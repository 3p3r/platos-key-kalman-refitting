"""PoC 1, the PoC 2 refitting check, and PoC 4 on aligned PopQA examples."""
import argparse
from itertools import product
import json
import time

import numpy as np

from . import cohorts, popqa
from .bank import fit_bank, oracle_report
from .collect import root, read_rows, save, records, filename
from .comparisons import compare
from .engine import Engine, SITES, guard
from .estimators import fit_map
from .limits import GPU
from .resolution import analyze
from .refit import refit
from .routing import fit_router
from .study import arrays, perturbation, grouped, frozen
from .variants import correct, predict


class Natural:
    def __init__(self, nfit, n, split, pilot):
        self.rows = read_rows("real",split)[:n]
        self.fit = read_rows("real","fit")[:nfit]
        self.split, self.nfit, self.n = split, nfit, n
        self.rank = 16 if nfit == 32 else (32 if pilot else 128)
        self.cfg = dict(nfit=nfit,n=n,rank=self.rank,split=split)
        self.S, self.s = arrays("real",split,"S",n,SITES["S"][:3])
        self.M, self.m = arrays("real",split,"M",n,SITES["M"][:3])
        self.fitS, self.Y = arrays("real","fit","S",nfit,SITES["S"][:3])
        self.fitM, self.X = arrays("real","fit","M",nfit,SITES["M"][:3])
        self.native = [r["correct"] for r in self.S]
        self.donor = [r["correct"] for r in self.M]
        self.allowed = (cohorts.cohorts(self.fit,self.fitS,self.fitM)["both"]
                        if all("correct" in r for r in self.fitS+self.fitM) else None)
        self.wrong = cohorts.wrong_fit(self.rows,self.fit)
        self.grid = [("8","7")] if pilot else list(product(self.X,self.Y))
        self.tag = f"{split}-{nfit}-{n}-r{self.rank}"
        if GPU and not pilot:
            self.tag+="-fixed16"
            self.cfg["batch_width"]=16

    def regression(self):
        fit_rows = [r|dict(group_id=r["group"],subject_token_count=s["subject_tokens"])
                    for r,s in zip(self.fit,self.fitS)]
        rows = [r|dict(group_id=r["group"],subject_token_count=s["subject_tokens"])
                for r,s in zip(self.rows,self.S)]
        result = analyze(self.Y["7"],self.X["8"],self.s["7"],self.m["8"],fit_rows,rows,
                         [not s["correct"] for s in self.fitS],np.logical_not(self.native),
                         [s["entropy"] for s in self.fitS],[s["entropy"] for s in self.S],self.rank)
        save(root()/f"residual-{self.tag}.json",result)
        print("Residual",result["status"],result.get("auroc_gain"),result.get("auroc_gain_ci95"))

    def methods(self,pair,extra=False):
        d,s = pair
        X,Y = self.X[d],self.Y[s]
        model = fit_map(X,Y,self.rank)
        rng = np.random.default_rng(popqa.seed("shuffle"))
        maps = {"aligned":model,"shuffled":fit_map(X[rng.permutation(len(X))],Y,self.rank)}
        if extra:
            if len(self.allowed) >= 64:
                k = len(self.allowed)
                maps.update(known=fit_map(X[self.allowed],Y[self.allowed],self.rank),
                            matched=fit_map(X[:k],Y[:k],self.rank))
            if self.nfit >= 257:
                maps["rank256"] = fit_map(X,Y,256)
            if self.nfit > X.shape[1]:
                maps["full"] = fit_map(X,Y,None)
            from collections import Counter
            counts = Counter(r["relation"] for r in self.fit)
            omit = sorted(counts,key=lambda k:(-counts[k],int(k)))[:2]
            excluded = popqa.excluded_subjects(omit)
            train = [i for i,r in enumerate(self.fit) if r["group"] not in excluded]
            self.held_train = len(train)
            maps["held_relation"] = fit_map(X[train],Y[train],self.rank)
            self.omit = omit
        return maps

    def selection(self, engine):
        mappings = {(d,s):fit_map(self.X[d],self.Y[s],self.rank) for d,s in self.grid}
        def evaluate(i):
            row = self.rows[i]
            ids,pos = engine.encode(popqa.prompt(row))
            patches = {f"{d}-{s}":{s:(mapper.map(self.m[d][i]),True)}
                       for (d,s),mapper in mappings.items()}
            responses = predict(engine,ids,pos,patches,self.S[i])
            return {"id":row["id"],"pred":responses,
                    "hits":{k:correct(v,row) for k,v in responses.items()}}
        scored = grouped(engine,"select-"+self.tag,range(self.n),evaluate,self.cfg)
        scores = {k:sum(v["hits"][k] for v in scored) for k in scored[0]["hits"]}
        d,s = min(self.grid,key=lambda pair:(-scores["-".join(pair)],int(pair[1]),int(pair[0])))
        print("Same-subject grid",scores)
        return [d,s],scores

    def controls(self,i,j,wrong,d,s,maps,carrier_state=None):
        target = self.s[s][j] if carrier_state is None else carrier_state[s]
        incoming = self.m[d][i]
        patches = {k:{s:(mapper.map(incoming),True)} for k,mapper in maps.items()}
        if wrong is not None:
            patches["wrong"] = {s:(maps["aligned"].map(self.X[d][wrong]),True)}
        delta = patches["aligned"][s][0]-target
        for r in range(5):
            patches[f"noise{r}"] = {s:(perturbation(target,delta,None,self.rows[i]["id"],r),False)}
        return patches

    def rescue(self, engine, pair):
        d,s = pair
        maps = self.methods(pair,True)
        def evaluate(i):
            row = self.rows[i]
            ids,pos = engine.encode(popqa.prompt(row))
            patches = self.controls(i,i,self.wrong[i],d,s,maps)
            pred = predict(engine,ids,pos,patches,self.S[i])
            out = {k:float(correct(v,row)) for k,v in pred.items()}
            out["native"] = float(self.native[i])
            out["noise"] = np.mean([out[f"noise{r}"] for r in range(5)])
            trace = {"id":row["id"],"pred":pred,"hits":out,
                     "displacement":float(np.linalg.norm(patches["aligned"][s][0]-self.s[s][i]))}
            if self.donor[i] and not self.native[i]:
                views = [engine.natural(*engine.encode(popqa.prompt(row,v)))["top"] for v in range(2,6)]
                trace.update(views=views,reworded=any(correct({"top":p},row) for p in views))
            return trace
        result = grouped(engine,"rescue-"+self.tag,range(self.n),evaluate,self.cfg|dict(pair=pair))
        if GPU and self.split=="dev" and self.tag.endswith("-fixed16"):
            selected=root()/("select-"+self.tag)
            for i,row in enumerate(result):
                earlier=json.loads((selected/f"case-{i}.json").read_text())
                if earlier["id"]!=row["id"] or earlier["pred"]["-".join(pair)]["top"]!=row["pred"]["aligned"]["top"]:
                    raise RuntimeError(f"Non-reproducible aligned answer at {i}")
        support = [i for i,r in enumerate(result) if "wrong" in r["hits"]]
        scores = {k:[result[i]["hits"][k] for i in support] for k in ["native","noise","wrong",*maps]}
        comparison = compare(scores,"aligned",["native","noise","wrong","shuffled"],.03)
        if self.split == "dev":
            comparison["decision"]="development_only"
        methods = {k:cohorts.accuracy(v,[self.native[i] for i in support],
                                      [self.donor[i] for i in support]) for k,v in scores.items()}
        held = [i for i,r in enumerate(self.rows) if r["relation"] in self.omit]
        held_scores = {k:sum(result[i]["hits"][k] for i in held) for k in ("native","aligned","held_relation")}
        overall = cohorts.accuracy([r["hits"]["aligned"] for r in result],self.native,self.donor)
        return dict(pair=pair,comparison=comparison,methods=methods,overall=overall,
                    without_wrong_donor=self.n-len(support),reworded_n=overall["donor_only_n"],
                    held_relations=dict(omit=self.omit,n=len(held),hits=held_scores,fit=self.held_train,
                                        status="insufficient coverage" if len(held)<50 else "evaluated"),
                    reworded=sum(r.get("reworded",False) for r in result),
                    total_hits={k:sum(r["hits"][k] for r in result) for k in ("aligned","native")})

    def swaps(self, engine, fixed=None):
        pairs = cohorts.swap_pairs(self.rows,self.S,self.M,self.fit)
        grid = [tuple(fixed)] if fixed else self.grid
        maps = {pair:self.methods(pair) for pair in grid}
        def evaluate(idx):
            i,j,wrong = pairs[idx]
            r,c = self.rows[i],self.rows[j]
            carrier = dict(c, question=r["question"].replace(r["subj"],c["subj"]))
            ids,pos = engine.encode(popqa.prompt(carrier))
            actual=None
            if carrier["question"] == c["question"]:
                base=self.S[j]
            else:
                actual={}
                base=engine.natural(ids,pos,capture=actual)
            if not correct(base,c):
                return {"skip":True}
            trials = {}
            for d,s in grid:
                label = f"{d}-{s}"
                patches = self.controls(i,j,wrong,d,s,maps[(d,s)],actual)
                patches["self"] = {s:(self.s[s][i],True)}
                responses = predict(engine,ids,pos,patches,base)
                responses["native"]={"top":base["top"]}
                hits = {k:float(correct(rec,r)) for k,rec in responses.items()}
                hits["noise"]=float(np.mean([hits[f"noise{q}"] for q in range(5)]))
                trials[label]={"hits":hits,"responses":responses}
            return dict(id=r["id"],donor=i,carrier=j,wrong_fit=wrong,trials=trials,
                        carrier_prompt=carrier["question"],pos=pos)
        result = grouped(engine,"swaps-"+self.tag,range(len(pairs)),evaluate,self.cfg)
        kept = [r for r in result if not r.get("skip")]
        if not kept:
            return dict(n=0, status="no eligible pairs", skipped=len(pairs))
        grid_scores = {}
        for label in kept[0]["trials"]:
            scores = {k:[r["trials"][label]["hits"][k] for r in kept]
                      for k in ("aligned","self","wrong","native","noise","shuffled")}
            grid_scores[label]=scores
        best = min(grid_scores,key=lambda label:(-np.mean(grid_scores[label]["aligned"]),
                                                  *map(int,reversed(label.split("-")))))
        chosen = grid_scores[best]
        controls = ["native","wrong","noise","shuffled"]
        return dict(n=len(kept),skipped=len(pairs)-len(kept),pair=best.split("-"),
                    status=("pilot" if self.n<128 else "underpowered" if len(kept)<20 else "evaluated"),
                    grid={k:float(np.mean(v["aligned"])) for k,v in grid_scores.items()},
                    aligned=compare(chosen,"aligned",controls,.05),
                    within=compare(chosen,"self",controls,.10))

    def variants(self, engine, stage, s, predictions):
        def evaluate(i):
            row = self.rows[i]
            ids,pos = engine.encode(popqa.prompt(row))
            # RLS and ridge often generate byte-identical inputs at model precision.
            # Reuse only predictions with the very same intervention tensor.
            patches,seen,source={},{},{}
            for k,a in predictions.items():
                key=a[i].astype(np.float32).tobytes() if not GPU else a[i].tobytes()
                source[k]=seen.setdefault(key,k)
                if source[k]==k:
                    patches[k]={s:(a[i],True)}
            unique = predict(engine,ids,pos,patches,self.S[i])
            preds = {k:unique[name] for k,name in source.items()}
            return {"id":row["id"],"pred":preds,"unique_inputs":len(unique),
                    "hits":{k:correct(v,row) for k,v in preds.items()}}
        result = grouped(engine,stage+"-"+self.tag,range(self.n),evaluate,
                         self.cfg|dict(student_site=s,methods=list(predictions)))
        return {k:np.array([v["hits"][k] for v in result]) for k in predictions}

    def routing(self, engine,pair):
        d,s = pair
        bank = fit_bank(self.X[d],self.Y[s],self.fit)
        lock=frozen("test")
        screen=root()/f'natural-dev-{self.nfit}-{lock["development_count"]}-r128-fixed16.json'
        data=json.loads(screen.read_text())["rescue"]
        options=["aligned","rank256","full","known","matched"]
        chosen=max((k for k in options if k in data["methods"]),key=lambda k:data["methods"][k]["accuracy"])
        global_maps=self.methods(pair,True)
        bank["primary"]=global_maps["aligned"]
        bank["best"]=global_maps[chosen]
        estimates = {k:r.map(self.m[d]) for k,r in bank.items()}
        scores = self.variants(engine,"bank",s,estimates)
        scores["native"] = np.array(self.native)
        report = oracle_report(scores)
        report["strongest_global_configuration"]=chosen
        report["pair"] = pair
        specialists = [k[8:] for k in bank if k.startswith("special:")]
        report["specialists"] = {k:sum(r["relation"]==k for r in self.fit) for k in specialists}
        if self.split=="routing":
            report["decision"]="frozen_stage_B"
        if report["decision"] in ("advance_to_routing","frozen_stage_B"):
            router = fit_router(self.fit,specialists)
            selected = []
            start = time.perf_counter()
            for row in self.rows:
                post = router.posterior(row)
                if not np.allclose(post[-1],router.complete_posterior(row)):
                    raise RuntimeError("Prefix update mismatch")
                selected.append([router.choose(p) for p in post])
            report["routing_seconds"]=time.perf_counter()-start
            for t in range(3):
                scores[f"prefix{t+1}"] = [scores["special:"+k[t] if k[t]!="global" else "global"][i]
                                           for i,k in enumerate(selected)]
            scores["true_relation"] = [scores.get("special:"+row["relation"],scores["global"])[i]
                                       for i,row in enumerate(self.rows)]
            controls = ["native","best","primary","global"] + [k for k in scores if k.startswith("special:")]
            report["route"]=compare(scores,"prefix3",controls,.03)
            report["full_question"]=cohorts.accuracy(scores["prefix3"], self.native,self.donor)
            if self.split=="dev":
                frozen("routing",dict(pair=pair,nfit=self.nfit,rank=self.rank,
                       n=len(read_rows("real","routing")),specialists=specialists,
                       threshold=.6,minimum_gain=.03))
        save(root()/f"bank-{self.tag}.json",report)
        print("Oracle",report["decision"], report["headroom_over_best_fixed"],
              report["headroom_over_random_or_global_oracle"])

    def sequential(self,engine,pair):
        d,s=pair
        predictions, diag=refit(self.X[d],self.Y[s],self.m[d])
        if max(t["relative_error"] for t in diag)>=1e-5:
            raise ValueError("RLS disagrees with batch solution")
        scores = self.variants(engine,"refit",s,predictions)
        results = {k:cohorts.accuracy(v,self.native,self.donor) for k,v in scores.items()}
        from .refit_summary import summarize_refit
        save(root()/f"refit-{self.tag}.json",dict(diagnostics=diag,methods=results,pair=pair,
             summary=summarize_refit(scores,diag,native=self.native)))
        print("refit",len(diag),"prefix comparisons")

    def main(self, stage):
        if stage=="refit" and self.rank==32 and self.nfit==256 and self.n==32 and self.split=="dev":
            self.sequential(Engine("S"),["8","7"])
            return
        if self.allowed is None:
            raise ValueError("Native answers required for this study")
        if stage in ("screen","confirm"):
            self.regression()
        engine = Engine("S")
        if stage in ("screen","confirm"):
            if stage=="screen":
                pair,scores=self.selection(engine)
                fixed=None
            else:
                lock=frozen("test")
                if lock["nfit"]!=self.nfit or lock["rank"]!=self.rank or lock["n"]!=self.n:
                    raise RuntimeError("Frozen evaluation settings changed")
                pair,scores,fixed=lock["pair"],None,lock.get("swap_pair")
            swaps = self.swaps(engine,fixed) if stage=="screen" or fixed else {"n":0,"status":"development stop"}
            rescue = self.rescue(engine,pair)
            counts = {k:len(v) for k,v in cohorts.cohorts(self.rows,self.S,self.M).items()}
            print("Natural",counts,"swaps",swaps["n"],"pair",pair,rescue["total_hits"])
            save(root()/f"natural-{self.tag}.json",dict(cfg=self.cfg,selection=scores,
                 cohorts=counts,fit_joint=len(self.allowed),swaps=swaps,rescue=rescue))
        else:
            lock=frozen("routing" if self.split=="routing" else "test")
            if self.nfit!=lock["nfit"] or self.rank!=lock["rank"] or (
                    self.split=="routing" and self.n!=lock["n"]):
                raise RuntimeError("Different settings than the frozen map")
            pair=lock["pair"]
            if stage=="refit":
                self.sequential(engine,pair)
            elif stage=="bank":
                self.routing(engine,pair)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["screen","confirm","refit","bank"])
    parser.add_argument("--split",default="dev",choices=["dev","test","routing"])
    parser.add_argument("--fit",type=int,required=True)
    parser.add_argument("--n",type=int,required=True)
    parser.add_argument("--pilot",action="store_true")
    a=parser.parse_args()
    if a.stage=="confirm" and a.split!="test" or a.split=="test" and a.stage!="confirm":
        parser.error("Only a frozen confirmation may score the test partition")
    if a.split=="routing" and a.stage!="bank":
        parser.error("PoC 4 held-out partition")
    if a.split!="dev":
        frozen(a.split)
    if not GPU and a.n>32:
        parser.error("Only a small pilot runs locally")
    guard()
    Natural(a.fit,a.n,a.split,a.pilot).main(a.stage)
