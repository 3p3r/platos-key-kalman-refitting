"""Evaluate frozen single- and multi-site transfer candidates with matched controls."""
import argparse
import json

import numpy as np

from .collect import root, read_rows, save, records, filename
from .comparisons import compare, paired_worlds
from .engine import Engine
from .limits import GPU
from .estimators import fit_map
from .popqa import normalize, seed
from .study import grouped, perturbation, frozen
from .transfer import synthetic, fit_maps, label, patch
from .variants import predict, unrestricted
from .worlds import prompt, task


def assessments(rows, methods):
    """Aggregate scores within pairs before resampling subjects."""
    metrics, scores, both = {}, {}, {}
    for method in methods:
        pairs = [{w:row[w][method] for w in "AB"} for row in rows]
        hits = np.asarray([[a["pred"] == a["label"] for a in pair.values()] for pair in pairs])
        scores[method] = hits.mean(axis=1)
        both[method] = hits.all(axis=1).astype(float)
        metrics[method] = dict(accuracy=float(hits.mean()), both=float(both[method].mean()),
                               pairs=len(hits), correct=int(hits.sum()),
                               unrestricted=float(np.mean([[a["exact"] for a in pair.values()]
                                                           for pair in pairs])))
    return metrics,scores,both


def assess_controlled(rows, arm, field):
    controls = ["native", "random_pairs","irrelevant","shuffled"]
    metrics, scores, both = assessments(rows,controls+["aligned","reverse"]+[f"noise{i}" for i in range(5)])
    scores["noise"]=np.mean([scores[f"noise{i}"] for i in range(5)],axis=0)
    full=compare(scores,"aligned",controls+["noise"],.05)
    paired=compare(both,"aligned",["random_pairs"],0.)
    passed=(full["decision"]=="advance" and paired["decision"]=="advance"
            and metrics["aligned"]["accuracy"]>=.60)
    result=dict(arm=arm,task=field,scores=metrics,comparison=full,paired=paired,
                meets_direct_criterion=passed if field=="direct" else None)
    if field in ("direct","reword"):
        details=paired_worlds([{w:x[w]["aligned"] for w in "AB"} for x in rows])
        result["aligned_details"]={k:v for k,v in details.items() if not isinstance(v,list)}
    return result


def controlled(engine,config,item,split,indices,fields,greedy=False):
    demo,kind,nfit,rank=(config[k] for k in ("demo","kind","nfit","rank"))
    n=max(indices)+1
    rows=read_rows("worlds",split)[:n]
    rec,stu=synthetic(split,"S",n,demo)
    _,donor=synthetic(split,"M",n,demo,keys="NABI")
    sites,arm,gain=item
    late=config["late"]
    sites=[tuple(p) for p in sites]
    fitted,X,Y=fit_maps(kind,nfit,rank,demo,sites)
    permutation=np.random.default_rng(seed("shuffle")).permutation(nfit)
    shuffled={(d,s):fit_map(X[d][permutation],Y[s],rank) for d,s in sites}
    order=np.random.default_rng(seed("pair-order")).permutation(indices)
    opposite={int(v):(int(order[(j+1)%len(order)]),j%2) for j,v in enumerate(order)}
    name=label(item).replace(":","-")
    run=f"controlled-{kind}-{nfit}-{rank}-{split}-{n}-d{int(demo)}-{name}"
    def do(i,field):
        row=rows[i]
        text,span=prompt(row,"N",1,demo)
        t="direct" if field=="bare" else field
        suffix,options,_=task(row,"A",t)
        if field=="bare":
            text="Record for "+row["name"]
            span=(len("Record for "),len(text))
        ids,pos=engine.encode((text+suffix,span))
        if late:
            pos=len(ids)-1
        native=stu
        if field=="bare":
            cache={}
            base=engine.binary(ids,pos,options,capture=cache)
            native={"N"+s:{i:cache[s]} for _,s in sites}
        else:
            base=rec[i]["N"] if field=="direct" else engine.binary(ids,pos,options)
        result={"id":row["id"],"pos":pos,"name":row["name"]}
        if i==indices[0]:
            result.update(prompt=text+suffix,tokens=engine.tok.convert_ids_to_tokens(ids))
        for w,reverse in [("A","B"),("B","A")]:
            answer=task(row,w,t)[2]
            j,flip=opposite[i]
            # Each permuted donor is used once. Match half the colors, reverse half.
            wrong_w="A" if (rows[j]["red"]==row["red"]) == ((w=="A")!=bool(flip)) else "B"
            changes={
                "aligned":patch(item,fitted,donor,native,i,w),
                "reverse":patch(item,fitted,donor,native,i,reverse),
                "irrelevant":patch((sites,"delta",gain),fitted,donor,native,i,"I"),
                "shuffled":patch(item,shuffled,donor,native,i,w),
                "random_pairs":patch(item,fitted,donor,native,i,wrong_w,j)}
            pred=predict(engine,ids,pos,changes,base,options)
            noise_changes={}
            for k in range(5):
                noise={}
                for d,s in sites:
                    key=s.removeprefix("late")
                    v,replace=changes["aligned"][key]
                    x=native["N"+s][i]
                    disp=(v-x)*float(replace) if replace else v
                    if len(sites)>1:
                        disp=np.array([pred["aligned"]["norms"][key][2]])
                    basis=fitted[d,s].dst_basis if arm=="delta" else None
                    noise[key]=(perturbation(x,disp,basis,row["id"]+s,k),False)
                noise_changes[f"noise{k}"]=noise
            pred.update(predict(engine,ids,pos,noise_changes,base,options))
            pred["native"]=base
            if greedy:
                lines=unrestricted(engine,ids,pos,changes)
                for key,line in lines.items():
                    normalized=normalize(line["top"])
                    pred[key]=pred[key]|dict(generation=line["top"],outside=normalized not in options,
                                               greedy_hit=normalized==options[answer])
            if field=="direct":
                pred["text"]=rec[i][w]
            else:
                content,actual=prompt(row,w,1,demo)
                pred["text"]=engine.binary(*engine.encode((content+suffix,actual)),options)
            result[w]={key:val|dict(label=answer,exact=normalize(val["top"])==options[answer])
                       for key,val in pred.items()}
        return result

    results={}
    for field in fields:
        cases=grouped(engine,run+"-"+field,indices,lambda i:do(i,field),
                      config|dict(item=json.loads(json.dumps(item)),task=field,greedy=greedy))
        report=assess_controlled(cases,name,field)
        from .transfer_summary import summarize
        report["breakdown"]=summarize({field:cases},records(filename("worlds",split,"M",demo),n))["tasks"][field]
        report["text_accuracy"]=assessments(cases,["text"])[0]["text"]["accuracy"]
        if greedy:
            report["greedy"]={key:{k:float(np.mean([row[w][key][k] for row in cases for w in "AB"]))
                                    for k in ("greedy_hit","outside")}
                              for key in cases[0]["A"] if "generation" in cases[0]["A"][key]}
        if field=="shape":
            report["damage"]=report["scores"]["native"]["accuracy"]-report["scores"]["aligned"]["accuracy"]
        save(root()/f"{run}-{field}.json",report)
        print(name,field,report["comparison"]["gain"],report["scores"]["aligned"])
        results[field]=report
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("grid",help="grid metrics filename in the active run")
    p.add_argument("--which",choices=["single","best","key","delta","raw"],default="best")
    p.add_argument("--tasks",nargs="+",choices=["direct","reword","shape","code","bare"],default=["direct"])
    p.add_argument("--split",choices=["dev","test"],default="dev")
    p.add_argument("--greedy",action="store_true",help="Also generate full first lines")
    a=p.parse_args()
    grid=json.loads((root()/a.grid).read_text())
    config=grid["config"]
    item=grid["finalists"][a.which]
    if a.split=="test":
        lock=frozen("worlds-test")
        if [config,item] not in lock["candidates"]:
            p.error("This candidate was not frozen")
        ids=range(512)
    else:
        ids=range(32) if config["pilot"] else range(32,256)
    if len(ids)>32 and not GPU:
        p.error("Local limit")
    if config["late"] and a.tasks!=["direct"]:
        p.error("Only the direct question is eligible for readout patches")
    controlled(Engine("S"),config,item,a.split,ids,a.tasks,a.greedy)
