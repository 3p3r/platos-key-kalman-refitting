"""PoC 3. Direct text and intervention gates on counterbalanced pairs."""
import argparse
from itertools import product
import json

import numpy as np

from .collect import filename, read_rows, records, root, save
from .comparisons import paired_worlds, compare
from .engine import Engine,SITES,guard
from .estimators import fit_map
from .limits import GPU
from .popqa import seed
from .study import arrays, grouped, perturbation, frozen
from .variants import predict
from . import worlds

EARLY = {r:list(map(str,ids[:3])) for r,ids in SITES.items()}
LATE = {r:["late"+str(i) for i in ids[3:]] for r,ids in SITES.items()}


def summary(pairs):
    data = paired_worlds(pairs)
    return {k:v for k,v in data.items() if not isinstance(v,list)}


def direct(demo=False,n=32):
    results={}
    for role in ("S","M"):
        data=records(filename("worlds","dev",role,demo),n)
        neutral = [{w:x["N"]|{"label":x[w]["label"]} for w in "AB"} for x in data]
        results[role]=dict(informed=summary(data),neutral=summary(neutral),
                           identity=max(r["identity"] for r in data))
        if results[role]["neutral"]["direct"]!=0.5:
            raise RuntimeError("Unpatched student saw evidence")
    passed=all(v["informed"]["direct"]>=0.85 for v in results.values())
    results.update(passed=passed,demo=demo)
    print(results)
    save(root()/f"direct-{int(demo)}-{n}.json",results)
    return passed


def batch_pairs(rows):
    keys=rows[0]["A"]
    return {method:[{w:r[w][method] for w in "AB"} for r in rows] for method in keys}


def self_controls(engine, rows, rec, states, demo):
    def apply(i):
        row=rows[i]
        text,span=worlds.prompt(row,"N",1,demo)
        suffix,opts,_=worlds.task(row,"A","direct")
        ids,pos=engine.encode((text+suffix,span))
        result={"id":row["id"]}
        for w in "AB":
            gold=rec[i][w]["label"]
            early = {s:{s:(states[w+s][i],True)} for s in EARLY["S"]}
            early["multiple"]={s:(states[w+s][i],True) for s in EARLY["S"]}
            early["multiple-add"]={s:((states[w+s][i]-states["N"+s][i])/3,False) for s in EARLY["S"]}
            late = {s:{s[4:]:(states[w+s][i],True)} for s in LATE["S"]}
            base=rec[i]["N"]
            predictions = predict(engine,ids,pos,early,base,opts)
            predictions.update(predict(engine,ids,len(ids)-1,late,base,opts))
            result[w]={k:v|dict(label=gold) for k,v in predictions.items()}
        return result
    tag="" if len(rows)==32 else "-selection"
    trials=grouped(engine,f"self-binary-d{int(demo)}"+tag,
                   range(32 if tag else 0,len(rows)),apply,dict(demo=demo))
    scores={k:summary(v) for k,v in batch_pairs(trials).items()}
    print("Self", {k:v["direct"] for k,v in scores.items()})
    save(root()/f"self-d{int(demo)}{tag}.json",scores)
    return scores


def synthetic(split,role,n,demo,view=1,keys="NAB"):
    fields=[w+s for w in keys for s in EARLY[role]+LATE[role]]
    return arrays("worlds",split,role,n,fields,demo=demo,view=view)


def fit_maps(kind, n, rank, demo, pairs):
    site_keys = {role:sorted({p[j] for p in pairs}) for j,role in enumerate(("M","S"))}
    if kind=="worlds":
        X = synthetic("fit","M",n,demo,keys="N")[1]
        Y = synthetic("fit","S",n,demo,keys="N")[1]
        X,Y = ({k[1:]:v for k,v in states.items()} for states in (X,Y))
    else:
        X,Y=(arrays("real","fit",r,n,site_keys[r])[1] for r in ("M","S"))
    return {(d,s):fit_map(X[d],Y[s],rank) for d,s in pairs},X,Y


def development_grid(pilot, late=False):
    if late:
        return [(tuple([pair]),"delta",1.) for pair in zip(LATE["M"],LATE["S"])] + [
            (tuple([pair]),"key",1.) for pair in zip(LATE["M"],LATE["S"])]
    pairs=[(("8","7"),)] if pilot else [(p,) for p in product(EARLY["M"],EARLY["S"])]
    if not pilot:
        pairs.append(tuple(zip(EARLY["M"],EARLY["S"])))
    return [(sites,method,alpha) for sites in pairs for method in ["delta","key"]
            for alpha in ([1.] if pilot else [0.5,1.,2.])]


def label(item):
    sites,method,alpha=item
    return "+".join(f"{d}-{s}" for d,s in sites)+f":{method}:{alpha:g}"


def patch(item, maps, teacher, student, index, w, donor_index=None):
    sites,method,alpha=item
    source=index if donor_index is None else donor_index
    result={}
    for d,s in sites:
        mapper=maps[(d,s)]
        target=student["N"+s][index]
        informed=teacher[w+d][source]
        change=(mapper.delta(informed-teacher["N"+d][source]) if method=="delta"
                else mapper.map(informed)-target)
        if method=="key":
            # At downstream blocks recompute interpolation against the live residual.
            factor=alpha/len(sites)
            result[s.removeprefix("late")]=(mapper.map(informed),True if factor==1 else factor)
        else:
            result[s.removeprefix("late")]=(alpha*change/len(sites),False)
    return result

def study(engine, split, n, kind, nfit, rank, demo, pilot=False, late=False, self_only=False):
    rows=read_rows("worlds",split)[:n]
    rec,student=synthetic(split,"S",n,demo)
    if self_only:
        return self_controls(engine,rows,rec,student,demo)
    teacher_info,teacher=synthetic(split,"M",n,demo,keys="NABI")
    grid=development_grid(pilot,late)
    sites=sorted({p for item in grid for p in item[0]})
    maps,X,Y=fit_maps(kind,nfit,rank,demo,sites)
    tag=f"{kind}-n{nfit}-r{rank}-d{int(demo)}-{split}-{n}" + ("-late" if late else "")
    cfg=dict(kind=kind,nfit=nfit,rank=rank,demo=demo,late=late,pilot=pilot)
    start=0 if pilot else 32
    def run(i):
        text,span=worlds.prompt(rows[i],"N",1,demo)
        suffix,options,_=worlds.task(rows[i],"A","direct")
        ids,pos=engine.encode((text+suffix,span))
        if late:
            pos=len(ids)-1
        out={"id":rows[i]["id"]}
        for w in "AB":
            methods={label(item):patch(item,maps,teacher,student,i,w) for item in grid}
            pred=predict(engine,ids,pos,methods,rec[i]["N"],options)
            out[w]={k:v|dict(label=rec[i][w]["label"]) for k,v in pred.items()}
        return out
    cases=grouped(engine,"world-grid-"+tag,range(start,n),run,cfg)
    scored={k:summary(v) for k,v in batch_pairs(cases).items()}
    tokens=sum((r.get("direct_tokens") if late else r.get("prefix_tokens")) or 0
               for r in teacher_info[start:n])
    # Debit one complete teacher pass per informed observation, plus neutral
    # for differences. The neutral pass can be shared across opposite worlds.
    for item in grid:
        scored[label(item)]["teacher_tokens"]=tokens*(3 if item[1]=="delta" else 2) if tokens else None
    def rank_key(item):
        return (-scored[label(item)]["direct"],scored[label(item)]["teacher_tokens"] or int(item[1]=="delta"),len(item[0]),
                int(item[0][0][1].removeprefix("late")),int(item[0][0][0].removeprefix("late")),item[2])
    best=min(grid,key=rank_key)
    finalists={"best":best,"single":min([item for item in grid if len(item[0])==1],key=rank_key)}
    for arm in ("key","delta"):
        finalists[arm]=min((item for item in grid if item[1]==arm),key=rank_key)
    raw=[item for item in grid if item[1]=="key" and item[2]==1 and len(item[0])==1]
    finalists["raw"]=min(raw,key=rank_key)
    print(tag, "best",label(best), scored[label(best)])
    save(root()/f"world-grid-{tag}.json",dict(config=cfg,methods=scored,finalists=finalists))
    return finalists,scored


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["text","self","pilot","grid","late"])
    parser.add_argument("--demo",action="store_true")
    parser.add_argument("--kind",choices=["real","worlds"],default="real")
    parser.add_argument("--fit",type=int,default=256)
    parser.add_argument("--n",type=int,default=32)
    a=parser.parse_args()
    if not direct(a.demo) or a.stage=="text":
        return
    if a.n>32 and not GPU:
        parser.error("Local pilot ends at 32")
    if a.stage=="late" and a.kind!="worlds":
        parser.error("Use matching neutral readout maps")
    engine=Engine("S")
    pilot=a.stage=="pilot" or (a.stage=="late" and a.n==32)
    rank=16 if a.fit==32 else (32 if pilot else 128)
    study(engine,"dev",a.n,a.kind,a.fit,rank,
          a.demo,pilot,a.stage=="late",a.stage=="self")


if __name__=="__main__":
    main()
