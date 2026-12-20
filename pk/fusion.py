"""Fuse four independent wordings of one subject, conditional on a transfer signal."""
import argparse
import json

import numpy as np

from .collect import root, read_rows, save
from .comparisons import compare
from .engine import Engine
from .fusion_study import fit_policy
from .limits import GPU
from .study import arrays, grouped, frozen
from .transfer import fit_maps
from .variants import correct, predict
from . import popqa, worlds


def tensors(config, mapper, pair, split, n):
    d,s=pair
    natural=config["branch"]=="real"
    prefix="" if natural else "N"
    kind="real" if natural else "worlds"
    demo=config["demo"]
    mode=config["arm"]
    keys=[""] if natural else ["A","B"]
    scores,S=arrays(kind,split,"S",n,[prefix+s] if natural else [k+s for k in "NAB"],demo=demo)
    native=np.repeat(S[prefix+s].astype(float),len(keys),axis=0)
    projected=[]
    cost=[]
    for view in range(1,5):
        labels=[d] if natural else [k+d for k in "NAB"]
        stats,M=arrays(kind,split,"M",n,labels,demo=demo,view=view)
        changes=[]
        for k in keys:
            if mode=="delta":
                changes.append(mapper.delta(M[k+d]-M["N"+d]))
            else:
                changes.append(mapper.map(M[k+d])-S[prefix+s])
        projected.append(np.stack(changes,axis=1).reshape(len(native),-1) @ mapper.dst_basis)
        # Charge evidence passes only. The control queries are research overhead.
        cost.append(np.repeat([r["length"] if natural else r["prefix_tokens"] *
                               (2 if mode=="delta" else 1) for r in stats],len(keys)))
    observations=np.stack(projected,axis=1)
    costs=np.stack(cost,axis=1)
    reference=None
    valid=np.ones(len(native),dtype=bool)
    if not natural:
        informed=np.stack([S[k+s] for k in keys],axis=1).reshape(len(native),-1)
        reference=(informed-native)@mapper.dst_basis
    elif split=="cal":
        valid[:]=False
        informed=native.copy()
        for view in range(2,6):
            scores_alt,data=arrays(kind,split,"S",n,[s],view=view)
            use=np.array([a["correct"] for a in scores_alt]) & ~valid
            informed[use]=data[s][use]
            valid |= use
        reference=(informed-native)@mapper.dst_basis
    return observations,native,reference,scores,valid,costs


def evaluate(config, split, n):
    if not GPU and n>32:
        raise RuntimeError("Large fusion evaluations outside the local pilot")
    if split=="fusion":
        frozen("fusion",config)
    if not config["qualified"]:
        raise RuntimeError("No working transfer signal")
    kind=config["branch"]
    keys=[""] if kind=="real" else ["A","B"]
    rows=read_rows(kind,split)[:n]
    engine=Engine("S")
    patches=[{} for _ in range(n*len(keys))]
    diagnostics=[]
    for pair in config["sites"]:
        d,s=pair
        mapper=fit_maps(config["kind"],config["nfit"],config["rank"],config["demo"],
                        [(d,s)])[0][d,s]
        cal=tensors(config,mapper,pair,"cal",config["cal"])
        dev=tensors(config,mapper,pair,"dev",64)
        mask=cal[4]
        policy=fit_policy(cal[0][mask],cal[2][mask],dev[0],group_size=len(keys))
        if not policy.diagnostics["equivalence_passed"]:
            raise RuntimeError("Static filter failed the solver identity")
        obs,native,ref,base,_,tokens=tensors(config,mapper,pair,split,n)
        estimates,counts=policy.estimate(obs)
        policy.diagnostics["calibration_subjects"]=int(mask.sum())//len(keys)
        policy.diagnostics["exploratory"]=int(mask.sum())//len(keys)<64
        diagnostics.append(policy.diagnostics)
        offset=0.
        if config["arm"]=="key":
            u=native-mapper.dst_mean
            offset=(u@mapper.dst_basis)@mapper.dst_basis.T-u
        for key,v in estimates.items():
            change=(v@mapper.dst_basis.T+offset)*config["gain"]/len(config["sites"])
            for i,values in enumerate(change):
                patches[i].setdefault(key,{})[s]=(values,False)
    def run(i):
        row=rows[i]
        if kind=="real":
            ids,pos=engine.encode(popqa.prompt(row))
            output=predict(engine,ids,pos,patches[i],base[i])
            return {"id":row["id"],"scores":{k:float(correct(r,row)) for k,r in output.items()},"pred":output}
        content,span=worlds.prompt(row,"N",1,config["demo"])
        suffix,options,label=worlds.task(row,"A","direct")
        ids,pos=engine.encode((content+suffix,span))
        out=[predict(engine,ids,pos,patches[2*i+j],base[i]["N"],options) for j in range(2)]
        hits={k:sum(out[j][k]["pred"]==label^j for j in range(2))/2 for k in out[0]}
        return {"id":row["id"],"scores":hits,"pred":out}

    result=grouped(engine,"fusion-"+split,range(n),run,config)
    scores={k:[v["scores"][k] for v in result] for k in estimates}
    for prefix in (1,2,4):
        if scores[f"kalman_{prefix}"]!=scores[f"precision_{prefix}"]:
            raise ValueError("Equivalent solvers disagree on answer accuracy")
    reference=["view1","view2","view3","view4","mean_4","scalar_4"]
    metrics=compare(scores,config["method"],reference,.03)
    overhead={}
    if len(config["sites"])==1:
        for k,v in counts.items():
            indices=policy.order if not k.startswith("view") else [int(k[-1])-1]
            required=tokens[:,indices]
            overhead[k]=float((required*(np.arange(required.shape[1])<v[:,None])).sum(axis=1).mean())
    recall={}
    if kind=="real":
        native=np.asarray([a["correct"] for a in base])
        recall={k:dict(rescued=int(np.sum((~native)&(np.array(v)==1))),
                       broken=int(np.sum(native&(np.array(v)==0)))) for k,v in scores.items()}
    save(root()/f"fusion-{split}.json",dict(config=config,comparison=metrics,
         teacher_tokens_per_case=overhead,recall=recall,
         diagnostics=diagnostics,mean_views={k:float(v.mean()) for k,v in counts.items()},
         cost_scope="cached replay only, no online speed claim"))
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--split",choices=["dev","fusion"],default="dev")
    args=p.parse_args()
    cfg=json.loads((root()/args.config).read_text())
    print(evaluate(cfg,args.split,64 if args.split=="dev" else cfg["n"]))
