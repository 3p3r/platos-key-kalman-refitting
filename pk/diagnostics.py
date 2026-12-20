"""Read-only analyses of cached activations and development gates."""
import argparse
from collections import Counter
import json
import numpy as np

from .collect import filename, records, root, save, read_rows
from .study import arrays, frozen
from .estimators import fit_map
from . import cohorts


def load(tag):
    return json.loads((root()/tag).read_text())


def coverage(split,n,nfit):
    rows=read_rows("real",split)[:n]
    fit=read_rows("real","fit")[:nfit]
    S,M=[records(filename("real",split,r),n) for r in ("S","M")]
    joint=cohorts.cohorts(rows,S,M)
    pairs=cohorts.swap_pairs(rows,S,M,fit)
    return dict(split=split,n=n,coverage={k:len(v) for k,v in joint.items()},
                pairs=len(pairs),fit_relations=Counter(r["prop"] for r in fit))


def variance(n,nfit):
    """Assess variability of five phrasings on development subjects only."""
    S,M=[arrays("real","fit",r,nfit,[key])[1][key] for r,key in (("S","7"),("M","8"))]
    result={}
    matrices=[]
    for role,key,fit in (("S","7",S),("M","8",M)):
        values=np.stack([arrays("real","dev",role,n,[key],view=v)[1][key]
                         for v in range(1,6)],axis=1).astype(float)
        total=np.mean(np.sum((fit-fit.mean(0))**2,axis=1))
        per_group=np.sum((values-values.mean(1,keepdims=True))**2,axis=2).mean(1)/total
        result[role]=dict(normalized_variance=float(np.mean(per_group)),n=n,
                          quantiles=np.percentile(per_group,[25,50,75]).tolist())
        matrices.append(values)
    model=fit_map(S,M,128)
    error=(model.map(matrices[0])-matrices[1])@model.dst_basis
    result["residual_correlation"]=np.corrcoef(error.transpose(1,0,2).reshape(5,-1)).tolist()
    result["error_norm_correlation"]=np.corrcoef(np.linalg.norm(error,axis=2).T).tolist()
    save(root()/f"variance-{nfit}-{n}.json",result)
    return result


def seal(n,nfit):
    data=load(f"natural-dev-{nfit}-{n}-r128-fixed16.json")
    swaps=data["swaps"]
    if n<128 or (swaps["n"]<20 and n<512):
        raise ValueError("Check at least 128 groups and expand to 512 when short of pairs")
    supported=(swaps["n"]>=20 and swaps["within"]["gain"]>=.1 and swaps["aligned"]["gain"]>=.05)
    return frozen("test",dict(nfit=nfit,rank=128,n=len(read_rows("real","test")),batch_width=16,
                              pair=data["rescue"]["pair"],swap_pair=swaps["pair"] if supported else None,
                              development_count=n,dev_swaps_supported=supported,
                              outcome="residual vs baseline AUROC, native versus same-subject patch gain",
                              controls=["native","noise","wrong","shuffled"],auroc_min=.03,rescue_min=.03))


def check_world_grid(names):
    """Select by development accuracy and predeclare the map family for each contrast."""
    grids=[load(name) for name in names]
    candidates={}
    for key in ("best","single","delta","raw","key"):
        from .transfer import label
        eligible=[]
        for grid in grids:
            item=grid["finalists"][key]
            info=grid["methods"][label(item)]
            d,s=item[0][0]
            order=(-info["direct"],info.get("teacher_tokens") or int(item[1]=="delta"),
                   len(item[0]),int(s.removeprefix("late")),int(d.removeprefix("late")),
                   item[2],grid["config"]["kind"]!="real")
            eligible.append((order,grid["config"],item))
        best=min(eligible,key=lambda entry:entry[0])
        candidates[key]=[best[1],best[2]]
    return candidates


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["coverage","variance","seal","select"])
    parser.add_argument("--n",type=int,default=32)
    parser.add_argument("--fit",type=int,default=256)
    parser.add_argument("--files",nargs="+")
    args=parser.parse_args()
    if args.stage=="coverage":
        print(coverage("dev",args.n,args.fit))
    if args.stage=="variance":
        print(variance(args.n,args.fit))
    if args.stage=="seal":
        print(seal(args.n,args.fit))
    if args.stage=="select":
        print(check_world_grid(args.files))
