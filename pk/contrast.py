"""Paired comparisons and admission decisions for a complete transfer experiment."""
import argparse
import json

import numpy as np

from .collect import root, save
from .comparisons import compare
from .diagnostics import check_world_grid, load
from .study import frozen
from .transfer import label


def controlled_id(config, item, split, n):
    stem = label(item).replace(":", "-")
    return (f'controlled-{config["kind"]}-{config["nfit"]}-{config["rank"]}-'
            f'{split}-{n}-d{int(config["demo"])}-{stem}')


def paired_preference(candidates, split, indices):
    """Read paired choices directly, retaining each subject as a single observation."""
    ids = None
    accuracy = {}
    for arm in ("delta","raw","key"):
        name = controlled_id(*candidates[arm],split,indices.stop) + "-direct"
        rows = [load(f"{name}/case-{i}.json") for i in indices]
        observed = [row["id"] for row in rows]
        if ids is not None and observed != ids:
            raise ValueError("Incompatible pairs")
        ids = observed
        accuracy[arm] = [np.mean([r[w]["aligned"]["label"] == r[w]["aligned"]["pred"]
                                 for w in "AB"]) for r in rows]
    return compare(accuracy,"delta",["raw","key"],.03)


def decide(candidates,split="dev",seal=False):
    config, best = candidates["best"]
    if config["late"] or config["pilot"]:
        raise ValueError("Readout and wiring pilots cannot enter selection")
    ids=range(32,256) if split=="dev" else range(512)
    self_scores=load(f'self-d{int(config["demo"])}-selection.json')
    control={k:v["direct"]-.5 for k,v in self_scores.items()}
    early=max(v for k,v in control.items() if not k.startswith("late"))
    late=max(v for k,v in control.items() if k.startswith("late"))
    results={}
    for name in ("best","single"):
        cfg, item = candidates[name]
        run=controlled_id(cfg,item,split,ids.stop)
        direct,reword,shape = [load(f"{run}-{field}.json") for field in ("direct","reword","shape")]
        if any(r["comparison"]["n"]!=len(ids) for r in (direct,reword,shape)):
            raise ValueError("Missing evaluation groups")
        direction = direct["breakdown"]["direction"]
        passes = (direct["meets_direct_criterion"] and
                  direction["gold_direction_flips"]>direction["opposite_direction_flips"])
        reuse = passes and reword["comparison"]["decision"]=="advance" and shape["damage"]<=.03
        results[name]=dict(config=cfg, item=item,run=run, direct=direct["comparison"],
                           both=direct["paired"],direction=direction,reword=reword["comparison"],
                           shape_loss=shape["damage"],direct_criteria=passes,reuse_criteria=reuse)
    preference=paired_preference(candidates,split,ids)
    result=dict(subject_self_gain=early,late_self_gain=late,
                finalists=results,delta_over_keys=preference,split=split)
    if split=="dev":
        if max(v["direct"]["gain"] for v in results.values())<.05:
            result["decision"]=("inconclusive_site" if early<.10 else "engineering_stop")
        elif not any(v["direct_criteria"] for v in results.values()):
            result["decision"]="inconclusive"
        else:
            result["decision"]="eligible_for_confirmation"
        if seal:
            if result["decision"]!="eligible_for_confirmation":
                raise RuntimeError("No eligible early intervention")
            frozen("worlds-test",dict(candidates=list(candidates.values()),selection=candidates,
                    n=512,accuracy=.60,benefit=.05,max_damage=.03,preference=.03))
    else:
        result["decision"]="advance" if results["best"]["direct_criteria"] else "no_transfer_pass"
        result["persistence_eligible"]=results["single"]["reuse_criteria"]
    save(root()/f"contrast-{split}.json",result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--grids",nargs=2)
    p.add_argument("--test",action="store_true")
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    if args.test:
        candidates=frozen("worlds-test")["selection"]
    else:
        if not args.grids:
            p.error("Provide both complete development grids")
        for file in args.grids:
            data=load(file)
            if (len(data["methods"])!=60 or data["config"]["late"] or
                any(v["n"]!=224 for v in data["methods"].values())):
                p.error("The full development grid is required")
        if {load(f)["config"]["kind"] for f in args.grids}!={"real","worlds"}:
            p.error("Both map families are required")
        candidates=check_world_grid(args.grids)
    print(decide(candidates,"test" if args.test else "dev",args.seal)["decision"])


if __name__=="__main__":
    main()
