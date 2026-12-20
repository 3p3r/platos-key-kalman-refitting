"""Reproject the surviving rows away from a finite list of native traces."""
import argparse
from pathlib import Path

import numpy as np

from .book import start,cases,facts
from .book_solve import State
from .collect import save
from .engine import Engine
from .late_common import load, sha, check
from .late_eval import Adapted, greedy
from .late_format import read,write
from .late_solve import arrays,null_basis
from .popqa import PREFIX,prompt


def extra():
    tasks={}
    for i,name in enumerate(list(facts()[0])[:2]):
        tasks[f"fresh-{i}"]=[PREFIX+q+"\nA:" for q in
             (f"Which city serves as the capital of {name}?",f"{name} has which capital city?")]
    for i,r in enumerate(load(Path("data/real.json"))["dev"][8:12],8):
        tasks[f"new-{i}"]=[prompt(r)[0]]
    return tasks


def native_keys(e,text,ids):
    """Teacher force the native token string, retaining only prediction features."""
    x=e.tok.encode(text,add_special_tokens=False)
    check(0<len(ids)<=12 and len(x)+len(ids)<=256,"Trace length")
    keys=[]
    def get(layer,args):
        keys.append(args[0][0,-len(ids):].detach().cpu().numpy().copy())
    handle=e.blocks[-1].mlp.down_proj.register_forward_pre_hook(get)
    try:
        logits=e.forward(x+ids[:-1],-1,keep=len(ids))
        check(logits.reshape(len(ids),-1).argmax(-1).tolist()==ids,"Teacher-forced replay mismatch")
    finally:
        handle.remove()
    return keys[0]


def solve(e,folder,job):
    keys=[]
    for name,items in cases().items():
        if name=="fact-1" or name.startswith("other"):
            native=load(folder/"answers"/"local"/(name+".json"))["native"]
            for text,y in zip(items,native,strict=True):
                keys.append(native_keys(e,text,y["ids"]))
        job.update(e,group=name)
    old=Path("runs")/load(Path("reports/evidence/late-adapter.json"))["run"]
    anchors=arrays(old,"anchor",32)["keys"]
    k=np.vstack(keys).astype(float)
    basis=null_basis(np.vstack([anchors,k]))
    blocks={}
    for i in range(8):
        if i==1:
            continue
        path=folder/"features"/("revision-0.npz" if i==0 else f"base-{i}.npz")
        check(sha(path)==load(path.with_suffix(".json"))["sha"],"Retained feature drift")
        with np.load(path) as f:
            x=f["keys"].astype(float)
            blocks[i]=dict(z=x-(x@basis.T)@basis,**{j:f[j] for j in ("u","scale","tokens")})
    state=State.build(blocks,load(folder/"versions.json")["lam"])
    a,b=state.factors()
    dest=folder/"protected"
    digest=write(dest,a,b)
    a,b=read(dest)
    info=dict(rows=len(k),prompts=len(keys),basis_rank=len(basis),width=len(a),sha=digest,
              max_leak=float(np.abs(k@a.astype(float).T@b.astype(float).T).max()),
              bytes=(dest/"adapter_model.safetensors").stat().st_size)
    save(folder/"protected.json",info)
    print(info)


def run(stage):
    job=start("protect-"+stage)
    job.info["code"].update({p:sha(p) for p in ("pk/book_protect.py","docs/14-preservation.md")})
    folder=job.folder
    e=Engine("S")
    if stage=="solve":
        solve(e,folder,job)
    else:
        mlp=e.blocks[-1].mlp
        base=mlp.down_proj
        methods={"native":base}
        for name in ("final","protected"):
            meta=load(folder/"protected.json") if name=="protected" else load(folder/"versions.json")["final"]
            check(sha(folder/name/"adapter_model.safetensors")==meta["sha"],"Wrong weights")
            methods[name]=Adapted(base,*read(folder/name))
        known=cases()
        known.pop("switch")
        tasks=known if stage=="known" else extra()
        for key,items in tasks.items():
            path=folder/"answers"/"protection"/(key+".json")
            if path.exists():
                continue
            results={}
            for name in (["protected"] if stage=="known" else methods):
                mlp.down_proj=methods[name]
                ids=[e.tok.encode(s,add_special_tokens=False) for s in items]
                check(all(len(x)<=244 for x in ids),"Prompt length")
                results[name]=[greedy(e,x) for x in ids]
                mlp.down_proj=base
            save(path,results)
            print(key,{k:[r["line"] for r in v] for k,v in results.items()},flush=True)
            job.update(e,group=key)
    job.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["solve","known","fresh"])
    run(p.parse_args().stage)
