"""Compile a qualified single-block change and reload in a separate process."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .collect import root, read_rows, save
from .engine import Engine, guard, tokenizer
from .limits import GPU,remote_check
from .editing import project, edit
from .transfer import fit_maps
from .study import arrays
from . import worlds, popqa


def checksum(weight):
    return hashlib.sha256(weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def read_site(config):
    if len(config["sites"])!=1 or not config["reuse_passed"] or config["late"]:
        raise ValueError("A successful single-block reusable intervention is required")
    return config["sites"][0]


def extract(engine,row,config,synthetic=True):
    _,s=read_site(config)
    if synthetic:
        text,span=worlds.prompt(row,"N",1,config["demo"])
    else:
        text,span=popqa.prompt(row)
    ids,pos=engine.encode((text,span))
    hidden,inputs={},{}
    engine.forward(ids,pos,capture=hidden,inputs=inputs)
    return inputs[s],hidden[s],ids,pos


def score(engine,rows,config):
    result=[]
    for i,row in enumerate(rows):
        if i%32==0:
            remote_check(force=True)
        text,span=worlds.prompt(row,"N",1,config["demo"])
        item={"id":row["id"]}
        for field in ("direct","reword","code","shape"):
            suffix,options,label=worlds.task(row,"A",field)
            ids,pos=engine.encode((text+suffix,span))
            item[field]=engine.binary(ids,pos,options)|dict(label=label)
        result.append(item)
    return result


def apply(config,n,lam,gamma,shuffle):
    d,s=read_site(config)
    if n>100 or n<=0:
        raise ValueError("Only 1–100 development edits at this entry point")
    rows=read_rows("worlds","edit_dev")[:n]
    engine=Engine("S")
    layer=engine.blocks[int(s)-1].mlp.down_proj
    fit=read_rows("real","fit")[:config.get("projection_fit",256)]
    inputs=np.stack([extract(engine,r,config,False)[0] for r in fit])
    basis=project(inputs)
    A,donor=arrays("worlds","edit_dev","M",n,["A"+d,"N"+d],demo=config["demo"])
    if [r["id"] for r in rows]!=[r["id"] for r in A]:
        raise ValueError("Mismatched edit manifest")
    mapper=fit_maps(config["kind"],config["nfit"],config["rank"],config["demo"],[(d,s)])[0][d,s]
    observed=[extract(engine,r,config) for r in rows]
    if config["arm"]=="delta":
        change=mapper.delta(donor["A"+d]-donor["N"+d])
    else:
        change=mapper.map(donor["A"+d])-np.stack([r[1] for r in observed])
    change*=config["gain"]
    if shuffle:
        change=np.random.default_rng(popqa.seed("edit-shuffle")).permutation(change,axis=0)
    # Validate the additive edit site in FP32 precision relative to the actual model dtype.
    _,_,ids,pos=observed[0]
    suffix=worlds.task(rows[0],"A","direct")[0]
    ids=engine.tok.encode(engine.tok.decode(ids)+suffix,add_special_tokens=False)
    expected=engine.forward(ids,pos,patches={s:(change[0],False)})
    def one_token(module,args,out):
        result=out.clone()
        result[0,pos]+=torch.as_tensor(change[0],device=result.device,dtype=result.dtype)
        return result
    handle=layer.register_forward_hook(one_token)
    try:
        actual=engine.forward(ids,pos)
    finally:
        handle.remove()
    discrepancy=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
    if discrepancy>(0.01 if GPU else 1e-5) or int(actual.argmax())!=int(expected.argmax()):
        raise RuntimeError("MLP edit site did not reproduce the target intervention")
    start=time.monotonic()
    correction,info=edit(basis,np.stack([r[0] for r in observed]),change,lam,gamma)
    if not info["equivalence_passed"]:
        raise RuntimeError("RLS and batch fits disagree")
    with torch.no_grad():
        layer.weight.add_(torch.as_tensor(correction,device=engine.device,dtype=layer.weight.dtype))
    checkpoint=root()/"edited"
    if checkpoint.exists():
        raise FileExistsError("Use a fresh run directory for each standalone checkpoint")
    engine.model.save_pretrained(checkpoint,safe_serialization=True)
    engine.tok.save_pretrained(checkpoint)
    save(checkpoint/"audit.json",dict(n=n,config=config,lam=lam,gamma=gamma,shuffled=shuffle,
         edit_and_save_s=time.monotonic()-start,site_discrepancy=discrepancy,solver=info,
         checksum=checksum(layer.weight),predictions=score(engine,rows,config)))


def reload_student():
    guard()
    checkpoint=root()/"edited"
    saved=json.loads((checkpoint/"audit.json").read_text())
    cfg=saved["config"]
    _,s=read_site(cfg)
    # Create a fresh scorer with no teacher or activation handles.
    engine=Engine.__new__(Engine)
    engine.device="cuda" if GPU else "cpu"
    engine.tok=tokenizer("S")
    engine.model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,
                    dtype=torch.bfloat16 if GPU else torch.float32).to(engine.device).eval()
    engine.role="S"
    engine.blocks=engine.model.model.layers
    engine.calls=engine.tokens=0
    if checksum(engine.blocks[int(s)-1].mlp.down_proj.weight)!=saved["checksum"]:
        raise RuntimeError("Reloaded weights differ")
    rows=read_rows("worlds","edit_dev")[:saved["n"]]
    results=score(engine,rows,cfg)
    if results!=saved["predictions"]:
        raise RuntimeError("Reloaded predictions differ")
    save(root()/"reload.json",dict(n=len(rows),checksum=saved["checksum"],predictions=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("edit","reload"))
    parser.add_argument("--n",type=int,default=10)
    parser.add_argument("--lam",type=float,default=.1)
    parser.add_argument("--gamma",type=float,default=10.)
    parser.add_argument("--shuffle",action="store_true")
    args=parser.parse_args()
    if args.stage=="reload":
        reload_student()
    else:
        apply(json.loads((root()/"qualified.json").read_text()),args.n,args.lam,args.gamma,args.shuffle)
