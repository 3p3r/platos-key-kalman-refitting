"""Estimate one held-out wording's student state from four teacher views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .collect import save
from .engine import Engine, guard
from .estimators import fit_map
from .late_common import Job, load, sha, check
from .signal_cache import load_views
from .popqa import prompt, normalize


def start(stage):
    j=Job("signal-"+stage)
    j.info["code"]={str(p):sha(p) for p in [Path("pk/signal_study.py"),Path("pk/signal_cache.py"),
                     Path("pk/estimators.py"),Path("pk/engine.py"),Path("pk/popqa.py"),
                     Path("docs/12-signal.md")]}
    return j


def recursive(z, c):
    # After whitening, additive noise has identity covariance in view space.
    # For diagonal c this is inverse variance weighting. Diffuse scalar prior.
    l=np.linalg.cholesky(c)
    t=np.linalg.solve(l,np.eye(len(c)))
    a=t@np.ones(len(c))
    y=t@z
    x=y[:,0]/a[0]
    p=1/a[0]**2
    for k in range(1,len(c)):
        g=p*a[k]/(1+p*a[k]**2)
        x+=g*(y[:,k]-a[k]*x)
        p*=1-g*a[k]
    return x,p


def gls(c):
    w=np.linalg.solve(c,np.ones(len(c)))
    return w/w.sum()


def stats(c):
    one=np.ones(len(c))/len(c)
    corr=c/np.sqrt(np.outer(c.diagonal(),c.diagonal()))
    return dict(mean_corr=float(corr[np.triu_indices(len(c),1)].mean()),
                effective=float(c.diagonal().mean()/(one@c@one)))


def fixture():
    a=np.arange(32,dtype=float).reshape(2,4,4)
    for c in (np.eye(4),np.diag([.1,.2,2,1]),np.eye(4)+2*np.ones((4,4))):
        x,p=recursive(a,c)
        w=gls(c)
        np.testing.assert_allclose(x,w@a,atol=1e-10)
        np.testing.assert_allclose(p,w@c@w)
    check(stats(np.ones((4,4)))["effective"]==1 and stats(np.eye(4))["effective"]==4,"Limit")
    rng=np.random.default_rng(1729)
    z=rng.normal(size=(1000,4,10))
    check(abs(float((recursive(z,np.eye(4))[0]**2).mean())-.25)<.02,"Independent-noise fixture")


def gram(e):
    return np.einsum("ivd,iwd->vw",e,e)/(len(e)*e.shape[-1])


def solve(x,y,a,b):
    m=fit_map(x[:,0],y[:,0],128)
    check(m.rank==128,"rank mismatch")
    z=m.map(a)
    cal=128
    target=b[:,-1]
    raw=z[cal:]
    bias=(z[:cal]-target[:cal,None]).mean(axis=0)
    c=gram(z[:cal]-target[:cal,None]-bias)
    e=raw-bias
    t=target[cal:]
    diag=np.diag(c.diagonal())
    best=int(np.argmin(c.diagonal()))
    predictions={"single":e[:,best],"mean":e.mean(axis=1)}
    controls={"raw_mean":raw.mean(axis=1),"constant":np.broadcast_to(target[:cal].mean(axis=0),t.shape),
              "student":b[cal:,0]-(b[:cal,0]-target[:cal]).mean(axis=0)}
    for i in range(4):
        controls[f"v{i+1}"]=e[:,i]
    desc={"single":dict(view=best+1,predicted=float(c[best,best])),
          "mean":dict(predicted=float(c.mean()))}
    for method,mat in [("kalman",diag),("gls",c)]:
        w=gls(mat)
        pred,var=recursive(e,mat)
        rev,_=recursive(e[:,::-1],mat[::-1,::-1])
        err=float(np.max(np.abs(pred-w@e)))
        reverse=float(np.max(np.abs(pred-rev)))
        check(max(err,reverse)<1e-8 and abs(w@mat@w-var)<1e-9,"Recursive discrepancy")
        desc[method]=dict(weights=w.tolist(),predicted=float(var),batch_error=err,reverse_error=reverse)
        predictions[method]=pred
    error={k:((v-t)**2).mean(axis=1) for k,v in {**predictions,**controls}.items()}
    info=dict(calibration=stats(c),panel=stats(gram(e-t[:,None])),covariance=c.tolist(),
              methods=desc,scale=float(m.scale),rank=m.rank)
    return predictions,info,error


def fit():
    fixture()
    j=start("fit")
    root=j.folder
    checksum=hashlib.sha256()
    def chunks(split):
        ids,aa,bb=[],[],[]
        for i in range(0,512,32):
            ix,m,s=load_views(Path("."),split,i,32)
            for arr in [m,s]:
                checksum.update(arr.tobytes())
            ids.extend(ix)
            aa.append(m)
            bb.append(s)
            j.update(None,group=[split,i])
        return ids,np.concatenate(aa),np.concatenate(bb)
    fitids,x,y=chunks("fit")
    devidos,a,b=chunks("dev")
    check(len(set(fitids+devidos))==1024,"ID overlap")
    manifest=load(Path("data/real.json"))
    check(len(set(r["group"] for k in ("fit","dev") for r in manifest[k][:512]))==1024,"Group overlap")
    pred,info,errors=solve(x,y,a,b)
    mse=[dict(id=id,errors={name:float(values[i]) for name,values in errors.items()})
         for i,id in enumerate(devidos[128:])]
    missed,hit=[],[]
    for i in range(128,512):
        def flag(role):
            meta=load(Path(f"runs/deezx/real-dev-{role}-d0-v1/{i}.json"))
            check(meta["id"]==devidos[i],"Label mismatch")
            return meta["correct"]
        if flag("S"):
            hit.append(i)
        elif flag("M"):
            missed.append(i)
    n=min(16,len(missed),len(hit))
    check(n>0,"No eligible groups")
    chosen=missed[:n]+hit[:n]
    subset={k:v[np.array(chosen)-128] for k,v in pred.items()}
    subset["wrong"]=np.roll(subset["gls"],1,axis=0)
    np.savez(root/"patches.npz",**subset)
    report=dict(methods=info,rows=mse,chosen=chosen,eligible=[len(missed),len(hit)],
                cache_sha=checksum.hexdigest(),patch_sha=sha(root/"patches.npz"),
                scripts=j.info["code"],manifest=sha("data/real.json"))
    save(root/"estimates.json",report)
    j.update(None,"done")
    print(info,report["eligible"],{k:float(v.mean()) for k,v in errors.items()})


def apply(limit):
    j=start(f"apply{limit}")
    path=j.folder
    fitdata=load(path/"estimates.json")
    check(fitdata["scripts"]==j.info["code"] and fitdata["manifest"]==sha("data/real.json")
          and fitdata["patch_sha"]==sha(path/"patches.npz"), "Source or input drift")
    with np.load(path/"patches.npz") as ar:
        patches=dict(ar)
    rows=load(Path("data/real.json"))["dev"]
    e=Engine("S")
    for k,i in enumerate(fitdata["chosen"][:limit]):
        out=path/"behavior"/f"{i}.json"
        if out.exists():
            continue
        r=rows[i]
        ids,pos=e.encode(prompt(r,5))
        check(len(ids)<=244 and r["id"]==fitdata["rows"][i-128]["id"],"Input mismatch")
        capture={}
        native=e.natural(ids,pos,capture=capture)["top"]
        identity=e.natural(ids,pos,patches={"5":(capture["5"],True)})["top"]
        check(native==identity,"Self identity")
        answers={"native":native}
        for name,arr in patches.items():
            answers[name]=e.natural(ids,pos,patches={"5":(arr[k],True)})["top"]
        record=dict(index=i,id=r["id"],answers=answers,aliases=r["answers"],self_line=identity)
        save(out,record)
        print(i,answers,flush=True)
        j.update(e,group=i)
    j.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["smoke","fit","1","8","32"])
    stage=p.parse_args().stage
    if stage=="smoke":
        fixture()
        for n in (1,8):
            for split in ("fit","dev"):
                ids,m,s=load_views(Path("."),split,0,n)
                print(split,n,m.shape,s.shape,guard())
    elif stage=="fit":
        fit()
    else:
        apply(int(stage))
