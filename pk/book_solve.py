"""Versioned dual ridge with one block per assertion, on fixed projected keys."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .book import start
from .collect import save
from .late_common import sha, load, check
from .late_format import write, read
from .late_solve import arrays, null_basis


def inverse(m):
    return cho_solve(cho_factor(m),np.eye(len(m)))


def error(a,b):
    return float(np.linalg.norm(a-b)/max(1e-30,np.linalg.norm(b)))


@dataclass
class State:
    blocks: dict
    lam: float
    h: np.ndarray

    @property
    def z(self):
        return np.concatenate([d["z"] for d in self.blocks.values()])

    @classmethod
    def build(cls,blocks,lam=None):
        check(bool(blocks), "No active rows, detach adapter")
        z=np.concatenate([d["z"] for d in blocks.values()])
        g=z@z.T
        if lam is None:
            lam=float(.001*np.median(g.diagonal()))
        check(lam>0, "Degenerate keys")
        return cls(blocks,lam,inverse(g+lam*np.eye(len(g))))

    def delete(self,key):
        rows=np.concatenate([np.full(len(b["z"]),i) for i,b in self.blocks.items()])
        keep,drop=np.where(rows!=key)[0],np.where(rows==key)[0]
        check(len(drop)>0 and len(keep)>0, "Unknown or last assertion")
        hk=self.h[np.ix_(keep,drop)]
        h=self.h[np.ix_(keep,keep)]-hk@inverse(self.h[np.ix_(drop,drop)])@hk.T
        return State({i:b for i,b in self.blocks.items() if i!=key},self.lam,(h+h.T)/2)

    def append(self,key,b):
        check(key not in self.blocks,"Remove previous assertion first")
        z=b["z"]
        u=self.z@z.T
        v=self.h@u
        t=inverse(z@z.T+self.lam*np.eye(len(z))-u.T@v)
        h=np.block([[self.h+v@t@v.T,-v@t],[-t@v.T,t]])
        return State({**self.blocks,key:b},self.lam,(h+h.T)/2)

    def factors(self):
        data={k:np.concatenate([b[k] for b in self.blocks.values()]) for k in ("tokens","scale","u")}
        ids, first, col=np.unique(data["tokens"],return_index=True,return_inverse=True)
        b=data["u"][first].T.astype(float)
        check(np.array_equal(b.T[col],data["u"]),"Nonunique direction")
        c=np.zeros((len(col),len(ids)))
        c[np.arange(len(c)),col]=data["scale"]
        a=c.T@self.h@self.z
        return a,b

    def audit(self):
        ref=State.build(self.blocks,self.lam)
        a,b=self.factors()
        c,d=ref.factors()
        result=dict(inverse=error(self.h,ref.h),factor=error(a,c))
        check(np.array_equal(b,d) and max(result.values())<1e-7, "Update mismatch")
        return result


def fixture():
    rng=np.random.default_rng(1729)
    u=rng.normal(size=(4,7))
    def block():
        t=rng.integers(0,4,size=5)
        return dict(z=rng.normal(size=(5,12)),scale=rng.uniform(size=5),tokens=t,u=u[t])
    s=State.build({k:block() for k in range(4)})
    for k in range(4):
        s.delete(k).audit()
        s.delete(k).append(k,block()).audit()
    print("Block fixture passed")


def run():
    fixture()
    job=start("solve")
    root=job.folder
    old=Path("runs")/load(Path("reports/evidence/late-adapter.json"))["run"]
    check(sha("models/S/model.safetensors")==load(old/"cohort.json")["base"],"Anchor revision")
    basis=null_basis(arrays(old,"anchor",32)["keys"])
    def part(kind,i):
        path=root/"features"/f"{kind}-{i}.npz"
        check(sha(path)==load(path.with_suffix(".json"))["sha"],"Feature change")
        with np.load(path) as f:
            x=f["keys"].astype(float)
            return dict(z=x-(x@basis.T)@basis,**{k:f[k] for k in ("tokens","u","scale")})
    base=State.build({i:part("base",i) for i in range(8)})
    correct=base.delete(0).append(0,part("revision",0))
    final=correct.delete(1)
    rebuilt=State.build({i:part("revision" if i==0 else "base",i) for i in range(8) if i!=1},base.lam)
    rotated=State.build({i:part("rotated",i) for i in range(8)},base.lam)
    stats=dict(leave_one_out=[base.delete(i).audit() for i in range(8)],lam=base.lam,anchor_rank=len(basis))
    for name,s in [("base",base),("corrected",correct),("final",final),("rebuilt",rebuilt),("rotated",rotated)]:
        info=s.audit()
        a,b=s.factors()
        digest=write(root/name,a,b)
        c,d=read(root/name)
        check(np.array_equal(c,a.astype("f")) and np.array_equal(d,b.astype("f")),"Serialization")
        file=root/name/"adapter_model.safetensors"
        info.update(rows=len(s.h),rank=len(a),bytes=file.stat().st_size,sha=digest)
        stats[name]=info
        job.update(None,group=name)
    a,b=final.factors()
    c,d=rebuilt.factors()
    stats["reordered_error"]=error(a,c)
    check(np.array_equal(b,d) and error(a,c)<1e-7,"Order dependence")
    save(root/"versions.json",stats)
    print(stats)
    job.update(None,"done")


if __name__=="__main__":
    run()
