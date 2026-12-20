"""Locate loss of the controlled assignment signal. All diagnostics are descriptive."""
import argparse
import numpy as np

from .collect import root, save
from .transfer import synthetic, fit_maps, EARLY, LATE


def norm(x):
    return np.linalg.norm(x,axis=-1)


def cosine(x,y):
    denominator=norm(x)*norm(y)
    good=denominator>0
    return {"groups":int(good.sum()), "zero":int((~good).sum()),
            "mean":float(np.mean(np.sum(x[good]*y[good],axis=1)/denominator[good])) if good.any() else None}


def energy_fraction(x,full):
    total=float(np.sum(full**2))
    return float(np.sum(x**2)/total) if total else None


def summarize(kind,nfit,rank,n,late,demo):
    sections=LATE if late else EARLY
    pairs=list(zip(sections["M"],sections["S"]))
    if n==32 and not late:
        pairs=[("8","7")]
    maps,X,Y=fit_maps(kind,nfit,rank,demo,pairs)
    begin=0 if n==32 else 32
    cache={role:synthetic("dev",role,n,demo)[1] for role in ("S","M")}
    result={}
    for d,s in pairs:
        mapper=maps[d,s]
        teacher,student=cache["M"],cache["S"]
        data={}
        for role,site,states in [("M",d,teacher),("S",s,student)]:
            baseline=states["N"+site][begin:].astype(float)
            dif=states["A"+site][begin:].astype(float)-states["B"+site][begin:]
            data[role]=dict(median_neutral_norm=float(np.median(norm(baseline))),
                            median_contrast_norm=float(np.median(norm(dif))),
                            median_relative_norm=float(np.median(norm(dif)/norm(baseline))),
                            identical_worlds=int((norm(dif)==0).sum()))
        delta=teacher["A"+d][begin:].astype(float)-teacher["B"+d][begin:]
        reference=student["A"+s][begin:].astype(float)-student["B"+s][begin:]
        mapped=mapper.delta(delta)
        xx=X[d]-mapper.src_mean
        yy=Y[s]-mapper.dst_mean
        data.update(map_rank=mapper.rank,scale=float(mapper.scale),
                    source_fit_energy=energy_fraction(xx@mapper.src_basis,xx),
                    target_fit_energy=energy_fraction(yy@mapper.dst_basis,yy),
                    source_contrast_energy=energy_fraction(delta@mapper.src_basis,delta),
                    target_contrast_energy=energy_fraction(reference@mapper.dst_basis,reference),
                    mapped_vs_target_cosine=cosine(mapped,reference),
                    mapped_to_target_energy=energy_fraction(mapped,reference))
        result[d+"-"+s]=data
    return dict(kind=kind,nfit=nfit,rank=rank,late=late,n=n-begin,sites=result,
                scope="Development only. The informed student contrast is privileged.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=["real","worlds"],default="real")
    p.add_argument("--fit",type=int,default=32)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--n",type=int,choices=[32,256],default=32)
    p.add_argument("--late",action="store_true")
    p.add_argument("--demo",action="store_true")
    a=p.parse_args()
    if a.late and a.kind!="worlds":
        p.error("Fit late maps on neutral synthetic evidence")
    data=summarize(a.kind,a.fit,a.rank,a.n,a.late,a.demo)
    save(root()/f"geometry-{a.kind}-{a.fit}-{a.rank}-{a.n}-late{int(a.late)}.json",data)
    print(data)


if __name__=="__main__":
    main()
