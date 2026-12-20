"""Export small result records or audit both papers from the portable evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .book_metrics import summarize
from .popqa import normalize

EVIDENCE=Path("reports/evidence")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_text())


def perf(run):
    logs=[read(p) for p in sorted((run/"logs").glob("*.json"))]
    check(all(r["status"]=="done" for r in logs),"Unfinished stage")
    return [{k:r.get(k,0) for k in ("stage","elapsed","calls","tokens","peak_mib","code")} for r in logs]


def export_book(run):
    from .book import facts,cases
    from .book_protect import extra
    initial,corrected,final,ignored=facts()
    original=cases()
    new=extra()
    records={}
    where=run/"answers"
    for key in [*original,*new]:
        data={}
        for method in ("local","peft","protection"):
            if method=="protection" and key=="switch" or method!="protection" and key in new:
                continue
            data.update(read(where/method/(key+".json")))
        records[key]={m:[dict(line=r["line"],ids=r["ids"]) for r in rows] for m,rows in data.items()}
    return dict(initial=initial,corrected=corrected,final=final,ignored=ignored,
                records=records,versions=read(run/"versions.json"),protection=read(run/"protected.json"),
                run=run.name,performance=perf(run),guide_sha=hashlib.sha256(Path("docs/field-guide.txt").read_bytes()).hexdigest())


def score_book(data):
    from .chapter import parse
    doc=Path("docs/field-guide.txt").read_bytes()
    check(hashlib.sha256(doc).hexdigest()==data["guide_sha"],"Unexpected chapter")
    initial,final,ignored=parse(doc.decode())
    check([(list(initial.items())),list(final.items()),ignored]==
          [list(data["initial"].items()),list(data["final"].items()),data["ignored"]],"Edition drift")
    check(data["corrected"]=={**initial,**final},"Incorrect correction")
    preds={k:{m:[r["line"] for r in rows] for m,rows in record.items()} for k,record in data["records"].items()}
    scores=summarize(dict(data,predictions=preds))
    def same(k,m,n):
        return sum(a==b for a,b in zip(data["records"][k][m],data["records"][k][n],strict=True))
    original=[f"fact-{i}" for i in range(8)]+[f"other-{i}" for i in range(8)]+["switch"]
    for k in original:
        for m in ("peft","rebuilt"):
            check(same(k,"final",m)==(1 if k.startswith("other") else 2),"Reload mismatch")
    v=data["versions"]
    check(len(v["leave_one_out"])==8,"Deletion checks missing")
    checks=v["leave_one_out"]+[v[k] for k in ["corrected","final"]]
    check(max(d[k] for d in checks for k in ("inverse","factor"))<1e-7 and v["reordered_error"]<1e-7,
          "Algebra check")
    keep=["fact-1"]+[f"other-{i}" for i in range(8)]
    fresh=["fresh-1"]+[f"new-{i}" for i in range(8,12)]
    subjects=list(initial)
    def matches(k,m,truth):
        return sum(normalize(s)==normalize(truth) for s in preds[k][m])
    scores["protection"]={m:dict(
        known=sum(same(k,"native",m) for k in keep),
        known_withdrawn=same("fact-1","native",m),
        active=sum(matches(f"fact-{i}",m,final[s]) for i,s in enumerate(subjects) if s in final),
        fresh_update=matches("fresh-0",m,final[subjects[0]]),
        fresh_withdrawn=same("fresh-1","native",m),
        fresh=sum(same(k,"native",m) for k in fresh),
    ) for m in ("native","final","protected")}
    scores["lookup"]={label:[edition.get(s) for s in subjects] for label,edition in
                      [("initial",initial),("corrected",data["corrected"]),("final",final)]}
    return scores


def interval(a):
    return np.percentile(a,[2.5,97.5]).tolist()


def state_scores(data):
    rows=data["rows"]
    check(len(rows)==384 and len({r["id"] for r in rows})==384,"Subject collision")
    loss={k:np.array([r["errors"][k] for r in rows]) for k in rows[0]["errors"]}
    info=data["methods"]
    c=np.asarray(info["covariance"])
    check(np.all(np.linalg.eigvalsh(c)>0),"Nonpositive covariance")
    check(int(c.diagonal().argmin())+1==info["methods"]["single"]["view"],"Selection drift")
    check(np.array_equal(loss["single"],loss["v"+str(info["methods"]["single"]["view"])]),"Single mismatch")
    for k,mat in [("gls",c),("kalman",np.diag(c.diagonal()))]:
        m=info["methods"][k]
        w=np.asarray(m["weights"])
        v=np.linalg.solve(mat,np.ones(len(mat)))
        np.testing.assert_allclose(w,v/v.sum())
        check(abs(m["predicted"]-w@mat@w)<1e-9 and max(m["batch_error"],m["reverse_error"])<1e-8,
              "Variance or mean mismatch")
    means={k:float(a.mean()) for k,a in loss.items()}
    rng=np.random.default_rng(1729)
    boot=[]
    names=["mean","single","kalman","gls"]
    vals=np.stack([loss[k] for k in names])
    for _ in range(100):
        ids=rng.integers(0,len(rows),size=(100,len(rows)))
        boot.append(vals[:,ids].mean(axis=2))
    boot=np.hstack(boot)
    best=min(means["mean"],means["single"])
    gain={}
    for i,k in enumerate(names[2:],2):
        forecast=info["methods"][k]["predicted"]
        gain[k]=dict(relative=100*(1-means[k]/best),
                     interval=interval(100*(1-boot[i]/boot[:2].min(axis=0))),
                     ratio=means[k]/forecast,ratio_ci=interval(boot[i]/forecast))
    return dict(mse=means,comparisons=gain)


def score_signal(data):
    out=state_scores(data)
    lines=data["behavior"]
    check([r["index"] for r in lines]==data["chosen"] and len(lines)%2==0,"Incomplete panel")
    check(all(data["rows"][r["index"]-128]["id"]==r["id"] and r["self_line"]==r["answers"]["native"]
              for r in lines),"Behavior pair error")
    names=["native","single","mean","wrong","kalman","gls"]
    y=np.array([[normalize(r["answers"][name]) in set(map(normalize,r["aliases"])) for r in lines]
                for name in names],dtype=int)
    half=len(lines)//2
    rng=np.random.default_rng(1729)
    ids=np.hstack([rng.integers(n,n+half,size=(10000,half)) for n in (0,half)])
    draws=y[:,ids].mean(axis=2)
    out["behavior"]={k:dict(hits=int(a.sum()),first=int(a[:half].sum()),second=int(a[half:].sum()),
                          wins=int((a>y[0]).sum()),losses=int((a<y[0]).sum()),
                          gain=100*float(a.mean()-y[:4].mean(axis=1).max()),
                          interval=interval(100*(draws[i]-draws[:4].max(axis=0))))
                     for i,(k,a) in enumerate(zip(names,y))}
    return out


def crosscheck(data,book):
    """Validate separate post hoc analyses without the model or cached arrays."""
    if book:
        extra=read(EVIDENCE/"compiler.json")
        check(extra["stage"]["status"]=="done" and extra["source_sha"]==data["guide_sha"],"Wrong document")
        for record,k in zip(extra["versions"],("base","corrected","final"),strict=True):
            check(record["sha"]==data["versions"][k]["sha"],"Standalone compiler mismatch")
        return
    diag=read(EVIDENCE/"span-check.json")
    check(data["cache_sha"]==diag["sha256"]["cache"],"Wrong cache")
    h=diag["oracle"]
    g=np.asarray(h["evaluation_gram"])
    np.linalg.cholesky(g)
    c=data["scores"]["mse"]
    np.testing.assert_allclose(g.diagonal(),[c[f"v{i}"] for i in range(1,5)])
    np.testing.assert_allclose(g.mean(),c["mean"])
    for name in ("gls","kalman"):
        w=np.array(data["methods"]["methods"][name]["weights"])
        np.testing.assert_allclose(w@g@w,c[name])
    w=np.asarray(h["weights"])
    np.testing.assert_allclose(w.sum(),1,atol=1e-12)
    np.testing.assert_allclose(g@w,h["minimum_mse"],atol=1e-12,rtol=0)
    np.testing.assert_allclose(h["maximum_gain_vs_mean_percent"],100*(1-w@g@w/g.mean()))
    a=diag["corrected_mean_evaluation_mse"]
    np.testing.assert_allclose(a["in_span_contribution"]+a["omitted_contribution"],g.mean())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("study",choices=["signal","book"])
    p.add_argument("--export",action="store_true")
    a=p.parse_args()
    book=a.study=="book"
    dest=EVIDENCE/("chapter.json" if book else "four-views.json")
    if a.export:
        run=Path(os.environ["PK_RUN"])
        if book:
            data=export_book(run)
        else:
            data=read(run/"estimates.json")
            data.update(run=run.name,performance=perf(run),
                        behavior=[read(run/"behavior"/f"{i}.json") for i in data["chosen"]])
    else:
        data=read(dest)
    out=(score_book if book else score_signal)(data)
    if a.export:
        data["scores"]=out
        dest.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    check(read(dest)["scores"]==out,"Replay mismatch")
    if not a.export:
        crosscheck(data,book)
    print(json.dumps(out,indent=2))
    logs=data["performance"]
    print({k:sum(j[k] for j in logs) for k in ("calls","tokens","elapsed")},max(j["peak_mib"] for j in logs))


if __name__=="__main__":
    main()
