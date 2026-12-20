"""Compile a small controlled geography document. One CPU student, no teacher."""
import argparse
from pathlib import Path

import numpy as np

from .book import row
from .book_solve import State
from .chapter import parse
from .collect import save,root
from .engine import Engine
from .fetch import WEIGHTS
from .late_collect import sample
from .late_common import Job,check,load,sha
from .late_format import write
from .late_solve import arrays,null_basis


def read_guide(doc):
    check(doc.stat().st_size<65536,"Use a small chapter")
    base,final,ignored=parse(doc.read_text(encoding="utf8"))
    check(1<=len(base)<=8,"Use one to eight entries")
    changed=[s for s in base if base[s]!=final.get(s)]
    check(len(changed)<=2,"Pilot supports two revisions")
    check(all(len(s)<=32 for v in (base,final) for s in (*v,*v.values())),"Name too long")
    return base,final,changed,ignored


def compile_guide(doc,preview):
    base,final,changed,ignored=read_guide(doc)
    print(f"{len(base)} entries, {len(changed)} changed, {len(final)} active. Ignored prose:",ignored)
    if preview:
        return
    dest=root()/"compiled"
    check(not dest.exists(),"Choose a new PK_RUN folder for each compilation")
    job=Job("compile-guide")
    job.info["code"]={str(p):sha(p) for p in (Path("pk")/(name+".py") for name in
                    ("book","book_solve","chapter","compile_guide","engine","late_collect","late_format","late_solve"))}
    job.info.update(document_sha=sha(doc))
    old=Path("runs")/load(Path("reports/evidence/late-adapter.json"))["run"]
    check(sha("models/S/model.safetensors")==WEIGHTS["S"][1]==load(old/"cohort.json")["base"],"Model revision")
    basis=null_basis(arrays(old,"anchor",32)["keys"])
    dest.mkdir(parents=True,exist_ok=False)
    e=Engine("S")
    def block(s,capital):
        x,_=sample(e,row(s)," "+capital,verify=True)
        k=x["keys"].astype(float)
        job.update(e,group=s)
        return dict(z=k-(k@basis.T)@basis,**{f:x[f] for f in ("tokens","u","scale")})
    state=State.build({i:block(s,a) for i,(s,a) in enumerate(base.items())})
    versions=[]
    def emit(name):
        if state is None:
            versions.append(dict(version=name,action="detach"))
        else:
            a,b=state.factors()
            digest=write(dest/name,a,b)
            versions.append(dict(version=name,active_rows=len(state.h),width=len(a),
                                 sha=digest,error=state.audit()))
        save(dest/"editions.json",dict(source_sha=sha(doc),ignored=ignored,versions=versions))
    emit("initial")
    for step,s in enumerate(changed,1):
        i=list(base).index(s)
        retained=state.delete(i) if len(state.blocks)>1 else None
        if s in final:
            b=block(s,final[s])
            state=retained.append(i,b) if retained else State.build({i:b},state.lam)
        else:
            state=retained
        emit("final" if step==len(changed) else f"change-{step}")
    job.update(e,"done")
    print(versions)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("document",type=Path)
    cli.add_argument("--preview",action="store_true",help="Parse and list ignored prose only")
    args=cli.parse_args()
    compile_guide(args.document,args.preview)
