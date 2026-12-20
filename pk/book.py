"""Small supervised document pilot. Each CLI operation is one CPU-only process."""
import argparse
import json
from pathlib import Path

import numpy as np

from .chapter import parse
from .collect import save
from .engine import Engine
from .fetch import WEIGHTS
from .late_common import Job, sha, check, load
from .late_collect import sample
from .popqa import prompt, PREFIX

DOC = Path("docs/field-guide.txt")


def facts():
    initial, final, ignored = parse(DOC.read_text())
    changed = [k for k in final if initial[k] != final[k]]
    check(len(initial)==8 and len(final)==7 and changed==[next(iter(initial))]
          and list(initial)[1] not in final, "Unexpected guide revision")
    corrected = dict(initial)
    corrected.update(final)
    return initial, corrected, final, ignored


def row(name):
    return dict(subj=name, prop="capital", question=f"Which city is the capital of {name}?")


def cases():
    initial, *_ = facts()
    a,b = list(initial)[:2]
    cases = {}
    for i, name in enumerate(initial):
        cases[f"fact-{i}"] = [prompt(row(name), v)[0] for v in (4,5)]
    for i,r in enumerate(load(Path("data/real.json"))["dev"][:8]):
        cases[f"other-{i}"] = [prompt(r)[0]]
    cases["switch"] = [PREFIX+f"Ignoring {x}, which city is the capital of {y}?\nA:"
                       for x,y in [(b,a),(a,b)]]
    return cases


def start(stage):
    job = Job("book-" + stage)
    job.info["code"].update({str(p):sha(p) for p in (DOC, Path("pk/book.py"),Path("pk/chapter.py"),
                                           Path("docs/13-book.md"))})
    cfg = dict(doc=sha(DOC), model=WEIGHTS["S"][1], protocol=sha("docs/13-book.md"),
               capture=sha("pk/late_collect.py"), parser=sha("pk/chapter.py"), cases=cases())
    path = job.folder/"chapter.json"
    if path.exists():
        check(load(path)==cfg, "Document or protocol changed")
    else:
        check(stage=="collect1" and sha("models/S/model.safetensors")==WEIGHTS["S"][1], "Check base")
        save(path,cfg)
    return job


def collect(n):
    job = start(f"collect{n}")
    original, corrected, _, _ = facts()
    e = Engine("S")
    target = job.folder/"features"
    target.mkdir(exist_ok=True)
    keys, values = list(original), list(original.values())
    for i,k in enumerate(keys[:n]):
        work = {"base":values[i],"rotated":values[(i+1)%len(keys)]}
        if original[k]!=corrected[k]:
            work["revision"] = corrected[k]
        for mode,answer in work.items():
            p = target / f"{mode}-{i}.npz"
            meta = p.with_suffix(".json")
            if meta.exists():
                check(sha(p)==load(meta)["sha"],"Feature drift")
                continue
            v, errors = sample(e,row(k)," "+answer,verify=i==0)
            np.savez(p,**v)
            save(meta,dict(sha=sha(p),rows=len(v["tokens"]),errors=errors,subject=k,answer=answer))
        job.update(e,group=i)
    job.update(e,"done")


def evaluate(n, mode):
    from .late_eval import Adapted, greedy
    from .late_format import read
    job = start(f"eval-{mode}-{n}")
    e = Engine("S")
    original = e.blocks[-1].mlp.down_proj
    if mode == "peft":
        from peft import PeftModel
        folder = job.folder / "final"
        check(sha(folder/"adapter_model.safetensors")==load(job.folder/"versions.json")["final"]["sha"],"Weight drift")
        e.model = PeftModel.from_pretrained(e.model,folder,local_files_only=True).eval()
        names = ["peft"]
    else:
        names = ["native","base","corrected","final","rebuilt","rotated"]
    prompts = cases()
    for key, questions in prompts.items():
        if n==1 and key!="fact-0":
            continue
        dest = job.folder/"answers"/mode/(key+".json")
        if dest.exists():
            continue
        inputs = [e.tok.encode(q,add_special_tokens=False) for q in questions]
        check(all(0<len(ids)<=244 for ids in inputs), "Decode budget")
        table = {}
        for name in names:
            if name not in ("native","peft"):
                folder = job.folder/name
                check(sha(folder/"adapter_model.safetensors")==load(job.folder/"versions.json")[name]["sha"],
                      "Weight drift")
                e.blocks[-1].mlp.down_proj=Adapted(original,*read(folder))
            table[name]=[greedy(e,ids) for ids in inputs]
            if name!="peft":
                e.blocks[-1].mlp.down_proj=original
        if mode=="peft":
            check([x["ids"] for x in table["peft"]]==[x["ids"] for x in
                        load(job.folder/"answers"/"local"/(key+".json"))["final"]],"PEFT mismatch")
        else:
            check([x["ids"] for x in table["rebuilt"]]==[x["ids"] for x in table["final"]],"Rebuild mismatch")
        save(dest,table)
        print(key,{k:[x["line"] for x in v] for k,v in table.items()},flush=True)
        job.update(e,group=key)
    job.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["collect","local","peft"])
    p.add_argument("n",type=int,choices=[1,8])
    args=p.parse_args()
    if args.stage=="collect":
        collect(args.n)
    else:
        evaluate(args.n,args.stage)
