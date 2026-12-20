"""Out-of-template questions and deliberate changes of relation."""
import argparse
from pathlib import Path
from .engine import Engine
from .late_common import Job, check, load, sha
from .late_eval import Adapted, greedy, read, save
from .late_manifest import cohort
from .popqa import PREFIX

DESIGN = Path("docs/09-trigger.md")


def probes():
    table = [[s.strip() for s in line.strip("|").split("|")]
             for line in DESIGN.read_text().splitlines() if line.startswith("| ")][2:]
    subjects = [row["subj"] for row in cohort()["edit"]]
    check(subjects==[r[0] for r in table], "Subjects differ from design")
    return [dict(short="Q: "+q+"\nA:", spelling=PREFIX+f"What is the first letter of the name {name}?\nA:",
                 other=PREFIX+other+"\nA:") for name,q,other in table]


def run(n, methods):
    job = Job("trigger")
    job.info["code"][str(DESIGN)] = sha(DESIGN)
    folder = job.folder
    prompts = probes()
    e = Engine("S")
    mlp = e.blocks[-1].mlp
    base = mlp.down_proj
    for method in methods:
        if method=="native":
            layer = base
        else:
            file = "solver.json" if method=="edit" else "repair.json"
            check(sha(folder/method/"adapter_model.safetensors")==load(folder/file)[method]["sha"],
                  "Unexpected adapter")
            layer = Adapted(base,*read(folder/method))
        mlp.down_proj = layer
        for i,questions in enumerate(prompts[:n]):
            path = folder/"outputs"/"trigger"/method/f"{i}.json"
            if path.exists():
                continue
            result = {}
            for key,text in questions.items():
                ids = e.tok.encode(text,add_special_tokens=False)
                check(0<len(ids)<=244,"Length")
                result[key] = greedy(e,ids)
            print(method,i,[r["line"] for r in result.values()])
            save(path,result)
            job.update(e,group=[i,method])
        mlp.down_proj = base
    job.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("n",type=int,choices=(1,8,10))
    p.add_argument("methods",nargs="+",choices=("native","edit","repair"))
    args=p.parse_args()
    run(args.n,args.methods)
