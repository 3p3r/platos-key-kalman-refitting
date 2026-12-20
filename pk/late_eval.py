"""Apply ordinary unit-scale LoRA to all positions. Greedy decoding takes input IDs only."""
import argparse
import time

import torch
from torch.nn import functional as F

from .collect import save
from .engine import Engine
from .late_common import Job, check, sha, load
from .late_format import read


class Adapted(torch.nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.register_buffer("a", torch.as_tensor(a,dtype=base.weight.dtype))
        self.register_buffer("b", torch.as_tensor(b,dtype=base.weight.dtype))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def greedy(e, ids):
    mark = time.monotonic()
    before = e.tokens
    sequence = []
    for _ in range(12):
        logits = e.forward(ids+sequence,-1)
        token = int(logits.argmax())
        sequence.append(token)
        if token==e.tok.eos_token_id or "\n" in e.tok.decode([token]):
            break
    line = e.tok.decode(sequence,skip_special_tokens=True).split("\n",1)[0]
    return dict(line=line, ids=sequence, calls=len(sequence), tokens=e.tokens-before,
                seconds=time.monotonic()-mark)


def preview(job,e,cases):
    import numpy as np
    from .late_solve import arrays, null_basis, solve
    folder = job.folder
    ids = cases[0]["1"]
    proj = e.blocks[-1].mlp
    base = proj.down_proj
    clean = e.forward(ids,-1)
    a,b,_ = solve(arrays(folder,"edit",10),null_basis(arrays(folder,"anchor",32)["keys"]))
    c,d = read(folder/"edit")
    check(np.array_equal(a.astype("f"),c) and np.array_equal(b.astype("f"),d),"Fresh solution mismatch")
    proj.down_proj = Adapted(base,a,b*0.)
    echo = e.forward(ids,-1)
    proj.down_proj = base
    after = e.forward(ids,-1)
    err = max(float((t-clean).abs().max()) for t in (echo,after))
    check(err<=1e-5 and all(t.argmax()==clean.argmax() for t in (echo,after)), "Zero correction check")
    proj.down_proj = Adapted(base,a,b)
    lines = [greedy(e,item["1"]) for item in cases]
    proj.down_proj = base
    save(folder/"preview.json",dict(zero_max=err,lines=lines))
    print([r["line"] for r in lines])


def evaluate(group, n, methods):
    job = Job("eval-"+group)
    folder = job.folder
    e = Engine("S")
    items = load(folder/"prompts.json")[group]
    if methods==["preview"]:
        check(group=="edit" and n in (1,10), "Only canonical preview")
        preview(job,e,items[:n])
        job.update(e,"done")
        return
    check(0<n<=len(items)<=32, "Bounded group count")
    mlp = e.blocks[-1].mlp
    base = mlp.down_proj
    adapters = {}
    for method in methods:
        if method=="native":
            adapters[method] = base
        else:
            path = folder/method
            expected = load(folder/"solver.json")[method]["sha"]
            check(sha(path/"adapter_model.safetensors")==expected,"Adapter checksum drift")
            adapters[method] = Adapted(base,*read(path))
    check(not any(t.requires_grad for t in e.model.parameters()),"Gradients enabled")
    for i,cases in enumerate(items[:n]):
        wrote = []
        for method,layer in adapters.items():
            dest = folder/"outputs"/group/method/f"{i}.json"
            if dest.exists():
                continue
            mlp.down_proj = layer
            table = {v:greedy(e,ids) for v,ids in cases.items()}
            mlp.down_proj = base
            save(dest,table)
            wrote.append(method)
            if group=="edit":
                print(i,method,[r["line"] for r in table.values()])
        if wrote:
            job.update(e,group=[i,wrote])
    job.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("edit","locality","near"))
    p.add_argument("n",type=int,choices=(1,8,10,32))
    p.add_argument("methods",nargs="+",choices=("preview","native","edit","shuffled"))
    args=p.parse_args()
    evaluate(args.group,args.n,args.methods)
