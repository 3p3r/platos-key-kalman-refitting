"""Fixed logit threshold on a single prompt. Only prompt activations enter the gate."""
import argparse
import torch
from .engine import Engine
from .late_common import Job, check, load, sha
from .late_eval import greedy, Adapted, read, save

THRESHOLD = 6.0


@torch.inference_mode()
def measure(e, ids, layer, *, details=False):
    values = {}
    def capture(module,args):
        values[module] = args[0][0,-1].clone()
    norm = e.model.model.norm
    mlp = e.blocks[-1].mlp
    check(mlp.down_proj is layer.base, "Score the clean student first")
    hooks = [m.register_forward_pre_hook(capture) for m in (norm,layer.base)]
    try:
        e.forward(ids,-1)
    finally:
        for h in hooks:
            h.remove()
    rms = (values[norm].square().mean()+norm.variance_epsilon).sqrt()
    estimate = (layer.b.T @ (layer.b @ (layer.a @ values[layer.base]))) / rms
    check(bool(torch.isfinite(estimate).all()),"Nonfinite score")
    return estimate if details else float(estimate.max())


def run(group):
    from .late_probes import probes
    job = Job("gate-"+group)
    job.info["code"]["docs/10-selective.md"]=sha("docs/10-selective.md")
    f = job.folder
    e = Engine("S")
    if group=="trigger":
        cases = [{k:e.tok.encode(s,add_special_tokens=False) for k,s in group_prompts.items()}
                 for group_prompts in probes()]
    else:
        cases = load(f/"prompts.json")[group]
    check(len(cases)<=32,"Pilot cap")
    check(sha(f/"edit"/"adapter_model.safetensors")==load(f/"solver.json")["edit"]["sha"],
          "Checksum mismatch")
    mlp = e.blocks[-1].mlp
    layer = Adapted(mlp.down_proj,*read(f/"edit"))
    checked = set()
    for i,views in enumerate(cases):
        path = f/"gate"/group/f"{i}.json"
        if path.exists():
            continue
        results = {}
        for key,ids in views.items():
            score = measure(e, ids, layer)
            arm = "edit" if score >= THRESHOLD else "native"
            record = dict(score=score,arm=arm)
            if arm not in checked:
                mlp.down_proj = layer if arm=="edit" else layer.base
                actual = greedy(e,ids)
                mlp.down_proj = layer.base
                prior = load(f/"outputs"/group/arm/f"{i}.json")[key]
                check(actual["ids"]==prior["ids"],"Greedy replay disagreement")
                record["live_ids"] = actual["ids"]
                checked.add(arm)
            results[key] = record
        save(path,results)
        job.update(e,group=i)
    job.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group", choices=("edit","near","locality","trigger"))
    run(p.parse_args().group)
