"""Teacher forcing for fitting only. No evaluation answer is used at inference."""
import argparse
import json
import numpy as np
import torch

from .collect import save
from .engine import Engine
from .fetch import REVISIONS, WEIGHTS
from .late_common import Job, check, sha, load
from .late_manifest import cohort
from .popqa import PREFIX, prompt


def prompts(e, data):
    result = {}
    for group in ("edit","locality","near"):
        result[group] = []
        for row in data[group]:
            cases = {}
            for view in (range(1,7) if group == "edit" else [1]):
                if view == 6:
                    sub = row["subj"]
                    p = (PREFIX+sub+"\nA:", (len(PREFIX), len(PREFIX)+len(sub)))
                else:
                    p = prompt(row,view)
                ids, _ = e.encode(p)
                check(len(ids) <= 244, "Generation too long")
                cases[str(view)] = ids
            result[group].append(cases)
    return result


@torch.inference_mode()
def sample(e, row, answer, verify):
    down = e.blocks[-1].mlp.down_proj
    norm = e.model.model.norm
    archive = []
    errors = []
    for view in (1,2,3):
        question = prompt(row,view)
        ids, _ = e.encode(question)
        if answer is None:
            steps = 2
            feed = ids
        else:
            labels = e.tok.encode(answer+"\n",add_special_tokens=False)
            check(ids + labels == e.tok.encode(question[0]+answer+"\n",add_special_tokens=False),
                  "Unstable answer tokenization")
            steps = len(labels)
            check(2 <= steps <= 12, "Unexpected target length")
            feed = ids+labels[:-1]
        cache = {}
        def store(module, args):
            cache["keys" if module is down else "residual"] = args[0][0,-steps:].clone()
        handles = [layer.register_forward_pre_hook(store) for layer in (down,norm)]
        try:
            logits = e.forward(feed, -1, keep=steps)
        finally:
            for h in handles:
                h.remove()
        keys = cache["keys"]
        residual = cache["residual"]
        if verify:
            replay = e.model.lm_head(norm(residual))
            check(torch.allclose(logits,replay,atol=3e-4,rtol=1e-5), "Readout mismatch")
            alone = e.forward(ids,-1)
            err = float((alone-logits[0 if answer is not None else -1]).abs().max())
            check(err < 0.002 and alone.argmax()==logits[0 if answer is not None else -1].argmax(),
                  "Answer prefix mismatch")
            errors.append(err)
        if answer is None:
            archive.append(dict(keys=keys.numpy()))
            continue
        idx = torch.tensor(labels)
        directions = e.model.lm_head.weight[idx]*norm.weight
        rms = (residual.square().mean(1)+norm.variance_epsilon).sqrt()
        deficits = logits.amax(1) - logits[torch.arange(steps),idx]
        scale = (12.+deficits)*rms/directions.square().sum(1)
        archive.append(dict(keys=keys.numpy(), tokens=idx.numpy(), u=directions.numpy(),
                            scale=scale.numpy(), deficit=deficits.numpy(),
                            view=np.full(steps,view), step=np.arange(steps)))
    return {k:np.concatenate([a[k] for a in archive]) for k in archive[0]}, errors


def run(n):
    job = Job("collect")
    folder = job.folder
    data = cohort()
    e = Engine("S")
    info = dict(source=sha("data/real.json"), cohorts={k:[r["id"] for r in v] for k,v in data.items()},
                teacher_lines=[row["answer"] for row in data["edit"]],
                revisions=REVISIONS, base=WEIGHTS["S"][1],
                sources={k:v for k,v in job.info["code"].items() if k.split("/")[-1] in
                         ("late_collect.py","late_manifest.py","engine.py","popqa.py","08-answer-adapter.md")})
    info = json.loads(json.dumps(info))
    conf = folder/"cohort.json"
    if conf.exists():
        check(info==load(conf), "Capture configuration changed")
    else:
        check(sha("models/S/model.safetensors")==info["base"], "Base model checksum")
        save(conf,info)
        save(folder/"prompts.json",prompts(e,data))
    for i in range(n):
        made = []
        for key in ("anchor","edit","shuffled"):
            if i >= len(data["anchor" if key=="anchor" else "edit"]):
                continue
            path = folder / "features" / f"{key}-{i}.npz"
            record = path.with_suffix(".json")
            if record.exists():
                check(load(record)["sha"]==sha(path), "Feature changed")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            row = data["anchor" if key=="anchor" else "edit"][i]
            answer = None if key=="anchor" else data["edit"][(i+int(key=="shuffled"))%10]["answer"]
            arrays,errors = sample(e,row,answer,verify=i==0)
            np.savez(path,**arrays)
            save(record,dict(id=row["id"], sha=sha(path), rows=len(arrays["keys"]), prefix_errors=errors))
            made.append(key)
        if made:
            job.update(e,group=[i,made])
    job.update(e,"done")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n",type=int,choices=(1,8,10,32))
    run(p.parse_args().n)
