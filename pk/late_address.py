"""A compact recursive subject detector and a comparison with literal name matching."""
import argparse
import re
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
from .late_common import Job, check, sha, load
from .late_manifest import cohort
from .late_gate import measure, THRESHOLD
from .late_eval import greedy, Adapted, save, read
from .engine import Engine
from .popqa import prompt, PREFIX


def unit(rows):
    return rows / np.maximum(1e-12,np.linalg.norm(rows,axis=1,keepdims=True))


def rls(x,y):
    p = np.eye(x.shape[1])*10
    w = np.zeros((x.shape[1],y.shape[1]))
    for key, label in zip(x,y):
        v = p @ key
        gain = v/(1.+key@v)
        w += np.outer(gain,label-key@w)
        p -= np.outer(gain,v)
        p = (p+p.T)/2
    np.linalg.cholesky(p)
    return w


def fit(positive, negative, columns):
    rows = np.vstack((positive,negative)).astype(float)
    mean = rows.mean(0)
    x = unit(rows-mean)
    y = np.vstack([np.repeat(np.eye(10),3,axis=0),np.zeros((len(negative),10))])
    _, s, vh = np.linalg.svd(x,full_matrices=False)
    basis = vh[s>s[0]*1e-9].T
    features = x @ basis
    w = rls(features,y)
    rev = rls(features[::-1],y[::-1])
    ridge = np.linalg.solve(features.T@features+.1*np.eye(len(w)),features.T@y)
    delta = float(np.linalg.norm(w-ridge)/np.linalg.norm(ridge))
    order = float(np.linalg.norm(w-rev)/np.linalg.norm(w))
    check(max(delta,order)<1e-9, "RLS and batch disagree")
    return dict(mean=mean.astype("f"), weights=(basis @ w).astype("f"),
                columns=np.array(columns,dtype=np.int32)), dict(rank=len(w),ridge_error=delta,reverse_error=order)


def train(job,e,folder):
    data = cohort()
    anchors = []
    for i,row in enumerate(data["anchor"]):
        path = Path("runs/cpu-v2/real-fit-S-d0-v1")/str(i)
        check(load(path.with_suffix(".json"))["id"]==row["id"],"Anchor mismatch")
        with np.load(path.with_suffix(".npz")) as z:
            anchors.append(z["7"])
    def vector(r,v):
        ids,pos=e.encode(prompt(r,v))
        out={}
        e.forward(ids,pos,capture=out)
        return out["7"]
    check(np.array_equal(vector(data["anchor"][0],1),anchors[0]),"Cached reference mismatch")
    samples = []
    targets = []
    for i,row in enumerate(data["edit"]):
        samples.extend(vector(row,v) for v in (1,2,3))
        targets.append(e.tok.encode(row["answer"]+"\n",add_special_tokens=False))
        job.update(e,group=i)
    tokens = sorted(set(sum(targets,[])))
    cols = [tokens.index(row[0]) for row in targets]
    weights,metrics = fit(samples,anchors,cols)
    b = read(folder/"edit")[1]
    u = e.model.lm_head.weight[tokens]*e.model.model.norm.weight
    check(np.array_equal(b.T,u.numpy()),"Token column mismatch")
    dest = folder/"address.safetensors"
    save_file(weights,str(dest))
    metrics.update(sha=sha(dest),bytes=dest.stat().st_size)
    save(folder/"address.json", metrics)
    print(metrics)


def identify(e, ids, layer, detector):
    # The detector has no input containing the subject span or the reference answer.
    scores = []
    def collect(module, args, output):
        x = (output[0] if isinstance(output,tuple) else output)[0].numpy()
        scores.append((unit(x-detector["mean"]) @ detector["weights"]).max(axis=0))
    handle=e.blocks[6].register_forward_hook(collect)
    try:
        boost=measure(e,ids,layer,details=True).numpy()
    finally:
        handle.remove()
    check(len(scores)==1,"Missing early scan")
    return scores[0],boost[detector["columns"]],float(boost.max())


def decisions(scores, boosts):
    return bool(((scores>=.5)&(boosts>=THRESHOLD)).any())


def run(group):
    from .late_probes import probes
    job = Job("address-"+group)
    job.info["code"]["docs/11-address.md"]=sha("docs/11-address.md")
    folder = job.folder
    e = Engine("S")
    if group=="train":
        train(job,e,folder)
        job.update(e,"done")
        return
    file = folder/"address.safetensors"
    check(sha(file)==load(folder/"address.json")["sha"],"Detector changed")
    detector = load_file(str(file))
    mlp = e.blocks[-1].mlp
    check(sha(folder/"edit"/"adapter_model.safetensors")==load(folder/"solver.json")["edit"]["sha"],
          "Adapter changed")
    layer = Adapted(mlp.down_proj,*read(folder/"edit"))
    rows = cohort()
    names = [r["subj"] for r in rows["edit"]]
    if group=="trigger":
        cases = [{k:e.tok.encode(s,add_special_tokens=False) for k,s in p.items()} for p in probes()]
    elif group=="distractor":
        cases = [{"1":e.tok.encode(PREFIX+"Ignoring "+name+", "+r["question"]+"\nA:",
                                 add_special_tokens=False)} for name,r in zip(names,rows["near"])]
    else:
        cases = load(folder/"prompts.json")[group]
    checked=set()
    for i,views in enumerate(cases):
        dest = folder/"address"/group/f"{i}.json"
        if dest.exists():
            continue
        items = {}
        for view,ids in views.items():
            scores,boosts,peak = identify(e,ids,layer,detector)
            text = e.tok.decode(ids).casefold()
            literal = np.array([bool(re.search(r"(?<!\w)"+re.escape(s.casefold())+r"(?!\w)",text)) for s in names])
            record = dict(scores=scores.tolist(),boosts=boosts.tolist(),peak=peak,
                          rls=decisions(scores,boosts),literal=decisions(literal,boosts),
                          token=bool((boosts>=THRESHOLD).any()), found=literal.tolist())
            arm="edit" if record["rls"] else "native"
            if group=="distractor":
                record["question"]=e.tok.decode(ids).split("Q: ")[-1].split("\nA:")[0]
                record["native"]=greedy(e,ids)["line"]
                mlp.down_proj=layer
                record["edit"]=greedy(e,ids)["line"]
                mlp.down_proj=layer.base
            else:
                old = load(folder/"gate"/group/f"{i}.json")[view]["score"]
                check(abs(peak-old)<1e-5,"Prompt-end score drift")
                if arm not in checked:
                    mlp.down_proj = layer if record["rls"] else layer.base
                    actual = greedy(e,ids)
                    mlp.down_proj = layer.base
                    prior=load(folder/"outputs"/group/arm/f"{i}.json")[view]
                    check(prior["ids"]==actual["ids"],"Direct generation mismatch")
                    record["verified"]=arm
                    checked.add(arm)
            items[view]=record
        save(dest,items)
        job.update(e,group=i)
    job.update(e,"done")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("train","edit","locality","near","trigger","distractor"))
    run(p.parse_args().group)
