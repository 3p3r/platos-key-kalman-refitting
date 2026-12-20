"""Cache named residual states and direct answers. One model per process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from . import worlds, popqa
from .engine import Engine, guard, SITES
from .limits import remote_check, GPU
from .fetch import REVISIONS


def root():
    return Path(os.environ.get("PK_RUN", "runs/pilot"))


def read_rows(kind, split):
    return json.loads(Path(f"data/{kind}.json").read_text())[split]


def filename(kind, split, role, demo=False, view=1):
    return root() / f"{kind}-{split}-{role}-d{int(demo)}-v{view}"


def save(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(file)


def records(folder, n, start=0):
    return [json.loads((folder/f"{i}.json").read_text()) for i in range(start, start+n)]


def vector(folder, i, key):
    with np.load(folder/f"{i}.npz") as data:
        return data[key].astype(np.float64)


def check_identity(engine, ids, pos, layers):
    clean = engine.forward(ids, pos)
    other = engine.forward(ids, pos)
    patched = engine.forward(ids, pos, patches={k:(v, True) for k,v in layers.items()})
    after = engine.forward(ids, pos)
    tolerance = float((other-clean).abs().max())+1e-5
    diff = max(float((v-clean).abs().max()) for v in (patched, after))
    if not diff <= tolerance or any(v.argmax() != clean.argmax() for v in (other, patched, after)):
        raise RuntimeError("Patch integrity failure")
    return diff


def collect(engine, row, args):
    start = time.monotonic()
    nc, nt = engine.calls, engine.tokens
    result, vectors = {"id":row["id"]}, {}
    if args.kind == "worlds":
        for key in (("N",) if args.split == "fit" else ("N","A","B","I")):
            if engine.role == "S" and key == "I":
                continue
            view = 1+int(row["id"])%4 if args.split == "fit" else args.view
            text, span = worlds.prompt(row, key, view, args.demo)
            suffix, options, label = worlds.task(row, key, "direct")
            ids, pos = engine.encode((text + suffix, span))
            if key == "N":
                reference = (len(ids), pos)
                result["prefix_tokens"]=len(engine.tok.encode(text,add_special_tokens=False))
                result["direct_tokens"]=len(ids)
            if (len(ids), pos) != reference:
                raise ValueError("Layout mismatch")
            # Capture with no suffix. A separate forward pass produces text scores.
            prefix, prefix_pos = engine.encode((text,span))
            if ids[:len(prefix)] != prefix or pos != prefix_pos:
                raise RuntimeError("Question changed subject segmentation")
            states, late = {}, {}
            engine.forward(prefix, pos, capture=states)
            if args.split == "fit":
                engine.forward(ids, len(ids)-1, capture=late)
            else:
                info = engine.binary(ids, len(ids)-1, options, capture=late)
                if key == "N" and args.integrity:
                    result["identity"] = check_identity(engine, prefix, prefix_pos, states)
                result[key] = info | {"label":label, "pos":pos}
            vectors.update({key+k:v for k,v in states.items()})
            vectors.update({key+"late"+k:v for k,v in late.items() if int(k) in SITES[engine.role][-2:]})
    else:
        text, span = popqa.prompt(row, args.view)
        ids, pos = engine.encode((text, span))
        if args.only_states:
            engine.forward(ids, pos, capture=vectors)
        else:
            info = engine.natural(ids, pos, capture=vectors, gold=row["answers"][0])
            result.update(info, correct=popqa.normalize(info["top"]) in set(map(popqa.normalize, row["answers"])))
        if args.integrity:
            result["identity"] = check_identity(engine, ids, pos, vectors)
        result["pos"] = pos
        result["length"] = len(ids)
        a,b=span
        offsets=engine.tok(text,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
        result["subject_tokens"] = sum(l<b and r>a and r>l for l,r in offsets)
    result["token"] = engine.tok.decode([ids[pos]])
    result["calls"] = engine.calls - nc
    result["tokens"] = engine.tokens - nt
    result["elapsed"] = time.monotonic()-start
    return result, vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("S","M"))
    parser.add_argument("kind", choices=("real","worlds"))
    parser.add_argument("split", choices=("fit","cal","dev","edit_dev","preserve_dev","test","routing","fusion"))
    parser.add_argument("end", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--integrity", action="store_true")
    parser.add_argument("--only-states", action="store_true")
    parser.add_argument("--view", type=int,default=1)
    args = parser.parse_args()
    rows = read_rows(args.kind, args.split)
    freeze="worlds-test" if (args.split,args.kind)==("test","worlds") else args.split
    if args.split in ("test","routing","fusion") and not (root()/f"freeze-{freeze}.json").exists():
        raise ValueError("Freeze the evaluation configuration before opening this split")
    if not 0 <= args.start < args.end <= min(4096, len(rows)) or (not GPU and args.end-args.start > 32):
        raise ValueError("Request one bounded slice of at most 32 examples")
    folder = filename(args.kind, args.split, args.role, args.demo, args.view)
    folder.mkdir(parents=True, exist_ok=True)
    source_sha = hashlib.sha256(b"".join(Path(f"pk/{s}.py").read_bytes()
                                for s in ("engine","collect","popqa","worlds"))).hexdigest()
    dataset_sha=hashlib.sha256(Path(f"data/{args.kind}.json").read_bytes()).hexdigest()
    key = dict(role=args.role,weights=REVISIONS[args.role][1],source=source_sha,
               dataset=dataset_sha,device="cuda" if GPU else "cpu",torch=str(torch.__version__),
               kind=args.kind,split=args.split,view=args.view,demo=args.demo)
    index=folder/"cache-key.json"
    if index.exists() and json.loads(index.read_text())!=key:
        raise RuntimeError("Cache key mismatch, select a new run ID")
    if not index.exists() and any(folder.glob("*.npz")):
        raise RuntimeError("Legacy pilot cache is read-only, use a new run ID")
    save(index,key)
    def complete(i):
        file = folder/f"{i}.json"
        if not file.exists() or not (folder/f"{i}.npz").exists():
            return False
        rec = json.loads(file.read_text())
        if rec["id"] != rows[i]["id"]:
            raise ValueError("Cache manifest changed")
        if args.integrity and "identity" not in rec:
            return False
        return args.kind == "worlds" or args.only_states or "correct" in rec
    todo = [i for i in range(args.start, args.end) if not complete(i)]
    if not todo:
        return
    start = time.monotonic()
    engine = Engine(args.role)
    manifest = {"args": vars(args), "command":sys.argv, "weights":REVISIONS[args.role],
                "start":time.time()-engine.load_s, "load_seconds":engine.load_s,
                "hostname":os.uname().nodename,"pid":os.getpid(),"torch":torch.__version__,
                "manifest_sha":dataset_sha,"source_sha":source_sha,
                "command_sha":hashlib.sha256(Path("/proc/self/cmdline").read_bytes()).hexdigest()}
    run_log=folder/f"run-{todo[0]}-{todo[-1]}.json"
    manifest.update(cwd=os.getcwd(),device=engine.device)
    save(run_log,manifest)
    for step, i in enumerate(todo):
        if step % 32 == 0:
            remote_check(force=True)
        record, vectors = collect(engine, rows[i], args)
        np.savez(folder/f"{i}.npz", **vectors)
        save(folder/f"{i}.json", record)
        if (i+1) % 32 == 0 or i in (todo[0], todo[-1]):
            manifest.update(last_complete=i,elapsed=time.monotonic()-start,peak_mib=guard(),
                            calls=engine.calls,tokens=engine.tokens,
                            gpu_mib=torch.cuda.max_memory_allocated()/2**20 if GPU else 0)
            save(run_log,manifest)
            print(i+1, f"{time.monotonic()-start:.2f}s", guard(), "MiB", record.get("top",""),
                  {k:record[k]["pred"]==record[k]["label"] for k in "AB" if k in record})
    manifest.update(elapsed=time.monotonic()-start,peak_mib=guard(),tokens=engine.tokens,calls=engine.calls,
                    device=engine.device, gpu_mib=torch.cuda.max_memory_allocated()/2**20 if GPU else 0)
    save(run_log, manifest)


if __name__ == "__main__":
    main()
