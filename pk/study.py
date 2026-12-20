"""Common experiment manifests and resumable group scoring."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .collect import root, filename, records, save, read_rows
from .engine import guard
from .limits import remote_check, GPU
from .popqa import seed


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def arrays(kind, split, role, n, labels, *, demo=False, view=1):
    folder = filename(kind,split,role,demo,view)
    if kind=="real" and split=="fit" and os.getenv("PK_ANCHORS"):
        if GPU or n>256 or view!=1:
            raise ValueError("Separate fit cache restricted to the CPU pilot")
        folder=Path(os.environ["PK_ANCHORS"])/folder.name
        key=json.loads((folder/"cache-key.json").read_text())
        if (key["device"]!="cpu" or key["dataset"]!=digest("data/real.json")
                or key["torch"]!=str(torch.__version__)):
            raise ValueError("Incompatible pilot anchors")
    rec = records(folder,n)
    rows = read_rows(kind,split)[:n]
    if [r["id"] for r in rows] != [v["id"] for v in rec]:
        raise RuntimeError(f"Misaligned records for {folder}")
    values = {str(k):[] for k in labels}
    for i in range(n):
        with np.load(folder/f"{i}.npz") as f:
            for name, parts in values.items():
                parts.append(f[name])
    return rec, {k:np.stack(v) for k,v in values.items()}


def perturbation(x, displacement, basis, key, repeat):
    rng = np.random.default_rng(seed("noise",key,repeat))
    # Full-state replacement changes the orthogonal complement too.
    draw = rng.normal(size=x.shape) if basis is None else basis @ rng.normal(size=basis.shape[1])
    return draw * np.linalg.norm(displacement) / np.linalg.norm(draw)


def grouped(engine, stage, indices, compute, config):
    """Save independent predictions promptly, resume only a matching configuration."""
    folder = root()/stage
    meta = dict(configuration=config, device=engine.device if engine else "analysis")
    path = folder/"config.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise RuntimeError(f"Use a new run id for changed settings in {folder}")
    save(path,meta)
    start = time.time()
    audit = dict(hostname=os.uname().nodename, pid=os.getpid(), cwd=os.getcwd(), command=sys.argv,
                 anchor_run=os.getenv("PK_ANCHORS"),
                 command_sha=digest("/proc/self/cmdline"),torch=str(torch.__version__),
                 start=start,stage=stage,config_sha=digest(path),
                 source={p.name:digest(p) for p in Path("pk").glob("*.py")})
    log = folder/f"run-{time.time_ns()}.json"
    save(log,audit)
    result = []
    for count,index in enumerate(indices):
        if count % 32 == 0:
            guard()
            remote_check(force=True)
        dest = folder/f"case-{index}.json"
        if not dest.is_file():
            t0 = time.monotonic()
            data = compute(index)
            data["elapsed"] = time.monotonic()-t0
            save(dest,data)
        result.append(json.loads(dest.read_text()))
        if (count+1)%32 == 0 or count==len(indices)-1:
            audit.update(processed=count+1,elapsed=time.time()-start,peak_mib=guard(),
                         gpu_mib=torch.cuda.max_memory_allocated()/2**20 if GPU else 0)
            if engine:
                audit.update(calls=engine.calls,tokens=engine.tokens,batch_fallbacks=getattr(engine,"batch_fallbacks",0))
            save(log,audit)
            print(stage,count+1,round(audit["elapsed"],1),"s",round(audit["gpu_mib"]),"MiB VRAM",flush=True)
    return result


def frozen(split, specification=None):
    path = root()/f"freeze-{split}.json"
    if specification is not None and not path.exists():
        save(path,specification)
    locked = json.loads(path.read_text())
    if specification is not None and specification != locked:
        raise RuntimeError("A different comparison was already locked")
    return locked
