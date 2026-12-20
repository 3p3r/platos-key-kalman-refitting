"""Keep one GPU model resident across a bounded sequence of 32-subject checkpoints."""
import hashlib
import json
from pathlib import Path
import sys
import time

from . import collect
from .engine import guard
from .limits import GPU, remote_check


def main():
    if not GPU:
        raise RuntimeError("Remote GPU collection only")
    if len(sys.argv)<5:
        raise ValueError("Use the same command line as pk.collect")
    role,kind,split,end=sys.argv[1:5]
    end=int(end)
    start=int(sys.argv[sys.argv.index("--start")+1]) if "--start" in sys.argv else 0
    if end-start>512 or start>=end:
        raise ValueError("Review at most 512 subjects per collection stage")
    if "--start" in sys.argv:
        j=sys.argv.index("--start")
        del sys.argv[j:j+2]
    base=sys.argv[:]
    remote_check(force=True)
    model=None
    def engine(who):
        nonlocal model
        if who!=role:
            raise ValueError("One role per process")
        if model is None:
            model=original(who)
        else:
            model.calls=model.tokens=0
            model.load_s=0.
        return model
    original=collect.Engine
    collect.Engine=engine
    view=int(base[base.index("--view")+1]) if "--view" in base else 1
    folder=collect.filename(kind,split,role,"--demo" in base,view)
    try:
        for left in range(start,end,32):
            remote_check(force=True)
            guard()
            right=min(left+32,end)
            sys.argv=base[:4]+[str(right)]+base[5:]+["--start",str(left)]
            t0=time.monotonic()
            collect.main()
            checksum=hashlib.sha256()
            hits=0
            for i in range(left,right):
                record=(folder/f"{i}.json").read_bytes()
                checksum.update(record)
                checksum.update((folder/f"{i}.npz").read_bytes())
                hits+=int(json.loads(record).get("correct",False))
            print(json.dumps(dict(folder=folder.name,start=left,end=right,sha256=checksum.hexdigest(),
                                  hits=hits,seconds=round(time.monotonic()-t0,3),
                                  peak_mib=guard())),flush=True)
    finally:
        collect.Engine=original


if __name__=="__main__":
    main()
