"""Build a portable, model-free evidence record of the input controls."""
import argparse
import json
from pathlib import Path

from .collect import root, save, records, filename, read_rows
from .transfer import direct
from .study import digest
from .fetch import REVISIONS, WEIGHTS
from .worlds import prompt, task
from .engine import tokenizer


def pilot_record(demo=False):
    passed=direct(demo)
    report={"revisions":REVISIONS,"checkpoint_sha256":{k:v[1] for k,v in WEIGHTS.items()},
            "groups":32,"run":root().name,"task_passed":passed,"models":{},
            "splits":{k:digest(f"data/{k}.json") for k in ("worlds","real")}}
    rows=read_rows("worlds","dev")[:32]
    for role in ("S","M"):
        tok=tokenizer(role)
        folder=filename("worlds","dev",role,demo)
        cached=records(folder,32)
        if [r["id"] for r in cached]!=[r["id"] for r in rows]:
            raise RuntimeError("Inconsistent groups")
        logs=[json.loads(f.read_text()) for f in folder.glob("run-*.json")]
        sample={}
        for w in "NAB":
            text,span=prompt(rows[0],w,1,demo)
            text+=task(rows[0],w,"direct")[0]
            sample[w]={"text":text,"span":span,"tokens":tok.tokenize(text)}
        report["models"][role]=dict(records=cached,example=sample,
              calls=sum(v["calls"] for v in cached),tokens=sum(v["tokens"] for v in cached),
              run_logs=[{k:entry[k] for k in ("device","torch","peak_mib","gpu_mib","elapsed",
                         "load_seconds","start","args","source_sha")} for entry in logs])
    report["metrics"]=json.loads((root()/f"direct-{int(demo)}-32.json").read_text())
    suffix="-demo" if demo else ""
    save(Path("reports/evidence")/f"{root().name}-direct{suffix}.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--demo",action="store_true")
    pilot_record(p.parse_args().demo)
