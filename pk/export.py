"""Package selected run evidence for the report without model files or hidden states."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from importlib.metadata import version

import pyarrow as pa
import pyarrow.parquet as pq

from .collect import root, save
from .fetch import REVISIONS, WEIGHTS
from .study import digest


def object_file(path):
    return json.loads(path.read_text())


def ineligible(stage):
    return stage=="self-d0" or stage.endswith("dev-4096-512-r128")


def input_files(folder):
    """Walk completed record files, skipping model and partial outputs."""
    for path in sorted(folder.glob("*/*.json")):
        if path.parent.name=="edited" or ineligible(path.parent.name):
            continue
        if path.stem.isdecimal() or path.name.startswith("case-"):
            yield path


def identifiers(stage, index, record, partitions):
    """Validate raw row IDs and expose the independent group in each partition."""
    kind = "worlds" if stage.startswith(("controlled-", "self-", "world-grid-", "worlds-")) else "real"
    split = next((part for part in stage.split("-") if part in partitions[kind]), None)
    if stage.startswith("self-"):
        split = "dev"
    if split is None:
        raise ValueError(f"Missing split for {stage}")
    rows = partitions[kind][split]
    if record.get("skip"):
        return dict(dataset=kind, split=split, row_id=None, subject_id=None, carrier_id=None)
    row = rows[record.get("donor", index)]
    if str(record.get("id", row["id"])) != str(row["id"]):
        raise ValueError(f"Unexpected subject in {stage} at index {index}")
    return dict(dataset=kind, split=split, row_id=str(row["id"]),
                subject_id=str(row.get("group", row["id"])),
                carrier_id=str(rows[record["carrier"]]["group"]) if "carrier" in record else None)


def package(destination):
    folder=root()
    if destination==folder:
        raise ValueError("Use a separate output directory")
    destination.mkdir(parents=True,exist_ok=True)
    runs, configs={},{}
    for f in sorted(folder.glob("*/run-*.json")):
        if ineligible(f.parent.name):
            continue
        # Exclude logins, process details and machine-local paths from portable records.
        record=object_file(f)
        for field in ("hostname","cwd","pid","command"):
            record.pop(field,None)
        runs[str(f.relative_to(folder))]=record
    for f in sorted(folder.glob("*/config.json")):
        if f.parent.name!="edited" and not ineligible(f.parent.name):
            configs[f.parent.name]=object_file(f)
    metrics={f.stem:object_file(f) for f in sorted(folder.glob("*.json"))
             if f.name!="checksums.json" and not ineligible(f.stem)}
    if not metrics or not runs:
        raise ValueError("No complete summaries in selected run")
    save(destination/"metrics.json",metrics)
    save(destination/"stages.json",runs)
    partitions={name:object_file(Path(f"data/{name}.json")) for name in ("real","worlds")}
    schema=pa.schema([("stage",pa.string()),("index",pa.int32()),("dataset",pa.string()),
                      ("split",pa.string()),("row_id",pa.string()),
                      ("subject_id",pa.string()),("carrier_id",pa.string()),
                      ("elapsed_s",pa.float64()),("record_json",pa.string())])
    parquet=destination/"predictions.parquet"
    count=0
    with pq.ParquetWriter(parquet,schema,compression="zstd") as writer:
        batch=[]
        for f in input_files(folder):
            data=object_file(f)
            index=int(f.stem.removeprefix("case-"))
            batch.append(dict(stage=f.parent.name,index=index,
                              **identifiers(f.parent.name,index,data,partitions),
                              elapsed_s=data.get("elapsed"), record_json=json.dumps(data,
                              ensure_ascii=False,allow_nan=False,separators=(",",":"))))
            count+=1
            if len(batch)>=128:
                writer.write_table(pa.Table.from_pylist(batch,schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch,schema=schema))
    if pq.read_metadata(parquet).num_rows!=count:
        raise ValueError("Incomplete evidence export")
    def git(*args):
        return subprocess.check_output(["git",*args])
    manifest=dict(run=folder.name,configuration=configs,rows=count,model_revisions=REVISIONS,
                  first_log_utc=datetime.fromtimestamp(min(v["start"] for v in runs.values()),
                                                       timezone.utc).isoformat(),
                  recorded_torch=sorted({v.get("torch","unknown") for v in runs.values()}),
                  runtime_notes="../../runtime.md",
                  activation_bytes=sum(f.stat().st_size for f in folder.glob("*/*.npz")
                                       if not ineligible(f.parent.name)),
                  sha256_weights={k:v[1] for k,v in WEIGHTS.items()},
                  sha256_manifests={k:digest(Path("data")/k) for k in
                                    ("popqa.tsv","real.json","worlds.json")},
                  export_environment=dict(python=platform.python_version(),pyarrow=version("pyarrow")),
                  code={p.name:digest(p) for p in sorted(Path("pk").glob("*.py"))},
                  design={p.name:digest(p) for p in sorted(Path("configs").glob("*.yaml"))},
                  cache_keys={p.parent.name:object_file(p) for p in folder.glob("*/cache-key.json")},
                  base_commit=git("rev-parse","HEAD").decode().strip(),
                  tracked_diff_sha256=hashlib.sha256(git("diff","HEAD")).hexdigest(),
                  files={p.name:digest(p) for p in (parquet,destination/"metrics.json",
                                                    destination/"stages.json")})
    save(destination/"manifest.json",manifest)
    print("Exported",count,"rows in",destination)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    package(args.out or Path("reports/evidence")/root().name)
