"""Freeze the subject partitions before extracting any activations."""
import csv
import json
import logging
from pathlib import Path

from . import popqa, worlds
from .engine import tokenizer, guard


def main():
    logging.basicConfig(level=logging.INFO)
    guard()
    source = Path("data/popqa.tsv")
    real = popqa.load(source)
    with source.open() as f:
        exclude = {popqa.normalize(r["subj"]) for r in csv.DictReader(f, delimiter="\t")}
    print("Natural splits:", {k: len(v) for k, v in real.items()}, flush=True)
    print("Fit coverage:", popqa.Counter(r["prop"] for r in real["fit"][:256]), flush=True)
    toks = [tokenizer(role) for role in ("S","M")]
    synthetic = worlds.make_splits(toks, exclude)
    for name, parts in (("real", real), ("worlds", synthetic)):
        keys = []
        for rows in parts.values():
            for row in rows:
                keys.extend([row["group"]] if name == "real" else [row["name"], row["other"]])
        if len(keys) != len(set(keys)):
            raise ValueError("Subjects repeated across partitions")
        file = Path(f"data/{name}.json")
        data = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        if file.exists() and file.read_text() != data:
            raise ValueError("Refusing to replace a different manifest")
        file.write_text(data)
        print(file, {k:len(v) for k,v in parts.items()}, "peak MiB", guard())
    popqa.index_fit()


if __name__ == "__main__":
    main()
