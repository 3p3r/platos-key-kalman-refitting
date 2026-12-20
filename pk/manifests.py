"""Write content-addressed split manifests and an aggregate audit."""

import csv
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

from . import popqa, worlds
from .fetch import REVISIONS, SOURCE_SHA

SCHEMA = "pk-splits-v1"
SOURCE = Path("data/popqa.tsv")
SEEDS = {"master": 1729, "replicate": 0, "deferred_replicates": [2718, 31415]}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class _Exclusions(logging.Handler):
    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def emit(self, record):
        if record.msg == "PopQA exclusions: %s":
            counts = record.args[0] if isinstance(record.args, tuple) else record.args
            self.counts.update(counts)


def _real_facts():
    logger = logging.getLogger(popqa.__name__)
    receiver = _Exclusions()
    level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(receiver)
    try:
        return [row for _, row in popqa._facts(SOURCE)], receiver.counts
    finally:
        logger.removeHandler(receiver)
        logger.setLevel(level)


def _groups(parts, key):
    index = {}
    for split, rows in parts.items():
        for row in rows:
            group = row[key]
            if group in index:
                raise ValueError(f"Duplicate {key} in split manifest")
            index[group] = (split, row["id"])
    return index


def _template_ids(stem, count):
    return [f"{stem}.v{view}" for view in range(1, count + 1)]


def _real_records(facts, primary, reasons):
    for row in facts:
        group = row["group"]
        split, representative = primary.get(group, (None, None))
        role = "primary" if row["id"] == representative else "secondary"
        if split is None:
            role = "excluded"
            reasons["outside_manifest_caps"] += 1
        records = _template_ids("real.direct", 1)
        family = "inverse_capital" if row["prop"] == "capital of" else (
            "person" if row["prop"] in popqa.PERSON_PROPERTIES else "general")
        records.extend(f"real.{family}.v{view}" for view in range(2, 6))
        yield {
            "type": "fact", "group": group, "id": row["id"], "split": split, "role": role,
            "relation": row["prop_id"], "template_ids": records,
            "aliases": sorted({popqa.normalize(alias) for alias in row["answers"]}),
            "exclusion": "outside_manifest_caps" if split is None else None,
        }


def _world_records(parts):
    for split, rows in parts.items():
        for row in rows:
            tasks = {}
            for label in ("direct", "reword", "shape", "code"):
                suffix, a, first = worlds.task(row, "A", label)
                _, b, second = worlds.task(row, "B", label)
                tasks[label] = {"suffix": suffix, "candidates": a,
                                "aliases": {"A": [a[first]], "B": [b[second]]}}
            if split in worlds.EDIT_SPLITS:
                stage = "edit-dev"
            elif row["name"].startswith("X"):
                stage = "worlds-fallback"
            else:
                stage = "worlds"
            yield {
                "type": "pair", "group": row["id"], "id": row["id"], "split": split,
                "assignment": row, "template_ids": _template_ids("worlds", len(worlds.TEMPLATES)),
                "seed": {"pool": popqa.seed(stage), "assignment": popqa.seed("worlds-assignment", row["id"])},
                "tasks": tasks, "exclusion": None,
            }


def _write_manifest(kind, path, counts, templates, reasons, records, **metadata):
    header = {
        "type": "metadata", "kind": kind, "schema": SCHEMA, "protocol": "v1",
        "input_sha256": _digest(path), "counts": counts, "templates": templates,
        "seeds": SEEDS,
    } | metadata
    lines = [_json(header)]
    lines.extend(_json(row) for row in records)
    lines.append(_json({"type": "exclusions", "reason_counts": dict(reasons)}))
    payload = ("\n".join(lines) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    out = Path("data/manifests") / f"{digest}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    return {"path": str(out), "sha256": digest, "input_sha256": header["input_sha256"],
            "schema": SCHEMA, "counts": counts, "reason_counts": dict(reasons)}


def main():
    real_path, world_path = Path("data/real.json"), Path("data/worlds.json")
    real = json.loads(real_path.read_text(encoding="utf-8"))
    synthetic = json.loads(world_path.read_text(encoding="utf-8"))
    if _digest(SOURCE)!=SOURCE_SHA or real != popqa.load(SOURCE):
        raise ValueError("Real manifest disagrees with PopQA snapshot preprocessing")
    counts = {split: len(rows) for split, rows in synthetic.items()}
    if counts != worlds.SPLITS | worlds.EDIT_SPLITS:
        raise ValueError("Synthetic manifest has unexpected split sizes")
    real_groups = _groups(real, "group")
    _groups(synthetic, "id")
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        real_names = {popqa.normalize(row["subj"]) for row in csv.DictReader(handle, delimiter="\t")}
    used = set(real_names) | worlds.DEMO_NAMES
    for rows in synthetic.values():
        for row in rows:
            for key in ("name", "other"):
                name = popqa.normalize(row[key])
                if name in used:
                    raise ValueError("Synthetic name collision")
                used.add(name)
    facts, reasons = _real_facts()
    source = {"repo": REVISIONS["popqa"][0], "revision": REVISIONS["popqa"][1],
              "sha256": _digest(SOURCE)}
    real_templates = {
        "prefix": popqa.PREFIX, "suffix": "\nA:", "real.direct.v1": "{question}",
        "person_properties": sorted(popqa.PERSON_PROPERTIES),
    }
    person=[s.replace("what is","who is").replace("What is","Who is") for s in popqa.VIEWS]
    for family, forms in (("general", popqa.VIEWS), ("inverse_capital", popqa.INVERSE_CAPITAL),
                          ("person",person)):
        real_templates.update({f"real.{family}.v{view}": form for view, form in enumerate(forms, 2)})
    world_templates = dict(zip(_template_ids("worlds", len(worlds.TEMPLATES)), worlds.TEMPLATES))
    world_templates.update(demos=worlds.DEMOS, query="Record for {name}")
    report = {
        "schema": SCHEMA, "source": source,
        "audit": {"real_preprocessing_matches_source": True, "real_groups_disjoint": True,
                  "synthetic_groups_disjoint": True, "synthetic_names_disjoint": True,
                  "synthetic_names_clear_of_source_and_demos": True},
        "real": _write_manifest(
            "real", real_path, {split: len(rows) for split, rows in real.items()},
            real_templates, reasons, _real_records(facts, real_groups, reasons), source=source,
        ),
        "worlds": _write_manifest(
            "worlds", world_path, counts, world_templates, {"generation_rejections": None},
            _world_records(synthetic), randomization="NumPy PCG64",
        ),
    }
    out = Path("reports/evidence/splits.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
