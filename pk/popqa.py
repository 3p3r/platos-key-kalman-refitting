"""Subject-grouped PopQA splits and prompt templates."""

import csv
import hashlib
import json
import logging
import unicodedata
from collections import Counter
from pathlib import Path

PREFIX = "Q: What is the capital of France?\nA: Paris\nQ: Who wrote Hamlet?\nA: William Shakespeare\nQ: "
VIEWS = (
    "Regarding {subj}, what is the {prop}?",
    "What is the {prop} of {subj}?",
    "For {subj}, give the {prop}.",
    "Name the {prop} associated with {subj}.",
)
PERSON_PROPERTIES = {"director","screenwriter","author","producer","composer","father","mother"}
INVERSE_CAPITAL = (
    "Regarding {subj}, which place has it as its capital?",
    "Which place has {subj} as its capital?",
    "For {subj}, give the place of which it is the capital.",
    "Name the place whose capital is {subj}.",
)
SPLITS = ("fit", "cal", "dev", "test", "fusion", "routing")
CAPS = (4096, 512, 512, 1024, 1024, 1024)


def seed(stage, group="all", replicate=0):
    digest = hashlib.sha256(f"1729|{stage}|{group}|{replicate}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    start, end = 0, len(value)
    while start < end and (value[start].isspace() or unicodedata.category(value[start]).startswith("P")):
        start += 1
    while end > start and (value[end - 1].isspace() or unicodedata.category(value[end - 1]).startswith("P")):
        end -= 1
    return " ".join(value[start:end].split())


def prompt(row, view=1):
    subj = row["subj"]
    if view == 1:
        query = row["question"]
        offset = query.find(subj)
        if offset < 0 or query.find(subj, offset + 1) >= 0:
            raise ValueError("Expected exactly one literal subject mention")
    elif 2 <= view <= 5:
        template = (INVERSE_CAPITAL if row["prop"]=="capital of" else VIEWS)[view-2]
        if row["prop"] in PERSON_PROPERTIES:
            template=template.replace("what is","who is").replace("What is","Who is")
        before, after = template.split("{subj}")
        before = before.format(prop=row["prop"])
        offset = len(before)
        query = before + subj + after.format(prop=row["prop"])
    else:
        raise ValueError(f"Unknown PopQA view {view}")
    start = len(PREFIX) + offset
    return PREFIX + query + "\nA:", (start, start + len(subj))


def _root(parents, group):
    while parents[group] != group:
        parents[group] = parents[parents[group]]
        group = parents[group]
    return group


def _facts(path):
    """Yield deduplicated facts in representative selection order."""
    parents, names, rows, seen = {}, {}, [], set()
    excluded = Counter()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        delimiter = "\t" if "\t" in handle.readline() else ","
        handle.seek(0)
        for raw in csv.DictReader(handle, delimiter=delimiter):
            name = normalize(raw["subj"])
            subject = int(raw["subj_id"].removeprefix("Q"))
            parents.setdefault(subject, subject)
            prior = names.setdefault(name, subject)
            left, right = sorted((_root(parents, prior), _root(parents, subject)))
            parents[right] = left
            if not name or name in {"france", "hamlet"}:
                excluded["reserved_or_empty_subject"] += 1
                continue
            start = raw["question"].find(raw["subj"])
            if start < 0 or raw["question"].find(raw["subj"], start + 1) >= 0:
                excluded["subject_span"] += 1
                continue
            aliases = json.loads(raw["possible_answers"])
            if not isinstance(aliases, list):
                raise ValueError(f"Expected a JSON answer list for row {raw['id']}")
            answers = list(dict.fromkeys(answer for answer in [raw["obj"], *aliases] if normalize(answer)))
            if not answers:
                excluded["empty_answer"] += 1
                continue
            fact = (subject, raw["prop_id"], raw["obj_id"])
            rows.append((fact, {key: raw[key] for key in (
                "id", "subj_id", "subj", "prop_id", "prop", "obj_id", "obj", "question", "possible_answers", "s_pop"
            )} | {"answers": answers, "pop": float(raw["s_pop"]), "relation": raw["prop_id"]}))

    reserved = {_root(parents, names[name]) for name in ("france", "hamlet") if name in names}
    for fact, row in sorted(rows, key=lambda entry: (seed("row", entry[1]["id"]), entry[1]["id"])):
        group = _root(parents, fact[0])
        if group in reserved:
            excluded["reserved_group"] += 1
            continue
        canonical_fact = (group, *fact[1:])
        if canonical_fact in seen:
            excluded["duplicate_fact"] += 1
            continue
        seen.add(canonical_fact)
        yield group, row | {"group": str(group)}
    logging.getLogger(__name__).info("PopQA exclusions: %s", dict(excluded))


def excluded_subjects(prop_ids):
    """Return string group IDs with any retained fact in a given property."""
    properties = {str(prop_id) for prop_id in prop_ids}
    if not properties:
        return set()
    index = Path("data/fit-properties.json")
    if index.exists():
        return {group for group, ids in json.loads(index.read_text()).items()
                if properties.intersection(ids)}
    return {
        row["group"] for _, row in _facts("data/popqa.tsv")
        if row["prop_id"] in properties
    }


def load(path):
    """Read the source snapshot and return the primary row per subject group."""
    representatives = {}
    for group, row in _facts(path):
        representatives.setdefault(group, row)

    groups = {split: [] for split in SPLITS}
    for group in sorted(representatives, key=lambda value: (seed("order", value), value)):
        bucket = seed("popqa", group) % 100
        split = "fit" if bucket < 50 else SPLITS[bucket // 10 - 4]
        groups[split].append(representatives[group])
    fit = groups["fit"]
    confirm, dev = (512, 256) if len(fit) >= 1024 else (len(fit) // 5, len(fit) // 10)
    boundary = len(fit) - confirm
    groups["preserve"] = fit[boundary:]
    groups["preserve_dev"] = fit[boundary - dev:boundary]
    groups["fit"] = fit[:boundary - dev]
    for split, cap in zip(SPLITS, CAPS):
        groups[split] = groups[split][:cap]

    return groups


def index_fit():
    """Only the fit ID-to-properties index accompanies the primary manifest."""
    current = json.loads(Path("data/real.json").read_text())
    if current != load("data/popqa.tsv"):
        raise RuntimeError("Manifest and current preprocessing disagree")
    index = {r["group"]: set() for r in current["fit"]}
    for _, row in _facts("data/popqa.tsv"):
        if row["group"] in index:
            index[row["group"]].add(row["prop_id"])
    Path("data/fit-properties.json").write_text(json.dumps({k: sorted(v) for k,v in index.items()}))


if __name__ == "__main__":
    index_fit()
