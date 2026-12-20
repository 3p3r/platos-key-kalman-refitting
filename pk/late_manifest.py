"""Select cohorts for the late supervised answer adapter development pilot."""

import json
from pathlib import Path

from .popqa import normalize


def _cached(index, row, model, aliases):
    path = Path("runs/deezx") / f"real-dev-{model}-d0-v1" / f"{index}.json"
    record = json.loads(path.read_text())
    assert record["id"] == row["id"], f"{path}: cached row ID differs"
    correct = normalize(record["top"]) in aliases
    assert record["correct"] is correct, f"{path}: cached correctness differs"
    return record


def cohort():
    """Return ordered edit, anchor, locality and same-property near cohorts."""
    manifest = json.loads(Path("data/real.json").read_text())
    dev = [dict(row, index=index) for index, row in enumerate(manifest["dev"])]
    edit = []
    for row in dev:
        aliases = {normalize(answer) for answer in row["answers"]}
        teacher = _cached(row["index"], row, "M", aliases)
        student = _cached(row["index"], row, "S", aliases)
        if teacher["correct"] and not student["correct"]:
            edit.append(dict(row, answer=teacher["top"].rstrip(), prior_native=student["top"]))
            if len(edit) == 10:
                break
    assert len(edit) == 10, "Need ten teacher-correct, student-wrong development rows"

    anchor = [dict(row, index=index) for index, row in enumerate(manifest["fit"][:32])]
    used = {row["group"] for row in edit}
    locality = []
    for row in dev:
        if row["group"] not in used:
            locality.append(row)
            used.add(row["group"])
            if len(locality) == 32:
                break

    near = []
    for edited in edit:
        for row in dev:
            if row["prop"] == edited["prop"] and row["group"] not in used:
                near.append(row)
                used.add(row["group"])
                break
        else:
            raise AssertionError(f"No unused development row for property {edited['prop']!r}")

    assert len(anchor) == len(locality) == 32 and len(near) == 10
    rows = edit + anchor + locality + near
    for key in ("id", "group"):
        assert len({row[key] for row in rows}) == len(rows), f"Duplicate cohort {key}"
    return dict(edit=edit, anchor=anchor, locality=locality, near=near)
