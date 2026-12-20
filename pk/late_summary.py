"""Summarize exact first-line outcomes for the late-site pilot."""

from collections import defaultdict

from .late_intervals import paired
from .popqa import normalize


METHODS = ("edit", "native", "shuffled")
COHORTS = {"edit": (10, range(1, 7)), "locality": (32, (1,)), "near": (10, (1,))}
EDIT_ENDPOINTS = {
    "fit": (1, 2, 3),
    "canonical": (1,),
    "reword": (4, 5),
    "bare": (6,),
}


def summarize(records):
    """Validate frozen support and report counts and paired intervals by endpoint."""
    expected = {
        (group, index, view)
        for group, (size, views) in COHORTS.items()
        for index in range(size)
        for view in views
    }
    rows = {}
    for record in records:
        group, index, view = record["group"], record["i"], record["view"]
        key = (group, index, view)
        if type(index) is not int or type(view) is not int or key not in expected or key in rows:
            raise ValueError(f"Unexpected or duplicate record {key!r}")
        truth = record["truth"]
        if not isinstance(truth, list) or not all(isinstance(alias, str) for alias in truth):
            raise ValueError(f"Expected a list of answer aliases for {key!r}")
        aliases = {normalize(alias) for alias in truth} - {""}
        if not aliases:
            raise ValueError(f"No nonempty answer aliases for {key!r}")
        teacher = record["teacher"]
        if teacher is not None and not isinstance(teacher, str):
            raise ValueError(f"Invalid teacher line for {key!r}")
        raw = record["predictions"]
        if raw.keys() != set(METHODS) or not all(isinstance(line, str) for line in raw.values()):
            raise ValueError(f"Expected one prediction per method for {key!r}")
        lines = {method: normalize(raw[method]) for method in METHODS}
        rows[key] = (aliases, normalize(teacher) if group == "edit" and teacher is not None else None,
                     raw, lines)
    missing = expected - rows.keys()
    if missing:
        raise ValueError(f"Missing records {sorted(missing)!r}")

    endpoints = {
        name: [key for key in sorted(rows) if key[0] == "edit" and key[2] in views]
        for name, views in EDIT_ENDPOINTS.items()
    }
    for name in ("locality", "near", "combined"):
        groups = ("locality", "near") if name == "combined" else (name,)
        endpoints[name] = [key for key in sorted(rows) if key[0] in groups]
    return {name: _endpoint(keys, rows) for name, keys in endpoints.items()}


def _endpoint(keys, rows):
    methods = {}
    averages = {}
    for method in METHODS:
        hits = defaultdict(list)
        counts = dict(hits=0, teacher_matches=0, raw_changes=0, normalized_changes=0, lost=0)
        for key in keys:
            aliases, teacher, raw, lines = rows[key]
            line = lines[method]
            hit = line in aliases
            hits[key[:2]].append(hit)
            counts["hits"] += hit
            counts["teacher_matches"] += teacher is not None and line == teacher
            counts["raw_changes"] += raw[method] != raw["native"]
            counts["normalized_changes"] += line != lines["native"]
            counts["lost"] += lines["native"] in aliases and not hit
        counts["all_views_correct"] = sum(all(views) for views in hits.values())
        methods[method] = counts
        averages[method] = [sum(views) / len(views) for views in hits.values()]

    return {
        "n_records": len(keys),
        "n_subjects": len(averages["edit"]),
        "n_teacher_lines": sum(rows[key][1] is not None for key in keys),
        "methods": methods,
        "comparison": paired(averages["edit"], {name: averages[name] for name in ("native", "shuffled")}),
    }
