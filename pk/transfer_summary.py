"""Summarize saved PoC 3 control cases without loading models or files."""

from .comparisons import paired_worlds
from .popqa import normalize


_CHOICES = {
    "direct": {"red", "blue"},
    "reword": {"red", "blue"},
    "bare": {"red", "blue"},
    "shape": {"circle", "square"},
    "code": {"3", "7"},
}


def _hit(record):
    return record["pred"] == record["label"]


def _metrics(pairs, field):
    n = len(pairs)
    a = sum(_hit(pair["A"]) for pair in pairs)
    b = sum(_hit(pair["B"]) for pair in pairs)
    both = sum(_hit(pair["A"]) and _hit(pair["B"]) for pair in pairs)
    records = [pair[world] for pair in pairs for world in "AB"]
    result = {
        "pairs": n,
        "correct": a + b,
        "accuracy": (a + b) / (2 * n) if n else None,
        "A": a / n if n else None,
        "B": b / n if n else None,
        "both": both / n if n else None,
        "outside_choice_first_token_rate": sum(
            normalize(record["top"]) not in _CHOICES[field] for record in records
        ) / (2 * n) if n else None,
        "correct_first_token_rate": sum(record["exact"] for record in records) / (2 * n) if n else None,
    }
    if field in ("direct", "reword", "bare"):
        odds = paired_worlds(pairs)
        for key in ("mean_signed_log_odds", "mean_signed_change"):
            result[key] = odds[key]
    return result


def _direction(rows):
    counts = {
        "pairs": 0, "worlds": 0, "prediction_flips": 0,
        "gold_direction_flips": 0, "opposite_direction_flips": 0, "pairs_both_gold_direction": 0,
    }
    follow = failure = None
    for row in rows:
        if not all("aligned" in row[w] and "reverse" in row[w] for w in "AB"):
            continue
        counts["pairs"] += 1
        counts["worlds"] += 2
        directions = []
        for world in "AB":
            aligned, reverse = (row[world][arm] for arm in ("aligned", "reverse"))
            flip = aligned["pred"] != reverse["pred"]
            counts["prediction_flips"] += int(flip)
            gold = flip and _hit(aligned) and not _hit(reverse)
            counts["gold_direction_flips"] += int(gold)
            counts["opposite_direction_flips"] += int(flip and _hit(reverse) and not _hit(aligned))
            directions.append(gold)
        if all(directions):
            counts["pairs_both_gold_direction"] += 1
            if follow is None:
                follow = row["id"]
        elif failure is None:
            failure = row["id"]
    return counts, {"follow_pair_id": follow, "failure_pair_id": failure}


def summarize(controls, teacher):
    """Return per-task method scores and directional checks from saved records."""
    teacher_by_id = {row["id"]: row for row in teacher}
    tasks = {}
    for field, rows in controls.items():
        if not rows:
            continue
        teachers = [teacher_by_id[row["id"]] for row in rows]
        teacher_solved = {
            row["id"] for row in teachers if all(_hit(row[world]) for world in "AB")
        }
        methods = sorted(set.intersection(*(set(row[world]) for row in rows for world in "AB")))
        text_pairs = [{world: row[world]["text"] for world in "AB"} for row in rows]
        ceiling = _metrics(text_pairs, field)
        entry = {"pairs": len(rows), "text_ceiling": ceiling,
                 "teacher_solved_both_pairs": len(teacher_solved), "methods": {}}
        if field == "code" and ceiling["accuracy"] < 0.85:
            entry["status"] = "below_text_ceiling_threshold"
            tasks[field] = entry
            continue
        entry["status"] = "scored"
        for method in methods:
            all_pairs = [{world: row[world][method] for world in "AB"} for row in rows]
            subset = [pair for row, pair in zip(rows, all_pairs) if row["id"] in teacher_solved]
            entry["methods"][method] = _metrics(all_pairs, field)
            entry["methods"][method]["teacher_solved_both"] = _metrics(subset, field)
        if field in ("direct", "reword", "bare"):
            counts, examples = _direction(rows)
            entry["direction"] = counts
            entry["examples"] = examples
        tasks[field] = entry
    return {"tasks": tasks}
