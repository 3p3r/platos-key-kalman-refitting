"""Aggregate paired red/blue outcomes for the synthetic site pilot."""

import numpy as np

from .comparisons import compare
from .popqa import normalize


COLORS = ("red", "blue")
WORLDS = ("A", "B")


def summarize(rows, candidate, controls):
    """Summarize methods and bootstrap their comparisons by independent group."""
    if not rows or not rows[0]["A"]:
        raise ValueError("The pilot needs at least one group and one method")

    by_method = {method: [] for method in rows[0]["A"]}
    reference_method = next(iter(by_method))
    seen = set()
    for row in rows:
        group_id = row["id"]
        if not isinstance(group_id, str) or group_id in seen:
            raise ValueError(f"Expected a unique string group ID, got {group_id!r}")
        seen.add(group_id)
        if any(row[world].keys() != by_method.keys() for world in WORLDS):
            raise ValueError(f"Group {group_id!r} must have the same methods in both worlds and across groups")

        expected_labels = tuple(row[world][reference_method]["label"] for world in WORLDS)
        for method, pairs in by_method.items():
            labels = tuple(row[world][method]["label"] for world in WORLDS)
            if labels not in ((0, 1), (1, 0)) or labels != expected_labels:
                raise ValueError(f"Group {group_id!r} must reverse the label across worlds and agree across methods")
            outcomes = []
            for world, label in zip(WORLDS, labels):
                record = row[world][method]
                pred = record["pred"]
                if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
                       for value in (label, pred)) or pred not in (0, 1):
                    raise ValueError(f"Invalid red/blue index in group {group_id!r}, {world}, {method!r}")
                scores = np.asarray(record["scores"], dtype=float)
                if scores.shape != (2,) or not np.isfinite(scores).all():
                    raise ValueError(f"Expected two finite log scores in group {group_id!r}, {world}, {method!r}")
                log_odds = float(scores[label]) - float(scores[1 - label])
                if not np.isfinite(log_odds):
                    raise ValueError(f"Nonfinite log odds in group {group_id!r}, {world}, {method!r}")
                top = normalize(record["top"])
                outcomes.append((pred == label, top == COLORS[label],
                                 log_odds, top not in COLORS))
            pairs.append(outcomes)

    methods = {}
    scores = {metric: {} for metric in ("binary", "both_binary", "first_token", "both_first_token")}
    for method, pairs in by_method.items():
        binary, first_token, log_odds, outside = np.moveaxis(np.asarray(pairs), -1, 0)
        both_binary = binary.all(axis=1)
        both_first_token = first_token.all(axis=1)
        scores["binary"][method] = binary.mean(axis=1)
        scores["both_binary"][method] = both_binary
        scores["first_token"][method] = first_token.mean(axis=1)
        scores["both_first_token"][method] = both_first_token
        methods[method] = {
            "binary_correct": int(binary.sum()),
            "binary_accuracy": float(binary.mean()),
            "A_binary_correct": int(binary[:, 0].sum()),
            "B_binary_correct": int(binary[:, 1].sum()),
            "both_binary_correct": int(both_binary.sum()),
            "both_binary_accuracy": float(both_binary.mean()),
            "both_binary_wrong": int((~binary.any(axis=1)).sum()),
            "first_token_correct": int(first_token.sum()),
            "first_token_accuracy": float(first_token.mean()),
            "A_first_token_correct": int(first_token[:, 0].sum()),
            "B_first_token_correct": int(first_token[:, 1].sum()),
            "both_first_token_correct": int(both_first_token.sum()),
            "both_first_token_accuracy": float(both_first_token.mean()),
            "mean_signed_log_odds": float((log_odds / log_odds.size).sum()),
            "outside_colors_first_token": int(outside.sum()),
        }

    controls = tuple(controls)
    comparisons = {}
    for metric, method_scores in scores.items():
        result = compare(method_scores, candidate, controls, minimum=0.10)
        if result["decision"] != "invalid":
            result["decision"] = "descriptive"
        comparisons[metric] = result
    return {"n": len(rows), "methods": methods, "comparisons": comparisons}
