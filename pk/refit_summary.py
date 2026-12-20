"""Summarize the exploratory PoC 2 sequential refit comparison."""

from collections import defaultdict
from collections.abc import Mapping

import numpy as np

from .comparisons import compare


METHODS = ("rotation", "rls", "batch")


def _accuracy(scores, native):
    """Describe accuracy and transitions conditional on native correctness."""
    result = {"accuracy": float(scores.mean())}
    if native is not None:
        misses = native == 0
        correct = native == 1
        result.update(
            native_misses=int(misses.sum()),
            native_correct=int(correct.sum()),
            rescue_rate=float(scores[misses].mean()) if misses.any() else None,
            damage_rate=float((1 - scores[correct]).mean()) if correct.any() else None,
        )
    return result


def summarize_refit(cases, diagnostics, native=None):
    """Return a JSON-ready summary from grouped refit rows or aligned score arrays.

    Pass the diagnostics returned by refit(). Cases may be the grouped runner
    rows with 'hits' mappings or the method-to-scores mapping from variants().
    Optional native scores must be in the same subject order.
    """
    diagnostics = list(diagnostics)
    report = {"exploratory": True, "n": 0, "prefixes": {}}
    if not diagnostics:
        return report
    labels = [
        f"s{item['seed']}-n{item['extra']}-{method}"
        for item in diagnostics for method in METHODS
    ]
    if isinstance(cases, Mapping):
        scores = {label: np.asarray(cases[label], dtype=float) for label in labels}
        if native is None:
            native = cases.get("native")
    else:
        hits = [row["hits"] for row in cases]
        scores = {label: np.asarray([row[label] for row in hits], dtype=float) for label in labels}
        if native is None and hits and all("native" in row for row in hits):
            native = [row["native"] for row in hits]
    if native is not None:
        native = np.asarray(native, dtype=float)
    n = len(scores[labels[0]])
    report["n"] = n
    if not n:
        return report
    vectors = list(scores.values()) + ([native] if native is not None else [])
    if any(v.shape != (n,) or not np.isin(v, (0, 1)).all() for v in vectors):
        raise ValueError("All scores must be aligned binary subject vectors")

    by_prefix = defaultdict(list)
    for item in diagnostics:
        by_prefix[int(item["extra"])].append(item)
    for extra, entries in sorted(by_prefix.items()):
        prefix = {"orders": {}}
        vectors_by_method = defaultdict(list)
        for entry in entries:
            order = int(entry["seed"])
            order_scores = {method: scores[f"s{order}-n{extra}-{method}"] for method in METHODS}
            for method, values in order_scores.items():
                vectors_by_method[method].append(values)
            prefix["orders"][str(order)] = {
                "methods": {method: _accuracy(values, native) for method, values in order_scores.items()},
                "seconds": {method: float(entry[f"{method}_s"]) for method in METHODS},
                "solver_relative_error": float(entry["relative_error"]),
            }

        averaged = {method: np.mean(values, axis=0) for method, values in vectors_by_method.items()}
        seconds = {
            method: float(np.mean([entry[f"{method}_s"] for entry in entries]))
            for method in METHODS
        }
        comparisons = {}
        for control in ("rotation", "batch"):
            result = compare({"rls": averaged["rls"], control: averaged[control]}, "rls", [control], 0.03)
            comparisons[f"rls_vs_{control}"] = {"gain": result["gain"], "ci95": result["ci95"]}
        gain = comparisons["rls_vs_rotation"]["gain"]
        time_reduction = 1 - seconds["rls"] / seconds["rotation"] if seconds["rotation"] > 0 else None
        accuracy_met = gain >= 0.03
        efficiency_met = time_reduction is not None and time_reduction >= 0.25 and gain >= -0.01
        worst_error = max(order["solver_relative_error"] for order in prefix["orders"].values())
        equivalent = worst_error < 1e-5
        prefix.update(
            methods={method: _accuracy(values, native) for method, values in averaged.items()},
            comparisons=comparisons,
            mean_seconds=seconds,
            time_reduction_vs_rotation=time_reduction,
            max_solver_relative_error=worst_error,
            solver_equivalent=equivalent,
            accuracy_threshold_met=accuracy_met,
            efficiency_threshold_met=efficiency_met,
            eligible_for_fresh_evaluation=equivalent and (accuracy_met or efficiency_met),
        )
        report["prefixes"][str(extra)] = prefix
    if native is not None:
        report["native_accuracy"] = float(native.mean())
    return report
