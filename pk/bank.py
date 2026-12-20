"""PoC 4 shared-basis map banks and Stage A oracle metrics."""

from collections import defaultdict

import numpy as np

from .estimators import RepresentationMap, fit_map
from .popqa import seed
from .routing import oracle_score
from .comparisons import compare


def _local_map(shared, donor, recipient, indices):
    local = fit_map(donor[indices], recipient[indices], rank=None)
    # The destination mean moves within the same shared projected space.
    return RepresentationMap(
        shared.src_basis,
        shared.dst_basis,
        shared.src_mean + local.src_mean @ shared.src_basis.T,
        shared.dst_mean + local.dst_mean @ shared.dst_basis.T,
        local.scale,
        local.rotation,
        shared.rank,
    )


def fit_bank(X, Y, rows):
    """Fit a global bank and five matched-size random banks on fit rows."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    if len(X) != len(rows) or len(Y) != len(rows):
        raise ValueError("States and rows must have the same count")
    relation_rows = defaultdict(list)
    property_ids = {}
    subjects = set()
    for index, row in enumerate(rows):
        relation = row["relation"]
        subject = row.get("group_id", row.get("subj_id", row.get("subj", index)))
        if subject in subjects:
            raise ValueError("Expected one fit row per subject for matched random partitions")
        subjects.add(subject)
        relation_rows[relation].append(index)
        property_ids[relation] = int(row.get("prop_id", 0))

    candidates = [relation for relation, indices in relation_rows.items() if len(indices) >= 128]
    relations = sorted(
        candidates, key=lambda relation: (-len(relation_rows[relation]), property_ids[relation], relation)
    )[:4]
    if len(relations) < 2:
        raise ValueError("Insufficient data: need two relations with at least 128 fit subjects each")

    shared = fit_map(X, Y, rank=32)
    maps = {"global": shared}
    donor = (X - shared.src_mean) @ shared.src_basis
    recipient = (Y - shared.dst_mean) @ shared.dst_basis
    for relation in relations:
        maps[f"special:{relation}"] = _local_map(
            shared, donor, recipient, relation_rows[relation]
        )

    for replicate in range(5):
        shuffled = np.random.default_rng(seed("routing-random", replicate=replicate)).permutation(len(rows))
        start = 0
        for relation in relations:
            end = start + len(relation_rows[relation])
            maps[f"random:{replicate}:{relation}"] = _local_map(
                shared, donor, recipient, shuffled[start:end]
            )
            start = end
    return maps


def oracle_report(correct):
    """Summarize paired correctness and apply the Stage A development gates."""
    scores = {label: np.asarray(values, dtype=bool) for label, values in correct.items()}
    native = scores["native"]
    if native.ndim != 1 or not len(native) or any(values.shape != native.shape for values in scores.values()):
        raise ValueError("Correctness must contain aligned, nonempty one-dimensional arrays")
    base = [native, scores["global"], scores["best"]]
    if "primary" in scores:
        base.append(scores["primary"])
    specialists = {label.removeprefix("special:") for label in scores if label.startswith("special:")}
    if len(specialists) < 2:
        raise ValueError("Stage A needs at least two specialist predictions")
    special_oracle = oracle_score(*base, *(scores[f"special:{relation}"] for relation in sorted(specialists)))
    global_oracle = oracle_score(*base)
    random_oracles = [
        oracle_score(*base, *(scores[f"random:{replicate}:{relation}"] for relation in sorted(specialists)))
        for replicate in range(5)
    ]
    random_mean = float(np.mean(random_oracles))
    strongest_fixed = max(float(values.mean()) for values in base)
    fixed_headroom = special_oracle - strongest_fixed
    random_headroom = special_oracle - max(random_mean, global_oracle)
    global_hits = np.logical_or.reduce(base)
    special_hits = np.logical_or.reduce([global_hits]+[scores[f"special:{r}"] for r in specialists])
    random_hits = np.mean([
        np.logical_or.reduce([global_hits]+[scores[f"random:{j}:{r}"] for r in specialists])
        for j in range(5)],axis=0)
    bound = dict(native=native,global32=scores["global"],best=scores["best"],
                 specialized=special_hits,random_mean=random_hits,global_oracle=global_hits)
    bound["primary"]=scores.get("primary",scores["best"])
    intervals={}
    for comparison,control,minimum in (
            ("fixed",["native","global32","best","primary"],.05),
            ("other_oracles",["random_mean","global_oracle"],.02)):
        interval=compare(bound,"specialized",control,minimum)
        interval["decision"]="descriptive_oracle"
        intervals[comparison]=interval
    methods = {}
    for label, values in scores.items():
        rescue = int(np.count_nonzero(values & ~native))
        breaks = int(np.count_nonzero(native & ~values))
        methods[label] = {
            "accuracy": float(values.mean()),
            "rescues": rescue,
            "breaks": breaks,
            "net_rescues": rescue - breaks,
            "net_accuracy_gain": (rescue - breaks) / len(native),
        }

    gates = {
        "fixed_headroom": fixed_headroom >= 0.05 - 1e-12,
        "random_or_global_oracle_headroom": random_headroom >= 0.02 - 1e-12,
    }
    return {
        "n": len(native),
        "native_correct": int(native.sum()),
        "native_misses": int((~native).sum()),
        "methods": methods,
        "incremental_rescues_over_global_oracle":int(np.sum(special_hits & ~global_hits)),
        "intervals":intervals,
        "specialized_oracle": special_oracle,
        "global_plus_native_oracle": global_oracle,
        "random_oracles": random_oracles,
        "mean_random_oracle": random_mean,
        "headroom_over_best_fixed": fixed_headroom,
        "headroom_over_random_or_global_oracle": random_headroom,
        "gates": gates,
        "decision": "advance_to_routing" if all(gates.values()) else "stop_before_routing",
    }
