"""Paired score comparisons and two-world transfer metrics."""

import numpy as np

from .popqa import normalize, seed


def compare(scores, candidate, controls, minimum):
    """Compare a candidate against the strongest control in each paired draw."""
    controls = tuple(dict.fromkeys(controls))
    arrays = {label: np.asarray(values, dtype=float) for label, values in scores.items()}
    for values in arrays.values():
        if values.ndim != 1 or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Scores must be one-dimensional finite arrays in [0, 1]")
    sizes = {len(values) for values in arrays.values()}
    if len(sizes) > 1:
        raise ValueError("Scores must contain the same paired subjects")
    n = next(iter(sizes), 0)
    means = {label: float(values.mean()) if n else None for label, values in arrays.items()}
    missing = [label for label in (candidate, *controls) if label not in arrays]
    result = {
        "n": n, "means": means, "gain": None, "ci95": None,
        "decision": "inconclusive", "paired": {},
    }
    if missing or not controls:
        result.update(decision="invalid", missing=missing)
        return result
    if not n:
        return result
    candidate_scores = arrays[candidate]
    for label in controls:
        delta = candidate_scores - arrays[label]
        result["paired"][label] = {
            "gain": float(delta.mean()),
            "wins": int(np.count_nonzero(delta > 0)),
            "losses": int(np.count_nonzero(delta < 0)),
            "ties": int(np.count_nonzero(delta == 0)),
        }

    rng = np.random.default_rng(seed("bootstrap"))
    draws = np.empty(10_000)
    for start in range(0, len(draws), 16):
        stop = min(start + 16, len(draws))
        sample = rng.integers(n, size=(stop - start, n))
        strongest = np.zeros(stop - start)
        for label in controls:
            np.maximum(strongest, arrays[label][sample].mean(axis=1), out=strongest)
        draws[start:stop] = candidate_scores[sample].mean(axis=1) - strongest
    low, high = np.percentile(draws, [2.5, 97.5]).tolist()
    gain = means[candidate] - max(means[label] for label in controls)
    result.update(gain=gain, ci95=[low, high])
    if n >= 100:
        if gain >= minimum and low > 0:
            result["decision"] = "advance"
        elif high < minimum:
            result["decision"] = "stop"
    return result


def paired_worlds(records):
    """Summarize paired red/blue assignments with log odds in the gold direction."""
    colors = ("red", "blue")
    hits = []
    unrestricted = []
    signed_log_odds = []
    signed_changes = []
    for pair in records:
        a, b = pair["A"], pair["B"]
        labels = (a["label"], b["label"])
        if labels not in ((0, 1), (1, 0)):
            raise ValueError("Each pair must reverse the red/blue assignment")
        pair_hits = []
        pair_odds = []
        for world, label in zip((a, b), labels):
            red, blue = world["scores"]
            scores = (float(red), float(blue))
            if not np.isfinite(scores).all():
                raise ValueError("World log scores must be finite")
            pair_hits.append(int(world["pred"] == label))
            unrestricted.append(int(normalize(world["top"]) == colors[label]))
            pair_odds.append(scores[label] - scores[1 - label])
        hits.append(pair_hits)
        signed_log_odds.append(pair_odds)
        # Reversing the assignment flips the orientation of the A-world odds.
        signed_changes.append(sum(pair_odds))

    n = len(hits)
    return {
        "n": n,
        "direct": float(np.mean(hits)) if n else None,
        "unrestricted": float(np.mean(unrestricted)) if n else None,
        "both": sum(a and b for a, b in hits) / n if n else None,
        "A": sum(a for a, _ in hits) / n if n else None,
        "B": sum(b for _, b in hits) / n if n else None,
        "hits": hits,
        "signed_log_odds": signed_log_odds,
        "mean_signed_log_odds": float(np.mean(signed_log_odds)) if n else None,
        "signed_changes": signed_changes,
        "mean_signed_change": float(np.mean(signed_changes)) if n else None,
    }
