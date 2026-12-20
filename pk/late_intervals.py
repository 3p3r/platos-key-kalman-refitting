"""Paired bootstrap intervals for subject-averaged late-site scores."""

import numpy as np

from .popqa import seed


def paired(candidate, controls):
    """Compare a candidate to the strongest control on matched subjects."""
    candidate = np.asarray(candidate, dtype=float)
    controls = {name: np.asarray(values, dtype=float) for name, values in controls.items()}
    if candidate.ndim != 1 or not candidate.size or not controls:
        raise ValueError("Expected a nonempty subject vector and at least one control")
    for values in (candidate, *controls.values()):
        if values.shape != candidate.shape:
            raise ValueError("Every score vector must contain the same paired subjects")
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Subject accuracies must be finite and in [0, 1]")

    candidate_mean = float(candidate.mean())
    control_means = {name: float(values.mean()) for name, values in controls.items()}
    counts = {
        name: {
            "wins": int(np.count_nonzero(candidate > values)),
            "losses": int(np.count_nonzero(candidate < values)),
            "ties": int(np.count_nonzero(candidate == values)),
        }
        for name, values in controls.items()
    }

    n = candidate.size
    rng = np.random.default_rng(seed("bootstrap"))
    draws = np.empty(10_000)
    for index in range(len(draws)):
        subjects = rng.integers(n, size=n)
        strongest = max(values[subjects].mean() for values in controls.values())
        draws[index] = candidate[subjects].mean() - strongest

    return {
        "n": n,
        "candidate_mean": candidate_mean,
        "control_means": control_means,
        "paired": counts,
        "gain": candidate_mean - max(control_means.values()),
        "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
    }
