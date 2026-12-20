"""Score the fixed field-guide pilot from raw first-line generations."""

import numpy as np

from .popqa import normalize


METHODS = ("native", "base", "corrected", "final", "rebuilt", "rotated", "peft")


def summarize(payload):
    """Return per-method counts and a paired initial-recall comparison."""
    initial = payload["initial"]
    corrected = payload["corrected"]
    final = payload["final"]
    predictions = payload["predictions"]
    countries = list(initial)
    first = countries[0]
    original_labels = [normalize(initial[country]) for country in countries]
    updated_label = normalize(corrected[first])
    final_labels = {country: normalize(capital) for country, capital in final.items()}
    withdrawn_native = predictions["fact-1"]["native"]

    counts = {}
    initial_subject_hits = {}
    for method in METHODS:
        answers = [
            [normalize(line) for line in predictions[f"fact-{i}"][method]]
            for i in range(len(countries))
        ]
        initial_hits = [
            sum(answer == label for answer in lines)
            for lines, label in zip(answers, original_labels, strict=True)
        ]
        initial_subject_hits[method] = initial_hits
        counts[method] = {
            "initial_hits": sum(initial_hits),
            "updated_hits": answers[0].count(updated_label),
            "old_echoes": initial_hits[0],
            "retained_hits": sum(initial_hits[2:]),
            "final_hits": sum(
                lines.count(final_labels[country])
                for country, lines in zip(countries, answers, strict=True)
                if country in final_labels
            ),
            "withdrawn_original_hits": initial_hits[1],
            "withdrawn_native_matches": sum(
                line == native_line
                for line, native_line in zip(
                    predictions["fact-1"][method], withdrawn_native, strict=True
                )
            ),
            "unrelated_changed": sum(
                predictions[f"other-{i}"][method][0] != predictions[f"other-{i}"]["native"][0]
                for i in range(8)
            ),
            "switch_initial_hits": sum(
                normalize(line) == label
                for line, label in zip(
                    predictions["switch"][method], original_labels[:2], strict=True
                )
            ),
        }
        if method == "rotated":
            rotated_labels = original_labels[1:] + original_labels[:1]
            rotated_label_hits = sum(
                lines.count(label) for lines, label in zip(answers, rotated_labels, strict=True)
            )

    comparison = ("base", "native", "rotated")
    subject_scores = np.array([initial_subject_hits[name] for name in comparison]) / 2
    rng = np.random.default_rng(1729)
    samples = rng.integers(len(countries), size=(10_000, len(countries)))
    scores = subject_scores[:, samples].mean(axis=2)
    gains = 100 * (scores[0] - scores[1:].max(axis=0))
    observed = subject_scores.mean(axis=1)
    return {
        "methods": counts,
        "rotated_label_hits": rotated_label_hits,
        "initial_gain_pp": float(100 * (observed[0] - observed[1:].max())),
        "initial_gain_interval_pp": np.percentile(gains, [2.5, 97.5]).tolist(),
    }
