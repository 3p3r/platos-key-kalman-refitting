"""Calibrated estimators and matched-cost comparisons for PoC 2."""

from dataclasses import dataclass

import numpy as np

from .estimators import Fusion, fit_fusion


def _observations(Z, rank):
    """Validate the four-view input shared by calibration and evaluation."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 3 or Z.shape[1:] != (4, rank) or not np.isfinite(Z).all():
        raise ValueError("Expected finite observations shaped (examples, 4, rank)")
    return Z


def _agreement(Z):
    """Measure raw cosine agreement between adjacent views in acquisition order."""
    earlier, later = Z[:, :-1], Z[:, 1:]
    norms = np.linalg.norm(earlier, axis=2) * np.linalg.norm(later, axis=2)
    return np.divide(
        (earlier * later).sum(axis=2),
        norms,
        out=np.full(norms.shape, -np.inf),
        where=norms > 0,
    ).clip(max=1.0)


def _agreement_counts(cosines, threshold):
    """Acquire at least two views and stop at the first qualifying cosine."""
    return np.where(cosines[:, 0] >= threshold, 2,
                    np.where(cosines[:, 1] >= threshold, 3, 4))


def _max_relative_error(actual, expected):
    """Use the maximum example-wise relative L2 equivalence discrepancy."""
    denominator = np.maximum(1.0, np.linalg.norm(expected, axis=1))
    return float(np.max(np.linalg.norm(actual - expected, axis=1) / denominator))


@dataclass(frozen=True)
class Policy:
    """A frozen four-view calibration, acquisition order, and cosine threshold."""

    fusion: Fusion
    order: np.ndarray
    threshold: float
    diagnostics: dict

    def estimate(self, Z):
        """Return displacements and view counts keyed by estimator label.

        The fixed-prefix labels end in _1, _2, or _4. Raw view labels
        refer to the original input order.
        """
        Z = _observations(Z, self.fusion.bias.shape[1])
        ordered = Z[:, self.order]
        estimates, counts = {}, {}
        for view in range(4):
            label = f"view{view + 1}"
            estimates[label] = Z[:, view]
            counts[label] = np.ones(len(Z), dtype=int)
        estimates["best_trace"] = ordered[:, 0] - self.fusion.bias[0]
        counts["best_trace"] = np.ones(len(Z), dtype=int)

        for prefix in (1, 2, 4):
            fusion = Fusion(
                self.fusion.bias[:prefix], self.fusion.variance[:prefix],
                self.fusion.corr[:prefix, :prefix],
            )
            observations = ordered[:, :prefix]
            for method, estimate in fusion.estimates(observations).items():
                label = f"{method}_{prefix}"
                estimates[label] = estimate
                counts[label] = (
                    fusion.counts(observations) if method == "adaptive"
                    else np.full(len(Z), prefix, dtype=int)
                )

        counts["agreement"] = _agreement_counts(_agreement(ordered), self.threshold)
        corrected = ordered - self.fusion.bias
        precision = 1 / self.fusion.variance
        numerator = np.cumsum(corrected * precision, axis=1)
        denominator = np.cumsum(precision, axis=0)
        rows = np.arange(len(Z))
        prefixes = counts["agreement"] - 1
        estimates["agreement"] = numerator[rows, prefixes] / denominator[prefixes]
        return estimates, counts


def fit_policy(Zcal, reference, Zdev, group_size=1):
    """Fit calibration on Zcal and match cosine-policy view cost on Zdev."""
    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim != 2 or not np.isfinite(reference).all():
        raise ValueError("reference must be a finite (examples, rank) matrix")
    rank = reference.shape[1]
    Zcal = _observations(Zcal, rank)
    Zdev = _observations(Zdev, rank)
    if not len(Zdev):
        raise ValueError("Development observations are required to freeze the threshold")
    calibration = fit_fusion(Zcal, reference,group_size=group_size)
    order = np.argsort(calibration.variance.sum(axis=1), kind="stable")
    fusion = Fusion(
        calibration.bias[order], calibration.variance[order],
        calibration.corr[np.ix_(order, order)],
    )
    ordered = Zdev[:, order]
    adaptive_cost = float(fusion.counts(ordered).mean())
    cosines = _agreement(ordered)
    thresholds = np.linspace(0.0, 1.0, 21)
    costs = [float(_agreement_counts(cosines, threshold).mean()) for threshold in thresholds]
    closest = int(np.argmin(np.abs(np.asarray(costs) - adaptive_cost)))
    threshold = float(thresholds[closest])

    forward = fusion.estimates(ordered)
    reverse = Fusion(fusion.bias[::-1], fusion.variance[::-1], fusion.corr[::-1, ::-1])
    equal = Fusion(fusion.bias, np.ones_like(fusion.variance), fusion.corr)
    batch_error = _max_relative_error(forward["kalman"], forward["precision"])
    reverse_error = _max_relative_error(
        reverse.estimates(ordered[:, ::-1])["kalman"], forward["precision"],
    )
    equal_error = _max_relative_error(equal.estimates(ordered)["kalman"], forward["mean"])
    diagnostics = {
        "batch_relative_error": batch_error,
        "reverse_relative_error": reverse_error,
        "equal_variance_relative_error": equal_error,
        "equivalence_passed": max(batch_error, reverse_error, equal_error) < 1e-5,
        "correlation": fusion.corr.tolist(),
        "mean_variances": fusion.variance.mean(axis=1).tolist(),
        "view_order": (order + 1).tolist(),
        "agreement_threshold": threshold,
        "adaptive_mean_views": adaptive_cost,
        "agreement_mean_views": costs[closest],
        "calibration_examples": len(Zcal)//group_size,
        "exploratory": len(Zcal)//group_size < 64,
    }
    return Policy(fusion, order, threshold, diagnostics)
