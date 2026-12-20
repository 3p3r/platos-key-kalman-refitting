"""Array-based projection and weight corrections for PoC 5."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .estimators import RLS, batch_ridge


@dataclass(frozen=True)
class Projection:
    """Fixed feature basis, RMS scale, and uncentered fit second moment."""

    basis: np.ndarray
    scale: float
    C0: np.ndarray

    def features(self, a):
        """Project a down-projection input vector or a batch of input rows."""
        return (np.asarray(a, dtype=np.float64) @ self.basis) / self.scale


def project(fit_inputs, rank=256):
    """Fit the uncentered feature transform on unrelated fit inputs."""
    fit_inputs = np.asarray(fit_inputs, dtype=np.float64)
    if fit_inputs.ndim != 2 or not all(fit_inputs.shape):
        raise ValueError("fit_inputs must be a nonempty matrix of input rows")
    if not np.isfinite(fit_inputs).all():
        raise ValueError("fit_inputs must be finite")
    if not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("rank must be a positive integer")

    left, singular, right = np.linalg.svd(fit_inputs, full_matrices=False)
    numerical_rank = np.count_nonzero(
        singular > singular[0] * max(fit_inputs.shape) * np.finfo(np.float64).eps
    )
    width = min(rank, 256, numerical_rank)
    scale = float(np.linalg.norm(singular[:width]) / np.sqrt(len(fit_inputs)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The projected fit inputs need a finite, positive RMS norm")
    basis = right[:width].T.copy()
    features = left[:, :width] * (singular[:width] / scale)
    C0 = (features.T @ features) / len(fit_inputs)
    return Projection(basis, scale, C0)


def edit(proj, inputs, targets, lam=0.1, gamma=10., variance=None):
    """Return a correction to add once to the original down-projection weights.

    Diagnostics compare forward and reversed sequential solutions with the
    batch solution on the supplied edit prefix. Fit errors use the supplied
    edit targets, and the timing covers the forward RLS updates.
    """
    inputs = np.asarray(inputs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if inputs.ndim != 2 or inputs.shape[1] != proj.basis.shape[0]:
        raise ValueError("inputs must be a matrix of down-projection input rows")
    if targets.ndim != 2 or targets.shape[0] != len(inputs) or not all(targets.shape):
        raise ValueError("targets must contain one nonempty output row per input")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError("inputs and targets must be finite")
    variances = np.broadcast_to(
        1.0 if variance is None else np.asarray(variance, dtype=np.float64),
        (len(inputs),),
    )
    if not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ValueError("Observation variances must be finite and positive")

    features = proj.features(inputs)
    width = features.shape[1]
    outputs = targets.shape[1]
    forward = RLS(width, outputs, lam=lam, gamma=gamma, C0=proj.C0)
    started = perf_counter()
    for x, y, v in zip(features, targets, variances):
        forward.update(x, y, v)
    elapsed = perf_counter() - started

    batch = batch_ridge(features, targets, v=variances, lam=lam, gamma=gamma, C0=proj.C0)
    reverse = RLS(width, outputs, lam=lam, gamma=gamma, C0=proj.C0)
    for x, y, v in zip(features[::-1], targets[::-1], variances[::-1]):
        reverse.update(x, y, v)

    denominator = max(1.0, np.linalg.norm(batch))
    batch_error = float(np.linalg.norm(forward.A - batch) / denominator)
    reverse_error = float(np.linalg.norm(reverse.A - batch) / denominator)
    residual = forward.predict(features) - targets
    diagnostics = {
        "edit_count": len(inputs),
        "rank": width,
        "batch_relative_error": batch_error,
        "reverse_relative_error": reverse_error,
        "equivalence_passed": max(batch_error, reverse_error) < 1e-5,
        "fit_rmse": float(np.sqrt(np.mean(residual**2))),
        "fit_relative_error": float(np.linalg.norm(residual) / max(1.0, np.linalg.norm(targets))),
        "sequential_seconds": elapsed,
    }
    return forward.A @ (proj.basis.T / proj.scale), diagnostics
