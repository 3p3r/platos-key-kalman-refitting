"""Factorized NumPy corrections for projected ridge edits."""

import numpy as np

from .estimators import _cholesky_solve, _prior, batch_ridge


def solve(projection, inputs, targets, lam=0.1, gamma=10., variance=None):
    """Return float64 LoRA factors A and B for the projected ridge correction.

    Their shapes are (rank, input width) and (output width, rank), where rank
    is the smaller of the number of edit rows and the projection width. Use
    alpha equal to rank so the correction is B @ A with unit scaling.
    """
    basis = np.asarray(projection.basis, dtype=np.float64)
    scale = np.asarray(projection.scale, dtype=np.float64)
    if basis.ndim != 2 or not all(basis.shape) or not np.isfinite(basis).all():
        raise ValueError("The projection basis must be a nonempty finite matrix")
    if scale.ndim != 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("The projection scale must be a finite positive scalar")
    input_width, width = basis.shape
    C0 = np.asarray(projection.C0, dtype=np.float64)
    if C0.shape != (width, width) or not np.isfinite(C0).all():
        raise ValueError("C0 must be a finite matrix matching the projection width")
    lam = np.asarray(lam, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    if lam.ndim != 0 or gamma.ndim != 0 or not np.isfinite([lam, gamma]).all():
        raise ValueError("lam and gamma must be finite scalars")

    inputs = np.asarray(inputs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if inputs.ndim != 2 or inputs.shape[1] != input_width:
        raise ValueError("inputs must be a matrix of down-projection input rows")
    count = len(inputs)
    if targets.ndim != 2 or targets.shape[0] != count or not all(targets.shape):
        raise ValueError("targets must contain one nonempty output row per input")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError("inputs and targets must be finite")
    variances = np.broadcast_to(
        1.0 if variance is None else np.asarray(variance, dtype=np.float64),
        (count,),
    )
    if not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ValueError("Observation variances must be finite and positive")

    features = (inputs @ basis) / scale
    A = basis.T / scale
    if count <= width:
        weighted = features / variances[:, None]
        precision = _prior(width, lam, gamma, C0) + features.T @ weighted
        precision = (precision + precision.T) * 0.5
        A = weighted @ _cholesky_solve(precision, A)
        B = targets.T
    else:
        B = batch_ridge(features, targets, v=variances, lam=lam, gamma=gamma, C0=C0)
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("The ridge solve produced nonfinite factors")
    return A, B
