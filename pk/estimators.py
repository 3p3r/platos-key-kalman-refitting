"""NumPy estimators for representation maps, fusion, and weight corrections."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RepresentationMap:
    """Scaled Procrustes map with column bases and a recipient-by-source rotation."""

    src_basis: np.ndarray
    dst_basis: np.ndarray
    src_mean: np.ndarray
    dst_mean: np.ndarray
    scale: float
    rotation: np.ndarray
    rank: int

    def map(self, x):
        """Map one donor state or a batch of donor rows to recipient states."""
        return self.dst_mean + self.delta(np.asarray(x) - self.src_mean)

    def delta(self, dx):
        """Map a donor displacement or batch of displacements without centering."""
        return self.scale * (np.asarray(dx) @ self.src_basis @ self.rotation.T) @ self.dst_basis.T


def fit_map(X, Y, rank=128):
    """Fit a map from paired donor rows X to recipient rows Y."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must be matrices with the same row count")
    if min(*X.shape, *Y.shape) == 0:
        raise ValueError("X and Y must be nonempty")
    src_mean, dst_mean = X.mean(axis=0), Y.mean(axis=0)
    X, Y = X - src_mean, Y - dst_mean
    if rank is None:
        src_basis, dst_basis = np.eye(X.shape[1]), np.eye(Y.shape[1])
        rank = min(X.shape[1], Y.shape[1])
    else:
        _, src_singular, src_vt = np.linalg.svd(X, full_matrices=False)
        _, dst_singular, dst_vt = np.linalg.svd(Y, full_matrices=False)
        rank = min(
            rank, X.shape[0] - 1,
            np.count_nonzero(src_singular > 1e-6 * src_singular[0]),
            np.count_nonzero(dst_singular > 1e-6 * dst_singular[0]),
        )
        if rank < 1:
            raise ValueError("The map needs a positive rank and nonzero spread")
        src_basis, dst_basis = src_vt[:rank].T, dst_vt[:rank].T
    donor, student = X @ src_basis, Y @ dst_basis
    src_spread, dst_spread = np.linalg.norm(donor), np.linalg.norm(student)
    if min(src_spread, dst_spread) == 0:
        raise ValueError("The map needs nonzero spread in both models")
    left, _, right = np.linalg.svd(student.T @ donor, full_matrices=False)
    return RepresentationMap(
        src_basis, dst_basis, src_mean, dst_mean, dst_spread / src_spread,
        left @ right, rank,
    )


@dataclass(frozen=True)
class Fusion:
    """Calibrated fusion with per-view biases, variances, and view correlations."""

    bias: np.ndarray
    variance: np.ndarray
    corr: np.ndarray

    def _corrected(self, Z):
        """Validate and bias-correct a batch of observations."""
        Z = np.asarray(Z, dtype=np.float64)
        if Z.ndim != 3 or Z.shape[1:] != self.bias.shape:
            raise ValueError("Z must have the calibrated view and coordinate dimensions")
        return Z - self.bias

    def _adaptive(self, corrected):
        """Return the recursive estimates and stopping counts in trace order."""
        order = np.argsort(self.variance.sum(axis=1), kind="stable")[:4]
        estimate = corrected[:, order[0]].copy()
        covariance = self.variance[order[0]].copy()
        initial_trace = covariance.sum()
        counts = np.full(len(corrected), len(order), dtype=int)
        active = np.ones(len(corrected), dtype=bool)
        for count, view in enumerate(order[1:], start=2):
            variance = self.variance[view]
            residual = corrected[:, view] - estimate
            total_variance = covariance + variance
            innovation = np.mean(residual**2 / total_variance, axis=1)
            gain = covariance / total_variance
            estimate[active] += gain * residual[active]
            covariance = gain * variance
            stopped = active & (covariance.sum() <= 0.5 * initial_trace) & (innovation <= 1)
            counts[stopped] = count
            active[stopped] = False
        return estimate, counts

    def estimates(self, Z):
        """Return each estimator's recipient displacement for every batch row."""
        corrected = self._corrected(Z)
        precision = 1 / self.variance
        scalar = 1 / self.variance.sum(axis=1)
        estimate = corrected[:, 0].copy()
        covariance = self.variance[0].copy()
        for view in range(1, self.variance.shape[0]):
            variance = self.variance[view]
            gain = covariance / (covariance + variance)
            estimate += gain * (corrected[:, view] - estimate)
            covariance = gain * variance

        # Solve one view covariance system per coordinate.
        std = np.sqrt(self.variance.T)
        view_covariance = self.corr * std[:, :, None] * std[:, None, :]
        weights = np.linalg.solve(view_covariance, np.ones((*std.shape, 1)))[..., 0]
        weights /= weights.sum(axis=1, keepdims=True)
        adaptive, _ = self._adaptive(corrected)
        return {
            "raw_mean": np.asarray(Z, dtype=np.float64).mean(axis=1),
            "mean": corrected.mean(axis=1),
            "scalar": np.average(corrected, axis=1, weights=scalar),
            "precision": (corrected * precision).sum(axis=1) / precision.sum(axis=0),
            "kalman": estimate,
            "gls": (corrected * weights.T).sum(axis=1),
            "adaptive": adaptive,
        }

    def counts(self, Z):
        """Return the number of views used by the adaptive estimator per row."""
        return self._adaptive(self._corrected(Z))[1]


def fit_fusion(Z, target, group_size=1):
    """Estimate bias, diagonal variance, and view correlation on calibration groups."""
    Z = np.asarray(Z, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if Z.ndim != 3 or target.shape != (Z.shape[0], Z.shape[2]):
        raise ValueError("Expected Z shaped (groups, views, rank) and target (groups, rank)")
    rows, views, rank = Z.shape
    if group_size not in (1,2) or rows%group_size:
        raise ValueError("Expected complete groups of one or two observations")
    groups=rows//group_size
    if groups < 2 or views < 1 or not 1 <= rank <= 128:
        raise ValueError("Fusion requires two groups, at least one view, and rank 1 to 128")
    errors = Z - target[:, None, :]
    bias = errors.reshape(groups,group_size,views,rank).mean(axis=1).mean(axis=0)
    centered = errors - bias
    # Average second moments within each pair. Opposite changes need not cancel.
    sample_variance = (centered**2).reshape(groups,group_size,views,rank).mean(axis=1).sum(axis=0)/(groups-1)
    pooled = sample_variance.mean(axis=0)
    variance = sample_variance if groups >= 64 else sample_variance.mean(axis=1, keepdims=True)
    variance = np.maximum(0.8 * variance + 0.2 * pooled, 1e-6 * pooled.mean() + 1e-12)

    sample_std = np.sqrt(sample_variance)
    standardized = np.divide(
        centered, sample_std, out=np.zeros_like(centered), where=sample_std > 0,
    )
    flattened = standardized.transpose(1, 0, 2).reshape(views, -1)
    corr = (flattened @ flattened.T) / ((groups - 1) * group_size * rank)
    np.fill_diagonal(corr, 1.0)
    corr = 0.8 * corr + 0.2 * np.eye(views)
    return Fusion(bias, variance, corr)


def _prior(width, lam, gamma, C0):
    """Build the symmetric regularization matrix shared by both solvers."""
    prior = lam * np.eye(width)
    if C0 is not None:
        C0 = np.asarray(C0, dtype=np.float64)
        if C0.shape != prior.shape or not np.allclose(C0, C0.T):
            raise ValueError("C0 must be a symmetric matrix of shape (width, width)")
        prior += gamma * (C0 + C0.T) * 0.5
    return prior


def _cholesky_solve(matrix, rhs):
    """Solve a finite positive definite system."""
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        raise ValueError("The system must be finite")
    lower = np.linalg.cholesky(matrix)
    return np.linalg.solve(lower.T, np.linalg.solve(lower, rhs))


@dataclass(init=False)
class RLS:
    """FP64 recursive least squares with a covariance shared across outputs."""

    A: np.ndarray
    P: np.ndarray

    def __init__(self, width, outputs, lam=1., gamma=0., C0=None):
        """Initialize the correction at zero under the regularized prior."""
        covariance = _cholesky_solve(_prior(width, lam, gamma, C0), np.eye(width))
        self.P = (covariance + covariance.T) * 0.5
        self.A = np.zeros((outputs, width), dtype=np.float64)

    def update(self, x, y, v=1.):
        """Assimilate one example with positive observation variance v."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        outputs, width = self.A.shape
        if x.shape != (width,) or y.shape != (outputs,):
            raise ValueError("x and y must be vectors matching the fitted dimensions")
        if not np.isfinite(v) or v <= 0:
            raise ValueError("Observation variance must be finite and positive")
        projected = self.P @ x
        denominator = v + x @ projected
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError("The update requires a finite positive innovation variance")
        gain = projected / denominator
        correction = self.A + np.outer(y - self.A @ x, gain)
        covariance = self.P - np.outer(gain, projected)
        covariance = (covariance + covariance.T) * 0.5
        if not np.isfinite(correction).all() or not np.isfinite(covariance).all():
            raise ValueError("The update produced nonfinite values")
        np.linalg.cholesky(covariance)
        self.A, self.P = correction, covariance

    def predict(self, X):
        """Predict output corrections from input rows or a single input vector."""
        return np.asarray(X, dtype=np.float64) @ self.A.T


def batch_ridge(X, Y, v=None, lam=1., gamma=0., C0=None):
    """Solve for the output-by-input correction given paired rows and variances."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must be matrices with the same row count")
    variances = np.broadcast_to(1.0 if v is None else np.asarray(v, dtype=np.float64), (len(X),))
    if not np.isfinite(variances).all() or np.any(variances <= 0):
        raise ValueError("Observation variances must be finite and positive")
    weighted = X / variances[:, None]
    system = _prior(X.shape[1], lam, gamma, C0) + X.T @ weighted
    system = (system + system.T) * 0.5
    return _cholesky_solve(system, weighted.T @ Y).T
