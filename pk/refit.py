"""Compare sequential and batch residual refits in fixed anchor coordinates."""

from time import perf_counter

import numpy as np

from .estimators import RLS, batch_ridge, fit_map


def refit(X, Y, D):
    """Return raw recipient predictions and timing/solver diagnostics by prefix."""
    X, Y, D = (np.asarray(states, dtype=np.float64) for states in (X, Y, D))
    if X.ndim != 2 or Y.ndim != 2 or D.ndim != 2:
        raise ValueError("Fit and development states must be matrices")
    if len(X) != len(Y) or X.shape[1] != D.shape[1]:
        raise ValueError("Fit rows must be paired and donor widths must agree")
    anchor_count = 128
    if len(X) < anchor_count:
        raise ValueError("Refitting requires 128 fit anchors")
    extra_count = min(len(X) - anchor_count, 512)
    sizes = [size for size in (32, 128, 512) if size <= extra_count]
    if not sizes:
        return {}, []

    started = perf_counter()
    anchor = fit_map(X[:anchor_count], Y[:anchor_count], rank=32)
    donor = (X[:anchor_count + extra_count] - anchor.src_mean) @ anchor.src_basis
    recipient = (Y[:anchor_count + extra_count] - anchor.dst_mean) @ anchor.dst_basis
    dev = (D - anchor.src_mean) @ anchor.src_basis
    shared_s = perf_counter() - started

    started = perf_counter()
    residual = recipient[anchor_count:] - anchor.scale * (
        donor[anchor_count:] @ anchor.rotation.T
    )
    residual_s = perf_counter() - started
    initial_dev = anchor.scale * (dev @ anchor.rotation.T)
    predictions, diagnostics = {}, []
    for seed in (1729, 2718, 31415):
        order = np.random.default_rng(seed).permutation(extra_count)
        started = perf_counter()
        sequential = RLS(anchor.rank, anchor.rank)
        sequential_s = perf_counter() - started
        consumed = 0
        for size in sizes:
            started = perf_counter()
            for index in order[consumed:size]:
                sequential.update(donor[anchor_count + index], residual[index])
            sequential_s += perf_counter() - started
            consumed = size

            started = perf_counter()
            extra = order[:size]
            batch = batch_ridge(donor[anchor_count + extra], residual[extra])
            batch_s = perf_counter() - started

            started = perf_counter()
            prefix = np.concatenate((np.arange(anchor_count), anchor_count + extra))
            rotation = fit_map(donor[prefix], recipient[prefix], rank=None)
            rotation_s = perf_counter() - started
            projected = {
                "rotation": rotation.map(dev),
                "rls": initial_dev + sequential.predict(dev),
                "batch": initial_dev + dev @ batch.T,
            }
            for method, vectors in projected.items():
                predictions[f"s{seed}-n{size}-{method}"] = (
                    anchor.dst_mean + vectors @ anchor.dst_basis.T
                )
            diagnostics.append({
                "seed": seed,
                "extra": size,
                "rotation_s": shared_s + rotation_s,
                "rls_s": shared_s + residual_s + sequential_s,
                "batch_s": shared_s + residual_s + batch_s,
                "relative_error": float(
                    np.linalg.norm(sequential.A - batch) / max(1.0, np.linalg.norm(batch))
                ),
            })
    return predictions, diagnostics
