"""Deterministic CPU numerical checks for fusion and sequential editing."""

import json
from pathlib import Path

import numpy as np

from .editing import edit, project
from .fusion_study import fit_policy


def numerical_checks():
    """Run small Gaussian fixtures and return JSON-ready diagnostics."""
    rng = np.random.default_rng(1729)
    noise_scale = np.array([0.25, 0.5, 1.0, 2.0])[None, :, None]
    latent = rng.normal(size=(96, 12))
    observations = latent[:, None, :] + rng.normal(size=(96, 4, 12)) * noise_scale
    policy = fit_policy(observations[:64], latent[:64], observations[64:])
    for key in ("batch_relative_error", "reverse_relative_error", "equal_variance_relative_error"):
        assert policy.diagnostics[key] < 1e-5, f"Fusion equivalence failed: {key}"
    estimates, _ = policy.estimate(observations[64:])
    mse = {
        method: float(np.mean((estimate - latent[64:]) ** 2))
        for method, estimate in estimates.items()
    }

    projection = project(rng.normal(size=(128, 24)), rank=16)
    inputs = rng.normal(size=(10, 24))
    targets = rng.normal(size=(10, 12))
    correction, diagnostics = edit(projection, inputs, targets)
    assert correction.shape == (12, 24), "The weight correction has the wrong shape"
    for key in ("batch_relative_error", "reverse_relative_error"):
        assert diagnostics[key] < 1e-5, f"Editing equivalence failed: {key}"
    return {
        "scope": "Numerical checks only",
        "seed": 1729,
        "fusion": {**policy.diagnostics, "development_examples": 32, "mse": mse},
        "editing": {**diagnostics, "projection_fit_examples": 128},
    }


def main():
    """Write the numerical diagnostic report."""
    output = Path("reports/evidence/algebra.json")
    result = numerical_checks()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
