"""Check direct LoRA construction on synthetic vectors with no model access."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file, save_file

from .adapter_factors import solve
from .editing import edit, project
from .estimators import batch_ridge


def relative(value, reference):
    return float(np.linalg.norm(value - reference) / max(np.linalg.norm(reference), 1e-12))


def check_case(fit, inputs, targets, held, width, variance=None, dense=True):
    projection = project(fit, rank=width)
    a, b = solve(projection, inputs, targets, variance=variance)
    rank = len(a)
    expected = batch_ridge(projection.features(inputs), targets, v=variance,
                           lam=0.1, gamma=10., C0=projection.C0)
    reference = projection.features(held) @ expected.T
    response = (held @ a.T) @ b.T
    trained_on = (inputs @ a.T) @ b.T
    report = dict(n=len(inputs), input_width=fit.shape[1], output_width=targets.shape[1],
                  projection_width=projection.basis.shape[1], rank=rank, alpha=rank,
                  A=list(a.shape), B=list(b.shape), parameters=a.size+b.size,
                  fp64_forward_relative_error=relative(response, reference),
                  requested_target_relative_error=relative(trained_on, targets),
                  evaluation_rows=len(held), factor_bytes_fp32=4*(a.size+b.size),
                  dense_bytes_fp32=4*fit.shape[1]*targets.shape[1])
    if dense:
        correction, diag = edit(projection, inputs, targets, variance=variance)
        report["vs_recursive_dense_relative_error"] = relative(b @ a, correction)
        if report["vs_recursive_dense_relative_error"] > 1e-10 or not diag["equivalence_passed"]:
            raise ArithmeticError("Dense and factored matrices disagree")
    else:
        # Post hoc sensitivity on the same random rows. Interpolate only if the
        # projected inputs are independent. No regularization or preservation term.
        keys = projection.features(inputs)
        if np.linalg.matrix_rank(keys) != len(keys):
            raise ValueError("Cannot interpolate all requests with dependent keys")
        exact_a = np.linalg.solve(keys @ keys.T, keys) @ (projection.basis.T / projection.scale)
        exact_b = targets.T
        def changed(x):
            return (x @ exact_a.T) @ exact_b.T
        def rms(rows):
            return float(np.linalg.norm(rows)/np.sqrt(len(rows)))
        exact_error = relative(changed(inputs), targets)
        if exact_error > 1e-10:
            raise ArithmeticError("Independent synthetic keys did not interpolate")
        report["sensitivity"] = dict(
            exact_target_relative_error=exact_error,
            exact_unrelated_rms_over_target=rms(changed(held))/rms(targets),
            ridge_unrelated_rms_over_target=rms(response)/rms(targets),
            projected_key_condition=float(np.linalg.cond(keys)))
    # These temporary keys describe a test layer. No model or PEFT checkpoint is touched.
    with TemporaryDirectory() as work:
        path = Path(work) / "fixture.safetensors"
        save_file({"fixture.lora_A.weight":np.ascontiguousarray(a, dtype=np.float32),
                   "fixture.lora_B.weight":np.ascontiguousarray(b, dtype=np.float32)},
                  str(path), metadata={"alpha":str(rank), "rank":str(rank)})
        reloaded = load_file(str(path))
        report["file_bytes"] = path.stat().st_size
        actual = (held.astype(np.float32) @ reloaded["fixture.lora_A.weight"].T
                  @ reloaded["fixture.lora_B.weight"].T)
        report["fp32_reload_forward_relative_error"] = relative(actual, reference)
    if not (report["fp64_forward_relative_error"] < 1e-10 and
            report["fp32_reload_forward_relative_error"] < 1e-5):
        raise ArithmeticError("Factored forward equivalence failed")
    return report


def checks():
    # Reproduce the exact random draws before the ten-target editor in pk.fixtures.
    rng = np.random.default_rng(1729)
    rng.normal(size=(96, 12))
    rng.normal(size=(96, 4, 12))
    original = check_case(rng.normal(size=(128, 24)), rng.normal(size=(10, 24)),
                          rng.normal(size=(10, 12)), rng.normal(size=(32, 24)), 16)
    # More observations than projection axes, with nonuniform noise.
    weighted = check_case(rng.normal(size=(64, 24)), rng.normal(size=(24, 24)),
                          rng.normal(size=(24, 12)), rng.normal(size=(32, 24)), 8,
                          variance=np.linspace(0.5, 1.5, 24))
    # Student down-projection dimensions with generated rows and no dense update.
    sized = check_case(rng.normal(size=(32, 4864)), rng.normal(size=(10, 4864)),
                       rng.normal(size=(10, 896)), rng.normal(size=(32, 4864)), 32, dense=False)
    return dict(scope="Generated vectors only. No model, real adapter, text or accuracy test.",
                seed=1729, regularization=dict(lam=0.1, gamma=10.0),
                original_fixture=original, weighted_fixture=weighted, student_shaped_fixture=sized)


if __name__ == "__main__":
    out = Path("reports/evidence/adapter-check.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(checks(), indent=2, allow_nan=False)+"\n")
    print(out)
