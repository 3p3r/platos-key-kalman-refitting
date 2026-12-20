"""Post hoc, model-free sensitivity for the cached four-view signal study."""

import hashlib
import os
from pathlib import Path

import numpy as np

from .collect import save
from .engine import guard
from .estimators import fit_map
from .late_common import check, load, sha
from .signal_cache import load_views
from .signal_study import gls, gram, stats


def read_cohort(split, checksum):
    ids, teacher, student = [], [], []
    for ordinal in range(0, 512, 32):
        guard()
        batch_ids, batch_teacher, batch_student = load_views(Path("."), split, ordinal, 32)
        checksum.update(batch_teacher.tobytes())
        checksum.update(batch_student.tobytes())
        ids.extend(batch_ids)
        teacher.append(batch_teacher)
        student.append(batch_student)
    guard()
    return ids, np.concatenate(teacher), np.concatenate(student)


def compare(calibration, evaluation):
    diagonal = np.diag(calibration.diagonal())
    result = {}
    for name, covariance in (("diagonal", diagonal), ("gls", calibration)):
        weights = gls(covariance)
        predicted = float(weights @ covariance @ weights)
        observed = float(weights @ evaluation @ weights)
        result[name] = {
            "weights": weights.tolist(),
            "predicted_mse": predicted,
            "calibration_mse_full_covariance": float(weights @ calibration @ weights),
            "observed_mse": observed,
            "observed_over_predicted": observed / predicted,
        }
    return result


def main():
    estimates = Path(os.environ["PK_RUN"]) / "estimates.json"
    estimates_sha = sha(estimates)
    frozen = load(estimates)
    manifest_sha = sha("data/real.json")
    check(frozen["manifest"] == manifest_sha, "Manifest hash mismatch")
    scripts = {path: sha(path) for path in frozen["scripts"]}
    check(frozen["scripts"] == scripts, "Frozen source hash mismatch")

    checksum = hashlib.sha256()
    fit_ids, fit_teacher, fit_student = read_cohort("fit", checksum)
    dev_ids, teacher, student = read_cohort("dev", checksum)
    cache_sha = checksum.hexdigest()
    check(frozen["cache_sha"] == cache_sha, "Cache hash mismatch")
    check(len(set(fit_ids + dev_ids)) == 1024, "ID overlap")

    model = fit_map(fit_teacher[:, 0], fit_student[:, 0], 128)
    check(model.rank == 128, "Rank mismatch")
    mapped = model.map(teacher)
    calibration = slice(0, 128)
    evaluation = slice(128, None)
    target = student[:, 4]
    bias = (mapped[calibration] - target[calibration, None]).mean(axis=0)
    corrected = mapped - bias
    residual = corrected - target[:, None]

    basis = model.dst_basis
    within = corrected @ basis - (target @ basis)[:, None]
    outside = residual - within @ basis.T
    max_difference = float(np.abs(outside - outside[:, :1]).max())
    check(max_difference < 1e-8, "Orthogonal residuals differ by view")

    c_cal = gram(within[calibration])
    c_eval = gram(within[evaluation])
    full_mse = float(np.square(residual[evaluation].mean(axis=1)).mean())
    width = residual.shape[-1]
    inside_contribution = float(c_eval.mean()) * model.rank / width
    outside_contribution = float(np.square(outside[evaluation].mean(axis=1)).mean())
    reconstructed = inside_contribution + outside_contribution
    reconstruction_error = abs(full_mse - reconstructed)
    check(np.isclose(full_mse, reconstructed, atol=1e-12, rtol=1e-12), "MSE reconstruction failed")

    matched = mapped - student[:, :4]
    matched -= matched[calibration].mean(axis=0)
    # Post hoc lower bound on this fixed sample. Never used for any patch.
    moment = gram(residual[evaluation])
    np.linalg.cholesky(moment)
    w = gls(moment)
    optimal = float(w @ moment @ w)
    direct = float(np.square(w @ residual[evaluation]).mean())
    check(abs(optimal-direct)<1e-12 and np.max(np.abs(moment@w-optimal))<1e-12,
          "Oracle lower bound verification failed")
    # Solve again in difference coordinates via least squares.
    differences = residual[evaluation, :3]-residual[evaluation, 3:4]
    x = differences.transpose(0,2,1).reshape(-1,3)
    alt = np.linalg.lstsq(x,-residual[evaluation,3].reshape(-1),rcond=None)[0]
    np.testing.assert_allclose(w,np.r_[alt,1-alt.sum()],atol=1e-10,rtol=0)
    guard()
    save(Path("reports/evidence/span-check.json"), {
        "oracle": {
            "scope":"Post hoc sample optimum with fixed calibration offsets and one weight per view, sum one",
            "evaluation_gram":moment.tolist(), "weights":w.tolist(), "minimum_mse":optimal,
            "maximum_gain_vs_mean_percent":100*(1-optimal/full_mse),
            "minimum_eigenvalue":float(np.linalg.eigvalsh(moment).min()),
            "alternative_error":float(np.max(np.abs(w[:3]-alt))),
        },
        "fit_groups": 512,
        "calibration_groups": 128,
        "evaluation_groups": 384,
        "span_rank": model.rank,
        "orthogonal_residual_max_view_difference": max_difference,
        "in_span": {
            "calibration": stats(c_cal),
            "evaluation": stats(c_eval),
            "methods": compare(c_cal, c_eval),
        },
        "corrected_mean_evaluation_mse": {
            "full": full_mse,
            "in_span_contribution": inside_contribution,
            "omitted_contribution": outside_contribution,
            "omitted_fraction": outside_contribution / full_mse,
            "reconstructed": reconstructed,
            "absolute_reconstruction_error": reconstruction_error,
        },
        "matched_student_views_sensitivity": {
            "target": "Student views 1–4 paired by view with mapped teacher states",
            "interpretation": "Full-width residual dependence with a view-specific target",
            "evaluation": stats(gram(matched[evaluation])),
        },
        "sha256": {
            "estimates": estimates_sha,
            "manifest": manifest_sha,
            "cache": cache_sha,
            "frozen_sources": scripts,
            "span_source": sha(__file__),
        },
    })


if __name__ == "__main__":
    main()
