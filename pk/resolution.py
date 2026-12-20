"""Fit and evaluate the PoC 1 direct-view miss predictors."""

import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .estimators import fit_map


def _features(rows, entropy, relations):
    numeric, categories, popularity = [], [], []
    proxy_count = 0
    for row, uncertainty in zip(rows, entropy, strict=True):
        value = row.get("s_pop")
        missing = value is None or value == "" or not np.isfinite(float(value))
        log_pop = None if missing else float(np.log1p(float(value)))
        popularity.append(log_pop)
        tokens = row.get("student_subject_token_count", row.get("subject_token_count"))
        if tokens is None:
            tokens = len(row["subj"].split())
            proxy_count += 1
        numeric.append([0.0 if missing else log_pop, missing, tokens, uncertainty])
        relation = row.get("relation", row.get("prop"))
        categories.append([relation == label for label in relations])
    return np.asarray(numeric), np.asarray(categories), popularity, proxy_count


def _residual(model, X, Y, reference_fit):
    reference = (Y - model.dst_mean) @ model.dst_basis
    predicted = model.scale * ((X - model.src_mean) @ model.src_basis) @ model.rotation.T
    fit_projection = (reference_fit - model.dst_mean) @ model.dst_basis
    normalizer = np.sum(fit_projection**2, axis=1).mean()
    vectors = reference - predicted
    return np.sum(vectors**2, axis=1) / normalizer, vectors


def _calibration(misses, risks):
    groups = np.array_split(np.argsort(risks, kind="stable"), 5)
    return [
        {"n": len(group), "mean_risk": float(risks[group].mean()),
         "miss_rate": float(misses[group].mean())}
        for group in groups if len(group)
    ]


def _weighted_auc(bins, misses, weights):
    positive = np.bincount(bins, weights * misses)
    negative = np.bincount(bins, weights * ~misses, minlength=len(positive))
    return np.dot(positive, negative.cumsum() - negative / 2) / (positive.sum() * negative.sum())


def _paired_interval(misses, baseline, augmented):
    # Each row is one distinct subject, so its multiplicity applies to both models.
    seed = int.from_bytes(hashlib.sha256(b"1729|bootstrap|all|0").digest()[:8], "big")
    rng = np.random.default_rng(seed)
    base_bins = np.unique(baseline, return_inverse=True)[1]
    augmented_bins = np.unique(augmented, return_inverse=True)[1]
    n = len(misses)
    draws = np.empty(10_000)
    completed = 0
    while completed < len(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        positives = weights[misses].sum()
        if 0 < positives < n:
            draws[completed] = (
                _weighted_auc(augmented_bins, misses, weights)
                - _weighted_auc(base_bins, misses, weights)
            )
            completed += 1
    return np.percentile(draws, [2.5, 97.5]).tolist()


def analyze(X_fit, Y_fit, X_eval, Y_eval, fit_rows, eval_rows,
            fit_misses, eval_misses, fit_entropy, eval_entropy, rank=32):
    """Estimate the held-out AUROC gain from the aligned S-to-M residual."""
    X_fit, Y_fit, X_eval, Y_eval = map(np.asarray, (X_fit, Y_fit, X_eval, Y_eval))
    fit_misses = np.asarray(fit_misses, dtype=bool)
    eval_misses = np.asarray(eval_misses, dtype=bool)
    coverage = {
        "fit_subjects": len(fit_rows), "fit_misses": int(fit_misses.sum()),
        "eval_subjects": len(eval_rows), "eval_misses": int(eval_misses.sum()),
    }
    result = {"coverage": coverage, "status": "invalid"}
    for rows, misses, X, Y, entropy in (
        (fit_rows, fit_misses, X_fit, Y_fit, fit_entropy),
        (eval_rows, eval_misses, X_eval, Y_eval, eval_entropy),
    ):
        if not (len(rows) == len(misses) == len(X) == len(Y) == len(entropy)):
            raise ValueError("Each split requires aligned rows, states, misses and entropy")
        if len(np.unique(misses)) < 2:
            return {**result, "reason": "Both fit and evaluation require both answer classes"}
    fit_ids, eval_ids = (
        [row.get("group_id", row.get("subj_id", row["subj"])) for row in rows]
        for rows in (fit_rows, eval_rows)
    )
    if len(set(fit_ids + eval_ids)) != len(fit_ids) + len(eval_ids):
        return {**result, "reason": "Expected disjoint splits with one row per subject group"}
    if len(fit_rows) < 5:
        return {**result, "reason": "Five out-of-fold residual folds require five fit subjects"}

    folds = list(KFold(n_splits=5, shuffle=True, random_state=1729).split(X_fit))
    maps = [fit_map(X_fit[train], Y_fit[train], rank=rank) for train, _ in folds]
    common_rank = min(model.rank for model in maps)
    fit_errors = np.empty(len(fit_rows))
    for (train, held), model in zip(folds, maps):
        if model.rank != common_rank:
            model = fit_map(X_fit[train], Y_fit[train], rank=common_rank)
        fit_errors[held], _ = _residual(model, X_fit[held], Y_fit[held], Y_fit[train])
    full_map = fit_map(X_fit, Y_fit, rank=common_rank)
    eval_errors, _ = _residual(full_map, X_eval, Y_eval, Y_fit)
    _, fit_vectors = _residual(full_map, X_fit, Y_fit, Y_fit)
    spectrum = np.linalg.svd(fit_vectors - fit_vectors.mean(axis=0),
                             full_matrices=False, compute_uv=False)**2
    energy = {str(k): float(spectrum[:k].sum() / spectrum.sum()) if spectrum.sum() else None
              for k in (1, 8, 32)}

    relations = list(dict.fromkeys(row.get("relation", row.get("prop")) for row in fit_rows))
    fit_numeric, fit_rel, fit_pop, fit_proxy = _features(fit_rows, fit_entropy, relations)
    eval_numeric, eval_rel, eval_pop, eval_proxy = _features(eval_rows, eval_entropy, relations)
    numeric_scaler = StandardScaler().fit(fit_numeric)
    fit_base = np.column_stack((numeric_scaler.transform(fit_numeric), fit_rel))
    eval_base = np.column_stack((numeric_scaler.transform(eval_numeric), eval_rel))
    error_scaler = StandardScaler().fit(fit_errors[:, None])
    fit_augmented = np.column_stack((fit_base, error_scaler.transform(fit_errors[:, None])))
    eval_augmented = np.column_stack((eval_base, error_scaler.transform(eval_errors[:, None])))
    baseline = LogisticRegression(C=1, max_iter=1000).fit(fit_base, fit_misses)
    augmented = LogisticRegression(C=1, max_iter=1000).fit(fit_augmented, fit_misses)
    base_risk = baseline.predict_proba(eval_base)[:, 1]
    added_risk = augmented.predict_proba(eval_augmented)[:, 1]

    observed_pop = [pop for pop in fit_pop if pop is not None]
    cutoffs = np.quantile(observed_pop, [0.25, 0.5, 0.75]).tolist() if observed_pop else None
    strata = [
        "missing" if pop is None else
        "unassigned" if cutoffs is None else
        str(1 + np.searchsorted(cutoffs, pop, side="right"))
        for pop in eval_pop
    ]
    summaries = {}
    for label in ("1", "2", "3", "4", "missing", "unassigned"):
        mask = np.asarray(strata) == label
        if mask.any():
            summaries[label] = {"n": int(mask.sum()), "mean_error": float(eval_errors[mask].mean()),
                                "miss_rate": float(eval_misses[mask].mean())}

    class_support = min(coverage["eval_misses"], len(eval_rows) - coverage["eval_misses"]) >= 30
    enough_groups = len(eval_rows) >= 100 and class_support
    aucs = [float(roc_auc_score(eval_misses, risk)) for risk in (base_risk, added_risk)] if class_support else [None, None]
    gain = aucs[1] - aucs[0] if class_support else None
    interval = _paired_interval(eval_misses, base_risk, added_risk) if enough_groups else None
    return {
        "status": "evaluated" if enough_groups else "insufficient_support",
        "coverage": coverage,
        "rank": full_map.rank,
        "baseline_auroc": aucs[0], "residual_auroc": aucs[1],
        "auroc_gain": gain, "auroc_gain_ci95": interval,
        "calibration": {"baseline": _calibration(eval_misses, base_risk),
                        "residual": _calibration(eval_misses, added_risk)},
        "residual_energy": energy,
        "popularity_cutoffs": cutoffs,
        "by_popularity_quartile": summaries,
        "subjects": [
            {"subject_id": subject_id, "miss": bool(miss), "error": float(error),
             "baseline_risk": float(base), "residual_risk": float(added)}
            for subject_id, miss, error, base, added
            in zip(eval_ids, eval_misses, eval_errors, base_risk, added_risk)
        ],
        "disclosure": {
            "auroc_minimum_per_class": 30, "interval_minimum_subjects": 100,
            "subject_length_whitespace_proxy": {"fit": fit_proxy, "eval": eval_proxy},
            "size_comparison": "Unmeasured without a third model",
            "multi_view_diagnostics": "Unmeasured with direct-view states alone",
        },
    }
