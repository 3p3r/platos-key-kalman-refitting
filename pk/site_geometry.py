"""Describe assignment contrasts at cached sites on the first 32 development pairs."""

import json
from pathlib import Path

import numpy as np


SITES = {"S": ("5", "7", "10", "late18", "late22"),
         "M": ("6", "8", "11", "late21", "late25")}
GROUPS = 32


def _manifest_prefix(kind, split):
    rows = json.loads(Path(f"data/{kind}.json").read_text())[split][:GROUPS]
    if len(rows) != GROUPS or len({row["id"] for row in rows}) != GROUPS:
        raise ValueError(f"Expected {GROUPS} distinct groups in {kind}/{split}")
    return rows


def _record(folder, index, row):
    path = folder / f"{index}.json"
    record = json.loads(path.read_text())
    if record["id"] != row["id"]:
        raise ValueError(f"Manifest ID mismatch in {path}")
    return record


def _synthetic(folder, rows, sites):
    vectors = {site: [] for site in sites}
    for i, row in enumerate(rows):
        record = _record(folder, i, row)
        a_label, b_label = int(not row["red"]), int(row["red"])
        if (record["A"]["label"], record["B"]["label"]) != (a_label, b_label):
            raise ValueError(f"Assignment labels disagree with manifest in {folder}/{i}.json")
        red, blue = ("A", "B") if record["A"]["label"] == 0 else ("B", "A")
        with np.load(folder / f"{i}.npz") as cache:
            for site in sites:
                change = np.asarray(cache[red + site], dtype=np.float64) - cache[blue + site]
                neutral = np.asarray(cache["N" + site], dtype=np.float64)
                vectors[site].append((change, neutral))
    return {site: tuple(map(np.stack, zip(*pairs))) for site, pairs in vectors.items()}


def _natural(folder, rows, sites):
    vectors = {site: [] for site in sites if not site.startswith("late")}
    for i, row in enumerate(rows):
        archive = folder / f"{i}.npz"
        if not archive.is_file() or not (folder / f"{i}.json").is_file():
            return {}
        _record(folder, i, row)
        with np.load(archive) as cache:
            for site in vectors:
                if site in cache.files:
                    vectors[site].append(np.asarray(cache[site], dtype=np.float64))
    return {site: np.stack(states) for site, states in vectors.items() if len(states) == GROUPS}


def _projection(change, fit):
    total_energy = np.sum(change ** 2)
    if fit is None or total_energy == 0:
        return None, None
    centered = fit - fit.mean(axis=0)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    rank = min(16, np.count_nonzero(singular > 1e-6 * singular[0]))
    if rank == 0:
        return None, None
    projected_energy = np.sum((change @ basis[:rank].T) ** 2)
    return float(projected_energy / total_energy), int(rank)


def _pair_cosines(change):
    norms = np.linalg.norm(change, axis=1)
    nonzero = norms > 0
    unit = change[nonzero] / norms[nonzero, None]
    i, j = np.triu_indices(len(unit), k=1)
    return {
        "groups": len(unit),
        "pairs": len(i),
        "mean": float(np.einsum("ij,ij->i", unit[i], unit[j]).mean()) if len(i) else None,
    }


def summarize(root):
    """Return metrics by role and site for view 1 without demonstrations.

    Use the first 32 natural fit subjects for the centered, same-block PCA at
    early sites. Read manifests from the repository's data directory.
    """
    dev_rows = _manifest_prefix("worlds", "dev")
    fit_rows = _manifest_prefix("real", "fit")
    query_first = np.array([row["first"] for row in dev_rows])
    result = {}
    for role, sites in SITES.items():
        dev = _synthetic(root / f"worlds-dev-{role}-d0-v1", dev_rows, sites)
        fit = _natural(root / f"real-fit-{role}-d0-v1", fit_rows, sites)
        result[role] = {}
        for site, (change, neutral) in dev.items():
            neutral_norm = np.linalg.norm(neutral, axis=1)
            defined = neutral_norm > 0
            ratios = np.linalg.norm(change[defined], axis=1) / neutral_norm[defined]
            retained, rank = _projection(change, fit.get(site))
            result[role][site] = {
                "groups": GROUPS,
                "natural_fit_rank": rank,
                "contrast_energy_retained": retained,
                "median_relative_norm": float(np.median(ratios)) if len(ratios) else None,
                "relative_norm_groups": len(ratios),
                "pair_cosine": _pair_cosines(change),
                "pair_cosine_by_query_order": {
                    "first": _pair_cosines(change[query_first]),
                    "second": _pair_cosines(change[~query_first]),
                },
            }
    return result
