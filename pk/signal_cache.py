"""Chunked access to the original PopQA fit and development states."""

import json
from pathlib import Path

import numpy as np


def load_views(
    root: Path, split: str, start: int, n: int
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load up to 32 groups in manifest order from a repository root."""
    if split not in ("fit", "dev"):
        raise ValueError("Only the fit and dev caches are available")
    if start < 0 or not 1 <= n <= 32:
        raise ValueError("Expected a nonnegative start and 1 to 32 groups")

    manifest = root / "data" / "real.json"
    with manifest.open(encoding="utf-8") as source:
        rows = json.load(source)[split]
    if start + n > len(rows):
        raise ValueError(f"Chunk [{start}, {start + n}) exceeds the {split} manifest")

    ids = [row["id"] for row in rows[start : start + n]]
    view_count = 1 if split == "fit" else 4
    teacher = np.empty((n, view_count, 1536), dtype=np.float64)
    student = np.empty((n, 1 if split=="fit" else 5, 896), dtype=np.float64)
    cache = root / "runs" / "deezx"

    for role, block, states in (("M", "11", teacher), ("S", "5", student)):
        width = states.shape[-1]
        for view in range(1, states.shape[1] + 1):
            folder = cache / f"real-{split}-{role}-d0-v{view}"
            for offset, expected_id in enumerate(ids):
                ordinal = start + offset
                metadata = folder / f"{ordinal}.json"
                with metadata.open(encoding="utf-8") as source:
                    if json.load(source)["id"] != expected_id:
                        raise ValueError(f"Manifest ID mismatch in {metadata}")
                archive = folder / f"{ordinal}.npz"
                with np.load(archive, allow_pickle=False) as vectors:
                    vector = vectors[block]
                if vector.shape != (width,) or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid block {block} vector in {archive}")
                states[offset, view - 1] = vector

    return ids, teacher, student
