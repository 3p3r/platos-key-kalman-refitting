"""Development-only application of Huh et al., arXiv:2405.07987, Eq. 11."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .popqa import seed


N = 512
K = 10
DRAWS = 1000


def load_development(folder, role, site, rows, inventory):
    path = folder / f"real-dev-{role}-d0-v1"
    vectors, tokens = [], []
    for start in range(0, N, 32):
        for i in range(start, min(N, start + 32)):
            for ext in ("json", "npz"):
                source = path / f"{i}.{ext}"
                with source.open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != inventory[str(source.relative_to(folder))]:
                        raise ValueError(f"Snapshot mismatch {source}")
            record = json.loads((path / f"{i}.json").read_text())
            if record["id"] != rows[i]["id"]:
                raise ValueError("Development ID mismatch")
            with np.load(path / f"{i}.npz") as matrices:
                vectors.append(matrices[str(site)].astype(np.float64))
            tokens.append(record["token"])
    return np.stack(vectors), tokens


def neighbors(x, clip):
    if clip:
        x = np.minimum(x, np.quantile(x, 0.95))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid development row")
    unit = x / norms
    result = []
    for start in range(0, N, 32):
        sims = unit[start:start + 32] @ unit.T
        index = np.arange(len(sims))
        sims[index, start + index] = -np.inf
        result.append(np.argsort(-sims, axis=1, kind="stable")[:, :K])
    return np.vstack(result)


def score(student, teacher, relations, tokens):
    ids = np.arange(N)
    adjacency = np.zeros((N, N), dtype=bool)
    adjacency[ids[:, None], teacher] = True
    shared = adjacency[ids[:, None], student]
    if np.any(student == ids[:, None]) or np.any(teacher == ids[:, None]):
        raise ValueError("Self included")
    report = dict(overlap=float(shared.mean()), shared_edges=int(shared.sum()),
                  shared_by_subject=shared.sum(axis=1).tolist())
    for name, labels in (("relation", relations), ("final_token", tokens)):
        values = np.array(labels)
        same = values[:, None] == values[student]
        report[f"same_{name}_shared_edges"] = int(np.sum(same & shared))
    strata = [np.flatnonzero(relations == label) for label in np.unique(relations)]
    for mode in ("global", "within_relation"):
        rng = np.random.default_rng(seed("mnn-" + mode))
        draws = np.empty(DRAWS)
        for i in range(DRAWS):
            if mode == "global":
                mapping = rng.permutation(N)
            else:
                mapping = ids.copy()
                for group in strata:
                    mapping[group] = rng.permutation(group)
            # Relabel the complete teacher graph, including both ends of every edge.
            draws[i] = adjacency[mapping[:, None], mapping[student]].mean()
        report[mode] = dict(mean=float(draws.mean()),
                            central_95=np.percentile(draws, [2.5, 97.5]).tolist(),
                            equal_or_higher=int(np.sum(draws >= shared.mean())))
    return report


def main():
    folder = Path("runs/deezx")
    inventory = json.loads((folder / "checksums.json").read_text())
    rows = json.loads(Path("data/real.json").read_text())["dev"]
    if len(rows) != N or len({r["group"] for r in rows}) != N:
        raise ValueError("Use the complete development split")
    student, tokens = load_development(folder, "S", 7, rows, inventory)
    teacher, other = load_development(folder, "M", 8, rows, inventory)
    if tokens != other:
        raise ValueError("Token strings differ across the paired subjects")
    relations = np.array([r["relation"] for r in rows])
    result = dict(stage="post hoc development only", source="arXiv:2405.07987v5 Eq. 11",
                  n=N, k=K, relabelings=DRAWS, global_expectation=K / (N-1),
                  sites={"student": 7, "teacher": 8}, row_ids=[r["id"] for r in rows])
    for name, clip in (("unclipped", False), ("clip_upper_95", True)):
        summary = score(neighbors(student, clip), neighbors(teacher, clip), relations, tokens)
        result[name] = summary
        print(name, {k: v for k, v in summary.items() if k != "shared_by_subject"})
    out = Path("reports/evidence/neighborhoods.json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
