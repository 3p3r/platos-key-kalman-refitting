"""Replay the key reported comparisons from the two portable evidence exports."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from .bank import oracle_report
from .comparisons import compare
from .refit_summary import summarize_refit
from .resolution import _paired_interval

EVIDENCE = Path("reports/evidence")
DEV = "dev-4096-512-r128-fixed16"
TEST = "test-4096-1023-r128-fixed16"


def check(value, message):
    if not value:
        raise ValueError(message)


def read_run(name):
    folder = EVIDENCE / name
    manifest = json.loads((folder / "manifest.json").read_text())
    for filename, digest in manifest["files"].items():
        with (folder / filename).open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == digest, filename)
    metrics = json.loads((folder / "metrics.json").read_text())
    groups = {}
    data = defaultdict(dict)
    wording_ids = defaultdict(dict)
    count = 0
    for batch in pq.ParquetFile(folder / "predictions.parquet").iter_batches(
            batch_size=128, use_threads=False):
        for row in batch.to_pylist():
            count += 1
            stage, number = row["stage"], row["index"]
            check(stage != "self-d0" and not stage.endswith("dev-4096-512-r128"), stage)
            kind, split = row["dataset"], row["split"]
            check(split in ("fit", "dev") or (name, kind, split) == ("deezx", "real", "test"),
                  f"Unexpected evaluation split in {stage}")
            for key in ("subject_id", "carrier_id"):
                if row[key] is not None:
                    subject = (kind, row[key])
                    check(groups.setdefault(subject, split) == split, f"Split overlap {subject}")
            if stage.startswith(("real-", "worlds-")) and not stage.endswith("-v1"):
                # Alternate wording stages are state-only.
                check(number not in wording_ids[stage], f"Repeated wording input at {stage} {number}")
                wording_ids[stage][number] = row["subject_id"]
                continue
            record = json.loads(row["record_json"])
            check(number not in data[stage], f"Duplicate {stage} row {number}")
            if "id" in record:
                check(str(record["id"]) == row["row_id"], f"Row mismatch in {stage}")
            record["group"] = row["subject_id"]
            data[stage][number] = record
    check(count == manifest["rows"], "Export length")
    if name == "deezx":
        for role in "SM":
            reference = {i: row["group"] for i, row in data[f"real-dev-{role}-d0-v1"].items()}
            for view in range(2, 6):
                stage = f"real-dev-{role}-d0-v{view}"
                check(wording_ids[stage] == reference, stage)
        variance = metrics["variance-4096-512"]
        for name_key in ("residual_correlation", "error_norm_correlation"):
            matrix = np.asarray(variance[name_key])
            check(matrix.shape == (5, 5) and np.allclose(matrix, matrix.T)
                  and np.allclose(np.diag(matrix), 1), name_key)
            print(name_key, matrix[np.triu_indices(5, 1)].mean())
    print(name, count, "rows with matching checksums and disjoint subject partitions")
    return metrics, {k: [v[i] for i in sorted(v)] for k, v in data.items()}


def confirmation(metrics, data):
    locked = metrics["freeze-test"]
    outcome = metrics["natural-" + TEST]
    residual = metrics["residual-" + TEST]
    rescue = data["rescue-" + TEST]
    student, teacher = (data[f"real-test-{role}-d0-v1"] for role in "SM")
    check(locked["pair"] == outcome["rescue"]["pair"] == ["11", "5"], "Changed block pair")
    check(locked["n"] == len(rescue) == 1023 and locked["rank"] == 128, "Frozen design")
    miss = []
    for s, t, r, risk in zip(student, teacher, rescue, residual["subjects"], strict=True):
        check(s["group"] == t["group"] == r["group"] == str(risk["subject_id"]), "Test ID")
        check(r["hits"]["native"] == s["correct"] != risk["miss"], "Native mismatch")
        check(("views" in r) == (t["correct"] and not s["correct"]), "Rewording denominator")
        miss.append(risk["miss"])
    scores = {k: [r["hits"][k] for r in rescue] for k in ["aligned", *locked["controls"]]}
    result = compare(scores, "aligned", locked["controls"], locked["rescue_min"])
    saved = outcome["rescue"]["comparison"]
    for key in ("decision", "gain", "ci95", "paired"):
        check(result[key] == saved[key], f"Rescue {key}")
    risks = [np.array([row[k] for row in residual["subjects"]])
             for k in ("baseline_risk", "residual_risk")]
    gain = roc_auc_score(miss, risks[1]) - roc_auc_score(miss, risks[0])
    interval = _paired_interval(np.asarray(miss), *risks)
    check(math.isclose(gain, residual["auroc_gain"], abs_tol=1e-10), "AUROC gain")
    check(np.allclose(interval, residual["auroc_gain_ci95"], rtol=0, atol=1e-10), "AUROC interval")
    print("Recall", result["paired"]["native"], result["ci95"], "AUROC", gain, interval)


def development(metrics, data):
    base = data["real-dev-S-d0-v1"]
    native = [row["correct"] for row in base]
    neighborhood = json.loads((EVIDENCE / "neighborhoods.json").read_text())
    check(neighborhood["row_ids"] == [s["id"] for s in base], "Neighborhood order")
    for label in ("unclipped", "clip_upper_95"):
        sample = neighborhood[label]
        counts = sample["shared_by_subject"]
        check(len(counts) == len(base) and all(0 <= n <= neighborhood["k"] for n in counts),
              "Neighbor counts")
        check(sum(counts) == sample["shared_edges"] and
              sum(counts) / (len(counts) * neighborhood["k"]) == sample["overlap"],
              "Neighbor overlap")
    for stage in ("bank", "refit", "select", "rescue"):
        rows = data[stage + "-" + DEV]
        check([r["group"] for r in rows] == [s["group"] for s in base], stage)
    bank = data["bank-" + DEV]
    for a, b, c in zip(data["select-" + DEV], data["rescue-" + DEV], bank, strict=True):
        check(a["pred"]["11-5"]["top"] == b["pred"]["aligned"]["top"]
              == c["pred"]["primary"]["top"], "Development drift")
    scores = {label: [row["hits"][label] for row in bank] for label in bank[0]["hits"]}
    bound = oracle_report(dict(scores, native=native))
    for key in ("decision", "specialized_oracle", "global_plus_native_oracle", "random_oracles", "intervals"):
        check(bound[key] == metrics["bank-" + DEV][key], f"Oracle {key}")
    refit = metrics["refit-" + DEV]
    recalculated = summarize_refit(data["refit-" + DEV], refit["diagnostics"], native=native)
    check(recalculated == refit["summary"], "Refitting results")
    print("Routing", bound["decision"], "refit accuracy gains",
          {n: p["comparisons"]["rls_vs_rotation"]["gain"]
           for n, p in recalculated["prefixes"].items()})


def check_direct(metrics, data, demo):
    direct = metrics[f"direct-{demo}-32"]
    for role in "SM":
        pairs = data[f"worlds-dev-{role}-d{demo}-v1"]
        check(len(pairs) == 32, "Direct-text pilot size")
        scores = []
        for pair in pairs:
            check(pair["A"]["label"] != pair["B"]["label"], "Non-reversing assignment")
            check(pair["identity"] == 0, "Identity error")
            scores.append([pair[w]["label"] == pair[w]["pred"] for w in "AB"])
        expected = direct[role]["informed"]
        check(np.mean(scores) == expected["direct"], "Direct-text accuracy")
        check(np.mean(np.all(scores, axis=1)) == expected["both"], "Direct-text paired hits")
        check(direct[role]["neutral"]["direct"] == 0.5, "Neutral control")
    print("Demonstrations", 2 * demo, "direct-text scores",
          [direct[role]["informed"]["direct"] for role in "SM"])


def transfer(metrics, data):
    check_direct(metrics, data, 0)
    for stage, rows in data.items():
        if not stage.startswith("world-grid-"):
            continue
        check(len(rows) == 32, "Pilot grid size")
        for name, stats in metrics[stage]["methods"].items():
            hits = [[row[w][name]["label"] == row[w][name]["pred"] for w in "AB"] for row in rows]
            check(np.mean(hits) == stats["direct"], name)
            check(np.mean(np.all(hits, axis=1)) == stats["both"], name)
            if "late" not in stage:
                check(stats["both"] == 0, "Early paired result")
            if name == "late25-late22:key:1":
                check(all(row[w][name]["top"].strip().casefold() == "gray"
                          for row in rows for w in "AB"), "Late first tokens")


def main():
    cpu, rows = read_run("cpu-v2")
    transfer(cpu, rows)
    del rows
    gpu, rows = read_run("deezx")
    check_direct(gpu, rows, 0)
    check_direct(gpu, rows, 1)
    confirmation(gpu, rows)
    development(gpu, rows)
    fixture = json.loads((EVIDENCE / "algebra.json").read_text())
    for stage in ("fusion", "editing"):
        check(fixture[stage]["batch_relative_error"] < 1e-5, stage)
        check(fixture[stage]["reverse_relative_error"] < 1e-5, stage)
    print("Report checks passed")


if __name__ == "__main__":
    main()
