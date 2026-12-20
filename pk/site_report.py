"""Package and audit the pilot from saved first-token and greedy responses."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .comparisons import compare
from .popqa import normalize
from .site_geometry import summarize as geometric_summary
from .site_summary import summarize as binary_summary


REPORTS = Path("reports/evidence")
OLD = Path("runs/cpu-v2")
COLORS = ("red","blue")
NOISE = [f"noise{k}" for k in range(5)]


def load(path):
    return json.loads(path.read_text())


def check(value, message):
    if not value:
        raise ValueError(message)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n")


def records(path):
    return [load(path / f"case-{i}.json") for i in range(32)]


def rates(rows, methods, metric):
    def one(case):
        if metric.endswith("binary"):
            return case["pred"] == case["label"]
        key = "line" if metric.endswith("exact") else "top"
        return normalize(case[key]) == COLORS[case["label"]]
    result = {}
    for method in methods:
        hits = np.array([[one(row[w][method]) for w in "AB"] for row in rows])
        result[method] = hits.all(axis=1) if metric.startswith("both") else hits.mean(axis=1)
    return result


def comparison(scores, candidate, baselines):
    test = compare(scores, candidate, baselines, .10)
    test["decision"] = "descriptive"
    return test


def summarize_profile(rows):
    result = binary_summary(rows, "colors", ["native", "symbol"])
    result["comparisons"] = {}
    for metric in ("binary", "both_binary", "first_token", "both_first_token"):
        scores = rates(rows, result["methods"], metric)
        scores["noise_mean"] = np.mean([scores.pop(k) for k in NOISE], axis=0)
        result["comparisons"][metric] = comparison(scores,"colors",["native","symbol","noise_mean"])
    result["changes"] = {}
    for k in rows[0]["contrast"]:
        data = [r["contrast"][k] for r in rows]
        energy = sum(item["squared"] for item in data)
        result["changes"][k] = dict(positions=[min(item["width"] for item in data),
                                           max(item["width"] for item in data)],
                                    projected_fraction=sum(item["projected"] for item in data)/energy,
                                    rms_ratio=(energy/sum(item["neutral"] for item in data))**.5)
    result["row_reversal"] = {}
    for key in rows[0]["reversed_rows"]["cosine"]:
        v = np.array([r["reversed_rows"]["cosine"][key] for r in rows])
        result["row_reversal"][key] = dict(median=float(np.median(v)),mean=float(v.mean()),
                                            negative=int((v<0).sum()), quartiles=np.quantile(v,[.25,.75]).tolist())
    result["reversed_text_correct"] = sum(t["pred"]==t["label"] for r in rows
                                            for t in r["reversed_rows"]["text"].values())
    result["max_identity_error"] = max(r["identity"] for r in rows)
    result["query_order_counts"] = dict(first=sum(r["first"] for r in rows), second=sum(not r["first"] for r in rows))
    result["by_query_order"] = {}
    for name, first in (("first",True), ("second",False)):
        subset = [r for r in rows if r["first"] == first]
        result["by_query_order"][name] = {
            key:int(sum(r[w][key]["pred"] == r[w][key]["label"] for r in subset for w in "AB"))
            for key in ("native","text","colors","evidence","subject7","subject22","readout22")}
    return result


def reuse_summary(rows):
    output = {}
    names = list(rows[0]["original"]["A"])
    role_scores = {}
    for role in ("original","partner"):
        cases = [r[role] for r in rows]
        scores = rates(cases, names, "exact")
        role_scores[role] = scores
        summary = binary_summary(cases,"colors",["native"])
        for key, values in scores.items():
            lines = [case[w][key]["line"] for case in cases for w in "AB"]
            summary["methods"][key].update(
                exact_correct=int(2*values.sum()), exact_both=int((values==1).sum()),
                outside_choice_lines=sum(normalize(line) not in COLORS for line in lines))
        summary["comparisons"]["exact"] = comparison(scores,"colors",["native"])
        output[role] = summary
    combined = {k: (role_scores["original"][k]+role_scores["partner"][k])/2 for k in names}
    output["exact_by_pair"] = {}
    for k,v in combined.items():
        both = np.array([[(r["original"][w][k]["exact"] and r["partner"][w][k]["exact"])
                          for w in "AB"] for r in rows])
        output["exact_by_pair"][k] = dict(hits_out_of_128=int(v.sum()*4),
            both_names_out_of_64=int(both.sum()), all_four_out_of_32=int((v==1).sum()),
            distribution_of_hits=np.bincount((4*v).astype(int),minlength=5).tolist())
    output["paired_exact"] = {baseline:comparison(combined,"colors",[baseline])
                               for baseline in ("native","text","evidence")}
    output["context_increment"] = comparison(combined,"evidence",["colors"])
    output["reversals"] = {}
    output["which_row"] = {}
    for key in names:
        trials = [[normalize(r[role][w][key]["line"]) for w in "AB"]
                  for r in rows for role in ("original","partner")]
        output["reversals"][key] = dict(
            assigned_direction=sum(all(r[role][w][key]["exact"] for w in "AB")
                                   for r in rows for role in ("original","partner")),
            two_distinct_color_answers=sum(set(pair) == set(COLORS) for pair in trials),
            constant_answer=sum(a==b for a,b in trials))
        by_order = {}
        for position in ("first","second"):
            outcomes = []
            for row in rows:
                role = "original" if row["first"] == (position == "first") else "partner"
                outcomes.extend(row[role][w][key] for w in "AB")
            by_order[position] = dict(
                correct=sum(t["exact"] for t in outcomes),
                other_row=sum(normalize(t["line"]) == COLORS[1-t["label"]] for t in outcomes),
                outside=sum(normalize(t["line"]) not in COLORS for t in outcomes))
        by_order["same_color_both_names"] = sum(
            normalize(r["original"][w][key]["line"]) in COLORS and
            normalize(r["original"][w][key]["line"]) == normalize(r["partner"][w][key]["line"])
            for r in rows for w in "AB")
        output["which_row"][key] = by_order
    return output


def check_records(profile, reuse):
    for i, (base, generated) in enumerate(zip(profile, reuse, strict=True)):
        check(base["id"] == generated["id"], f"Pair {i}")
        for w in "AB":
            label = base[w]["text"]["label"]
            for role in ("original", "partner"):
                for name, record in generated[role][w].items():
                    target = label ^ int(role=="partner")
                    check(record["label"]==target and record["exact"] ==
                          (normalize(record["line"])==COLORS[target]), "Bad target or exact score")
                    if role == "original":
                        check(record["top"]==base[w][name]["top"] and
                              record["scores"]==base[w][name]["scores"], "Changed first response")
        check(base["identity"] <= 1e-5, "Identity")
        for w in "AB":
            for method,record in base[w].items():
                check(record["pred"] == min((0,1), key=lambda k:(-record["scores"][k],COLORS[k])),
                      f"Choice {method}")
            sizes = np.array([base[w][k]["norms"][2] for k in ["colors",*NOISE]])
            check(np.allclose(sizes,sizes[0],rtol=1e-5,atol=1e-5), "Unmatched noise")
    check(len(profile)==32, "Incomplete profile")


def log_summary(folder):
    logs = [load(f) for f in sorted(folder.glob("run-*.json"))]
    check(logs[-1]["processed"]==32, f"Incomplete {folder.name}")
    keys = ("processed","elapsed","calls","tokens","peak_mib","torch","start","config_sha")
    return dict(calls=sum(r["calls"] for r in logs), tokens=sum(r["tokens"] for r in logs),
                elapsed=sum(r["elapsed"] for r in logs), peak_mib=max(r["peak_mib"] for r in logs),
                jobs=[{k:v for k,v in r.items() if k in keys} for r in logs])


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    record = load(REPORTS/"site-records.json")
    result = load(REPORTS/"site-metrics.json")
    check(file_sha(REPORTS/"site-records.json")==result["record_sha256"], "Record hash")
    check_records(record["profile"], record["reuse"])
    check(summarize_profile(record["profile"]) == result["profile"], "Profile summary")
    check(reuse_summary(record["reuse"]) == result["reuse"], "Reproduction of greedy scores")
    print("First tokens, controls, complete lines and paired comparisons agree")


def audit_prompts(profile):
    """Re-tokenize the two row orders offline without loading a checkpoint."""
    from types import SimpleNamespace
    from .engine import Engine, tokenizer
    from .localize import inputs
    from .site_reuse import partner
    processor = SimpleNamespace(tok=tokenizer("S"))
    processor.encode = lambda prompt: Engine.encode(processor, prompt)
    counts = 0
    for row, record in zip(load(Path("data/worlds.json"))["dev"][:32], profile, strict=True):
        check(row["id"] == record["id"], "Manifest alignment")
        for item in (row, dict(row, first=not row["first"])):
            original, sites = inputs(processor, item)
            other, paired = inputs(processor, partner(item))
            check(sites == paired, "Mismatched partner sites")
            if row == item:
                check(sites == record["positions"], "Mismatch with recorded patch")
            start = sites["record"][0]
            for w in "NAB":
                check(original[w][0][:start] == other[w][0][:start], "Changed evidence")
            counts += 1
    return counts


def export(folder):
    profile, reuse = records(folder/"profile"), records(folder/"reuse")
    check_records(profile, reuse)
    check([r["id"] for r in profile] == [r["id"] for r in load(Path("data/worlds.json"))["dev"][:32]],
          "Wrong development order")
    save(REPORTS/"site-records.json", dict(profile=profile, reuse=reuse))
    config = load(folder/"reuse"/"config.json")["configuration"]
    config["sha"] = {str(Path(k).relative_to(Path.cwd())) if Path(k).is_absolute() else k:v
                     for k,v in config["sha"].items()}
    for path, digest in config["sha"].items():
        check(file_sha(Path(path))==digest, f"Input changed {path}")
    check(file_sha(Path("pk/site_reuse.py"))==config["reuse_sha"], "Changed reuse source")
    report = dict(run=folder.name, scope="Exploratory within-student development only", n=32,
                  profile=summarize_profile(profile), reuse=reuse_summary(reuse), config=config,
                  layouts_verified=audit_prompts(profile),
                  geometry=geometric_summary(OLD), costs={s:log_summary(folder/s) for s in ("profile","reuse")},
                  record_sha256=file_sha(REPORTS/"site-records.json"))
    report["analysis_sha256"] = {p.name:file_sha(p) for p in sorted(Path("pk").glob("site_*.py"))}
    report["model_revisions"] = load(REPORTS/"cpu-v2"/"manifest.json")["model_revisions"]
    save(REPORTS/"site-metrics.json", report)
    from .site_plot import render
    render(report, REPORTS/"site-comparison.png")
    verify()


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        verify()
    else:
        export(Path(os.environ["PK_RUN"]))
