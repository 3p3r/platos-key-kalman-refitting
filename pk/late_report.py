"""Replay the late adapter records without models, downloads, or test data."""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
from .late_summary import summarize, METHODS, COHORTS
from .popqa import normalize, prompt
from .late_manifest import cohort
from . import late_verdict

EVIDENCE = Path("reports/evidence/late-adapter.json")
OUT = Path("reports/answer-lab.html")


def read(path):
    return json.loads(path.read_text())


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def verify(payload):
    rows = payload["records"]
    summary = summarize(rows)
    require(summary==payload["summary"], "Stored endpoint mismatch")
    for i, teacher in enumerate(payload["teacher"]):
        group = [r for r in rows if r["group"]=="edit" and r["i"]==i]
        require(len(group)==6 and all(r["teacher"]==teacher for r in group),"Inconsistent teacher")
        require(all(normalize(teacher) in set(map(normalize,r["truth"])) for r in group),"Alias mismatch")
    require(payload["reload"]["canonical_match"]==10 and payload["reload"]["zero_max"]<=1e-5,
            "Reload or identity failed")
    if "probes" in payload:
        require(payload["probe_stats"]==probe_metrics(payload["probes"]), "Probe mismatch")
    require(all(r["correct"]==points(r) for r in rows),"Hit flags disagree")
    require(gate_stats(rows,payload["probes"])==payload["selective"],"Gate aggregates differ")
    require(len({r["id"] for r in rows})==52, "Group overlap")
    require(payload["rotated_matches"]==rotation(rows,payload["teacher"]),"Rotation differs")
    require(late_verdict.summarize(payload)==payload["routing"],"Address scores differ")
    print("Cohorts, normalized scores, paired intervals and replay checks agree")


def points(r):
    return {m:normalize(line) in set(map(normalize,r["truth"])) for m,line in r["predictions"].items()}


def rotation(records,answers):
    return {k:sum(normalize(r["predictions"]["shuffled"])==
                  normalize(answers[(r["i"]+1)%10]) for r in records if r["group"]=="edit"
                  and r["view"] in views) for k,views in (("fit",[1,2,3]),("reword",[4,5]))}


def add_gate(folder,rows,probes):
    for r in rows+probes:
        g = r["group"] if "view" in r else "trigger"
        k = str(r["view"]) if "view" in r else r["group"]
        item = read(folder/"gate"/g/f"{r['i']}.json")[k]
        if "live_ids" in item:
            actual = read(folder/"outputs"/g/item["arm"]/f"{r['i']}.json")[k]
            require(actual["ids"]==item["live_ids"], "Live replay failure")
        r["gate"] = item


def gate_stats(rows,probes):
    def select(r):
        active = r["gate"]["score"]>=6.
        key = "edit" if active else "native"
        require(r["gate"]["arm"]==key, "Wrong decision")
        return dict(r,predictions=dict(r["predictions"],edit=r["predictions"][key]))
    counts = defaultdict(int)
    live = defaultdict(int)
    for r in rows+probes:
        key = r["group"]
        if key=="edit":
            key = "fit" if r["view"]<=3 else "reword" if r["view"]<=5 else "bare"
        counts[key] += r["gate"]["arm"]=="edit"
        if "live_ids" in r["gate"]:
            live[r["gate"]["arm"]]+=1
    require(set(live)=={"edit","native"},"Need both live branches")
    return dict(threshold=6, enabled=dict(counts), live=dict(live), summary=summarize(list(map(select,rows))),
                probes=probe_metrics(list(map(select,probes))))


def costs(folder):
    stages = defaultdict(list)
    for src in sorted((folder/"logs").glob("*.json")):
        job = read(src)
        require(job["status"]=="done",f"Incomplete job {src}")
        stages[job["stage"]].append(job)
    return {s:dict(seconds=sum(r["elapsed"] for r in rows), loads=sum(r.get("load_s",0) for r in rows),
            tokens=sum(r.get("tokens",0) for r in rows), calls=sum(r.get("calls",0) for r in rows),
            peak_mib=max(r["peak_mib"] for r in rows), jobs=len(rows)) for s,rows in stages.items()}


def main_records(folder,data):
    records = []
    for group,(size,views) in COHORTS.items():
        for i,row in enumerate(data[group]):
            answers = {m:read(folder/"outputs"/group/m/f"{i}.json") for m in METHODS}
            for v in views:
                lines = {m:a[str(v)] for m,a in answers.items()}
                question = row["subj"] if v==6 else prompt(row,v)[0].split("Q: ")[-1].rsplit("\nA:",1)[0]
                r = dict(group=group,i=i,view=v,subject=row["subj"],prop=row["prop"],id=row["id"],
                         question=question,truth=row["answers"],teacher=row.get("answer"),
                         predictions={m:a["line"] for m,a in lines.items()},
                         cost={m:[a["calls"],a["tokens"],a["seconds"]] for m,a in lines.items()})
                r["correct"] = points(r)
                records.append(r)
    return records


def probe_metrics(probes):
    result = {}
    for key in ("short","spelling","other","unrelated"):
        cases = [r for r in probes if r["group"]==key or
                 (key=="unrelated" and r["group"] in ("spelling","other"))]
        require(len(cases)==(20 if key=="unrelated" else 10),"Incomplete probes")
        name = {"n":len(cases)}
        for m in cases[0]["predictions"]:
            def echo(r,method):
                return normalize(r["predictions"][method])==normalize(r["teacher"])
            name[m] = dict(hits=sum(points(r)[m] for r in cases) if key in ("short","spelling") else None,
                           echoes=sum(echo(r,m) for r in cases),
                           new_echoes=sum(echo(r,m) and not echo(r,"native") for r in cases),
                           changes=sum(normalize(r["predictions"][m])!=normalize(r["predictions"]["native"])
                                       for r in cases))
        result[key] = name
    return result


def challenge(folder,data):
    from .late_probes import probes
    methods = ["native","edit"]+(["repair"] if (folder/"repair.json").exists() else [])
    records = []
    for i,q in enumerate(probes()):
        row = data["edit"][i]
        answers = {m:read(folder/"outputs"/"trigger"/m/f"{i}.json") for m in methods}
        for key,text in q.items():
            r = dict(group=key,i=i,subject=row["subj"],teacher=row["answer"],
                     question=text.split("Q: ")[-1].rsplit("\nA:",1)[0],
                     predictions={m:a[key]["line"] for m,a in answers.items()},
                     truth={"short":row["answers"],"spelling":[row["subj"][0]],"other":[]}[key])
            r["correct"] = points(r) if r["truth"] else {}
            records.append(r)
    return records


def export():
    from .late_common import sha
    folder = Path(os.environ["PK_RUN"])
    data = cohort()
    config = read(folder/"cohort.json")
    require(config["cohorts"]=={g:[r["id"] for r in rows] for g,rows in data.items()},"Cohort drift")
    require(config["source"]==sha("data/real.json"),"Source changed")
    require(all(sha(n)==h for n,h in config["sources"].items()),"Extraction code drift")
    solved = read(folder/"solver.json")
    for m in ("edit","shuffled"):
        require(sha(folder/m/"adapter_model.safetensors")==solved[m]["sha"],"Adapter mismatch")
    prev = read(folder/"preview.json")
    peft = read(folder/"peft.json")
    ids = [read(folder/"outputs"/"edit"/"edit"/f"{i}.json")["1"]["ids"] for i in range(10)]
    require(len(prev["lines"])==10 and len(peft["lines"])==10,"Preview coverage")
    matches = sum(a==b["ids"]==c["ids"] for a,b,c in zip(ids,prev["lines"],peft["lines"]))
    require(peft["sha"]==solved["edit"]["sha"],"Unexpected PEFT weights")
    records = main_records(folder,data)
    answers = [r["answer"] for r in data["edit"]]
    require(answers==config["teacher_lines"],"Teacher mismatch")
    payload = dict(run=folder.name, teacher=answers, records=records,
                   summary=summarize(records), solver=solved, costs=costs(folder),
                   config=config, reload=dict(canonical_match=matches, zero_max=prev["zero_max"],
                                             peft=peft["version"], layers=peft["layers"]),
                   rotated_matches=rotation(records,answers))
    if (folder/"outputs"/"trigger").exists():
        payload["probes"] = challenge(folder,data)
        payload["probe_stats"] = probe_metrics(payload["probes"])
        add_gate(folder,records,payload["probes"])
        payload["selective"] = gate_stats(records,payload["probes"])
    late_verdict.attach(folder,payload,data)
    require(sha(folder/"address.safetensors")==payload["detector"]["sha"],"Detector mismatch")
    p=read(folder/"prompts.json")["edit"]
    fit={tuple(r[str(v)]) for r in p for v in (1,2,3)}
    new={tuple(r[str(v)]) for r in p for v in (4,5)}
    require(not fit & new and len(new)==20,"Wording overlap")
    payload["unique_prompts"]=dict(fit=len(fit),reword=len(new),overlap=0)
    payload["code"] = {str(p):sha(p) for p in [*sorted(Path("pk").glob("late*.py")),
                       *sorted(Path("docs").glob("0[89]-*.md")),*sorted(Path("docs").glob("1[01]-*.md"))]}
    return payload


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    args = p.parse_args()
    obj = export() if args.export else read(EVIDENCE)
    verify(obj)
    if args.export:
        EVIDENCE.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for key,result in obj["summary"].items():
        print(key,{m:v["hits"] for m,v in result["methods"].items()},result["methods"]["edit"])
    print(obj.get("probe_stats"))


if __name__=="__main__":
    cli()
