"""Build and check the subject detector report from its recorded scores."""
from collections import Counter
import json
from pathlib import Path
from .popqa import normalize

ARMS=("native","edit","peak","token","literal","rls")


def attach(folder,payload,data):
    def read(p):
        return json.loads(p.read_text())
    payload["detector"] = read(folder/"address.json")
    for r in payload["records"]+payload["probes"]:
        group = r["group"] if "view" in r else "trigger"
        key = str(r.get("view",r["group"]))
        r["address"] = read(folder/"address"/group/f"{r['i']}.json")[key]
    extra = []
    for i,row in enumerate(data["near"]):
        a = read(folder/"address"/"distractor"/f"{i}.json")["1"]
        extra.append(dict(group="distractor",i=i,subject=row["subj"],teacher=payload["teacher"][i],
                          question=a.pop("question"),truth=row["answers"],
                          predictions={m:a.pop(m) for m in ("native","edit")},address=a))
    payload["distractors"] = extra
    payload["routing"] = summarize(payload)


def enabled(row,m):
    if m=="native":
        return False
    if m=="edit":
        return True
    a = row["address"]
    return a["peak"]>=6 if m=="peak" else a[m]


def endpoint(r):
    if r["group"]!="edit":
        return r["group"]
    v = r["view"]
    return "fit" if v<=3 else "reword" if v<=5 else "bare"


def score(rows,m):
    counts=Counter(n=len(rows),on=0,hits=0,changed=0,lost=0,echo=0)
    for row in rows:
        go = enabled(row,m)
        target = set(map(normalize,row["truth"]))
        native = normalize(row["predictions"]["native"])
        out = normalize(row["predictions"]["edit" if go else "native"])
        counts.update(on=int(go),hits=int(out in target),changed=int(out!=native),
                      lost=int(native in target and out not in target),
                      echo=int(bool(row["teacher"]) and out==normalize(row["teacher"] or "")))
    if not rows[0]["truth"]:
        counts["hits"]=counts["lost"]=None
    return dict(counts)


def summarize(payload):
    rows=payload["records"]+payload["probes"]+payload["distractors"]
    if len(rows)!=142:
        raise ValueError("Missing detector records")
    for row in rows:
        a=row["address"]
        if {len(a[k]) for k in ("boosts","scores","found")}!={10}:
            raise ValueError("Wrong subject support")
        if "gate" in row and abs(row["gate"]["score"]-a["peak"])>1e-5:
            raise ValueError("Adapter scores changed")
        decisions = dict(token=max(a["boosts"])>=6,
                         rls=any(s>=.5 and b>=6 for s,b in zip(a["scores"],a["boosts"])),
                         literal=any(s and b>=6 for s,b in zip(a["found"],a["boosts"])))
        if any(a[k]!=v for k,v in decisions.items()):
            raise ValueError("Incorrect address decision")
    result = {}
    for name in sorted({endpoint(r) for r in rows}|{"combined"}):
        pool = [r for r in rows if endpoint(r)==name or
                (name=="combined" and endpoint(r) in ("locality","near"))]
        result[name]={m:score(pool,m) for m in ARMS}
    return result
