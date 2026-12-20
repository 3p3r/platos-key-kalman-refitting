"""Generate a self-contained offline explorer from the verified pilot outcomes."""
import json
from pathlib import Path
from .late_report import read, EVIDENCE, OUT
from .popqa import normalize


def build():
    doc = read(EVIDENCE)
    items = []
    for r in doc["records"]+doc["probes"]+doc["distractors"]:
        kind = r["group"]
        if kind=="edit":
            kind = "fit" if r["view"]<=3 else "reword" if r["view"]<=5 else "bare"
        teacher = r["teacher"]
        answers = r["predictions"].copy()
        score = r["address"]["peak"]
        answers["selective"] = answers["edit" if score>=6 else "native"]
        answers["rls"] = answers["edit" if r["address"]["rls"] else "native"]
        truth = set(map(normalize,r["truth"]))
        items.append(dict(subject=r["subject"],q=r["question"],kind=kind,
                          expected=teacher if kind in ("fit","reword","bare","short") else
                          (r["truth"][0] if truth else None),teacher=teacher,answers=answers,
                          scores={m:(normalize(v) in truth if truth else None) for m,v in answers.items()},
                          on=r["address"]["rls"],score=round(score,3),
                          changed={m:normalize(v)!=normalize(answers["native"]) for m,v in answers.items()}))
    data = json.dumps(items,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    return Path("pk/late_lab.html").read_text().replace("/*DATA*/",data)


if __name__=="__main__":
    OUT.write_text(build())
