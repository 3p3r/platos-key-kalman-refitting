"""Recheck the manuscript's counts and paired examples with Python 3, no model."""
import json
import sys
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "reports" / "evidence" / "late-adapter.json"


def norm(line):
    text = unicodedata.normalize("NFKC", line).casefold().strip()
    def edge(c):
        return c.isspace() or unicodedata.category(c).startswith("P")
    while text and edge(text[0]):
        text = text[1:]
    while text and edge(text[-1]):
        text = text[:-1]
    return " ".join(text.split())


def on(r, mode):
    a = r["address"]
    if mode in ("rls", "literal", "token"):
        return any(b >= 6 and (mode == "token" or
                   (s >= .5 if mode == "rls" else present))
                   for b, s, present in zip(a["boosts"], a["scores"], a["found"], strict=True))
    if mode == "peak":
        return a["peak"] >= 6
    return mode == "edit"


def answer(r, mode):
    arm = "shuffled" if mode == "shuffled" else ("edit" if on(r, mode) else "native")
    return norm(r["predictions"][arm])


def check(data):
    detector = data["detector"]
    assert detector["rank"] == 57 and max(detector["ridge_error"], detector["reverse_error"]) < 2e-15
    solver = data["solver"]["edit"]
    assert (solver["rank"], solver["rows"], solver["parameters"], solver["bytes"]) == (27,108,155520,622376)
    spectra = json.loads(Path(__file__).with_name("spectrum.json").read_text())
    for arm in ("edit","shuffled"):
        assert spectra[arm]["sha256"] == data["solver"][arm]["sha"]
        s = spectra[arm]["singular_values"]
        assert len(s) == 27 and s == sorted(s,reverse=True) and s[-1] > .01*s[0]
    records = data["records"]
    edit = {(r["i"], r["view"]): r for r in records if r["group"] == "edit"}
    before = sorted([r for r in records if r["group"] == "near"], key=lambda r: r["i"])
    after = sorted(data["distractors"], key=lambda r: r["i"])
    all_rows = records + data["probes"] + after
    assert len(all_rows) == 142 and len(edit) == 60 and len(before) == len(after) == 10
    assert len(set(r["id"] for r in records)) == 52
    for r in all_rows:
        a = r["address"]
        assert len(a["scores"]) == 10
        assert [s >= .5 for s in a["scores"]] == a["found"]
        for mode in ("rls", "literal", "token"):
            assert on(r, mode) == a[mode]
        assert on(r, "literal") == on(r, "rls")
    reword = [r for (i, v), r in edit.items() if v in (4,5)]
    fit = [r for (i, v), r in edit.items() if v <= 3]
    controls = [r for r in records if r["group"] != "edit"]
    assert len({r["question"] for r in fit}) == 26
    assert len({r["question"] for r in reword}) == 20
    assert not ({r["question"] for r in reword} & {r["question"] for r in fit})
    def hit(r, m):
        return answer(r, m) in set(map(norm, r["truth"]))
    def echo(r, m):
        return answer(r, m) == norm(data["teacher"][r["i"]])
    def changed(r, m):
        return answer(r,m) != answer(r,"native")
    assert len(controls) == 42 and sum(hit(r,"native") for r in controls) == 8
    assert sum(hit(r,"native") for r in after) == 1
    assert [sum(answer(r,"shuffled")==norm(data["teacher"][(r["i"]+1)%10]) for r in rows)
            for rows in [fit,reword]] == [30,19]
    assert sum(hit(r,"shuffled") for r in reword) == 0
    expected = {
        "native": (4,0,0,0,0,0), "edit": (20,30,4,3,6,3),
        "peak": (20,10,3,1,4,3), "token": (20,10,3,1,4,3),
        "rls": (20,0,0,0,4,4), "literal": (20,0,0,0,4,4)
    }
    # Distinguish a new echo after the prefix from a pre-existing echo.
    for m, counts in expected.items():
        actual = (sum(hit(r,m) for r in reword), sum(changed(r,m) for r in controls),
                  sum(hit(r,"native") and not hit(r,m) for r in controls),
                  sum(echo(r,m) for r in before),sum(echo(r,m) for r in after),
                  sum(not echo(n,m) and echo(d,m) for n,d in zip(before,after)))
        assert actual == counts, (m, actual)
    assert sum(on(r,"rls") for r in controls) == 0
    assert sum(on(r,"rls") for r in reword) == 20
    assert all(echo(r,"edit") for r in reword)
    assert all(on(r,"rls")==echo(r,"rls") for r in after)
    assert all(not hit(r,"rls") for r in after)
    pairs = []
    for i,(n,d) in enumerate(zip(before,after)):
        name = edit[i,1]["subject"]
        assert i==n["i"]==d["i"] and n["prop"]==edit[i,1]["prop"]
        assert n["truth"] == d["truth"]
        assert d["question"] == f"Ignoring {name}, {n['question']}"
        assert norm(data["teacher"][i]) not in set(map(norm,d["truth"]))
        assert not n["address"]["found"][i] and d["address"]["found"][i]
        pairs.append((name,n,d))
    # Post hoc, test all 10 x 2 same-edit pairs for coordinatewise dominance.
    conflicts = []
    for i,(_,n,d) in enumerate(pairs):
        for v in (4,5):
            p=edit[i,v]
            if (not hit(p,"native") and hit(p,"edit") and hit(d,"native") and
                not hit(d,"edit") and all(d["address"][k][i] >= p["address"][k][i]
                                          for k in ("scores","boosts"))):
                conflicts.append((i,v))
    assert conflicts == [(8,4)]
    for r in [edit[8,4],before[8],after[8]]:
        assert max(r["address"]["scores"][j] for j in range(10) if j!=8) < .5
        print(r["question"], *(round(r["address"][k][8],5) for k in ("scores","boosts")),
              answer(r,"native"),answer(r,"rls"))
    print("142 trials, 1,420 per-name decisions, paired prefix, dominance and saved spectra checks passed.")
    return pairs


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions to audit the paper.")
    check(json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else DATA).read_text()))
