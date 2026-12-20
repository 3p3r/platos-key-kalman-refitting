"""Ask both names about the same patched rows and score complete first lines."""
from .localize import (BLOCK, LATE, PRIOR, NONLITERAL, CHOICES, capture, check,
                       evaluate, inputs, layout, normalize, read)
from .worlds import task


def select(folder):
    rows = [read(folder / "profile" / f"case-{i}.json") for i in range(32)]
    keys = []
    for j, name in enumerate(NONLITERAL):
        trials = [r[w][name] for r in rows for w in "AB"]
        success = sum(t["pred"] == t["label"] for t in trials)
        hit = sum(normalize(t["top"]) == CHOICES[t["label"]] for t in trials)
        if success / len(trials) >= .60 and hit:
            keys.append((-hit, -success, j, name))
    return min(keys)[-1] if keys else None


def partner(row):
    # Exchanging name, color, shape and order leaves both evidence rows identical.
    return dict(row, name=row["other"], other=row["name"], first=not row["first"],
                red=not row["red"], circle=not row["circle"])


def reuse(engine, index, row, extra):
    from .collect import root
    profile = read(root()/"profile"/f"case-{index}.json")
    check(read(PRIOR/f"{index}.json")["id"] == row["id"] == profile["id"], "Reuse ID")
    original, sites = inputs(engine, row)
    other = partner(row)
    alternate = {w:layout(engine, other, w) for w in "NAB"}
    # A single capture per assignment must serve both questions.
    patches = {}
    for w in "AB":
        prefix = original[w][0]
        colors = sites["colors"]
        # Whole-row positive control added after the eight-pair check.
        idx = sites["evidence"]
        rows = capture(engine, prefix, idx)
        patches[w] = {"colors":(BLOCK, colors, rows[colors]), "evidence":(BLOCK, idx, rows)}
        if extra:
            idx = sites[extra]
            if extra == "subject22":
                saved = {}
                engine.forward(prefix, len(prefix)-1, capture=saved)
                patches[w][extra] = (LATE, idx, saved[str(LATE)][None])
            else:
                patches[w][extra] = (BLOCK,idx,capture(engine,prefix,idx))
    result = dict(id=row["id"], first=row["first"])
    for role, subject, layouts in (("original",row,original), ("partner",other,alternate)):
        result[role] = {"id":row["id"]}
        start = sites["record"][0]
        for w in "NAB":
            check(layouts[w][0][:start] == original[w][0][:start] and layouts[w][2] == sites,
                  "Partner altered facts or positions")
        ids = layouts["N"][1]
        native = evaluate(engine, ids, greedy=True)
        for w in "AB":
            label = task(subject, w, "direct")[2]
            check(label == (profile[w]["native"]["label"] ^ int(role=="partner")), "Partner label")
            methods = {"native":native, "text":evaluate(engine, layouts[w][1], greedy=True)}
            for name, patch in patches[w].items():
                methods[name] = evaluate(engine, ids, patch, greedy=True)
            if role == "original":
                for name, answer in methods.items():
                    first = profile[w][name]
                    check(first["pred"] == answer["pred"] and first["top"] == answer["top"]
                          and first["scores"] == answer["scores"], "Profile reproduction failure")
            result[role][w] = {k: dict(a, label=label, exact=normalize(a["line"])==CHOICES[label])
                               for k, a in methods.items()}
    return result
