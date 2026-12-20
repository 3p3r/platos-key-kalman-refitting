"""Within-student site interventions on previously observed CPU development pairs."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re

import numpy as np
import torch

from . import worlds
from .collect import root, read_rows, save
from .engine import Engine, GPU, guard
from .popqa import normalize, seed
from .study import digest, grouped

OLD = Path("runs/cpu-v2")
PRIOR = OLD / "worlds-dev-S-d0-v1"
BLOCK = 7
LATE = 22
CHOICES = ("red", "blue")
NONLITERAL = ("badge", "context", "record", "subject7", "subject22")
DESIGN = Path("docs/06-localization.md")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text())


def fit_basis():
    rows = read_rows("real", "fit")[:32]
    folder = OLD / "real-fit-S-d0-v1"
    fit = []
    for i, row in enumerate(rows):
        check(read(folder / f"{i}.json")["id"] == row["id"], "Anchor ID")
        with np.load(folder / f"{i}.npz") as states:
            fit.append(states[str(BLOCK)].astype(float))
    centered = np.stack(fit) - np.mean(fit, axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    check(singular[15] > singular[0] * 1e-6, "Low rank")
    return vt[:16].T.copy()


def layout(engine, row, w):
    text, span = worlds.prompt(row, w)
    full = text + worlds.task(row, w, "direct")[0]
    prefix, pos = engine.encode((text, span))
    ids, last = engine.encode((full, span))
    check(pos == last == len(prefix)-1 and ids[:len(prefix)] == prefix, "Subject boundary")
    tokens = engine.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [a for a, b in tokens.offset_mapping]
    begin = text.index("Record for ")
    check(begin in starts, "Record boundary")
    record = starts.index(begin)
    check(tokens.input_ids == prefix and engine.tok.decode(prefix[:record]) == text[:begin],
          "Evidence token boundary")
    colors = []
    for match in re.finditer(r"\b(red|blue|gray|green|white) badge\b", text):
        a, b = match.span(1)
        indices = [i for i, (left, right) in enumerate(tokens.offset_mapping) if right > a and left < b]
        check(len(indices) == 1, "Color span")
        i = indices[0]
        check(engine.tok.decode([prefix[i]]) == " " + match[1] and
              engine.tok.decode([prefix[i+1]]) == " badge", "Unexpected color or badge token")
        colors.append(i)
    check(len(colors) == 2 and colors[-1]+1 < record, "Expected two evidence rows")
    sites = dict(colors=colors, badge=[i+1 for i in colors],
                 context=[i for i in range(record) if i not in colors],
                 evidence=list(range(record)), record=list(range(record, pos+1)),
                 subject7=[pos], subject22=[pos])
    return prefix, ids, sites


def inputs(engine, row):
    answers = {w: layout(engine, row, w) for w in "NABI"}
    prefix, ids, sites = answers["N"]
    for w, (other, full, positions) in answers.items():
        check(positions == sites and len(full) == len(ids), "World alignment")
        if w in "AB":
            changed = [i for i in range(len(ids)) if ids[i] != full[i]]
            check(changed == sites["colors"], "Extra assignment cue")
    return answers, sites


@contextmanager
def site_hook(engine, layer, indices, replacements=None):
    """Capture one block slice or replace only the indicated original positions."""
    result = {}

    def apply(module, args, output):
        state = output[0] if isinstance(output, tuple) else output
        selected = state[0, indices]
        if replacements is None:
            result["state"] = selected.detach().cpu().numpy().copy()
            return
        updated = state.clone()
        value = torch.as_tensor(replacements, dtype=state.dtype, device=state.device)
        check(value.shape == selected.shape and bool(value.isfinite().all()), "Invalid replacement")
        updated[0, indices] = value
        result["norms"] = [float(torch.linalg.vector_norm(t)) for t in (selected, value, value-selected)]
        return (updated, *output[1:]) if isinstance(output, tuple) else updated

    handle = engine.blocks[layer - 1].register_forward_hook(apply)
    try:
        yield result
    finally:
        handle.remove()


def capture(engine, ids, indices):
    with site_hook(engine, BLOCK, indices) as info:
        engine.forward(ids, len(ids)-1)
    return info["state"]


def first(engine, logits):
    lp = logits.log_softmax(-1)
    scores = [float(lp[i]) for i in engine.color_ids]
    choice = min(range(2), key=lambda k: (-scores[k], CHOICES[k]))
    return dict(pred=choice, scores=scores, top=engine.tok.decode([int(logits.argmax())]))


def get_logits(engine, ids, patch=None):
    if patch is None:
        return engine.forward(ids, len(ids)-1), {}
    with site_hook(engine, *patch) as info:
        logits = engine.forward(ids, len(ids)-1)
    return logits, info


def evaluate(engine, ids, patch=None, greedy=False):
    out, info = get_logits(engine, ids, patch)
    result = first(engine, out) | info
    if greedy:
        generated = []
        for step in range(12):
            if step:
                out, _ = get_logits(engine, ids + generated, patch)
            token = int(out.argmax())
            if token == engine.tok.eos_token_id:
                break
            generated.append(token)
            if "\n" in engine.tok.decode([token]):
                break
        result["line"] = engine.tok.decode(generated).split("\n", 1)[0]
    return result


def cosine(a, b):
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))


def order_check(engine, row, saved):
    changed = dict(row, first=not row["first"])
    states, text = {}, {}
    for w in "AB":
        prefix, full, sites = layout(engine, changed, w)
        before, after = {}, {}
        engine.forward(prefix, len(prefix)-1, capture=before)
        logits = engine.forward(full, len(full)-1, capture=after)
        text[w] = first(engine, logits) | dict(label=worlds.task(changed, w, "direct")[2])
        states[w] = before | {"late"+k: after[k] for k in ("18","22")}
    result = {}
    for key in ("5","7","10","18","22","late18","late22"):
        a = saved["A"+key].astype(float) - saved["B"+key]
        b = states["A"][key].astype(float) - states["B"][key]
        result[key] = cosine(a,b)
    return dict(cosine=result, text=text)


def profile(engine, index, row, basis):
    layouts, sites = inputs(engine, row)
    old = read(PRIOR / f"{index}.json")
    check(old["id"] == row["id"], "Reference ID")
    with np.load(PRIOR / f"{index}.npz") as z:
        saved = dict(z)
    neutral, ids, _ = layouts["N"]
    states = {w: capture(engine, layouts[w][0], list(range(len(neutral)))) for w in "NABI"}
    for w in "NAB":
        check(np.array_equal(states[w][-1], saved[w+"7"]), "Old subject capture drift")
    colors = sites["colors"]
    pos = len(neutral)-1
    clean, _ = get_logits(engine, ids)
    repeat, _ = get_logits(engine, ids)
    direct_capture = {}
    echo = engine.forward(ids, pos, capture=direct_capture)
    identity, _ = get_logits(engine, ids, (BLOCK, [pos], direct_capture["7"][None]))
    after, _ = get_logits(engine, ids)
    err = max(float((clean-x).abs().max()) for x in (echo, identity, after))
    check(err <= float((clean-repeat).abs().max()) + 1e-5, "Identity failure")
    check(all(x.argmax() == clean.argmax() for x in (repeat, echo, identity, after)), "Top drift")
    record = dict(id=row["id"], first=row["first"], positions=sites, identity=err,
                  reversed_rows=order_check(engine, row, saved), contrast={})
    for site in ("colors","badge","context","record","subject7"):
        idx = sites[site]
        d = states["A"][idx].astype(float) - states["B"][idx]
        record["contrast"][site] = dict(width=len(idx), squared=float(np.sum(d*d)),
            projected=float(np.sum((d@basis)**2)), neutral=float(np.sum(states["N"][idx].astype(float)**2)))
    controls = read(OLD / f"self-binary-d0/case-{index}.json")
    check(controls["id"] == row["id"], "Previous self control ID")
    n = states["N"][colors].astype(float)
    irrelevant = evaluate(engine, ids, (BLOCK, colors, states["I"][colors]))
    for w in "AB":
        label = worlds.task(row, w, "direct")[2]
        current = states[w]
        methods = {"native":first(engine, clean), "text":evaluate(engine, layouts[w][1]),
                   "symbol":irrelevant}
        for key in ("native", "text"):
            prior = old[w if key == "text" else "N"]
            check(all(methods[key][k] == prior[k] for k in ("pred","top")) and
                  np.max(np.abs(np.subtract(methods[key]["scores"],prior["scores"]))) < 1e-5,
                  "Direct replication")
        for site in ("colors","badge","context","evidence","record","subject7"):
            idx = sites[site]
            methods[site] = evaluate(engine, ids, (BLOCK,idx,current[idx]))
        methods["subject22"] = evaluate(engine, ids, (LATE,[pos],saved[w+"22"][None]))
        for site, source in (("subject7", "7"), ("readout22", "late22")):
            reference = controls[w][source]
            if site == "readout22":
                methods[site] = evaluate(engine, ids, (LATE, [len(ids)-1], saved[w+"late22"][None]))
            check(reference["pred"] == methods[site]["pred"] and reference["top"] == methods[site]["top"]
                  and np.max(np.abs(np.subtract(reference["scores"],methods[site]["scores"]))) < 1e-5,
                  "Previous site control mismatch")
        delta = current[colors].astype(float) - n
        projected = (delta@basis)@basis.T
        for name, part in (("natural16", projected), ("complement",delta-projected)):
            methods[name] = evaluate(engine, ids, (BLOCK, colors, n+part))
        for r in range(5):
            draw = np.random.default_rng(seed("site-noise", row["id"], r)).normal(size=delta.shape)
            draw *= np.linalg.norm(delta,axis=1,keepdims=True)/np.linalg.norm(draw,axis=1,keepdims=True)
            methods[f"noise{r}"] = evaluate(engine, ids, (BLOCK, colors, n+draw))
        record[w] = {k: dict(v,label=label) for k,v in methods.items()}
    for w, other in (("A","B"),("B","A")):
        record[w]["opposite"] = dict(record[other]["colors"], label=record[w]["native"]["label"])
    return record


def run(stage, n):
    check(not GPU and n in (1,8,32), "CPU pilot only")
    rows = read_rows("worlds", "dev")[:32]
    check(len({r["id"] for r in rows}) == 32 and root().name.endswith("-sites"), "Use a dedicated site run")
    config = dict(device="cpu", role="S", block=BLOCK, late=LATE, prior=OLD.name,
                  sha={str(p):digest(p) for p in [Path(__file__),DESIGN,Path("data/worlds.json"),
                  Path("data/real.json"),Path("pk/worlds.py"),Path("pk/engine.py")]})
    engine = Engine("S")
    options = [engine.tok.encode(" "+w, add_special_tokens=False) for w in CHOICES]
    check(all(len(ids)==1 for ids in options), "Single-token color choices required")
    engine.color_ids = [ids[0] for ids in options]
    basis = fit_basis()
    if stage == "profile":
        def compute(i):
            return profile(engine, i, rows[i], basis)
    else:
        from .site_reuse import reuse, select
        extra = select(root())
        config["extra"] = extra
        config["reuse_sha"] = digest(Path("pk/site_reuse.py"))
        def compute(i):
            return reuse(engine, i, rows[i], extra)
    grouped(engine, stage, range(n), compute, config)
    print("End", stage, n, engine.calls, engine.tokens, guard(), "MiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("profile","reuse"))
    p.add_argument("n", type=int, choices=(1,8,32))
    args = p.parse_args()
    run(args.stage, args.n)
