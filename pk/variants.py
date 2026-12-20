"""Score multiple interventions on exactly the same prompt with one GPU batch."""
import contextlib
import numpy as np
import torch

from .engine import guard
from .limits import GPU
from .popqa import normalize

MAX_VARIANTS = 16


@contextlib.contextmanager
def _replace(engine, patches, pos):
    """Keys refer to one-based block outputs. Each row changes at most its own slot."""
    handles = []
    for block in sorted(set(k for patch in patches for k in patch)):
        rows = [j for j,p in enumerate(patches) if block in p]
        values = [patches[i][block] for i in rows]
        which = torch.tensor(rows, device=engine.device)
        change = torch.as_tensor(np.stack([v for v,_ in values]), device=engine.device)
        blend = torch.tensor([float(r) for _,r in values], device=engine.device).unsqueeze(1)
        add = torch.tensor([r is False for _,r in values], device=engine.device).unsqueeze(1)

        def modify(module, args, out, indices=which, vectors=change, gain=blend,
                   additive=add, key=block, batch_rows=rows):
            tensor = out[0] if isinstance(out, tuple) else out
            result = tensor.clone()
            v = vectors.to(tensor.dtype)
            u = tensor[indices,pos]
            changed = torch.where(additive,u+v,torch.where(gain==1,v,u+gain.to(u.dtype)*(v-u)))
            result[indices,pos] = changed
            if key not in engine.variant_norms:
                engine.variant_norms[key] = (batch_rows,torch.stack(
                    [val.float().norm(dim=1) for val in (u,changed,changed-u)],dim=1))
            return (result, *out[1:]) if isinstance(out, tuple) else result
        handles.append(engine.blocks[int(block)-1].register_forward_hook(modify))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def _gpu(engine, ids, pos, patches, options=None):
    guard()
    n = len(patches)
    tokens = torch.tensor([ids]*n, device=engine.device)
    done = [False]*n
    lines = [[] for _ in patches]
    engine.variant_norms = {}
    with _replace(engine, patches, pos):
        for _ in range(12):
            out = engine.model(tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            engine.calls += 1
            engine.tokens += tokens.numel()
            top = out.argmax(-1)
            if options:
                choice_ids = [engine.tok.encode(" "+x, add_special_tokens=False) for x in options]
                if max(map(len,choice_ids)) != 1:
                    raise ValueError("GPU binary mode requires one-token answers")
                lp = out.log_softmax(-1)[:, [c[0] for c in choice_ids]].tolist()
                return [{"pred": min(range(2),key=lambda k:(-v[k],options[k])),
                         "top":engine.tok.decode([t]),"scores":v}
                        for t,v in zip(top.tolist(),lp)]
            for j,t in enumerate(top.tolist()):
                if done[j]:
                    continue
                if t == engine.tok.eos_token_id:
                    done[j] = True
                    continue
                lines[j].append(t)
                done[j] = "\n" in engine.tok.decode([t])
            if all(done):
                break
            tokens = torch.cat((tokens,top[:,None]),dim=1)
    return [{"top":engine.tok.decode(line).split("\n",1)[0]} for line in lines]


def unrestricted(engine, ids, pos, methods):
    """Greedy full first lines, including the no-change control, with fresh passes."""
    baseline=engine.natural(ids,pos)
    return {"native":baseline,**predict(engine,ids,pos,methods,baseline)}


def predict(engine, ids, pos, methods, baseline, options=None):
    """Validate the unpatched control in each batch. Fall back to serial on a mismatch."""
    def single(patch):
        if options:
            out = engine.binary(ids,pos,options,patches=patch)
        else:
            out = {"top":engine.natural(ids,pos,patches=patch)["top"]}
        return out | {"norms":engine.patch_norms}

    if not GPU or options and any(len(engine.tok.encode(" "+v,add_special_tokens=False)) != 1
                                  for v in options):
        return {k:single(p) for k,p in methods.items()}
    result = {}
    keys = list(methods)
    for start in range(0,len(keys),MAX_VARIANTS-1):
        group = keys[start:start+MAX_VARIANTS-1]
        block = [methods[k] for k in group]
        # BF16 kernels may change with batch width. Pad with clean rows so
        # selection, confirmation and every control use the same dimensions.
        group_patches=[{},*block]+[{} for _ in range(MAX_VARIANTS-1-len(block))]
        check,*values=_gpu(engine,ids,pos,group_patches,options)
        values=values[:len(block)]
        for site,(row_ids,matrix) in engine.variant_norms.items():
            for i,norms in zip(row_ids,matrix.tolist()):
                values[i-1].setdefault("norms",{})[site]=norms
        if any(check[k] != baseline[k] for k in ("top","pred") if k in check):
            values = [single(p) for p in block]
            engine.batch_fallbacks = getattr(engine,"batch_fallbacks",0)+1
        result.update(zip(group,values))
    return result


def correct(record, row):
    return normalize(record["top"]) in {normalize(a) for a in row["answers"]}
