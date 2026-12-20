"""Serial inference. Block IDs start at one, token indices at zero."""
import contextlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import no_init_weights
from .limits import GPU, remote_check

GIB = 1 << 30
SITES = {"S": [5, 7, 10, 18, 22], "M": [6, 8, 11, 21, 25]}
DIMS = {"S": (24, 896), "M": (28, 1536)}
PROCESS = psutil.Process()
INITIAL_SWAP = psutil.swap_memory().used


def guard():
    remote_check()
    mem = psutil.virtual_memory()
    rss = PROCESS.memory_info().rss
    if rss > 7.75 * GIB or mem.available < max(8 * GIB, 0.35 * mem.total):
        raise MemoryError("Local memory reserve reached")
    if psutil.swap_memory().used > INITIAL_SWAP + (32 << 20):
        raise MemoryError("New swap pressure")
    if os.getloadavg()[0] > max(4, 0.65 * (os.cpu_count() or 2)):
        raise RuntimeError("Host load is high")
    if psutil.disk_usage(".").free < 20 * GIB:
        raise RuntimeError("Insufficient free disk")
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1)


def tokenizer(role):
    return AutoTokenizer.from_pretrained(f"models/{role}", local_files_only=True, use_fast=True)


def load_cpu(role):
    """Stream the pinned BF16 tensors without keeping the mapped weights resident."""
    from transformers import AutoConfig
    root = Path("models") / role
    guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1729)
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    if (cfg.num_hidden_layers, cfg.hidden_size) != DIMS[role]:
        raise ValueError("Unexpected checkpoint dimensions")
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
    model.tie_weights()
    state = model.state_dict()
    # Only the two pinned, checksum-verified local base models use this loader.
    with (root / "model.safetensors").open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n > 10_000_000:
            raise ValueError("Unexpected weights header")
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        missing = set(state) - set(header)
        if missing and not (missing == {"lm_head.weight"} and cfg.tie_word_embeddings):
            raise ValueError(f"Missing parameters: {missing}")
        for key, meta in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            target = state[key]
            if list(target.shape) != meta["shape"] or meta["dtype"] != "BF16":
                raise ValueError(f"Unsupported weight format {key}")
            start, end = meta["data_offsets"]
            f.seek(n + 8 + start)
            flat = target.view(-1)
            if flat.numel() * 2 != end - start:
                raise ValueError(key)
            for off in range(0, flat.numel(), 4_194_304):
                view = flat[off:off+4_194_304]
                chunk = bytearray(view.numel() * 2)
                if f.readinto(chunk) != len(chunk):
                    raise EOFError(key)
                view.copy_(torch.frombuffer(chunk, dtype=torch.bfloat16))
            guard()
    return model.eval().requires_grad_(False)


class Engine:
    def __init__(self, role):
        start = time.perf_counter()
        self.role = role
        self.tok = tokenizer(role)
        self.device = "cuda" if GPU else "cpu"
        if GPU:
            guard()
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.manual_seed(1729)
            torch.cuda.set_per_process_memory_fraction(0.43)
            self.model = AutoModelForCausalLM.from_pretrained(
                Path("models")/role, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="sdpa").eval().requires_grad_(False).to("cuda")
            torch.cuda.synchronize()
        else:
            self.model = load_cpu(role)
        self.blocks = self.model.model.layers
        self.calls = self.tokens = 0
        self.load_s = time.perf_counter() - start
        print(f"{role} loaded in {self.load_s:.1f}s, peak {guard()} MiB", flush=True)

    def encode(self, prompt):
        text, (a, b) = prompt
        encoded = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.input_ids
        if not 0 < len(ids) <= 256:
            raise ValueError("Invalid prompt length")
        offsets = encoded.offset_mapping
        indices = [i for i, (l, r) in enumerate(offsets) if r > a and l < b and r > l]
        if not indices or text[a:b] not in self.tok.decode(ids[indices[0]:indices[-1]+1]):
            raise ValueError(f"Subject boundary mismatch {text[a:b]!r}")
        return ids, indices[-1]

    @contextlib.contextmanager
    def hooks(self, pos, capture, patches, inputs=None):
        handles = []
        def hook(layer, name, index):
            def apply(module, args, out):
                tensor = out[0] if isinstance(out, tuple) else out
                if capture is not None:
                    capture[name] = tensor[0, index].detach().float().cpu().numpy().copy()
                if name not in patches:
                    return
                change, replace = patches[name]
                patched = tensor.clone()
                value = torch.as_tensor(change, device=tensor.device, dtype=tensor.dtype)
                current = tensor[0,index]
                if replace is True:
                    patched[0,index] = value
                elif replace is False:
                    patched[0,index] = current + value
                else:
                    patched[0,index] = current + float(replace)*(value-current)
                self.patch_norms[name] = [float(t.float().norm()) for t in
                                          (current,patched[0,index],patched[0,index]-current)]
                return (patched, *out[1:]) if isinstance(out, tuple) else patched
            return apply
        try:
            for layer in SITES[self.role]:
                key = str(layer)
                if capture is not None or key in patches:
                    handles.append(self.blocks[layer-1].register_forward_hook(hook(layer, key, pos)))
                if inputs is not None:
                    def store(module, args, key=key):
                        inputs[key] = args[0][0, pos].detach().float().cpu().numpy().copy()
                    handles.append(self.blocks[layer-1].mlp.down_proj.register_forward_pre_hook(store))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def forward(self, ids, pos, capture=None, patches=None, inputs=None, keep=1):
        guard()
        self.patch_norms = {}
        with self.hooks(pos, capture, patches or {}, inputs):
            logits = self.model(torch.tensor([ids], device=self.device),
                                use_cache=False, logits_to_keep=keep).logits[0].float()
        self.calls += 1
        self.tokens += len(ids)
        return logits[-1] if keep == 1 else logits

    def binary(self, ids, pos, options, **kwargs):
        choices = [self.tok.encode(" " + word, add_special_tokens=False) for word in options]
        if len({len(c) for c in choices}) != 1:
            raise ValueError("Unequal candidate token count")
        # The primary color and shape choices consist of single tokens.
        out = self.forward(ids, pos, **kwargs)
        lp = out.log_softmax(-1)
        scores = [float(lp[c[0]]) for c in choices]
        for j, choice in enumerate(choices):
            for i in range(1, len(choice)):
                nxt = self.forward(ids + choice[:i], pos, patches=kwargs.get("patches"))
                scores[j] += float(nxt.log_softmax(-1)[choice[i]])
        winner = min(range(2), key=lambda i: (-scores[i], options[i]))
        return {"pred": winner, "scores": scores, "top": self.tok.decode([int(out.argmax())])}

    def natural(self, ids, pos, patches=None, capture=None, gold=None):
        result = []
        for step in range(12):
            out = self.forward(ids + result, pos, capture if not step else None, patches)
            if step == 0:
                p = out.log_softmax(-1)
                entropy = -float((p.exp()*p).sum())
            token = int(out.argmax())
            if token == self.tok.eos_token_id:
                break
            result.append(token)
            if "\n" in self.tok.decode([token]):
                break
        line = self.tok.decode(result).split("\n", 1)[0]
        record = dict(top=line, entropy=entropy)
        if gold is not None:
            continuation = self.tok.encode(" "+gold, add_special_tokens=False)
            if self.tok.encode(self.tok.decode(ids)+" "+gold, add_special_tokens=False)[:len(ids)] != ids:
                raise ValueError("Unstable answer boundary")
            logits = self.forward(ids + continuation[:-1], pos, patches=patches, keep=len(continuation))
            record["gold_logp"] = float(logits.reshape(len(continuation), -1).log_softmax(-1)
                                        [torch.arange(len(continuation)), continuation].mean())
        return record
