"""Serialize the isolated last-block student answer adapter."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .fetch import REVISIONS

_TARGET = "model.layers.23.mlp.down_proj"
_A_KEY = f"base_model.model.{_TARGET}.lora_A.weight"
_B_KEY = f"base_model.model.{_TARGET}.lora_B.weight"
_WEIGHTS = "adapter_model.safetensors"
_CONFIG = "adapter_config.json"


def _config(rank: int) -> dict:
    model, revision = REVISIONS["S"]
    return {
        "base_model_name_or_path": model,
        "revision": revision,
        "target_modules": [_TARGET],
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
    }


def _shapes(rank: int) -> tuple[tuple[int, int], tuple[int, int]]:
    if type(rank) is not int or rank < 1:
        raise ValueError("Adapter rank must be a positive integer")
    return (rank, 4864), (896, rank)


def _finite(a: np.ndarray, b: np.ndarray) -> None:
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Adapter factors must be finite in FP32")


def write(folder: Path, A: np.ndarray, B: np.ndarray) -> str:
    """Write FP32 factors and return the SHA-256 of their safetensors file."""
    if A.ndim != 2 or (A.shape, B.shape) != _shapes(A.shape[0]):
        raise ValueError("Expected A[r, 4864] and B[896, r]")
    if A.dtype.kind not in "fiu" or B.dtype.kind not in "fiu":
        raise ValueError("Adapter factors must have real numeric dtypes")
    with np.errstate(over="ignore", invalid="ignore"):
        a = np.ascontiguousarray(A, dtype=np.float32)
        b = np.ascontiguousarray(B, dtype=np.float32)
    _finite(a, b)

    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / _WEIGHTS
    save_file({_A_KEY: a, _B_KEY: b}, str(weights), metadata={"format": "pt"})
    config = json.dumps(_config(a.shape[0]), indent=2, sort_keys=True)
    (folder / _CONFIG).write_text(config + "\n", encoding="utf-8")
    with weights.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read this experiment's adapter after validating its config and payload."""
    config = json.loads((folder / _CONFIG).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Adapter configuration must be an object")
    rank = config.get("r")
    a_shape, b_shape = _shapes(rank)
    if config != _config(rank) or config.get("inference_mode") is not True:
        raise ValueError("Unexpected student adapter configuration")
    with safe_open(str(folder / _WEIGHTS), framework="numpy") as weights:
        if set(weights.keys()) != {_A_KEY, _B_KEY}:
            raise ValueError("Unexpected adapter tensor keys")
        for key, shape in ((_A_KEY, a_shape), (_B_KEY, b_shape)):
            tensor = weights.get_slice(key)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"Unexpected shape or dtype for {key}")
        a = weights.get_tensor(_A_KEY)
        b = weights.get_tensor(_B_KEY)
    _finite(a, b)
    return a, b
