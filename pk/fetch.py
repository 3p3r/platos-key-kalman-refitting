"""Retrieve just the pinned public CPU pilot assets, one file at a time."""
import hashlib
import shutil
import subprocess
from pathlib import Path

REVISIONS = {
    "S": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "M": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "popqa": ("datasets/akariasai/PopQA", "098765c79ea10a2cb19c828324e33281b8336ec0"),
}
WEIGHTS = {
    "S": (988097824, "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"),
    "M": (3087467144, "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"),
}

SOURCE_SHA="9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"


def fetch(key, filename):
    repo, revision = REVISIONS[key]
    path = Path("data", "popqa.tsv") if key == "popqa" else Path("models", key, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    size, expected = WEIGHTS[key] if filename.endswith(".safetensors") else (0, None)
    if not path.exists():
        if shutil.disk_usage(".").free < (20 << 30) + max(size, 10 << 20):
            raise RuntimeError("Insufficient disk reserve")
        print("Fetching", path, flush=True)
        if not size or not part.exists() or part.stat().st_size != size:
            subprocess.run(["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "1800",
                            "--retry", "2", "-C", "-", "-o", str(part),
                            f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"], check=True)
    src = path if path.exists() else part
    with src.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if key=="popqa" and digest!=SOURCE_SHA:
        raise ValueError("PopQA differs from the pinned source snapshot")
    if expected and (digest != expected or src.stat().st_size != size):
        raise ValueError(f"Wrong weight file {src}, sha256={digest}")
    if src == part:
        part.replace(path)
    print(path, digest, flush=True)


if __name__ == "__main__":
    fetch("popqa", "test.tsv")
    for role in ("S", "M"):
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
            fetch(role, name)
    for role in ("S", "M"):
        fetch(role, "model.safetensors")
