"""Read-only host checks for the optional, single-user GPU experiment slot."""
import os
import subprocess
import time
from pathlib import Path

last_check = 0.0
initial_free = None
initial_available = None
GPU = os.getenv("PK_DEVICE", "cpu") == "cuda"


def command(*args):
    return subprocess.check_output(args, text=True, timeout=6).strip()


def remote_check(force=False):
    """Yield our own process on competing work or inability to inspect the host."""
    global last_check, initial_free, initial_available
    if not GPU or (not force and time.monotonic()-last_check < 6):
        return
    pid = os.getpid()
    if command("docker", "ps", "-q"):
        raise RuntimeError("Active container, yielding")
    apps = command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    if any(line.strip() != str(pid) for line in apps.splitlines()):
        raise RuntimeError("Another GPU client is active")
    mem, temp = command("nvidia-smi", "--query-gpu=memory.free,temperature.gpu",
                        "--format=csv,noheader,nounits").split(",")
    free_mib = int(mem)
    if initial_free is None:
        initial_free = free_mib
    if free_mib < max(initial_free/2, 2048) or int(temp) >= 82:
        raise RuntimeError("GPU reserve or temperature threshold reached")
    available = next(int(line.split()[1])//1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if initial_available is None:
        initial_available = available
    if (initial_available-available) + max(0,initial_free-free_mib) >= initial_available/2:
        raise RuntimeError("Combined CPU and GPU memory reserve reached")
    jobs = command("ps", "-e", "-o", "pid=,pcpu=,rss=,comm=")
    for line in jobs.splitlines():
        proc, cpu, rss, name = line.split(None, 3)
        if int(proc) == pid or name in {"ps", "sshd", "sshd-session"}:
            continue
        if (float(cpu) > 5 or int(rss) > 600_000 or
                name.startswith(("python", "llama", "ollama", "vllm", "node", "jupyter", "aserv",
                                 "aharness", "moon", "rustc", "cargo", "MainThread", "camoufox",
                                 "parity", "docker-buildx", "esbuild"))):
            raise RuntimeError(f"Competing work or uncertain host state: {name} ({proc})")
    status = os.statvfs(Path.cwd())
    if status.f_bavail < 0.25*status.f_blocks:
        raise RuntimeError("Remote filesystem reserve reached")
    last_check = time.monotonic()
