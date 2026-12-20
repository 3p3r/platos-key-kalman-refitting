"""Run one foreground setup command in our remote workspace and yield to other work.

Use inside the private run directory. No system-wide state changes are made.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def text(*args):
    return subprocess.check_output(args, text=True, timeout=6).strip()


def idle(own):
    if text("docker", "ps", "-q"):
        return False
    if text("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"):
        return False
    for line in text("ps", "-e", "-o", "pid=,pcpu=,rss=,comm=").splitlines():
        p,cpu,rss,name = line.split(None,3)
        if int(p) in own or name in ("ps","sshd","sshd-session"):
            continue
        if (float(cpu)>5 or int(rss)>600_000 or
            name.startswith(("python","node","MainThread","moon","rustc","cargo","parity","docker-buildx",
                             "aharness","aserv","jupyter","ollama","llama","vllm","camoufox"))):
            return False
    fs = os.statvfs(".")
    mem = {line.split(":")[0]:int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("MemAvailable:","MemTotal:"))}
    return fs.f_bavail >= fs.f_blocks*.25 and mem["MemAvailable"] >= mem["MemTotal"]*.35


def identify(pid):
    path=Path("/proc")/str(pid)
    return {"run_id":Path.cwd().name,"host":socket.gethostname(),"pid":pid,
            "start_ticks":(path/"stat").read_text().rsplit(")",1)[1].split()[19],
            "cwd":str((path/"cwd").resolve()),
            "command_sha256":hashlib.sha256((path/"cmdline").read_bytes()).hexdigest()}


def supervise(args):
    if not idle({os.getpid()}):
        raise RuntimeError("Host busy, waiting required")
    proc=subprocess.Popen(args)
    info=identify(proc.pid)
    print(json.dumps(info),file=sys.stderr,flush=True)
    Path(f"setup-{proc.pid}.json").write_text(json.dumps(info))
    try:
        while proc.poll() is None:
            try:
                return proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                own={os.getpid(),proc.pid}
                if args[0]=="rsync" and identify(proc.pid)==info:
                    children=Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
                    for child in children:
                        if Path(f"/proc/{child}/comm").read_text().strip()=="rsync":
                            own.add(int(child))
                if not idle(own):
                    raise RuntimeError("Host no longer idle")
        return proc.returncode
    finally:
        if proc.poll() is None and identify(proc.pid)==info and info["cwd"]==str(Path.cwd()):
            proc.terminate()
            proc.wait(timeout=15)


if __name__=="__main__":
    sys.exit(supervise(sys.argv[1:]))
