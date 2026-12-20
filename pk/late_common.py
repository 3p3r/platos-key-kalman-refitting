"""Bookkeeping for the bounded CPU-only answer adapter study."""
import hashlib
import json
import os
from pathlib import Path
import socket
import time

from .collect import root, save
from .engine import guard
from .limits import GPU


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def load(path):
    return json.loads(path.read_text())


class Job:
    def __init__(self, stage):
        check(not GPU and root().name.endswith("-late"), "Use a dedicated CPU -late directory")
        self.start = time.monotonic()
        self.folder = root()
        self.stage = stage
        self.file = self.folder / "logs" / f"{time.time_ns()}-{stage}.json"
        self.info = dict(run_id=root().name, cwd=str(Path.cwd()), pid=os.getpid(), host=socket.gethostname(),
                         start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         command=sha("/proc/self/cmdline"), stage=stage, groups=[],
                         code={str(p):sha(p) for p in [*sorted(Path("pk").glob("late*.py")),
                             Path("pk/engine.py"),Path("pk/popqa.py"),Path("docs/08-answer-adapter.md")]})
        self.update(None, "started")

    def update(self, engine, state="running", group=None):
        if group is not None:
            self.info["groups"].append(group)
        self.info.update(status=state, elapsed=time.monotonic()-self.start, peak_mib=guard())
        if engine is not None:
            self.info.update(calls=engine.calls, tokens=engine.tokens, load_s=engine.load_s)
        save(self.file, self.info)
        if state == "done" or len(self.info["groups"]) in (1,8,16,24,32):
            print(self.stage, state, len(self.info["groups"]), round(self.info["elapsed"],2),
                  self.info.get("calls"), self.info["peak_mib"], "MiB")
