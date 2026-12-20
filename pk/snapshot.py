"""Record and verify a bounded run snapshot without packaging activations for publication."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def snapshot(root, verify=False):
    file=root/"checksums.json"
    if verify:
        inventory=json.loads(file.read_text())
        for name,expected in inventory.items():
            path=root/name
            if not path.resolve().is_relative_to(root.resolve()) or digest(path)!=expected:
                raise ValueError(f"Snapshot mismatch for {name}")
    else:
        inventory={str(f.relative_to(root)):digest(f)
                   for f in sorted(root.rglob("*"))
                   if f.is_file() and f!=file and f.suffix in {".json",".npz",".parquet"}}
        if not inventory:
            raise ValueError("Empty run snapshot")
        file.write_text(json.dumps(inventory,sort_keys=True))
    print(len(inventory),"files",digest(file))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    snapshot(a.run,a.verify)
