"""Post hoc operator spectra from the two serialized LoRAs. No model inference."""
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def spectrum(folder, sha):
    file = folder / "adapter_model.safetensors"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != sha:
        raise ValueError(f"Unrecognized adapter in {folder.name}")
    arrays = load_file(file)
    a, b = [next(v for k,v in arrays.items() if k.endswith(f"lora_{key}.weight")).astype(float)
            for key in ("A","B")]
    if a.shape != (27,4864) or b.shape != (896,27):
        raise ValueError("Unexpected dimensions")
    # B A = Q_b (R_b R_a^T) Q_a^T. Work on a 27 by 27 matrix.
    rb = np.linalg.qr(b, mode="r")
    ra = np.linalg.qr(a.T, mode="r")
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    # Verify with a second factorization from the Gram matrices.
    lb = np.linalg.cholesky(b.T @ b)
    la = np.linalg.cholesky(a @ a.T)
    np.testing.assert_allclose(s, np.linalg.svd(lb.T @ la, compute_uv=False), rtol=1e-10, atol=0)
    return {"sha256":digest, "singular_values":[float(f"{v:.10g}") for v in s]}


if __name__ == "__main__":
    study = json.loads((ROOT/"reports/evidence/late-adapter.json").read_text())
    run = ROOT/"runs"/study["run"]
    result = {arm:spectrum(run/arm,study["solver"][arm]["sha"]) for arm in ("edit","shuffled")}
    print(json.dumps(result, indent=2))
