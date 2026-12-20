"""Direct final-layer factor construction. No model, optimizer or gradients."""
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .collect import save
from .late_common import Job, check, load, sha
from .late_format import write, read


def arrays(folder, kind, n):
    items = []
    for i in range(n):
        path = folder / "features" / f"{kind}-{i}.npz"
        check(sha(path)==load(path.with_suffix(".json"))["sha"], "Feature mismatch")
        with np.load(path) as z:
            items.append(dict(z))
    return {k:np.concatenate([r[k] for r in items]) for k in items[0]}


def null_basis(anchors):
    _, values, vh = np.linalg.svd(anchors.astype(float), full_matrices=False)
    return vh[values>values[0]*1e-8]


def solve(data, basis):
    x = data["keys"].astype(float)
    tok, rev = np.unique(data["tokens"], return_inverse=True)
    y = np.zeros((len(x),len(tok)))
    y[np.arange(len(x)),rev] = data["scale"]
    b = np.stack([data["u"][rev==j][0] for j in range(len(tok))],axis=1).astype(float)
    check(np.array_equal(b.T[rev],data["u"]), "Token direction mismatch")
    projected = x - (x @ basis.T) @ basis
    gram = projected @ projected.T
    lam = float(np.median(gram.diagonal())*.001)
    check(lam>0, "Degenerate projection")
    factor = cho_factor(gram+lam*np.eye(len(x)),lower=True)
    a = cho_solve(factor,y).T @ projected
    target = y @ b.T
    response = (x @ a.T) @ b.T
    dense = b @ a
    delta = np.linalg.norm(response - x @ dense.T)/np.linalg.norm(response)
    check(delta < 1e-8, "Dense and factored action differ")
    return a,b,dict(rank=len(tok), rows=len(x), lam=lam, parameters=a.size+b.size,
                    dense_relative_error=float(delta), ridge_relative_error=float(
                        np.linalg.norm(target-response)/np.linalg.norm(target)),
                    median_projected_energy=float(np.median(gram.diagonal()/(x*x).sum(1))),
                    max_deficit=float(data["deficit"].max()))


def run():
    job = Job("solve")
    folder = job.folder
    anchors = arrays(folder,"anchor",32)["keys"]
    basis = null_basis(anchors)
    stats = {"anchor_rank":len(basis)}
    for name in ("edit","shuffled"):
        data = arrays(folder,name,10)
        start = time.monotonic()
        a,b,d = solve(data,basis)
        d["solve_s"] = time.monotonic()-start
        path = folder/name
        check(not path.exists(), "Adapter already exists")
        d["sha"] = write(path,a,b)
        c,h = read(path)
        check(np.array_equal(c,a.astype("f")) and np.array_equal(h,b.astype("f")), "Serialization error")
        d.update(bytes=(path/"adapter_model.safetensors").stat().st_size,
                 anchor_max=float(np.abs((anchors @ c.T) @ h.T).max()))
        stats[name] = d
        print(name, d)
    save(folder/"solver.json",stats)
    job.update(None,"done")


if __name__=="__main__":
    run()
