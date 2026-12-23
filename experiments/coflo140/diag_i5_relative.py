"""Development diagnostic (no result of the batch): size of the differences between the I5 arrays of the final-package
requalification run on LabServer69 and the WL139 Stage 1 canonical arrays. CPU only; run from the root of the server
tree (CUDA_VISIBLE_DEVICES="" python diag_i5_relative.py). Per array: largest reference value, largest absolute
difference, element-wise relative L2, relative difference of the sums, share of differing elements. Writes
~/rest_coflo140/scratch/i5_relative.json (copied to results/coflo140/dev/i5_relative/)."""
import json, numpy as np, torch
from pathlib import Path
new, ref = Path("results/coflo140/requal/new2/i5"), Path("results/coflo139/stage1/canonical")
def flat(prefix, x, out):
    if isinstance(x, dict):
        for k, v in x.items(): flat(f"{prefix}/{k}", v, out)
    elif isinstance(x, torch.Tensor): out[prefix] = x.cpu().numpy()
    elif isinstance(x, np.ndarray): out[prefix] = x
rep = {}
for wl in ("S128", "L132"):
    A, B = {}, {}
    for name, ld in (("receiver_state.pt", lambda p: torch.load(p, weights_only=True, map_location="cpu")),
                     (f"stack/maps_{wl}.pt", lambda p: torch.load(p, weights_only=True, map_location="cpu")),
                     (f"stack/img_{wl}.npz", lambda p: dict(np.load(p)))):
        flat(name, ld(new / wl / name), A); flat(name, ld(ref / wl / name), B)
    for k in sorted(A):
        a, b = A[k].astype(np.float64), B[k].astype(np.float64)
        d = a - b
        m = float(np.nanmax(np.abs(b)))
        rep[f"{wl}/{k}"] = dict(shape=list(a.shape), dtype=str(A[k].dtype), max_abs_ref=m,
            max_abs_diff=float(np.nanmax(np.abs(d))), rel_l2=float(np.sqrt(np.nansum(d*d) / max(np.nansum(b*b), 1e-300))),
            rel_sum=float((np.nansum(a) - np.nansum(b)) / (abs(np.nansum(b)) + 1e-300)),
            share_differing=float(np.mean(a != b)), share_gt=float(np.mean(np.abs(d) > 1e-3 * m)))
Path("/home/nd/rest_coflo140/scratch/i5_relative.json").write_text(json.dumps(rep, indent=1))
for k, v in rep.items():
    print("%-46s %-20s max|ref| %.3g maxdiff %.2e relL2 %.2e relsum %+.1e differ %.3f >1e-3max %.5f" % (
        k, v["shape"], v["max_abs_ref"], v["max_abs_diff"], v["rel_l2"], v["rel_sum"], v["share_differing"], v["share_gt"]))
