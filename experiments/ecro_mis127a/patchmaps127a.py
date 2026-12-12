"""WL127A reviewer illustration, written after the phase-B result: not evidence and not part of the frozen protocol.

For each scene's probe validation items (4 files x 4 lights, the qualified phase-A predictor halves x the frozen scale) and
each final probe checkpoint (A0 = nee, A1 = mis; seeds 10202 / 10203), it stores per-patch outgoing energy summed over the
64 direction bins, per RGB channel, for:
  target halves h0 (f2 + fhF) and h1 (f2b + fhFb), split into Single Flight and Global;
  the checkpoint's Single Flight and Global prediction, divided by k as in eval118d.
The model, geometry state and apply() are eval118d's (load_model, geostate, input_state), run on the CPU so the shared GPU
stays free. Patch centres, normals and areas come from geometry.npz, for a patch-centre splat figure.

    python patchmaps127a.py EXPERIMENTS_DIR RESULTS_ROOT SCENE OUT_NPZ
EXPERIMENTS_DIR = the frozen WL127 experiments tree (holds ecro_learn118d, ecro_stab118c, ecro_lr3_102, ...).
"""
import sys
from pathlib import Path

import numpy as np
import torch


def main(exp, root, scene, out):
    exp, root = Path(exp), Path(root)
    for sub in ("ecro86", "ecro_lr3_114c", "ecro_lr3_102", "ecro_stab118c", "ecro_learn118d"):
        sys.path.insert(0, str(exp/sub))
    import train102
    train102.DEV = torch.device("cpu")          # before train118c / eval118d bind DEV at import
    import eval118d as E
    assert str(E.DEV) == "cpu", E.DEV
    torch.set_num_threads(6)
    data = root/scene/"probe"
    gs, rows = E.T.geostate(data/"mis"); gin = E.T.input_state(gs)
    geo = np.load(data/"mis"/"geometry.npz")
    files = {arm: sorted((data/arm/"val").glob("g*.npz")) for arm in ("nee", "mis")}
    store = dict(pc=geo["pc"], pn=geo["pn"], parea=geo["parea"], pobj=geo["pobj"])
    for arm in ("nee", "mis"):
        h = {k: [] for k in ("h0_single", "h0_global", "h1_single", "h1_global")}
        names = []
        for f in files[arm]:
            z = np.load(f)
            h["h0_single"].append(z["f2"].sum(2)); h["h0_global"].append(z["fhF"].sum(2))
            h["h1_single"].append(z["f2b"].sum(2)); h["h1_global"].append(z["fhFb"].sum(2))
            names.append(f.name)
        for k, v in h.items():
            store[f"{arm}_{k}"] = np.concatenate(v, 0).astype(np.float32)        # (16, N, 3)
        store[f"{arm}_files"] = np.array(names)
    for arm in ("nee", "mis"):
        for seed in (10202, 10203):
            run = data/"runs"/f"{arm}_{seed}"
            model, meta, step = E.load_model(run, rows)
            with torch.no_grad():
                f = E.TR.factors(model, gin, meta["arm"])
                single, glob = [], []
                for p in files[arm]:
                    s = torch.as_tensor(np.load(p)["s"])
                    single.append((model.apply(f, gs, s, use_global=False) / meta["k"]).sum(2).numpy())
                    glob.append((model.apply(f, gs, s, use_single=False) / meta["k"]).sum(2).numpy())
            store[f"{arm}_{seed}_pred_single"] = np.concatenate(single, 0).astype(np.float32)
            store[f"{arm}_{seed}_pred_global"] = np.concatenate(glob, 0).astype(np.float32)
            print("MAP", scene, arm, seed, "step", step, "pred/target",
                  float(store[f"{arm}_{seed}_pred_single"].sum() + store[f"{arm}_{seed}_pred_global"].sum())
                  / float(0.5 * sum(store[f"{arm}_{k}"].sum() for k in ("h0_single", "h0_global", "h1_single", "h1_global"))),
                  flush=True)
            del model, f
    np.savez_compressed(out, **store)
    print("MAP_DONE", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
