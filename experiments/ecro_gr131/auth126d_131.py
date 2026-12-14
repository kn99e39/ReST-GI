"""WL131 Stage A authentication of the frozen WL126D H2 consumer on LabServer69 (Mitsuba 3.8 / Dr.Jit 1.3.1).

Rebuilds, per Stage D view, the cohort, the C0 group, the dense (half A) and native couplings and the frozen C1 chain
(render126d.build), evaluates every D arm (render126d.Chain.run) and the physical half-A / half-B tables
(Chain.physical), and records their differences from the stored local-5080 (Mitsuba 3.5.1) Stage D tables
(results/dft126d/stageD/tables/{view}.npz). No arm is re-trained; no frozen file is modified. Readouts / images are not
rendered (WL131 evaluates the cohort tables only).
python auth126d_131.py OUT.json [VIEW ...]
"""
import env131  # noqa: F401  (must be first)
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import render126d as R

REPO = Path(env131.REPO)
STAGED = REPO / "results" / "dft126d" / "stageD"


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-30))


def main():
    out_path = Path(sys.argv[1]).resolve()
    os.chdir(REPO)                      # the WL126D protocol stores repository-relative paths
    full = json.loads((REPO / "experiments" / "ecro_dft126d" / "protocol126D.json").read_text())
    proto = full["stageD"]
    c0p = dict(full["stageC0"], dev_banks=0)
    c0_root = REPO / full["stageC1"]["c0_root"]
    specs = proto["views"]
    order = [s["view"] for s in specs]
    want = sys.argv[2:] or order
    env131.configure()
    env131.record_digest_mismatch()
    res = dict(env=env131.device(), views={}, digest_log=env131.DIGEST_LOG)
    cache = {}
    for s in specs:
        if s["view"] not in want:
            continue
        t0 = time.time()
        ix = order.index(s["view"])
        E = R.build(s, c0p, c0_root, cache, None)
        co, g, ch = E["co"], E["g"], E["ch"]
        er = s["family"] == "er"
        v = None if er else dict(R.registry()[s["registry"]])
        cfg = R.view_light(s, g, v)
        kind = "light" if er else "sss"
        cfgd = {"lights": cfg}
        x, atoms = ch.inputs(kind, cfgd)
        seed = proto["physical_seed_base"] + ix * 104729
        halves, TP, subP = ch.physical(kind, cfgd, seed, c0p["sss_draws"])
        Tarm, deliver = ch.run(x)
        stored = np.load(STAGED / "tables" / f"{s['view']}.npz")
        assert np.array_equal(stored["recv"], co.recv) and np.array_equal(stored["patches"], co.patches)
        tp = torch.stack(TP).cpu().numpy()
        row = dict(contracts={k: (v_ if isinstance(v_, (bool, float, int)) else str(v_)) for k, v_ in E["contracts"].items()},
                   TP_rel_l1_vs_stored=[rel(tp[h], stored["TP"][h]) for h in (0, 1)],
                   TP_precision_halfA_vs_B=rel(tp[0], tp[1]),
                   stored_precision_halfA_vs_B=rel(stored["TP"][0], stored["TP"][1]),
                   arms={})
        for k, T in Tarm.items():
            Tn = T.cpu().numpy()
            row["arms"][k] = dict(rel_l1_vs_stored=rel(Tn, stored[f"T|{k}"]),
                                  err_vs_TB=rel(Tn, tp[1]), stored_err_vs_stored_TB=rel(stored[f"T|{k}"], stored["TP"][1]))
        row["seconds"] = time.time() - t0
        res["views"][s["view"]] = row
        print(s["view"], json.dumps(row), flush=True)
        out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
