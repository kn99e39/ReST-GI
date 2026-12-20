"""Compiled ER states of the frozen WL83 learned material compiler for the three WL84 held descriptors.

The WL83 compiler (MLP 10 -> 256^3 -> 64, seed 8301, checkpoint sha256 in results/fnto_compiled83/results/compiler/
train_ER_s8301.json) predicted raw closures for its held populations (results/fnto_compiled83/results/fit/
fit_<set>_L_ER_s8301.npz). The WL84 cases test83_iid_1, test83_iid_0 and test83_hard_1 are rows of those held sets.
This script decodes the stored predictions with the unchanged WL82 decode (cert) and writes the 69-float compiled
states the canonical ER runtime executes. Scene-configuration data step; the framework never imports this file.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/fnto_compiled83"), str(ROOT / "experiments/fnto_compiled82")]
import closure82 as CL  # noqa: E402
import closure83  # noqa: E402,F401
import closure83_dr  # noqa: E402

SEED = 8301
CASES = ("test83_iid_1", "test83_iid_0", "test83_hard_1")


def main(out):
    fitdir = ROOT / "results/fnto_compiled83/results/fit"
    train = json.loads((ROOT / f"results/fnto_compiled83/results/compiler/train_ER_s{SEED}.json").read_text())
    rows = {}
    for case in CASES:
        population, index = case.rsplit("_", 1)
        f = fitdir / f"fit_{population}_L_ER_s{SEED}.npz"
        z = torch.as_tensor(np.load(f)["z"][int(index)][None], dtype=torch.float64)
        p = CL.decode("ER", "cert", z)
        state = closure83_dr.compiled_state("ER", p)[0]
        rows[case] = dict(state=[float(x) for x in state], source=str(f.relative_to(ROOT)).replace("\\", "/"),
                          source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), row=int(index))
    doc = dict(compiler="WL83 ER compiler", seed=SEED, checkpoint_sha256=train.get("checkpoint_sha256"),
               decode="closure82.decode('ER', 'cert')", states=rows)
    Path(out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({k: v["state"][-1] for k, v in rows.items()}))


if __name__ == "__main__":
    main(sys.argv[1])
