"""WL117 Amendment QC reviewer figure: raw timing distributions of the RAW-overhead campaign (A0, A1, B; per-block paired differences).
python figs_qc.py OUTDIR   -> OUTDIR/amendQC_raw_overhead_lr3_640x360_1spp.png
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

import common_r117 as C  # noqa: E402


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = json.loads((C.OUT / "amend_qc" / "rawqc_lr3.json").read_text(encoding="utf-8"))
    a = json.loads((C.OUT / "amend_qc" / "analysis_qc.json").read_text(encoding="utf-8"))["task_B"]
    mb = [b for b in r["blocks"] if b["phase"] == "measured"]
    X = {lab: np.array([b[lab] for b in mb]) for lab in ("A0", "A1", "B")}
    col = {"A0": "#7a7a7a", "A1": "#b0b0b0", "B": "#2b6cb0"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    bins = np.linspace(min(v.min() for v in X.values()), max(v.max() for v in X.values()), 40)
    for lab, v in X.items():
        axs[0].hist(v, bins=bins, histtype="step", lw=1.6, color=col[lab], label=f"{lab} (median {np.median(v):.4f} ms)")
    axs[0].set_xlabel("synchronized complete-frame wall time (ms)")
    axs[0].set_ylabel("measured blocks")
    axs[0].legend(fontsize=8)
    axs[0].set_title("LR3 640 x 360, 1 spp: raw distributions (120 blocks)", fontsize=9)
    idx = np.arange(len(mb))
    for lab, v in X.items():
        axs[1].plot(idx, v, ".", ms=4, color=col[lab], label=lab)
    axs[1].set_xlabel("measured block (execution order)")
    axs[1].set_ylabel("ms")
    axs[1].legend(fontsize=8)
    axs[1].set_title("per block (orders balanced, shuffled)", fontsize=9)
    axs[2].hist(X["A1"] - X["A0"], bins=30, histtype="step", lw=1.6, color=col["A1"], label="A1 - A0 (same native work)")
    axs[2].hist(X["B"] - X["A0"], bins=30, histtype="step", lw=1.6, color=col["B"], label="B - A0 (integrated RAW - native)")
    axs[2].axvline(0, color="#333", lw=0.8)
    axs[2].set_xlabel("paired difference within a block (ms)")
    axs[2].legend(fontsize=8)
    aa, ov = a["AA"], a["overhead"]
    axs[2].set_title(f"A/A {aa['ratio']:.4f} [{aa['ci95_block'][0]:.3f}, {aa['ci95_block'][1]:.3f}]; "
                     f"B/A0 {ov['ratio']:.4f} [{ov['ci95_block'][0]:.3f}, {ov['ci95_block'][1]:.3f}]", fontsize=9)
    fig.tight_layout()
    Path(out).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out) / "amendQC_raw_overhead_lr3_640x360_1spp.png", dpi=130)
    print("FIGQC_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
