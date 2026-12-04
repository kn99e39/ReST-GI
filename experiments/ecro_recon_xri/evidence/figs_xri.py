"""XRI reviewer figure (descriptive; after the evidence run): raw RAW-timing distributions of the T1 (LR3 640 x 360) and T2 (SSS 512 x 512)
campaigns, labels A0 / A1 (Main native), Q (qualified pipe_r117 RAW), B (public ReconPipeline RAW), with the block-bootstrap ratios.
python figs_xri.py --root C:/Projects/recon_xri/out   -> <root>/analysis/xri_raw_timing.png
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = Path(root)
    an = json.loads((R / "analysis" / "analysis_xri.json").read_text(encoding="utf-8"))["T_timing"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (scene, run, title) in zip(axs, (("lr3", "t1_lr3", "T1 LR3 640x360, 1 spp (1.05 contract)"),
                                             ("sss", "t2_sss", "T2 SSS 512x512, 1 spp (descriptive)"))):
        p = R / run / f"rawqc_{scene}.json"
        if not p.exists():
            ax.set_title(title + ": not executed")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        mb = [b for b in r["blocks"] if b["phase"] == "measured"]
        labs = ("A0", "A1", "Q", "B")
        data = [np.array([b[k] for b in mb]) for k in labs]
        names = ["A0 native", "A1 native", "Q qualified", "B public"]
        try:
            ax.boxplot(data, tick_labels=names, showfliers=True, whis=(5, 95))      # matplotlib >= 3.9
        except TypeError:
            ax.boxplot(data, labels=names, showfliers=True, whis=(5, 95))
        a = an[scene]
        txt = (f"B/A0 {a['public_over_native']['ratio']:.4f} [{a['public_over_native']['ci95'][0]:.3f}, {a['public_over_native']['ci95'][1]:.3f}]\n"
               f"A1/A0 {a['AA']['ratio']:.4f} [{a['AA']['ci95'][0]:.3f}, {a['AA']['ci95'][1]:.3f}]\n"
               f"B/Q {a['public_over_qualified_class']['ratio']:.4f} [{a['public_over_qualified_class']['ci95'][0]:.3f}, {a['public_over_qualified_class']['ci95'][1]:.3f}]\n"
               f"valid {r['valid']}")
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8, family="monospace")
        ax.set_ylabel("synchronized complete-call wall time (ms)")
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out = R / "analysis" / "xri_raw_timing.png"
    fig.savefig(out, dpi=130)
    print("FIG", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    main(ap.parse_args().root)
