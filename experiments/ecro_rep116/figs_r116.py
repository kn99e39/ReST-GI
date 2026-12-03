"""WL116 reviewer figures and tables (descriptive; reads Stage B / E summaries, analysis.json, timing, vis npz).

python figs_r116.py OUTDIR      -> OUTDIR/*.png, OUTDIR/tables.md
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import common_r116 as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"R0": "#888888", "R3C": "#d1495b", "R3U": "#c05299", "M": "#edae49", "U": "#2e86ab", "G": "#3a7d44", "T": "#6a4c93",
       "D": "#b5838d"}
LABEL = {"U": "U (WL115)", "G": "G = U + direct-light relation", "T": "T = G + ECRO R1 relation", "D": "D = G + deranged R1",
         "M": "M-fixed (WL114)", "R3C": "R3C", "R3U": "R3U", "R0": "R0 raw"}


def tonemap(x, exposure):
    y = np.clip(np.asarray(x, np.float64).transpose(1, 2, 0) * exposure, 0, None)
    y = y / (1 + y)
    return np.clip(y ** (1 / 2.2), 0, 1)


def lum(x):
    return np.tensordot(C.LUMA, np.asarray(x, np.float64), 1)


def read(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def interval(ax, d, x, color, w=0.6, label=None):
    if not d or d.get("gm") is None:
        return
    ks = sorted(d["per_realization"], key=lambda k: int(k))
    vals = [d["per_realization"][k] for k in ks]
    ax.scatter([x] * len(vals), vals, s=10, color=color, zorder=3, label=label)
    ax.plot([x - w / 2, x + w / 2], [d["gm"], d["gm"]], color=color, lw=2)
    ax.plot([x, x], [d["lo95"], d["hi95"]], color=color, lw=1)


def fig_stageB(out):
    for sc in ("sss", "lr3"):
        R = read(C.OUT / "stageB" / f"stageB_{sc}_summary.json")
        if R is None:
            continue
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
        comps = ("high", "e2h", "low", "e1")
        descs = ("R1", "R1D", "edir")
        for j, st in enumerate(("S0", "seam_cell")):
            ax = axs[j]
            for i, k in enumerate(descs):
                vals = [R["auc"].get(f"{k}|{c}|0.1|{st}", {}).get("auc") or np.nan for c in comps]
                ax.bar(np.arange(len(comps)) + (i - 1) * 0.26, vals, 0.26, label=k, color=("#6a4c93", "#b5838d", "#3a7d44")[i])
            ax.axhline(0.5, color="k", lw=0.8)
            ax.set_ylim(0.4, 1.0)
            ax.set_xticks(range(len(comps)), comps)
            ax.set_title(f"{sc.upper()} Stage B: AUC of |d mu_X| for a true > 0.1 log change, pairs {st}", fontsize=9)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"stageB_auc_{sc}.png", dpi=110)
        plt.close(fig)


def fig_stageE(out):
    rows = []
    for name, f in (("first candidate", "devan_sss_eval_dev_c1.json"), ("refined", "devan_sss_eval_dev2.json")):
        R = read(C.OUT / "stageE" / f)
        if R:
            rows.append((name, R))
    if not rows:
        return
    rois = ("primary", "transport_boundary", "material_boundary", "texture_boundary", "cls_car_seam", "silhouette")
    fig, axs = plt.subplots(1, len(rows), figsize=(7 * len(rows), 3.8), squeeze=False)
    for j, (name, R) in enumerate(rows):
        ax = axs[0, j]
        arms = sorted({k.split("|")[0] for k in R["vs_U"]})
        for i, a in enumerate(arms):
            vals = [R["vs_U"].get(f"{a}|total|{r}", {}).get("mse_ratio", np.nan) for r in rois]
            ax.bar(np.arange(len(rois)) + (i - len(arms) / 2 + 0.5) * 0.8 / len(arms), vals, 0.8 / len(arms), label=a)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xticks(range(len(rois)), [r.replace("cls_", "") for r in rois], rotation=20, fontsize=7)
        ax.set_title(f"Stage E {name}: MSE ratio vs U_r0 (11 development views, 4 spp, realization 0)", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "stageE_development.png", dpi=110)
    plt.close(fig)


def fig_realizations(out, an):
    for sc, key, sfx in (("sss", "sss", ""), ("lr3", "lr3", "_LR3")):
        A = an.get(key)
        if not A:
            continue
        pairs = ("T/U", "G/U", "D/U", "T/G", "T/D")
        rois = ("primary", "transport_boundary", "transport_boundary|high", "transport_boundary|low", "texture_boundary")
        fig, axs = plt.subplots(1, len(rois), figsize=(4 * len(rois), 3.6), sharey=True)
        for j, roi in enumerate(rois):
            ax = axs[j]
            for i, p in enumerate(pairs):
                interval(ax, A.get(f"{p}|{roi}"), i, ("#6a4c93", "#3a7d44", "#b5838d", "#2e86ab", "#d1495b")[i])
            ax.axhline(1, color="k", lw=0.8)
            ax.axhline(0.9, color="k", lw=0.6, ls=":")
            ax.set_xticks(range(len(pairs)), pairs, fontsize=8)
            ax.set_title(f"{sc.upper()} {roi} (MSE ratio)", fontsize=9)
        fig.suptitle("per training realization (dots), GM (bar) and t 95 % interval, 4 spp", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"per_realization_{sc}.png", dpi=110)
        plt.close(fig)


def fig_maps(out):
    for p in sorted((C.OUT / "vis").glob("*.npz")):
        z = np.load(p)
        ref = z["ref_total"]
        exp = 0.5 / max(float(np.percentile(lum(ref), 90)), 1e-6)
        arms = [a for a in ("U", "G", "T", "D", "M") if f"{a}|mean" in z.files]
        n = 2 + len(arms)
        fig, axs = plt.subplots(3, n, figsize=(2.6 * n, 8))
        axs[0, 0].imshow(tonemap(ref, exp))
        axs[0, 0].set_title("T_ECRO reference", fontsize=8)
        inp = z["input4"]
        axs[0, 1].imshow(tonemap(inp[0:3] + inp[3:6] + inp[6:9], exp))
        axs[0, 1].set_title("4 spp input", fontsize=8)
        lref = lum(ref)
        vmax = float(np.percentile(np.abs(lref), 95)) * 0.15 + 1e-6
        for i, a in enumerate(arms):
            axs[0, 2 + i].imshow(tonemap(z[f"{a}|mean"], exp))
            axs[0, 2 + i].set_title(f"{a}_r0 mean (8 frames)", fontsize=8)
            axs[1, 2 + i].imshow(lum(z[f"{a}|mean"]) - lref, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            axs[1, 2 + i].set_title(f"{a} bias (mean - ref)", fontsize=8)
            axs[2, 2 + i].imshow(lum(z[f"{a}|std"]), cmap="magma", vmin=0, vmax=vmax * 2)
            axs[2, 2 + i].set_title(f"{a} std over frames", fontsize=8)
        axs[1, 0].imshow(z["tb"], cmap="gray")
        axs[1, 0].set_title("transport_boundary ROI", fontsize=8)
        axs[1, 1].imshow(z["mu_R1"], cmap="viridis")
        axs[1, 1].set_title("mu of log R1 (ECRO)", fontsize=8)
        axs[2, 0].imshow(z["logA_R1_d2_right"], cmap="gray_r", vmin=-5, vmax=0)
        axs[2, 0].set_title("logA R1, d = 2 right tap", fontsize=8)
        axs[2, 1].imshow(z["logA_edir_d2_right"], cmap="gray_r", vmin=-5, vmax=0)
        axs[2, 1].set_title("logA edir, d = 2 right tap", fontsize=8)
        for ax in axs.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(out / f"maps_{p.stem}.png", dpi=90)
        plt.close(fig)
        if "T|beta" in z.files:
            b = z["T|beta"]
            names = [f"{rel} p{ps + 1} {c}" for rel in ("edir", "R1") for ps in range(3) for c in ("LOW", "HIGH")]
            fig, axs = plt.subplots(2, 6, figsize=(16, 5.6))
            for i in range(min(12, b.shape[0])):
                ax = axs[i // 6, i % 6]
                ax.imshow(b[i], cmap="inferno", vmin=0, vmax=float(np.percentile(b, 99)) + 1e-6)
                ax.set_title(f"beta {names[i]}", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.tight_layout()
            fig.savefig(out / f"beta_{p.stem}.png", dpi=90)
            plt.close(fig)
        if "T|kernels" in z.files and "U|kernels" in z.files:
            kU, kT = z["U|kernels"], z["T|kernels"]
            P = kU.shape[0]
            fig, axs = plt.subplots(P, 5, figsize=(12, 2.5 * P), squeeze=False)
            r = kU.shape[-1] // 2
            for i, (y, x) in enumerate(z["kernel_pixels"]):
                crop = lum(ref)[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
                axs[i, 0].imshow(crop, cmap="gray")
                axs[i, 0].set_title(f"ref around ({y},{x})", fontsize=8)
                for j, (k, nm) in enumerate(((kU[i, 0], "U LOW"), (kT[i, 0], "T LOW"), (kU[i, 1], "U HIGH"), (kT[i, 1], "T HIGH"))):
                    axs[i, 1 + j].imshow(k, cmap="viridis", vmin=0, vmax=float(max(kU[i].max(), kT[i].max())))
                    axs[i, 1 + j].set_title(f"{nm} composed kernel", fontsize=8)
                for ax in axs[i]:
                    ax.set_xticks([])
                    ax.set_yticks([])
            fig.tight_layout()
            fig.savefig(out / f"kernels_{p.stem}.png", dpi=90)
            plt.close(fig)


def fig_seams(out):
    for p in sorted((C.OUT / "stageB").glob("sss_*_maps.npz"))[:1]:
        z = np.load(p)
        fig, axs = plt.subplots(1, 4, figsize=(15, 4))
        cell = z["cell"]
        seam = np.zeros_like(cell, bool)
        seam[:, 1:] |= cell[:, 1:] != cell[:, :-1]
        seam[1:, :] |= cell[1:, :] != cell[:-1, :]
        g = np.zeros_like(z["logT_e2h"])
        g[:, 1:] = np.abs(np.diff(z["logT_e2h"], axis=1))
        h = np.zeros_like(z["mu_R1"])
        h[:, 1:] = np.abs(np.diff(z["mu_R1"], axis=1))
        for ax, im, t, cm in zip(axs, (z["logT_e2h"], seam, g, h), ("reference log E2+HIGH", "CAR cell seams (centre sub-sample)",
                                                                  "|d log E2+HIGH| (x)", "|d mu R1| (x)"), ("viridis", "gray", "magma", "magma")):
            ax.imshow(im, cmap=cm, vmax=None if cm != "magma" else 0.3)
            ax.set_title(t, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{p.stem}: true transport changes vs representation seams (development view)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "seams_vs_transport.png", dpi=100)
        plt.close(fig)


def fig_runtime(out, an):
    c = an.get("cost") or {}
    rows = []
    if c.get("sss"):
        rows.append(("SSS 512x512", c["sss"]["components"]))
    for k, v in (c.get("lr3") or {}).items():
        rows.append((f"LR3 {k}", v["components"]))
    if not rows:
        return
    fig, axs = plt.subplots(1, len(rows), figsize=(4.5 * len(rows), 3.8), squeeze=False)
    for j, (name, comp) in enumerate(rows):
        ax = axs[0, j]
        for i, (lab, parts) in enumerate((("U", ("guides_U", "recon_U")), ("G", ("guides_G", "recon_G")), ("T", ("guides_T", "recon_T")))):
            bottom = 0
            for k, colr in zip(parts, ("#86c3dd", "#2e86ab")):
                v = comp.get(k, {}).get("median_ms", 0)
                ax.bar(i, v, bottom=bottom, color=colr)
                bottom += v
            ax.text(i, bottom, f"{bottom:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(3), ("U", "G", "T"))
        ax.set_ylabel("ms (median)")
        ax.set_title(f"{name}: guide pass (light) + reconstruction (dark)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "runtime_breakdown.png", dpi=110)
    plt.close(fig)


def tables(an, verdict, out):
    L = ["# WL116 tables", "", "## Verdicts", "", "| question | disposition |", "|---|---|"]
    for k, v in verdict.items():
        L.append(f"| {k} | {v} |")
    for sc in ("sss", "lr3"):
        A = an.get(sc)
        if not A:
            continue
        L += ["", f"## {sc.upper()}: paired training-level MSE ratios at 4 spp (qualified decision views)", "",
              "| comparison | ROI | MSE ratio | 95 % | per realization |", "|---|---|---|---|---|"]
        for k, d in A.items():
            if d and d.get("gm") is not None:
                pr = ", ".join(f"{d['per_realization'][r]:.3f}" for r in sorted(d["per_realization"], key=int))
                pair, roi = k.split("|", 1)
                L.append(f"| {pair} | {roi} | {d['gm']:.3f} | [{d['lo95']:.3f}, {d['hi95']:.3f}] | {pr} |")
    for key in ("sss_tables", "lr3_tables"):
        T = an.get(key)
        if not T:
            continue
        for roi, tab in T.items():
            L += ["", f"## {key}: GM relative RMSE ({roi}; realization mean)", ""]
            if isinstance(tab, dict):
                spps = sorted({s for row in tab.values() for s in row}, key=lambda s: int(s))
                L.append("| arm | " + " | ".join(f"{s} spp" for s in spps) + " |")
                L.append("|---|" + "---|" * len(spps))
                for arm, row in tab.items():
                    L.append(f"| {arm} | " + " | ".join(f"{row[s]:.4f}" if row.get(s) is not None else "-" for s in spps) + " |")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    an = read(C.OUT / "analysis" / "analysis.json") or {}
    verdict = read(C.OUT / "analysis" / "verdict.json") or {}
    done = []
    for f in (lambda: fig_stageB(out), lambda: fig_stageE(out), lambda: fig_realizations(out, an), lambda: fig_maps(out),
              lambda: fig_seams(out), lambda: fig_runtime(out, an), lambda: tables(an, verdict, out)):
        try:
            f()
            done.append("ok")
        except Exception as e:                                # a missing input skips its figure only
            done.append(f"skip: {type(e).__name__}: {e}")
    print("FIGS_DONE", sorted(p.name for p in out.glob("*")), done, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
