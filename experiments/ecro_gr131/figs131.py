"""WL131 reviewer figures (post-run; reads the primary outputs and analysis.json, computes no new evidence).
python figs131.py RESULTS_PRIMARY_DIR ANALYSIS_JSON OUT_DIR"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge
from matplotlib import cm, colors

LADDER = [128, 256, 512]
# fixed categorical order (identity by arm, never by rank)
ARM_COL = {"R0": "#7f7f7f", "R2": "#111111", "R1_SA": "#1f77b4", "R1_A": "#9ecae1", "R3": "#d95f02", "R4": "#7570b3"}
NZ, NPHI = 4, 16
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#dddddd", "grid.linewidth": 0.6, "savefig.dpi": 150})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ hemisphere maps
def hemi(ax, v, norm, cmap, title):
    """64-bin hemisphere in equal-area polar projection: ring iz spans z = cos(theta) in [iz/4, (iz+1)/4], r = sqrt(1 - z)."""
    for iz in range(NZ):
        r_in, r_out = math.sqrt(1 - (iz + 1) / NZ), math.sqrt(1 - iz / NZ)
        for ip in range(NPHI):
            a0 = -180 + ip * 360 / NPHI
            ax.add_patch(Wedge((0, 0), r_out, a0, a0 + 360 / NPHI, width=r_out - r_in,
                               facecolor=cmap(norm(v[iz * NPHI + ip])), edgecolor="white", linewidth=0.4))
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=8)


def fig_hemis(P, out, case, seed):
    f = P / "b1" / f"b1_{case}_E1physical.npz"
    if not f.exists():
        return None
    z = np.load(f)
    D = z["D"].mean(-1)  # [n_eval, 64]  channel-mean physical E1
    arms = [("R0", "R0"), ("R1_SA_512", f"R1_SA_512_s{seed}"), ("R1_A_512", f"R1_A_512_s{seed}"),
            ("R3_512", f"R3_512_s{seed}"), ("R4_512", f"R4_512_s{seed}")]
    errs = {lab: np.abs(z[k].mean(-1) - D).mean(0) for lab, k in arms if k in z.files}
    ref = D.mean(0)
    vmax_e = max(v.max() for v in errs.values())
    n = len(errs)
    fig = plt.figure(figsize=(2.2 * (n + 1) + 1.6, 2.9))
    gs = fig.add_gridspec(1, n + 4, width_ratios=[1, 0.06, 0.35] + [1] * n + [0.06], wspace=0.08)
    axs = [fig.add_subplot(gs[0, 0])] + [fig.add_subplot(gs[0, 3 + i]) for i in range(n)]
    nr = colors.PowerNorm(0.5, 0, ref.max()); ne = colors.PowerNorm(0.5, 0, vmax_e)
    hemi(axs[0], ref, nr, cm.viridis, "dense reference E1\n(mean over receivers)")
    for ax, (lab, v) in zip(axs[1:], errs.items()):
        hemi(ax, v, ne, cm.magma, f"|{lab} - dense|\nmean {v.sum() / ref.sum():.3f} of ref")
    fig.colorbar(cm.ScalarMappable(nr, cm.viridis), cax=fig.add_subplot(gs[0, 1]), label="E1 per bin")
    fig.colorbar(cm.ScalarMappable(ne, cm.magma), cax=fig.add_subplot(gs[0, n + 3]), label="mean |E1 error| per bin (one scale)")
    fig.suptitle(f"{case}: hemisphere (equal-area, centre = normal), seed {seed}, n_eval {D.shape[0]}, sqrt colour scale", fontsize=9)
    name = f"fig03_hemisphere_E1_error_{case}"
    save(fig, out, name)
    return name


# ------------------------------------------------------------------------------------------------ ladders
def fig_ladder(A, out):
    cases = list(A["static"].keys())
    n = len(cases); cols = 5; rows = math.ceil(n / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.6 * rows), squeeze=False)
    for ax, c in zip(axs.ravel(), cases):
        s = A["static"][c]; a = s["arms"]
        for base in ("R1_SA", "R1_A", "R3", "R4"):
            m = [a[f"{base}_{K}"]["total"]["mean"] for K in LADDER]
            e = [2 * (a[f"{base}_{K}"]["total"]["se"] or 0) for K in LADDER]
            if any(v is None for v in m):
                continue
            ax.errorbar(LADDER, m, yerr=e, marker="o", ms=4, lw=1.6, color=ARM_COL[base], label=base, capsize=2)
        ax.axhline(a["R0"]["total_l1"], color=ARM_COL["R0"], ls="--", lw=1.2, label="R0 native")
        vals = [a["R0"]["total_l1"], s["dense_pooled"]] + [a[f"{b}_{K}"]["total"]["mean"] for b in ("R1_SA", "R1_A", "R3", "R4")
                                                           for K in LADDER if a[f"{b}_{K}"]["total"]["mean"] is not None]
        lo, hi = min(v for v in vals if v > 0) * 0.6, max(vals) * 1.6
        ax.axhspan(lo, s["dense_pooled"], color="#eeeeee", label="dense precision", zorder=0)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(lo, hi)
        ax.set_xlim(100, 650); ax.set_xticks(LADDER); ax.set_xticklabels(LADDER); ax.minorticks_off()
        ax.set_title(f"{c} ({s['lineage']}){'' if s['qualified'] else '  NOT QUALIFIED'}", fontsize=9)
        ax.set_xlabel("rays per receiver K"); ax.set_ylabel("total L1 / dense")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    axs.ravel()[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Static E1 error vs budget (seed mean +/- 2 SE, 8 seeds; physical E1)", fontsize=10)
    fig.tight_layout()
    save(fig, out, "fig01_static_error_vs_budget_all_cases")
    return "fig01_static_error_vs_budget_all_cases"


def fig_decomp(A, out):
    cases = list(A["static"].keys())
    arms = ["R1_SA_512", "R1_A_512", "R3_512", "R4_512"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    w = 0.8 / (len(arms) + 1); x = np.arange(len(cases))
    for j, key in enumerate(("missing", "within", "total")):
        ax = axs[j]
        r0 = [A["static"][c]["arms"]["R0"]["missing_share" if key == "missing" else ("within_l1" if key == "within" else "total_l1")] for c in cases]
        ax.bar(x - 0.4 + w / 2, r0, w, color=ARM_COL["R0"], label="R0")
        for i, arm in enumerate(arms):
            v = [A["static"][c]["arms"][arm][key]["mean"] for c in cases]
            ax.bar(x - 0.4 + w * (i + 1.5), v, w, color=ARM_COL[arm.rsplit("_", 1)[0]], label=arm)
        ax.set_xticks(x); ax.set_xticklabels(cases, rotation=30, fontsize=8)
        ax.set_title({"missing": "missing share (D - A) / D", "within": "within-coverage L1 (N - A)", "total": "total L1 (N - D)"}[key])
    axs[0].legend(fontsize=7)
    fig.suptitle("Coverage decomposition at K = 512 (seed mean, physical E1; WL126 definitions)", fontsize=10)
    fig.tight_layout()
    save(fig, out, "fig02_coverage_decomposition_K512")
    return "fig02_coverage_decomposition_K512"


# ------------------------------------------------------------------------------------------------ H2 consumer
def fig_h2(A, out):
    views = list(A["h2sub"]["views"].keys())
    arms = ["R0", "R2", "R1_SA", "R1_A", "R3", "R4"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), sharey=False)
    w = 0.8 / len(arms); x = np.arange(len(views))
    for ax, snd in zip(axs, ("FF", "SS")):
        for i, arm in enumerate(arms):
            m, e = [], []
            for v in views:
                u = A["h2sub"]["views"][v]["units"][f"{snd}/1268101"][arm]
                m.append(u if isinstance(u, float) else u["mean"]); e.append(0 if isinstance(u, float) else 2 * u["se"])
            ax.bar(x - 0.4 + w * (i + 0.5), m, w, yerr=e, color=ARM_COL[arm], label=arm, capsize=1.5)
        for k, v in enumerate(views):
            p = A["h2sub"]["views"][v]["precision"]
            ax.plot([k - 0.42, k + 0.42], [p, p], color="#d62728", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([v + ("" if A["h2sub"]["views"][v]["qualified"] else "\n(not qualified)") for v in views], fontsize=7, rotation=20)
        ax.set_title(f"{snd} sender, C1 seed 1268101: frozen-H2 response error vs held-out half B"); ax.set_ylabel("relative error")
    axs[1].set_yscale("log"); axs[1].set_ylabel("relative error (log)")
    axs[0].legend(fontsize=7, ncol=3)
    fig.suptitle("GR-H3: banks substituted into the unchanged WL126D H2 consumer (seed mean +/- 2 SE; red = target precision A vs B)", fontsize=10)
    fig.tight_layout()
    save(fig, out, "fig04_frozen_H2_consumer_error_by_view")
    return "fig04_frozen_H2_consumer_error_by_view"


# ------------------------------------------------------------------------------------------------ lifecycle
def fig_life(A, out):
    L = A["lifecycle"]["cases"]
    rows = [(c, e, st) for c, v in L.items() for e, sts in v["edits"].items() for st in sts]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(max(8, 0.28 * len(rows)), 3.6))
    x = np.arange(len(rows)); w = 0.22
    for i, (p, col, lab) in enumerate((("r3", ARM_COL["R3"], "R3 rays retraced"), ("p1", ARM_COL["R4"], "R4 pass 1 retraced"), ("p2", "#b3b0d9", "R4 pass 2 retraced"))):
        ax.bar(x + (i - 1) * w, [st["retraced"][p] for _, _, st in rows], w, color=col, label=lab)
    ax.plot(x, [st["D_frac"] for _, _, st in rows], "k.", label="rediscovered receivers / all")
    for k, (_, _, st) in enumerate(rows):
        if not st["exact"]:
            ax.annotate("MISMATCH", (k, 0.95), color="#d62728", fontsize=6, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([f"{c}:{e}:{st['step']}" for c, e, st in rows], rotation=90, fontsize=6)
    ax.set_ylabel("fraction"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    ax.set_title(f"GR-H4 selective lifecycle: {A['lifecycle']['steps']} steps, all selective == fresh bitwise: {A['verdicts']['GR-H4']['all_exact']}")
    fig.tight_layout()
    save(fig, out, "fig05_lifecycle_retrace_fractions_per_step")
    return "fig05_lifecycle_retrace_fractions_per_step"


# ------------------------------------------------------------------------------------------------ economics
def fig_econ(A, out):
    E = {c: e for c, e in A["economics"].items() if not e.get("counts_only")}
    if not E:
        return None
    cases = list(E.keys())
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(cases)); w = 0.27
    parts = [("trace", "#d95f02"), ("alloc", "#fdae6b"), ("discovery", "#7f7f7f"), ("hierarchy", "#cccccc")]
    for j, cand in enumerate(("R3", "R4")):
        bottom = np.zeros(len(cases))
        for p, col in parts:
            v = np.array([E[c][cand]["parts"][p] or 0 for c in cases])
            ax.bar(x + (j - 0.5) * w, v, w, bottom=bottom, color=col, edgecolor="white", linewidth=0.5,
                   label=f"{p}" if j == 0 else None, hatch="//" if cand == "R4" else None)
            bottom += v
    tr = [E[c]["R3"]["t_R1_at_Keq_s"] or np.nan for c in cases]
    tr4 = [E[c]["R4"]["t_R1_at_Keq_s"] or np.nan for c in cases]
    ax.bar(x + 1.5 * w, tr, w * 0.48, color=ARM_COL["R1_SA"], label="R1_SA trace at K_eq(R3)")
    ax.bar(x + 1.5 * w + w * 0.5, tr4, w * 0.48, color=ARM_COL["R1_A"], label="R1_SA trace at K_eq(R4)")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(cases)
    ax.set_ylabel("seconds (uncontended window, n_eval receivers)")
    ax.set_title("GR-H5: candidate time at K = 512 (left R3, hatched R4; stacked parts) vs R1_SA trace time at equal fidelity")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    save(fig, out, "fig06_coupling_economics_time_at_equal_fidelity")
    return "fig06_coupling_economics_time_at_equal_fidelity"


def fig_r4(A, out):
    cases = [c for c in A["static"] if A["static"][c]["lineage"] == "B1-Q"]
    keys = ("candidates", "observed", "refuted", "unobserved", "techniques")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(cases)); w = 0.8 / len(keys)
    pal = ["#bdbdbd", "#7570b3", "#d62728", "#969696", "#1b9e77"]
    for i, k in enumerate(keys):
        v = [A["static"][c]["arms"]["R4_512"]["techniques"][k]["mean"] for c in cases]
        ax.bar(x - 0.4 + w * (i + 0.5), v, w, color=pal[i], label=k)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(cases); ax.legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    ax.set_title("R4 relation-local candidates at K = 512 (seed mean over eval receivers)")
    fig.tight_layout()
    save(fig, out, "fig07_R4_relation_local_techniques")
    return "fig07_R4_relation_local_techniques"


def main():
    P, Aj, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    A = json.loads(Aj.read_text())
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1310001
    made = [fig_ladder(A, out), fig_decomp(A, out), fig_h2(A, out), fig_life(A, out), fig_econ(A, out), fig_r4(A, out)]
    for c in [c for c in A["static"] if A["static"][c]["lineage"] == "B1-Q"]:
        made.append(fig_hemis(P, out, c, seed))
    print(json.dumps([m for m in made if m]))


if __name__ == "__main__":
    main()
