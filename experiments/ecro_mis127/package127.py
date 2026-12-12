"""WL127 reviewer package (presentation only, post hoc; no decision reads it).

Reads the pilot evidence copied from LabServer69 (results/mis127/results, gitignored) and the post hoc camera readouts of
viz127.py (results/mis127/viz), and writes evaluation/127/: figures, index.html, its PDF (Edge headless, one figure per
page) and manifest.json (sha256 of every file).

usage: python experiments/ecro_mis127/package127.py
"""

import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results/mis127/results"
VIZ = REPO / "results/mis127/viz"
E = REPO / "evaluation/127"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
SCENE = {"bmw": "BMW27 (Smooth NoGlass)", "lr3": "LR3"}
FILE = {"bmw": "bmw27", "lr3": "lr3"}
PANELS = ("0", "5")
VIEWS = {"bmw": (0, 2, 3), "lr3": (0,)}
COMPONENTS = (("whole", "whole table"), ("single", "Single Flight"), ("global", "Global"))
NEE, MIS, PRED = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CAP = 0.35
BIN = 4
COMMITS = "protocol c17262c6, qualification fix 24dd0fa9, implementation freeze 6e0ad0be"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 110, "savefig.dpi": 150})


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load():
    return {s: json.loads((RAW / s / "pilot.json").read_text()) for s in SCENE}


def groups():
    return [(s, p) for s in SCENE for p in PANELS]


def glabel(s, p):
    return f"{SCENE[s].split(' ')[0]}\npanel {p}"


def bars(ax, values, colors, labels, width=.36, fmt="{:.2f}", text=True, fs=8):
    x = np.arange(len(groups()))
    n = len(values)
    for i, (v, c, lab) in enumerate(zip(values, colors, labels)):
        pos = x + (i - (n - 1) / 2) * width
        ax.bar(pos, v, width * .92, color=c, label=lab, edgecolor="white", linewidth=1)
        if text:
            for xx, vv in zip(pos, v):
                ax.annotate(fmt.format(vv), (xx, vv), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=fs, color=INK)
    ax.set_xticks(x, [glabel(*g) for g in groups()])
    ax.grid(axis="x", visible=False)


def fig_precision(P, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (c, name) in zip(axs, COMPONENTS):
        v = [P[s]["panels"][p]["split_rel_l1"][c] for s, p in groups()]
        bars(ax, [v], [PRED], ["predictor"], width=.6, fmt="{:.3f}")
        ax.axhline(CAP, color=INK, lw=1.2, ls="--")
        ax.annotate("frozen cap 0.35", (2.5, CAP), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
                    color=INK)
        ax.set_title(name + (" (decides eligibility)" if c == "whole" else " (labels a component unresolved)"),
                     fontsize=11, color=INK)
    axs[0].set_ylabel("relative L1, half A vs half B")
    fig.suptitle("Predictor precision: two independent 512-proposal Balance MIS tables per pilot light", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_noise(P, out):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.4))
    for j, (c, name) in enumerate(COMPONENTS):
        l1 = [[P[s]["panels"][p][a]["components"][c]["replica_rel_l1"] for s, p in groups()] for a in ("nee", "mis")]
        var = [[P[s]["panels"][p][a]["components"][c]["replica_squared_variance_norm"] for s, p in groups()]
               for a in ("nee", "mis")]
        bars(axs[0, j], l1, [NEE, MIS], ["NEE (A0)", "Balance MIS (A1)"])
        bars(axs[1, j], var, [NEE, MIS], ["NEE (A0)", "Balance MIS (A1)"], fmt="{:.2g}", fs=7.5)
        axs[1, j].set_yscale("log")
        axs[0, j].set_title(name, fontsize=11, color=INK)
    axs[0, 0].set_ylabel("relative L1 between\ntwo 64-proposal replicas")
    axs[1, 0].set_ylabel("per-slot variance over 4 replicas\n/ squared predictor energy (log)")
    axs[0, 0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Training-target noise at 64 proposals per slot: NEE (A0) vs Balance MIS (A1), same rays and accepted counts",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_extreme(P, out):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(groups()))
    for i, (a, col, lab) in enumerate((("nee", NEE, "NEE (A0)"), ("mis", MIS, "Balance MIS (A1)"))):
        for k, (s, p) in enumerate(groups()):
            v = P[s]["panels"][p][a]["max_sample_share"]
            ax.scatter(np.full(len(v), x[k] + (i - .5) * .3), v, s=40, color=col, edgecolor="white", linewidth=1.2,
                       label=lab if k == 0 else None, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x, [glabel(*g) for g in groups()])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("largest single-sample contribution\n/ whole-table total (log)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Extreme sample contribution per 64-proposal replica (4 replicas per arm)", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_concentration(P, out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key, ref, title in ((axs[0], "replica_top_0p1pct_slot_share", "reference_top_0p1pct_slot_share",
                                 "energy share of the top 0.1 % slots"),
                                (axs[1], "zero_slot_fraction", "reference_zero_slot_fraction", "fraction of zero slots")):
        pred = [P[s]["panels"][p]["mis"]["components"]["whole"][ref] for s, p in groups()]
        arm = [[float(np.mean(np.atleast_1d(P[s]["panels"][p][a]["components"]["whole"][key]))) for s, p in groups()]
               for a in ("nee", "mis")]
        bars(ax, [pred, *arm], [PRED, NEE, MIS], ["predictor (2 × 512 Balance MIS)", "NEE 64 (A0)", "Balance MIS 64 (A1)"],
             width=.26, fmt="{:.3f}", fs=7.5)
        ax.set_title(title + " (whole table)", fontsize=11, color=INK)
    axs[0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Concentration and support: predictor vs 64-proposal training targets (replica mean)", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_own(P, out):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    spec = ((0, 0, "own", "common_gamma", "γ*, OWN's own denominator (from the target)"),
            (0, 1, "own", "unit_vs_zero", "OWN loss at scale 1 / loss at zero (log)"),
            (1, 0, "independent_denominator", "common_gamma", "γ*, denominator from the independent predictor"),
            (1, 1, "independent_denominator", "unit_vs_zero", "loss at scale 1 / at zero, independent denominator (log)"))
    x = np.arange(len(groups()))
    for r, c, which, key, title in spec:
        ax = axs[r, c]
        for i, (a, col, lab) in enumerate((("nee", NEE, "NEE (A0)"), ("mis", MIS, "Balance MIS (A1)"))):
            for k, (s, p) in enumerate(groups()):
                v = [l[which][key] for l in P[s]["panels"][p][a]["losses"]]
                ax.scatter(np.full(len(v), x[k] + (i - .5) * .3), v, s=40, color=col, edgecolor="white", linewidth=1.2,
                           label=lab if k == 0 else None, zorder=3)
        ax.axhline(1, color=INK, lw=1, ls="--")
        if key == "unit_vs_zero":
            ax.set_yscale("log")
        ax.set_xticks(x, [glabel(*g) for g in groups()])
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=10.5, color=INK)
    axs[0, 0].legend(loc="center left", fontsize=9)
    fig.suptitle("OWN scale diagnostics: pooled 2 × 512 Balance MIS predictor against each 64-proposal target "
                 "(BMW27: predictor above the precision cap, unresolved)", fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_physical(P, out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    names = (("native_mixture", "scene\nmixture"), ("nee", "NEE"), ("bsdf", "BSDF\nonly"))
    for ax, s in zip(axs, SCENE):
        g = P[s]["integral"]
        ref = np.asarray(g["estimates"]["mis"]["mean"])
        rse = np.asarray(g["estimates"]["mis"]["se"])
        for j, (c, cname) in enumerate(COMPONENTS):
            for i, (k, kname) in enumerate(names):
                m = g["estimates"][k]["mean"][j] / ref[j]
                se = np.hypot(g["estimates"][k]["se"][j], rse[j]) / ref[j]
                allowed = g["comparison"][k]["allowed"][j] / ref[j]
                xx = j * 4 + i
                ax.add_patch(plt.Rectangle((xx - .3, 1 - allowed), .6, 2 * allowed, color=GRID, zorder=1))
                resolved = g["comparison"][k]["resolved"]
                ax.errorbar(xx, m, yerr=se, fmt="o", color=INK if resolved else INK2, mfc=INK if resolved else "white",
                            ms=7, capsize=3, zorder=3)
            ax.annotate(cname, (j * 4 + 1, 0), xycoords=("data", "axes fraction"), xytext=(0, -38),
                        textcoords="offset points", ha="center", fontsize=10, color=INK)
        ax.axhline(1, color=MIS, lw=1.5)
        ax.set_xticks([j * 4 + i for j in range(3) for i in range(3)], [n for _ in range(3) for _, n in names], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-.8, 10.8)
        ax.set_title(f"{SCENE[s]}: physical integral {'PASS' if g['passed'] else 'FAIL'}", fontsize=11, color=INK)
        ax.set_ylabel("estimate / Balance MIS estimate")
    fig.suptitle("Physical integral agreement on 2,048 fixed slots, panel 0 (8 replicas × 1,024 proposals per estimator)",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.subplots_adjust(bottom=.2)
    fig.savefig(out)
    plt.close(fig)


# ---------- camera readouts ----------

def block(im):
    h, w = im.shape[0] // BIN * BIN, im.shape[1] // BIN * BIN
    return im[:h, :w].reshape(h // BIN, BIN, w // BIN, BIN, -1).mean((1, 3))


def lum(im):
    return im @ np.array([.2126, .7152, .0722])


def readouts(path):
    z = np.load(path)
    phys = z["physical"].astype(np.float64)          # (2, 4, H, W, 3): e0, e1, e2, HIGH
    out = dict(physical_full=phys.mean(0).sum(0), physical_high=phys[:, 3].mean(0), physical_high_a=phys[0, 3],
               physical_high_b=phys[1, 3])
    for src in ("predictor_pooled", "predictor_half0", "predictor_half1", "nee64", "mis64"):
        s, g = (z[f"{src}_{part}"][2].astype(np.float64) for part in ("single", "global"))
        out[f"{src}_single"], out[f"{src}_global"], out[f"{src}_whole"] = s, g, s + g
    return out


def errors(r):
    """Absolute error maps: mean over RGB of |difference| after the 4 x 4 block mean."""
    d = lambda a, b: np.abs(block(a) - block(b)).mean(-1)
    rows = {}
    for part, name in COMPONENTS:
        rows[part] = [(f"predictor half A vs half B ({name})", d(r[f"predictor_half0_{part}"], r[f"predictor_half1_{part}"])),
                      (f"NEE 64 vs predictor ({name})", d(r[f"nee64_{part}"], r[f"predictor_pooled_{part}"])),
                      (f"Balance MIS 64 vs predictor ({name})", d(r[f"mis64_{part}"], r[f"predictor_pooled_{part}"]))]
    extra = [("predictor readout vs physical camera reference (higher order)", d(r["predictor_pooled_whole"], r["physical_high"])),
             ("physical camera reference: half A vs half B (higher order)", d(r["physical_high_a"], r["physical_high_b"]))]
    return rows, extra


def tone(im, white):
    return np.clip(im / white, 0, 1) ** (1 / 2.2)


def fig_camera(s, p, v, r, out):
    white_full = np.percentile(lum(r["physical_full"]), 99.5)
    white_high = np.percentile(lum(block(r["physical_high"])), 99.5)
    panels = [("physical camera reference: full frame (own white point)", r["physical_full"], white_full),
              ("physical camera reference: higher order", r["physical_high"], white_high),
              ("predictor table readout (2 × 512 Balance MIS)", r["predictor_pooled_whole"], white_high),
              ("predictor half A (512 proposals)", r["predictor_half0_whole"], white_high),
              ("predictor half B (512 proposals)", r["predictor_half1_whole"], white_high),
              ("predictor: Single Flight part", r["predictor_pooled_single"], white_high),
              ("NEE training target readout (64 proposals, A0)", r["nee64_whole"], white_high),
              ("Balance MIS training target readout (64 proposals, A1)", r["mis64_whole"], white_high),
              ("predictor: Global part", r["predictor_pooled_global"], white_high)]
    fig, axs = plt.subplots(3, 3, figsize=(16, 9.6))
    for ax, (title, im, white) in zip(axs.flat, panels):
        ax.axis("off")
        ax.imshow(tone(im, white))
        ax.set_title(title, fontsize=9.5, color=INK)
    fig.suptitle(f"{SCENE[s]}, training panel {p}, camera view {v}: what the pilot tables look like through the native "
                 f"frame9 readout (higher-order term; display white point shared within the figure)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130, pil_kwargs={"quality": 90})   # photographic, noisy content: JPEG
    plt.close(fig)


def fig_errors(s, p, v, rows, extra, M, out):
    norm = LogNorm(M * 1e-4, M)
    fig, axs = plt.subplots(3, 4, figsize=(18, 8.2))
    im = None
    for i, (part, name) in enumerate(COMPONENTS):
        for j, (title, e) in enumerate(rows[part]):
            ax = axs[i, j]
            im = ax.imshow(np.maximum(e, M * 1e-4), norm=norm, cmap="inferno")
            ax.set_title(title, fontsize=9, color=INK)
            ax.axis("off")
    for i, (title, e) in enumerate(extra):
        ax = axs[i, 3]
        ax.imshow(np.maximum(e, M * 1e-4), norm=norm, cmap="inferno")
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.axis("off")
    axs[2, 3].axis("off")
    cax = axs[2, 3].inset_axes([.06, .55, .88, .1])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=8)
    axs[2, 3].text(.5, .38, f"absolute error (scene radiance)\nlog scale [M·1e-4, M], M = {M:.3g}\nsame scale in every WL127 error map",
                   transform=axs[2, 3].transAxes, ha="center", va="top", fontsize=9, color=INK)
    fig.suptitle(f"{SCENE[s]}, training panel {p}, camera view {v}: absolute error maps of the higher-order readout, "
                 f"{BIN} × {BIN}-pixel block mean, one scale for every error map of WL127", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


FIGS = []


def add(file, title, caption):
    FIGS.append(dict(file=file, title=title, caption=caption))


def figures(P):
    fig_dir = E
    fig_physical(P, fig_dir / "physical_integral_agreement_both_scenes.png")
    add("physical_integral_agreement_both_scenes.png", "Physical integral agreement (estimator correctness)",
        "Each dot is one estimator's slot-and-channel mean over 8 replicas, divided by the Balance MIS mean (orange line). "
        "Error bars: one combined standard error. Grey band: the frozen allowance, 5 SE + 3 % of the MIS mean. Open dots are "
        "unresolved estimators (relative SE above 0.12; none here). Both scenes PASS.")
    fig_precision(P, fig_dir / "predictor_precision_split_half_l1.png")
    add("predictor_precision_split_half_l1.png", "Predictor precision (the frozen training-eligibility rule)",
        "Relative L1 between two independent 512-proposal Balance MIS whole tables of the same pilot light. The frozen pilot "
        "rule requires the whole-table value to be at most 0.35 on both pilot panels. BMW27 fails on both panels "
        "(0.616, 0.397); LR3 passes (0.068, 0.066). The decision is TRAINING_INELIGIBLE.")
    fig_noise(P, fig_dir / "training_target_noise_nee_vs_mis.png")
    add("training_target_noise_nee_vs_mis.png", "Training-target noise at the training budget: NEE (A0) vs Balance MIS (A1)",
        "Top row: relative L1 between independent 64-proposal replicas (mean of two pairs). Bottom row: per-slot variance over "
        "the 4 replicas, summed and divided by the squared energy of the pooled predictor (log scale; 4 replicas, so the "
        "heavy-tailed estimate is itself uncertain). The arms share rays and accepted counts.")
    fig_extreme(P, fig_dir / "extreme_sample_share_nee_vs_mis.png")
    add("extreme_sample_share_nee_vs_mis.png", "Extreme sample contribution",
        "Largest single accepted sample's contribution divided by the replica's whole-table total, one dot per replica.")
    fig_concentration(P, fig_dir / "concentration_and_zero_support.png")
    add("concentration_and_zero_support.png", "Concentration and zero support",
        "Left: share of the whole-table energy carried by the top 0.1 % of slots. Right: fraction of slots that are exactly "
        "zero. The predictor is the pooled 2 × 512 Balance MIS table; the arm bars are the mean over 4 replicas.")
    fig_own(P, fig_dir / "own_objective_scale_bias.png")
    add("own_objective_scale_bias.png", "OWN objective scale diagnostics",
        "γ* is the loss-optimal common output scale when the pooled predictor is scaled against one 64-proposal target. The "
        "loss ratio compares the loss at scale 1 with the loss of the zero output; above 1 the zero output is preferred. Top: "
        "OWN's own weighting (denominator from the target). Bottom: denominator from the independent predictor (diagnostic "
        "only). On BMW27 the predictor is above the precision cap, so these BMW27 values are measured but unresolved for "
        "attribution.")
    maps = {}
    for s in SCENE:
        for p in PANELS:
            for v in VIEWS[s]:
                path = VIZ / s / f"panel{int(p):02d}_view{v}.npz"
                r = readouts(path)
                maps[(s, p, v)] = (r, *errors(r))
    M = max(float(e.max()) for _, rows, extra in maps.values() for e in [x for rr in rows.values() for _, x in rr] +
            [x for _, x in extra])
    for (s, p, v), (r, rows, extra) in maps.items():
        name = f"{FILE[s]}_panel{int(p):02d}_view{v}"
        fig_camera(s, p, v, r, fig_dir / f"{name}_camera_readouts.jpg")
        add(f"{name}_camera_readouts.jpg", f"{SCENE[s]}, training panel {p}, camera view {v}: camera readouts",
            "All table images are native frame9 readouts with common camera samples, so differences between them are table "
            "differences. The first image is the full physical frame (own white point). All other images show the higher-order "
            "term and share one white point (99.5th percentile of the 4 × 4-binned physical higher-order luminance).")
        fig_errors(s, p, v, rows, extra, M, fig_dir / f"{name}_error_maps.png")
        add(f"{name}_error_maps.png", f"{SCENE[s]}, training panel {p}, camera view {v}: error maps",
            "Rows: whole table, Single Flight, Global. Columns 1-3: predictor split-half difference, NEE 64 vs predictor, "
            "Balance MIS 64 vs predictor. Column 4: the pooled predictor's readout vs the physical camera reference (native "
            "readout approximation plus residual noise), and the physical reference's own half-vs-half difference.")
    stats = {f"{FILE[s]}_panel{int(p):02d}_view{v}": {
        "predictor_split_half_high_l1_4x4": float(np.abs(block(r["predictor_half0_whole"]) - block(r["predictor_half1_whole"])).sum()
                                                  / np.abs(block(r["predictor_half1_whole"])).sum()),
        "physical_split_half_high_l1_4x4": float(np.abs(block(r["physical_high_a"]) - block(r["physical_high_b"])).sum()
                                                 / np.abs(block(r["physical_high_b"])).sum()),
        "predictor_readout_over_physical_high": float(r["predictor_pooled_whole"].sum() / r["physical_high"].sum())}
        for (s, p, v), (r, _, _) in maps.items()}
    return M, stats


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>" +
            "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def tables(P):
    out = {}
    rows = []
    for s in SCENE:
        g = P[s]["integral"]
        for k in ("native_mixture", "nee", "bsdf"):
            c = g["comparison"][k]
            rows.append([SCENE[s], k, ", ".join(f"{z:.2f}" for z in c["z"]), c["consistent"], c["resolved"]])
        rows.append([SCENE[s], "Balance MIS relative SE", ", ".join(f"{x:.4f}" for x in g["mis_relative_se"]), "", ""])
    out["physical"] = table(["scene", "estimator vs Balance MIS", "z (whole, Single, Global)", "within 5 SE + 3 %",
                             "resolved"], rows)
    rows = []
    for s, p in groups():
        row = P[s]["panels"][p]
        for c, name in COMPONENTS:
            n, m = row["nee"]["components"][c], row["mis"]["components"][c]
            rows.append([SCENE[s], p, name, f"{row['split_rel_l1'][c]:.3f}", f"{n['replica_rel_l1']:.3f}",
                         f"{m['replica_rel_l1']:.3f}", f"{n['replica_squared_variance_norm']:.3g}",
                         f"{m['replica_squared_variance_norm']:.3g}", f"{np.mean(n['energy_over_independent']):.3f}",
                         f"{np.mean(m['energy_over_independent']):.3f}", f"{n['zero_slot_fraction']:.3f}",
                         f"{n['reference_zero_slot_fraction']:.3f}"])
    out["reliability"] = table(["scene", "panel", "component", "predictor split-half L1", "NEE 64 replica L1",
                                "MIS 64 replica L1", "NEE variance norm", "MIS variance norm", "NEE energy / predictor",
                                "MIS energy / predictor", "zero slots (64)", "zero slots (predictor)"], rows)
    rows = []
    for s, p in groups():
        for a in ("nee", "mis"):
            L = P[s]["panels"][p][a]["losses"]
            f = lambda w, k: f"{min(l[w][k] for l in L):.3g} – {max(l[w][k] for l in L):.3g}"
            comp = [[l["own"]["component_gamma"][i] for l in L] for i in range(3)]
            rows.append([SCENE[s], p, a.upper(), f("own", "common_gamma"), f("own", "unit_vs_zero"),
                         " / ".join(f"{min(c):.3f}–{max(c):.3f}" for c in comp),
                         f("independent_denominator", "common_gamma"), f("independent_denominator", "unit_vs_zero")])
    out["own"] = table(["scene", "panel", "arm", "γ* (OWN)", "loss(1) / loss(0) (OWN)", "component γ* whole / Single / Global",
                        "γ* (independent denominator)", "loss(1) / loss(0) (independent denominator)"], rows)
    rows = []
    for s, p in groups():
        row = P[s]["panels"][p]
        acc = {a: row[a]["accounting"] for a in ("nee", "mis")}
        share = [x["strategy_rgb_nee_hit"][1] / max(sum(x["strategy_rgb_nee_hit"]), 1e-30) for x in acc["mis"]]
        rows.append([SCENE[s], p, f"{np.mean(row['timings']['nee']):.1f}", f"{np.mean(row['timings']['mis']):.1f}",
                     f"{np.mean(row['timings']['reference']):.1f}", f"{acc['nee'][0]['accepted']:,}",
                     f"{min(share):.4f} – {max(share):.4f}"])
    out["cost"] = table(["scene", "panel", "NEE 64 bank (s)", "MIS 64 bank (s)", "MIS 512 bank (s)",
                         "accepted samples per 64 bank", "MIS BSDF-hit share of the replica total"], rows)
    return out


HOWTO = [
    "A0 = NEE training targets; A1 = Balance MIS training targets. Both arms of one bank share the seed, the probe rays and "
    "the accepted counts; only the light-transport estimator differs.",
    "Predictor = the pooled two independent 512-proposal Balance MIS tables of the same pilot light (1,024 proposals per slot).",
    "Whole table = Single Flight (event 2) + Global (events 3-96), WL118J probe event contract.",
    "Camera images: native frame9 readout at 640 × 360, 512 spp, of each table; all readouts of one figure share their camera "
    "samples. The physical camera reference is the WL118K camera Balance MIS tracer, two independent 512-spp halves. Only the "
    "higher-order term reads the table; the LOW events 1-2 are shared and not shown.",
    "Error maps: absolute error, mean over RGB, after a 4 × 4-pixel block mean; one logarithmic scale [M·1e-4, M] for every "
    "error map of this worklog (M recorded in manifest.json); inferno colour map, monotone in lightness.",
    "On BMW27 the physical camera reference is itself imprecise in the higher-order term (two 512-spp halves differ by "
    "relative L1 0.57-1.56 at 4 × 4 blocks; LR3 0.06), so the comparison of the predictor readout with the physical reference "
    "(column 4 of the error maps) is not a resolved comparison on BMW27.",
    "The camera figures and error maps are a post hoc visualisation (viz127.py, seeds disjoint from evidence); no decision reads "
    "them. The decision reads only the frozen pilot statistics.",
]


def main():
    E.mkdir(parents=True, exist_ok=True)
    P = load()
    M, stats = figures(P)
    T = tables(P)
    T["camera"] = table(["scene / panel / view", "predictor half A vs B, higher order, 4 × 4 L1",
                         "physical reference half A vs B, higher order, 4 × 4 L1", "predictor readout / physical, higher order"],
                        [[k, f"{v['predictor_split_half_high_l1_4x4']:.3f}", f"{v['physical_split_half_high_l1_4x4']:.3f}",
                          f"{v['predictor_readout_over_physical_high']:.3f}"] for k, v in stats.items()])
    decision = json.loads((RAW / "decision.json").read_text())
    progress = (RAW / "progress.log").read_text().strip().splitlines()
    copies = []
    for rel in ("bmw/pilot.json", "lr3/pilot.json", "decision.json", "progress.log", "qualification_bmw.json",
                "qualification_lr3.json", "historical.json"):
        dst = rel.replace("/", "_")
        shutil.copyfile(RAW / rel, E / dst)
        copies.append(dict(file=dst, source=f"LabServer69 ~/rest_mis127/results/{rel}", sha256=sha(E / dst)))
    (E / "camera_readout_statistics.json").write_text(json.dumps(stats, indent=1), newline="\n")
    copies.append(dict(file="camera_readout_statistics.json", source="package127.py from results/mis127/viz (post hoc)",
                       sha256=sha(E / "camera_readout_statistics.json")))
    outcome = (f"Frozen decision: {decision['outcome']} (stage {decision['stage']}; failed test: BMW27 "
               f"{decision['tests']['bmw']}). Both scenes pass the physical integral check. The BMW27 predictor misses the frozen "
               "whole-table split-half cap of 0.35 on both pilot panels (0.616, 0.397); LR3 meets it (0.068, 0.066). No training "
               "dataset, probe training, continuation gate, full training or held-out render was run. Nothing is adopted; no "
               "successor is authorised.")
    def aspect(p):
        with Image.open(p) as im:
            return im.size[0] / im.size[1]
    wide = lambda f: ' class="wide"' if aspect(E / f["file"]) > 1.6 else ""
    fig_html = "\n".join(f'<figure{wide(f)}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption>'
                         f'<b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    links = " | ".join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in copies)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL127 reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:12.5px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 7px;text-align:left}}
th{{background:#f3f3f3}}
.box{{background:#f6f6f6;border-left:4px solid #257de0;padding:8px 12px;margin:10px 0}}
pre{{font-size:12px;background:#f6f6f6;padding:6px 10px}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:200mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs + figure{{break-before:auto}}
figure.wide{{page:wide}} figure.wide img{{max-height:150mm}}
.widepage{{page:wide}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL127: MIS-based cross-scene learnability and training stability</h1>
<p>Worklog: docs/worklogs/127_WORKLOG_MIS_CROSS_SCENE_LEARNABILITY.md. Code: experiments/ecro_mis127/ ({html.escape(COMMITS)};
post hoc visualisation viz127.py / viz69.sh / package127.py). Machine: LabServer69, RTX 3090 24 GB. Scenes: Smooth NoGlass BMW27
(primary) and LR3 (control), each with 20 area panels; pilot panels 0 and 5.</p>
<div class="box">{html.escape(outcome)}</div>
<h2>Chain progress (frozen orchestrator)</h2>
<pre>{html.escape(chr(10).join(progress))}</pre>
<h2>Estimator correctness: physical integral check (panel 0, 2,048 slots, 8 × 1,024 proposals per estimator)</h2>
{T['physical']}
<div class="widepage">
<h2>Target reliability per pilot panel and component</h2>
{T['reliability']}
<h2>OWN scale diagnostics (range over 4 replicas; BMW27 unresolved: predictor above the precision cap)</h2>
{T['own']}
</div>
<h2>Cost (pilot banks; the GPU was shared with another project's jobs, so these timings are not uncontended)</h2>
{T['cost']}
<h2>Camera readouts (post hoc visualisation; no decision reads them)</h2>
{T['camera']}
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (~/rest_mis127/results, ~/rest_mis127/viz) and in the gitignored local copy results/mis127.
manifest.json lists every file of this folder with its sha256.</p>
</body></html>"""
    (E / "index.html").write_text(page, encoding="utf-8", newline="\n")
    (E / ".gitattributes").write_text("*.html text eol=lf\n*.json text eol=lf\n*.log text eol=lf\n*.pdf binary\n*.png binary\n"
                                      "*.jpg binary\n", newline="\n")
    man = dict(batch="WL127: MIS-based Cross-scene Learnability and Training Stability", machine="LabServer69 RTX 3090 24 GB",
               code_commits=COMMITS, raw_root="LabServer69 ~/rest_mis127 (local copy results/mis127, gitignored)",
               figure_script="experiments/ecro_mis127/package127.py (presentation only); camera readouts viz127.py",
               error_map_scale_M=M, error_map_display="log, [M*1e-4, M], mean over RGB of |difference| after 4x4 block mean",
               copies=copies, figures=[dict(file=f["file"], sha256=sha(E / f["file"])) for f in FIGS],
               note="Presentation only; no decision reads this folder.")
    pdf = (E / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix="edge127_")
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                    f"--print-to-pdf={pdf}", (E / "index.html").resolve().as_uri()], check=True, timeout=300,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man["index_html_sha256"] = sha(E / "index.html")
    man["index_pdf_sha256"] = sha(pdf)
    (E / "manifest.json").write_text(json.dumps(man, indent=1), newline="\n")
    print(len(FIGS), "figures; M", M, "; pdf", pdf.stat().st_size)


if __name__ == "__main__":
    main()
