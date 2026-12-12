"""WL127A reviewer package (presentation only, written after the result; no decision reads it).

Reads the phase-A and phase-B evidence copied from LabServer69 (results/mis127a, gitignored) and the post hoc patch maps of
patchmaps127a.py (results/mis127a/review), and writes evaluation/127A/: figures, index.html, its PDF (Edge headless, one
figure per page) and manifest.json (sha256 of every file).

usage: python experiments/ecro_mis127a/package127a.py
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
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "results/mis127a"
B = RAW / "phaseB"
E = REPO / "evaluation/127A"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
SCENE = {"bmw": "BMW27 (Smooth NoGlass)", "lr3": "LR3"}
FILE = {"bmw": "bmw27", "lr3": "lr3"}
ARMS = (("nee", "NEE-trained (A0)"), ("mis", "MIS-trained (A1)"))
SEEDS = (10202, 10203)
NEE, MIS = "#257de0", "#f47230"
COLOR = {"nee": NEE, "mis": MIS}
DASH = {10202: "-", 10203: "--"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CAP, DEAD = 0.35, 0.05
COMMITS = ("WL127 implementation freeze 6e0ad0be (imported unchanged); WL127A freeze 3cd682c5, phase A result 70db7d43, "
           "Amendment 1 b442dbeb")
SHOW = (0, 0)   # validation file g000, light 0 (first validation light) for the patch maps

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 110, "savefig.dpi": 150})
FIGS = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def add(file, title, caption):
    FIGS.append(dict(file=file, title=title, caption=caption))


def steps(scene, arm, seed):
    return [json.loads(x) for x in open(B / scene / "probe/runs" / f"{arm}_{seed}" / "steps.jsonl")]


def run_label(arm, seed):
    return f"{dict(ARMS)[arm]}, seed {'1' if seed == SEEDS[0] else '2'}"


def legend_handles():
    from matplotlib.lines import Line2D
    return ([Line2D([], [], color=COLOR[a], lw=2, label=lab) for a, lab in ARMS] +
            [Line2D([], [], color=INK2, lw=1.6, ls=DASH[s], label=f"seed {i + 1}") for i, s in enumerate(SEEDS)])


# ---------------------------------------------------------------- figures

def fig_ladder(out):
    lad = json.loads((RAW / "bmw/ladder.json").read_text())
    tiers = lad["tiers"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, comp, name in zip(axes, ("whole", "global"), ("whole table", "Global component")):
        ends = []
        for p, v in lad["panels"].items():
            y = [v["tiers"][str(t)]["split_rel_l1"][comp] for t in tiers]
            pilot = p in ("0", "5")
            ax.plot(tiers, y, marker="o", ms=4, lw=2 if pilot else 1.2, color=NEE if pilot else "#9c9c9c",
                    ls="-" if p in ("0", "12") else "--" if p in ("5", "13") else ":")
            ends.append([y[-1], p, pilot])
        ends.sort()
        for i in range(1, len(ends)):   # keep end labels at least 0.022 apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + .022)
        for yl, p, pilot in ends:
            ax.annotate(f"panel {p}", (tiers[-1] * 1.08, yl), va="center", fontsize=8, color=INK if pilot else INK2,
                        annotation_clip=False)
        ax.axhline(CAP, color=INK, lw=1)
        ax.text(tiers[0], CAP + .012, "cap 0.35", fontsize=8, color=INK)
        ax.set_xscale("log", base=2); ax.set_xticks(tiers); ax.set_xticklabels([f"{t:,}" for t in tiers])
        ax.set_xlim(400, 8000); ax.set_xlabel("proposals per slot per predictor half")
        ax.set_title(f"BMW27, {name}", fontsize=10.5)
    axes[0].set_ylabel("split-half relative L1 (half 0 vs half 1)")
    fig.tight_layout(); fig.savefig(E / out); plt.close(fig)
    add(out, "BMW27 evaluation predictor: split-half error against predictor budget (phase A)",
        "Blue = pilot panels 0 and 5 (decide PREDICTOR_QUALIFIED), grey = validation panels 12-15 (decide "
        "VALIDATION_QUALIFIED). At 4,096 proposals per half every panel's whole table is below the cap; the Global "
        "component stays above it on panels 0, 5, 12 and 13 (labelled unresolved). LR3 qualified at 512 (0.059-0.074) and "
        "is not plotted.")


def fig_scale(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, scene in zip(axes, SCENE):
        for arm, _ in ARMS:
            for seed in SEEDS:
                r = steps(scene, arm, seed)
                ax.plot([x["step"] for x in r], [x["pred_over_target"] for x in r], color=COLOR[arm], ls=DASH[seed], lw=1.4)
        ax.axhline(DEAD, color=INK, lw=1)
        ax.text(5, DEAD * 1.4, "dead threshold 0.05", fontsize=8)
        ax.axhline(1, color=INK2, lw=.8, ls=":")
        ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_title(SCENE[scene], fontsize=10.5)
        ax.set_xlim(0, 3000 if scene == "lr3" else 1100)
    axes[0].set_ylabel("prediction / target energy on the training item")
    axes[1].legend(handles=legend_handles(), loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(E / out); plt.close(fig)
    add(out, "Training prediction scale per step, BMW27 and LR3, NEE- vs MIS-trained",
        "Logged every step to 1,000, then every 25. All four BMW27 runs fall from 80-87x the target to below 0.05 at "
        "steps 74-79, stay dead and are stopped by the frozen 1,000-step dead rule at steps 1,077-1,079. The NEE and MIS "
        "curves of one seed lie on top of each other. LR3 dips to 0.03-0.04 around step 75, recovers by step 500 and ends "
        "at 0.955-0.988.")


def fig_collapse(out):
    keys = (("pred_over_target", "prediction / target", True), ("gnorm_pre", "pre-clip gradient norm", True),
            ("dead_c", "head c: share of outputs below 1e-6 (softplus saturated)", False), ("gamma_star", "loss-optimal output scale gamma*", True))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for ax, (k, name, log) in zip(axes.flat, keys):
        for arm, _ in ARMS:
            for seed in SEEDS:
                r = [x for x in steps("bmw", arm, seed) if x["step"] <= 200]
                ax.plot([x["step"] for x in r], [x[k] for x in r], color=COLOR[arm], ls=DASH[seed], lw=1.4)
        if log:
            ax.set_yscale("log")
        if k == "pred_over_target":
            ax.axhline(DEAD, color=INK, lw=1)
        if k == "gamma_star":
            ax.axhline(1, color=INK2, lw=.8, ls=":")
        ax.set_title(name, fontsize=10); ax.set_xlabel("training step"); ax.set_xlim(0, 200)
    axes[0, 0].legend(handles=legend_handles(), loc="lower left", fontsize=8)
    fig.suptitle("BMW27, first 200 training steps", fontsize=11)
    fig.tight_layout(); fig.savefig(E / out); plt.close(fig)
    add(out, "BMW27 collapse dynamics in the first 200 steps (gradient, head saturation, loss-optimal scale)",
        "Head c's dead share is the fraction of its softplus outputs below 1e-6 (pre-activation below about -13.8), "
        "as logged by the trainer. The learning-rate warm-up starts at 2e-6. Up to step ~50 the output stays 45-88x too bright "
        "(gamma* ~3-5e-4); by step 100 it is 1e-6 of the target, 59-64 % of head c's outputs are below 1e-6 and the "
        "gradient norm has fallen from ~2-3e4 to ~5e-5. The NEE- and MIS-trained runs of one seed follow the same path.")


def fig_validation(out):
    gate = json.loads((B / "training_gate.json").read_text())["results"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    for ax, (ci, comp) in zip(axes, enumerate(("whole", "Single Flight", "Global"))):
        for arm, _ in ARMS:
            for seed in SEEDS:
                vh = gate["lr3"][arm][str(seed)]["run"]["val_history"]
                ax.plot([v["step"] for v in vh], [v["rel_l1_whole_single_global"][ci] for v in vh], marker="o", ms=3.5,
                        color=COLOR[arm], ls=DASH[seed], lw=1.4)
        fl = gate["lr3"]["mis"]["10202"]["metrics"][("whole", "single", "global")[ci]]["floor"]
        ax.axhline(fl, color=INK2, lw=1, ls=":")
        ax.text(3000, fl, f"half-difference level {fl:.3f}", fontsize=7.5, ha="right", va="bottom", color=INK2)
        if ci == 0:
            avg = gate["lr3"]["mis"]["10202"]["average_field_l1"]
            ax.axhline(avg, color=INK, lw=1)
            ax.text(3000, avg, f"average-field baseline {avg:.3f}", fontsize=7.5, ha="right", va="bottom")
        ax.set_title(f"LR3, {comp}", fontsize=10.5); ax.set_xlabel("training step"); ax.set_xticks(range(500, 3001, 500))
    axes[0].set_ylabel("validation relative L1 (4 items, independent predictor)")
    axes[2].legend(handles=legend_handles(), fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(E / out); plt.close(fig)
    add(out, "LR3 independent validation error at each checkpoint, NEE- vs MIS-trained",
        "Validation items are the qualified phase-A predictor halves times the frozen scale (identical for both arms). The "
        "frozen progress clause needs a drop of at least 0.02 in whole relative L1 from step 2,000 to 3,000: seed 1 misses "
        "it in both arms (NEE +0.007, MIS -0.007), seed 2 meets it in both (-0.025, -0.024). Every BMW27 run scores 1.000 "
        "in all three components at steps 500 and 1,000 (not plotted).")


def splat(z, val, view, thr, cut, crop, size=900):
    pc, pn, area = z["pc"], z["pn"], z["parea"]
    v = np.asarray(view, float); v /= np.linalg.norm(v)
    up = np.array([0., 1., 0.])
    right = np.cross(-v, up); right /= np.linalg.norm(right)
    upv = np.cross(right, -v)
    vis = (pn @ v > thr) & (pc[:, 1] < cut)
    if crop:   # keep the floor only within 1 m of the objects' footprint (patches between 0.05 m and 2 m height)
        obj = (pc[:, 1] > .05) & (pc[:, 1] < 2.0)
        lo3, hi3 = pc[obj].min(0) - 1.0, pc[obj].max(0) + 1.0
        vis &= (pc[:, 0] > lo3[0]) & (pc[:, 0] < hi3[0]) & (pc[:, 2] > lo3[2]) & (pc[:, 2] < hi3[2])
    x, y, d = pc @ right, pc @ upv, pc @ v
    lo, hi = np.array([x[vis].min(), y[vis].min()]), np.array([x[vis].max(), y[vis].max()])
    scale = (size - 20) / max(hi - lo)
    w, h = (np.ceil((hi - lo) * scale) + 20).astype(int)
    img = np.full((h, w) + val.shape[1:], np.nan, np.float32)
    px, py = 10 + (x - lo[0]) * scale, 10 + (hi[1] - y) * scale
    r = np.maximum(1, np.ceil(np.sqrt(area) * scale * .75)).astype(int)
    for i in np.where(vis)[0][np.argsort(d[vis])]:
        cx, cy, ri = int(px[i]), int(py[i]), r[i]
        img[max(cy - ri, 0):cy + ri + 1, max(cx - ri, 0):cx + ri + 1] = val[i]
    return img


VIEW = {"bmw": ((0.75, 0.6, 0.85), 0.05, 2.0, True), "lr3": ((0.25, 1.0, 0.35), 0.4, 2.6, False)}   # direction, facing threshold, y cut, crop


def patch_maps():
    """Per scene: per-patch mean over the 64 direction bins of the shown validation light (target = mean of halves)."""
    out = {}
    f, l = SHOW
    for s in SCENE:
        z = np.load(RAW / "review" / f"patchmaps_{s}.npz")
        i = f * 4 + l
        t_s = .5 * (z["mis_h0_single"][i] + z["mis_h1_single"][i]) / 64
        t_g = .5 * (z["mis_h0_global"][i] + z["mis_h1_global"][i]) / 64
        maps = dict(target=t_s + t_g, target_single=t_s, target_global=t_g)
        for arm, _ in ARMS:
            ps, pg = z[f"{arm}_10202_pred_single"][i] / 64, z[f"{arm}_10202_pred_global"][i] / 64
            maps[arm] = ps + pg
            maps[f"{arm}_err"] = np.abs(ps + pg - maps["target"]).mean(-1)
            maps[f"{arm}_err_single"] = np.abs(ps - t_s).mean(-1)
            maps[f"{arm}_err_global"] = np.abs(pg - t_g).mean(-1)
        out[s] = (z, maps)
    return out


def tone(img, white):
    m = np.isnan(img[..., 0])
    t = np.clip(np.nan_to_num(img) / white, 0, 1) ** (1 / 2.2)
    t[m] = 1.0
    return t


LOGSPAN = 1e-4


def errshow(ax, img, M, cmap):
    m = np.isnan(img)
    a = np.log10(np.clip(np.nan_to_num(img) / M, LOGSPAN, 1)) / -np.log10(LOGSPAN) + 1
    rgba = cmap(a); rgba[m] = (1, 1, 1, 1)
    ax.imshow(rgba, interpolation="nearest")
    return a


def fig_patchmaps(P, M):
    cmap = plt.get_cmap("inferno")
    for s, (z, maps) in P.items():
        lum = maps["target"].mean(-1)
        white = float(np.percentile(lum[lum > 0], 99))
        im = {k: splat(z, v, *VIEW[s]) for k, v in maps.items()}
        ar = im["target"].shape[0] / im["target"].shape[1]
        fig, axes = plt.subplots(2, 4, figsize=(17, 2 * 3.9 * ar + 1.3))
        panels = [("target", "Target (independent predictor, mean of halves)", "rgb"),
                  ("nee", "NEE-trained model (A0)", "rgb"), ("mis", "MIS-trained model (A1)", "rgb"),
                  ("mis_err", "|MIS-trained - target|, whole", "err"),
                  ("target_single", "Target, Single Flight", "rgb"), ("target_global", "Target, Global", "rgb"),
                  ("mis_err_single", "|MIS-trained - target|, Single Flight", "err"),
                  ("mis_err_global", "|MIS-trained - target|, Global", "err")]
        for ax, (k, title, kind) in zip(axes.flat, panels):
            if kind == "rgb":
                ax.imshow(tone(im[k], white), interpolation="nearest")
            else:
                errshow(ax, im[k], M, cmap)
            ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        cb = fig.colorbar(sm, ax=axes[:, 3], fraction=.05, pad=.02)
        ticks = M * 10.0 ** np.arange(-4, 1)
        cb.set_ticks(np.log10(ticks / M) / -np.log10(LOGSPAN) + 1); cb.set_ticklabels([f"{t:.2g}" for t in ticks])
        cb.set_label("|error| per patch, table units (log display, one scale for this worklog)")
        name = f"{FILE[s]}_validation_patch_energy_target_vs_nee_and_mis_trained.png"
        fig.savefig(E / name, bbox_inches="tight"); plt.close(fig)
        extra = ("Both trained BMW27 models output ~1e-8 of the target, so their panels are black and the error equals the "
                 "target.") if s == "bmw" else ("The NEE- and MIS-trained models reproduce the target's structure; the "
                                                 "error is concentrated at bright direct-lit patches.")
        add(name, f"{SCENE[s]}: per-patch outgoing energy of one validation light, target vs NEE- and MIS-trained models",
            "Patch-centre splat of the transport table (not a rendered image): each patch facing the viewer is drawn, in "
            "painter's order, as a square of its size with the mean over its 64 direction bins. "
            + ("Oblique view of the two cars and the floor within 1 m of them; patches above 2 m hidden. " if s == "bmw" else
               "Near top-down view of up-facing surfaces; ceiling (above 2.6 m) and walls hidden. ")
            + "Validation file g000, light 0; models of seed 1 (10202). RGB panels share one exposure (99th percentile of "
            "the target). " + extra)


# ---------------------------------------------------------------- tables

def table(head, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def yn(v):
    return "pass" if v else "FAIL"


def tables():
    T = {}
    q = json.loads((RAW / "qualification127a.json").read_text())
    rows = []
    for s in SCENE:
        lad = json.loads((RAW / s / "ladder.json").read_text())
        wh = [lad["panels"][p]["tiers"][str(lad["panels"][p]["final_tier"])]["split_rel_l1"]["whole"] for p in ("0", "5")]
        va = [lad["panels"][p]["tiers"][str(lad["panels"][p]["final_tier"])]["split_rel_l1"]["whole"] for p in ("12", "13", "14", "15")]
        rows.append([SCENE[s], lad["predictor"], lad["validation"], max(lad["final_tier"].values()),
                     " / ".join(f"{x:.3f}" for x in wh), f"{min(va):.3f}-{max(va):.3f}"])
    T["phaseA"] = table(["scene", "predictor", "validation", "final tier (per half)", "pilot whole split (panels 0 / 5)",
                         "validation whole split (12-15)"], rows)
    T["phaseA_note"] = f"Phase-A decision: eligible = {q.get('eligible')}, outcome HOLD_BEFORE_TRAINING."
    g = json.loads((B / "training_gate.json").read_text())
    rows = []
    for s in SCENE:
        for arm, lab in ARMS:
            for seed in SEEDS:
                o = g["results"][s][arm][str(seed)]
                c, m = o["checks"], o["metrics"]
                rows.append([SCENE[s], lab, seed, o["run"]["status"], o["run"]["last_step"], yn(c["completed"]),
                             yn(c["independent_error"]), yn(c["scale"]), yn(c["progress"]), yn(c["objective_progress"]),
                             "PASS" if o["passed"] else "FAIL",
                             f"{m['whole']['rel_l1']:.4f} / {m['single']['rel_l1']:.4f} / {m['global']['rel_l1']:.4f}",
                             f"{m['whole']['pred_over_target']:.3g}", f"{o['average_field_l1']:.4f}", f"{m['whole']['floor']:.4f}"])
    T["gate"] = table(["scene", "arm", "seed", "status", "last step", "completed 3,000", "independent error < .95 and < "
                       "average field", "scale in [0.1, 2]", "progress 2,000 to 3,000 >= .02", "objective progress",
                       "run", "independent rel L1 whole / Single / Global", "pred / target (whole)", "average-field rel L1",
                       "half-difference level (whole)"], rows)
    nr = g["lr3_nonreg_per_seed"]
    T["nonreg"] = table(["LR3 seed", "A0 viable", "A1 within 0.05 of A0 (whole rel L1)", "A1 - A0"],
                        [[s, v["a0_viable"], v["within_0p05"],
                          f"{g['results']['lr3']['mis'][s]['metrics']['whole']['rel_l1'] - g['results']['lr3']['nee'][s]['metrics']['whole']['rel_l1']:+.4f}"]
                         for s, v in nr.items()])
    T["gate_note"] = (f"Frozen continuation gate: passed = {g['passed']} (needs every A1 seed of both scenes to pass and LR3 "
                      f"non-regression; LR3 non-regression = {g['lr3_nonreg']}). Decision: FULL_TRAINING_INELIGIBLE.")
    rows = []
    for s in SCENE:
        for arm, lab in ARMS:
            for seed in SEEDS:
                r = steps(s, arm, seed)
                pt = np.array([x["pred_over_target"] for x in r]); st = np.array([x["step"] for x in r])
                alive = st[pt >= DEAD]
                last = r[-1]
                rows.append([SCENE[s], lab, seed, f"{pt[0]:.3g}", f"{r[0]['gamma_star']:.2g}",
                             int(alive.max()) if len(alive) else 0, f"{pt.min():.2g}",
                             f"{last['dead_c']:.2f} / {last['dead_a']:.2f}", f"{last['gnorm_pre']:.2g}", f"{last['pred_over_target']:.2g}"])
    T["dyn"] = table(["scene", "arm", "seed", "pred / target at step 1", "gamma* at step 1", "last step with pred / target >= 0.05",
                      "minimum pred / target", "share of head c / a outputs below 1e-6 at the last logged step", "gradient norm at the last "
                      "logged step", "pred / target at the last logged step"], rows)
    rows = []
    for s in SCENE:
        for arm, lab in ARMS:
            for seed in SEEDS:
                rr = json.loads((B / s / "probe/runs" / f"{arm}_{seed}" / "result.json").read_text())
                rows.append([SCENE[s], lab, seed, f"{rr['seconds']:.0f}", f"{rr['peak_mib']:.0f}", rr["checkpoint_sha256"][:16]])
    T["cost"] = table(["scene", "arm", "seed", "training seconds (shared GPU, contended)", "peak allocated MiB",
                       "final checkpoint sha256 (first 16)"], rows)
    return T


HOWTO = [
    "Arms: A0 = NEE-trained (area-light next-event estimation targets), A1 = MIS-trained (Balance MIS targets); both use 64 "
    "proposals per training slot, the unchanged ECRO generator (BASE), the VDEN OWN loss, seeds 10202 (seed 1) and 10203 "
    "(seed 2), 3,000-step probes. Colours: blue = NEE-trained, orange = MIS-trained; solid = seed 1, dashed = seed 2.",
    "Validation items (both arms): the qualified phase-A predictor halves (BMW27 4,096, LR3 512 proposals per half) times "
    "the frozen scale. Relative L1 = sum |p - t| / sum t with t the mean of the halves; 1.000 is the zero-output score.",
    "Dead rule (frozen): a training step is dead when its prediction / target energy is below 0.05; 1,000 consecutive dead "
    "steps stop the run (STOP_DEAD_1000).",
    "Patch maps are a post hoc illustration (patchmaps127a.py, CPU, run after the decision): mean over the 64 direction bins "
    "per patch, splatted at patch centres; error panels use one absolute scale M for the whole worklog (recorded in "
    "manifest.json), log display over [M x 1e-4, M], inferno colour map.",
    "All timings are from LabServer69's RTX 3090 shared with the TransGI session's jobs and with the concurrent other-scene "
    "trainer: contended, not isolated, measurements.",
]


def main():
    E.mkdir(parents=True, exist_ok=True)
    fig_ladder("bmw27_evaluation_predictor_split_half_error_vs_budget.png")
    fig_scale("bmw27_and_lr3_training_prediction_scale_per_step_nee_vs_mis.png")
    fig_collapse("bmw27_first_200_steps_collapse_dynamics_nee_vs_mis.png")
    fig_validation("lr3_validation_error_per_checkpoint_nee_vs_mis.png")
    P = patch_maps()
    M = float(max(np.nanmax(m[k]) for _, m in P.values() for k in m if "err" in k))
    fig_patchmaps(P, M)
    T = tables()
    copies = []
    for src, dst in ((RAW / "qualification127a.json", "phaseA_qualification127a.json"),
                     (RAW / "bmw/ladder.json", "phaseA_bmw27_ladder.json"), (RAW / "lr3/ladder.json", "phaseA_lr3_ladder.json"),
                     (RAW / "bmw/own.json", "phaseA_bmw27_own.json"), (RAW / "lr3/own.json", "phaseA_lr3_own.json"),
                     (B / "training_gate.json", "phaseB_training_gate.json"), (B / "decision.json", "phaseB_decision.json"),
                     (B / "progress.log", "phaseB_progress.log"), (B / "logs/placement.log", "placement.log"),
                     (REPO / "experiments/ecro_mis127a/protocol127a.json", "protocol127a.json")):
        shutil.copyfile(src, E / dst)
        copies.append(dict(file=dst, source=str(src.relative_to(REPO)).replace("\\", "/"), sha256=sha(E / dst)))
    progress = (B / "progress.log").read_text().strip().splitlines()
    outcome = ("Phase A: both scenes PREDICTOR_QUALIFIED and VALIDATION_QUALIFIED (BMW27 at 4,096 proposals per half, LR3 at "
               "512). Phase B: all four BMW27 probes (NEE- and MIS-trained, two seeds) collapsed to ~1e-8 of the target by "
               "step 79 and were stopped by the frozen dead rule at ~1,078 steps; LR3 trained in all four runs (whole "
               "relative L1 0.078-0.095) but one MIS-trained seed missed the frozen progress clause. Frozen continuation "
               "gate: failed. Decision FULL_TRAINING_INELIGIBLE; phase C (full training and held-out render) was not run. "
               "Nothing is adopted; no successor is authorised.")
    def aspect(p):
        with Image.open(p) as im:
            return im.size[0] / im.size[1]
    wide = lambda f: ' class="wide"' if aspect(E / f["file"]) > 1.6 else ""
    fig_html = "\n".join(f'<figure{wide(f)}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption>'
                         f'<b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    links = " | ".join(f'<a href="{c["file"]}">{c["file"]}</a>' for c in copies)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL127A reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left}}
th{{background:#f3f3f3}}
.box{{background:#f6f6f6;border-left:4px solid #257de0;padding:8px 12px;margin:10px 0}}
pre{{font-size:11.5px;background:#f6f6f6;padding:6px 10px;white-space:pre-wrap}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:200mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}}
figure.wide{{page:wide}} figure.wide img{{max-height:150mm}}
.widepage{{page:wide}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL127A: MIS training learnability qualification closure</h1>
<p>Worklog: docs/worklogs/127A_WORKLOG_MIS_TRAINING_LEARNABILITY_CLOSURE.md. Code: experiments/ecro_mis127a/ ({html.escape(COMMITS)}).
Phase A on vislab70 (RTX 3090 and RTX 3080 Ti), phase B on LabServer69 (RTX 3090 shared with the TransGI session; Amendment 1).
Scenes: Smooth NoGlass BMW27 (primary) and LR3 (control).</p>
<div class="box">{html.escape(outcome)}</div>
<h2>Phase A: evaluation predictor qualification</h2>
{T['phaseA']}<p>{html.escape(T['phaseA_note'])} OWN diagnostics: see the worklog table and phaseA_*_own.json.</p>
<div class="widepage">
<h2>Phase B: frozen continuation gate, every clause</h2>
{T['gate']}
<p>{html.escape(T['gate_note'])}</p>
<h3>LR3 non-regression (frozen definition)</h3>
{T['nonreg']}
<h2>Training dynamics summary (training-item prediction scale, per-step log)</h2>
{T['dyn']}
<h2>Cost per probe run</h2>
{T['cost']}
</div>
<h2>Chain progress (frozen orchestrator, phase B)</h2>
<pre>{html.escape(chr(10).join(progress))}</pre>
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
{fig_html}
<h2 class="newpage">Result files</h2><p>{links}</p>
<p>Raw results stay on LabServer69 (~/rest_mis127a/results) and vislab70 (~/rest_mis127a/results, phase A), with the gitignored
local copy results/mis127a. manifest.json lists every file of this folder with its sha256.</p>
</body></html>"""
    (E / "index.html").write_text(page, encoding="utf-8", newline="\n")
    (E / ".gitattributes").write_text("*.html text eol=lf\n*.json text eol=lf\n*.log text eol=lf\n*.pdf binary\n*.png binary\n",
                                      newline="\n")
    man = dict(batch="WL127A: MIS Training Learnability Qualification Closure",
               machines="phase A vislab70 RTX 3090 / RTX 3080 Ti; phase B LabServer69 RTX 3090 (shared)", code_commits=COMMITS,
               raw_root="LabServer69 ~/rest_mis127a/results (local copy results/mis127a, gitignored)",
               figure_script="experiments/ecro_mis127a/package127a.py (presentation only); patch maps patchmaps127a.py (CPU, post hoc)",
               error_map_scale_M=M, error_map_display="log, [M*1e-4, M], mean over RGB of |difference| per patch (mean over 64 bins)",
               copies=copies, figures=[dict(file=f["file"], sha256=sha(E / f["file"])) for f in FIGS],
               note="Presentation only; no decision reads this folder.")
    pdf = (E / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix="edge127a_")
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
