"""WL126D Stage D / E reviewer package (presentation only, post hoc; no decision reads it).

Reads the Stage D / E run root (results/dft126d/stageD, gitignored: views/*.json, images/*.npz, refs/, masks/,
decision_stageDE.json) and the reference files it names, and writes evaluation/126D/: figures, index.html, its PDF
(Edge headless, one figure per page) and manifest.json (sha256 of every file).

usage: python experiments/ecro_dft126d/package126d.py [run_root] [out_dir]
"""
import hashlib
import html
import json
import textwrap
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import render126d as R  # noqa: E402

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
NATIVE, SS, FF, FFN = "#f47230", "#8e5cd9", "#257de0", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEEDS = (1268101, 1268102)
LUM = R.LUM
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 110, "savefig.dpi": 150})

TITLE = {"E2_T0_fix": "E2 glossy room, fixture light", "E2_T0_L119": "E2 glossy room, held light 119",
         "E2_T1_fix": "E2 after the box-B edit, fixture light", "E2_T1_L119": "E2 after the box-B edit, held light 119",
         "N5_W0": "N5 subsurface sphere near contact, view W0", "N5_W2": "N5 subsurface sphere near contact, view W2",
         "N7_W0": "N7 subsurface sphere at 8 mm gap, view W0"}
FILE = {"E2_T0_fix": "e2_fixture_light", "E2_T0_L119": "e2_held_light_119", "E2_T1_fix": "e2_after_edit_fixture_light",
        "E2_T1_L119": "e2_after_edit_held_light_119", "N5_W0": "n5_view_w0", "N5_W2": "n5_view_w2", "N7_W0": "n7_view_w0"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lum(x):
    return x @ LUM


def tone(im, white):
    return np.clip(np.maximum(im, 0) / max(white, 1e-30), 0, 1) ** (1 / 2.2)


def nat_key(view):
    return "NC_patch" if view.startswith("E2") else "NC_hist"


def references(run, spec, r):
    """HIGH reference per draw (the files the run read)."""
    if spec["family"] == "er":
        if spec["refs"] == "wl125b" and not r.get("_dev"):
            return [R.read(R.FX125B / "er" / "1" / f"{spec['geometry']}_{i}.npz")["high"] for i in range(2)]
        return [R.read(run / "refs" / f"{spec['view']}__{i}.npz")["high"] for i in range(2)]
    v = dict(R.registry()[spec["registry"]])
    st, _ = R.AB.load_refs(R.D115, spec["registry"], v)
    return [(s["phys_h"] + s["phys_c7_12"] + s["phys_c13_24"]).astype(np.float32) for s in st]


class View:
    def __init__(self, run, spec, r):
        self.spec, self.r, self.name = spec, r, spec["view"]
        self.img = R.read(run / "images" / f"{self.name}__n1__0.npz")
        self.ref = references(run, spec, r)
        self.nc = nat_key(self.name)

    def c(self, k):
        return self.img["hl|" + k]

    def high(self, k):
        return self.c("REST") + self.c(k) + self.c("TAIL")


# ------------------------------------------------------------------ figures ---

FIGS = []


def add(file, title, caption):
    FIGS.append(dict(file=file, title=title, caption=caption))


def error_maps(views):
    """Every error map shown in the package (luminance |difference|), for the one scale M."""
    out = []
    for V in views.values():
        ref = V.ref[0]
        out += [np.abs(lum(V.ref[0] - V.ref[1]))] + [np.abs(lum(V.high(k) - ref)) for k in (V.nc, "D1_SS/1268101|patch", "D3_FF/1268101|patch")]
        opb = V.c("OPB_patch")
        out += [np.abs(lum(V.c(k) - opb)) for k in ("OPA_patch", V.nc, "D1_SS/1268101|patch", "D3_FF/1268101|patch", "D4_FF_native/1268101|patch")]
        ob = V.c("OPB_bin")
        out += [np.abs(lum(V.c(k) - ob)) for k in ("OPA_bin", "D1_SS/1268101|sub", "D3_FF/1268101|sub", "OPB_patch")]
    return max(float(e.max()) for e in out)


def show_err(ax, e, M, title):
    im = ax.imshow(np.maximum(e, M * 1e-5), norm=LogNorm(M * 1e-5, M), cmap="inferno")
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.axis("off")
    return im


def show_img(ax, x, white, title):
    ax.imshow(tone(x, white))
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.axis("off")


def colorbar(fig, ax, im, M):
    cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.01)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(f"|luminance difference| (log, [M·1e-5, M], M = {M:.3g}; one scale for every WL126D error map)", fontsize=7)


def fig_high(V, M, out):
    ref = V.ref[0]
    white = np.percentile(lum(ref), 99.5)
    tops = [("reference higher-order (HIGH), draw 1", ref), ("native ECRO HIGH", V.high(V.nc)),
            ("learned scalar chain (SS) in HIGH", V.high("D1_SS/1268101|patch")),
            ("learned functional chain (FF) in HIGH", V.high("D3_FF/1268101|patch"))]
    bots = [("reference draw 1 vs draw 2 (precision)", np.abs(lum(V.ref[0] - V.ref[1]))),
            ("native ECRO vs reference", np.abs(lum(V.high(V.nc) - ref))),
            ("SS chain vs reference", np.abs(lum(V.high("D1_SS/1268101|patch") - ref))),
            ("FF chain vs reference", np.abs(lum(V.high("D3_FF/1268101|patch") - ref)))]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.6))
    for ax, (t, x) in zip(axs[0], tops):
        show_img(ax, x, white, t)
    im = None
    for ax, (t, e) in zip(axs[1], bots):
        im = show_err(ax, e, M, t)
    colorbar(fig, axs[1, :], im, M)
    fig.suptitle(f"{TITLE[V.name]}: full-frame higher-order image (HIGH = native rest + cohort component + native tail), "
                 f"display white point shared in the top row", fontsize=11, color=INK)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fig_component(V, M, out):
    opb = V.c("OPB_patch")
    white = np.percentile(lum(opb), 99.5)
    tops = [("physical oracle, half B (reference)", opb), ("native ECRO cohort flight", V.c(V.nc)),
            ("learned scalar chain (SS)", V.c("D1_SS/1268101|patch")), ("learned functional chain (FF)", V.c("D3_FF/1268101|patch")),
            ("FF on native relation rays (diagnostic)", V.c("D4_FF_native/1268101|patch"))]
    bots = [("physical half A vs half B (precision)", "OPA_patch"), ("native ECRO vs physical", V.nc),
            ("SS vs physical", "D1_SS/1268101|patch"), ("FF vs physical", "D3_FF/1268101|patch"),
            ("FF on native rays vs physical", "D4_FF_native/1268101|patch")]
    fig, axs = plt.subplots(2, 5, figsize=(19, 8))
    for ax, (t, x) in zip(axs[0], tops):
        show_img(ax, x, white, t)
    im = None
    for ax, (t, k) in zip(axs[1], bots):
        im = show_err(ax, np.abs(lum(V.c(k) - opb)), M, t)
    colorbar(fig, axs[1, :], im, M)
    fig.suptitle(f"{TITLE[V.name]}: the cohort component alone through the camera readout (patch readout; white point = 99.5th "
                 f"percentile of the physical component)", fontsize=11, color=INK)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fig_sub(V, M, out):
    ob = V.c("OPB_bin")
    white = np.percentile(lum(ob), 99.5)
    tops = [("physical oracle binned by 4 x 4 subcell", ob), ("physical patch mean (no subcell structure)", V.c("OPB_patch")),
            ("SS chain, subcell readout", V.c("D1_SS/1268101|sub")), ("FF chain, subcell readout", V.c("D3_FF/1268101|sub"))]
    bots = [("physical half A vs half B (subcell)", "OPA_bin"), ("patch mean vs subcell oracle", "OPB_patch"),
            ("SS subcell vs subcell oracle", "D1_SS/1268101|sub"), ("FF subcell vs subcell oracle", "D3_FF/1268101|sub")]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.6))
    for ax, (t, x) in zip(axs[0], tops):
        show_img(ax, x, white, t)
    im = None
    for ax, (t, k) in zip(axs[1], bots):
        im = show_err(ax, np.abs(lum(V.c(k) - ob)), M, t)
    colorbar(fig, axs[1, :], im, M)
    fig.suptitle(f"{TITLE[V.name]}: spatial structure inside the receiver patches (subcell readout against the binned physical "
                 f"oracle)", fontsize=11, color=INK)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def bbox(mask, pad, shape):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = max(y1 - y0, x1 - x0, 32) + 2 * pad
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(0, min(cy - s // 2, shape[0] - s)), max(0, min(cx - s // 2, shape[1] - s))
    return slice(y0, y0 + s), slice(x0, x0 + s)


def fig_crop(V, M, region, label, out):
    ref = V.ref[0]
    sl = region
    opb = V.c("OPB_patch")
    w_h = np.percentile(lum(ref[sl]), 99.5)
    w_c = np.percentile(lum(opb[sl]), 99.5)
    rows = [[("reference HIGH", ref, w_h, None), ("native ECRO HIGH", V.high(V.nc), w_h, None),
             ("FF chain in HIGH", V.high("D3_FF/1268101|patch"), w_h, None),
             ("FF chain HIGH vs reference", None, None, np.abs(lum(V.high("D3_FF/1268101|patch") - ref)))],
            [("physical cohort component", opb, w_c, None), ("native ECRO cohort flight", V.c(V.nc), w_c, None),
             ("FF cohort component", V.c("D3_FF/1268101|patch"), w_c, None),
             ("FF component vs physical", None, None, np.abs(lum(V.c("D3_FF/1268101|patch") - opb)))]]
    fig, axs = plt.subplots(2, 4, figsize=(15, 8))
    im = None
    for i, row in enumerate(rows):
        for ax, (t, x, w, e) in zip(axs[i], row):
            if e is None:
                ax.imshow(tone(x[sl], w), interpolation="nearest")
                ax.set_title(t, fontsize=8.5, color=INK)
                ax.axis("off")
            else:
                im = show_err(ax, e[sl], M, t)
    colorbar(fig, axs[:, 3], im, M)
    fig.suptitle(f"{TITLE[V.name]}: crop on {label} (top: HIGH, own white point; bottom: cohort component, own white point)",
                 fontsize=11, color=INK)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def fig_edit(views, M, out):
    pairs = [(t1, t0) for t1, t0 in (("E2_T1_fix", "E2_T0_fix"), ("E2_T1_L119", "E2_T0_L119")) if t1 in views and t0 in views]
    fig, axs = plt.subplots(2 * len(pairs), 4, figsize=(17, 8.2 * len(pairs)), squeeze=False)
    im = None
    for p, (t1, t0) in enumerate(pairs):
        A, B = views[t0], views[t1]
        white = np.percentile(lum(B.c("OPB_patch")), 99.5)
        tops = [("before the edit: physical component", A.c("OPB_patch")), ("after the edit: physical component", B.c("OPB_patch")),
                ("after: FF, state rebuilt, weights frozen", B.c("D3_FF/1268101|patch")),
                ("after: stale FF (output reused)", B.c("STALE_D3_FF/1268101|patch"))]
        for ax, (t, x) in zip(axs[2 * p], tops):
            show_img(ax, x, white, t)
        bots = [("before: FF vs physical", np.abs(lum(A.c("D3_FF/1268101|patch") - A.c("OPB_patch")))),
                ("after: SS (rebuilt) vs physical", np.abs(lum(B.c("D1_SS/1268101|patch") - B.c("OPB_patch")))),
                ("after: FF (rebuilt) vs physical", np.abs(lum(B.c("D3_FF/1268101|patch") - B.c("OPB_patch")))),
                ("after: stale FF vs physical", np.abs(lum(B.c("STALE_D3_FF/1268101|patch") - B.c("OPB_patch"))))]
        for ax, (t, e) in zip(axs[2 * p + 1], bots):
            im = show_err(ax, e, M, t)
        axs[2 * p, 0].text(-.08, .5, TITLE[t1].split(",")[1].strip(), transform=axs[2 * p, 0].transAxes, rotation=90,
                           va="center", ha="right", fontsize=10, color=INK)
    colorbar(fig, axs[:, 3], im, M)
    fig.suptitle("E2 box-B edit (Stage E): cohort component before and after the edit, frozen learned weights", fontsize=11, color=INK)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def dotplot(rows, series, xlabel, title, out, ref_marks=None):
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.8))
    yl, seen, seen_mk = [], set(), set()
    for i, (lab, vals) in enumerate(rows):
        yl.append(lab)
        for j, (name, color, *mk) in enumerate(series):
            xs = vals.get(name)
            if xs is None:
                continue
            xs = [x for x in np.atleast_1d(xs) if x is not None and np.isfinite(x) and x > 0]
            if not xs:
                continue
            marker = mk[0] if mk else "o"
            hollow = marker != "o"
            ax.scatter(xs, [i + (j - (len(series) - 1) / 2) * 0.11] * len(xs), s=40 if hollow else 36, marker=marker,
                       facecolor="white" if hollow else color, edgecolor=color if hollow else "white",
                       linewidth=1.6 if hollow else 1.2, zorder=3, label=name if name not in seen else None)
            seen.add(name)
        if ref_marks:
            for mk, (mlab, style) in ref_marks.items():
                x = vals.get(mk)
                if x is not None and np.isfinite(x) and x > 0:
                    ax.plot([x, x], [i - .38, i + .38], style, color=INK2, lw=1.6, zorder=2, label=mlab if mk not in seen_mk else None)
                    seen_mk.add(mk)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(yl)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    fig.suptitle(textwrap.fill(title, 110), fontsize=11, color=INK, x=0.01, ha="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12 - 0.6 / max(len(rows), 1)), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def patch_mean_floor(run, name):
    """Relative L1 of the physical patch-mean component against the binned physical subcell oracle, mean of the
    two draws (computed from the stored images; the view JSON has no such entry)."""
    v = []
    for i in range(2):
        im = R.read(Path(run) / "images" / f"{name}__n1__{i}.npz")
        v.append(R.rel_l1_img(im["hl|OPB_patch"], im["hl|OPB_bin"]))
    return float(np.mean(v))


def comp_rows(res, readout, ref):
    rows = []
    for name, r in res.items():
        c = r["component"]
        g = lambda k: c[k][ref] if k in c else None
        nk = (("NC_sub" if "NC_sub" in c else nat_key(name)) if readout == "sub" else nat_key(name))
        rows.append((TITLE[name], {"native ECRO": g(nk),
                                   "learned scalar chain (SS)": [g(f"D1_SS/{s}|{readout}") for s in SEEDS],
                                   "learned functional chain (FF)": [g(f"D3_FF/{s}|{readout}") for s in SEEDS],
                                   "FF, rank-constrained coupling r16": g(f"D2_FF_r16/{SEEDS[0]}|{readout}"),
                                   "FF, rank-constrained coupling r256": g(f"D2_FF_r256/{SEEDS[0]}|{readout}"),
                                   "FF on native relation rays": [g(f"D4_FF_native/{s}|{readout}") for s in SEEDS],
                                   "prec": g("OPA_patch") if readout == "patch" else g("OPA_bin"),
                                   "floor": r.get("_floor") if readout == "sub" else None}))
    return rows


SERIES = [("native ECRO", NATIVE), ("learned scalar chain (SS)", SS), ("learned functional chain (FF)", FF),
          ("FF, rank-constrained coupling r16", FF, "D"), ("FF, rank-constrained coupling r256", FF, "s"),
          ("FF on native relation rays", FFN)]


def fig_frame(res, out):
    rows = []
    for name, r in res.items():
        mi_ = r["matched_impact"]
        rows.append((TITLE[name], {"native ECRO": mi_[nat_key(name)]["frame"],
                                   "learned scalar chain (SS)": [mi_[f"D1_SS/{s}|patch"]["frame"] for s in SEEDS],
                                   "learned functional chain (FF)": [mi_[f"D3_FF/{s}|patch"]["frame"] for s in SEEDS],
                                   "FF on native relation rays": [mi_[f"D4_FF_native/{s}|patch"]["frame"] for s in SEEDS],
                                   "prec": r["reference_precision_high"]["frame"]}))
    dotplot(rows, SERIES, "frame-level HIGH deviation caused by the cohort component, sum |C - C_physical| / sum HIGH (log)",
            "How much each cohort component moves the full HIGH image, against the HIGH reference precision", out,
            {"prec": ("HIGH reference precision (draw 1 vs draw 2)", "-")})


def fig_retention(res, out):
    rows = []
    for t1, t0 in (("E2_T0_fix", None), ("E2_T1_fix", "E2_T0_fix"), ("E2_T0_L119", None), ("E2_T1_L119", "E2_T0_L119")):
        if t1 not in res:
            continue
        tc = res[t1]["tables_class"]["moved"]
        d = {"learned scalar chain (SS)": [tc[f"D1_SS/{s}"]["patch"] for s in SEEDS],
             "learned functional chain (FF)": [tc[f"D3_FF/{s}"]["patch"] for s in SEEDS],
             "prec": tc["O_phys_halfA"]["patch"]}
        if t0:
            d["stale FF (before-edit output reused)"] = [tc[f"STALE_D3_FF/{s}"]["patch"] for s in SEEDS]
        rows.append((TITLE[t1], d))
    dotplot(rows, [("learned scalar chain (SS)", SS), ("learned functional chain (FF)", FF), ("stale FF (before-edit output reused)", FF, "X")],
            "receiver table error on the moved box-B receivers, patch readout (log)",
            "Stage E: frozen-weight reuse across the box-B edit (cohort receivers on box B)", out,
            {"prec": ("physical half A vs half B (precision)", "-")})


def fig_economics(res, out):
    rows = []
    for name in ("E2_T0_fix", "N5_W0"):
        if name not in res or "economics" not in res[name]:
            continue
        b = res[name]["economics"]["busy_seconds"]
        er = res[name]["economics_render"]
        # group: 0 = intrinsic learned mechanism, 1 = native ECRO, 2 = experimental dense-coupling apparatus, 3 = readout
        items = [("functional source encoding", b.get("encode"), 0), ("sender SS", b.get("sender/SS"), 0),
                 ("sender FF", b.get("sender/FF"), 0), ("projection FF", b.get("project/FF"), 0),
                 ("receiver FF", b.get("receiver/FF"), 0),
                 ("native ECRO whole-scene evaluation", b.get("native_frame"), 1),
                 ("coupling application FF (dense)", b.get("couple/FF"), 2),
                 ("dense coupling build", b.get("dense_coupling_build"), 2),
                 ("cohort dense banks + sender queries", b.get("cohort_dense_banks_and_sender_queries"), 2),
                 ("readout launch, 3 native tables", er.get("native3"), 3),
                 ("readout launch, + 1 learned table", er.get("native3_plus_learned"), 3)]
        for lab, v, g in items:
            if v is not None:
                rows.append((f"{TITLE[name].split(',')[0]}: {lab}", v * 1e3, g))
    groups = [("intrinsic learned mechanism", FF), ("native ECRO", NATIVE),
              ("experimental dense-coupling apparatus (not part of the mechanism)", "#9a9a9a"),
              ("camera readout launch (ECRO, all tables)", "#4d4d4d")]
    fig, ax = plt.subplots(figsize=(11, 0.38 * len(rows) + 2.2))
    for gi, (glab, gcol) in enumerate(groups):
        idx = [i for i, r in enumerate(rows) if r[2] == gi]
        ax.barh(idx, [rows[i][1] for i in idx], color=gcol, height=.6, label=glab)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for lab, _, _ in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("busy milliseconds (log; shared RTX 5080 under the duty cap: contended indications)")
    for i, (_, v, _) in enumerate(rows):
        ax.text(v * 1.05, i, f"{v:.3g} ms", va="center", fontsize=8, color=INK)
    ax.set_xlim(right=max(v for _, v, _ in rows) * 8)
    ax.legend(loc="upper center", bbox_to_anchor=(.35, -.06 - 1.2 / max(len(rows), 1)), ncol=2, fontsize=8.5)
    fig.suptitle(textwrap.fill("Economics: busy time per stage (median of 3; readout launches: mean of 8 after a warm-up). "
                               "Intrinsic mechanism cost is separated from the experimental dense-coupling apparatus.", 110),
                 fontsize=11, color=INK, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# -------------------------------------------------------------------- page ---

def fmt(x, d=3):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def summary_table(res, dec):
    h = ("<table><tr><th>View</th><th>Stage</th><th>Component precision</th><th>Native ECRO</th><th>SS (two seeds)</th>"
         "<th>FF (two seeds)</th><th>FF on native rays</th><th>Component gate</th><th>Spatial gate</th><th>Frame gate</th>"
         "<th>Cohort share of HIGH</th></tr>")
    rows = {**dec["stageD"]["views"]}
    for name, r in res.items():
        c = r["component"]
        g = lambda k: c[k]["OPB_patch"] if k in c else None
        dv = rows.get(name) or {}
        ev = dec["stageE"]["views"].get(name)
        h += (f"<tr><td>{TITLE[name]}</td><td>{r['stage']}</td><td>{fmt(r['component_precision']['patch'])}</td>"
              f"<td>{fmt(g(nat_key(name)))}</td><td>{fmt(g('D1_SS/1268101|patch'))} / {fmt(g('D1_SS/1268102|patch'))}</td>"
              f"<td>{fmt(g('D3_FF/1268101|patch'))} / {fmt(g('D3_FF/1268102|patch'))}</td>"
              f"<td>{fmt(g('D4_FF_native/1268101|patch'))} / {fmt(g('D4_FF_native/1268102|patch'))}</td>"
              f"<td>{dv.get('component', {}).get('status', '-') if dv else (ev or {}).get('advantage_at_T1', {}).get('status', '-')}</td>"
              f"<td>{dv.get('spatial', {}).get('status', '-') if dv else '-'}</td><td>{dv.get('frame', {}).get('status', '-') if dv else '-'}</td>"
              f"<td>{r['cohort_share']['frame']:.2e}</td></tr>")
    return h + "</table>"


HOWTO = [
    "HIGH is the ECRO higher-order image: at a camera pixel, the first surface reflects the outgoing radiance B of the second surface "
    "it sees, where B holds light that has already scattered at least twice. B = native rest + cohort component + native tail.",
    "The cohort component is the only part the learned chain replaces: light that leaves the cohort's sender patches (E2: the glossy "
    "panel; N5 / N7: the subsurface sphere) and arrives at the cohort's 16 diffuse receiver patches in one flight. Everything else "
    "(LOW, native rest, native tail, camera paths) is identical in every panel of a view.",
    "Physical oracle: the same component computed from dense physical incident samples at the receivers (half B = reference, half A = "
    "an independent repeat that shows the oracle's own noise).",
    "Native ECRO: the historical native table. SS: learned chain with scalar (bin-averaged) source and output. FF: learned chain with "
    "functional (within-bin spatial and angular) source and output. 'On native relation rays': the same learned sender and receiver "
    "fed through the native 8 relation rays per receiver address instead of the dense qualified coupling.",
    "Patch readout: one value per receiver patch. Subcell readout: 4 x 4 subcell averages of the bilinear reconstruction from the "
    "chain's four spatial probes, compared with the physical hits binned by subcell.",
    "Error maps: absolute luminance difference, log colour scale [M·1e-5, M] with one M for every error map of this package (value in "
    "the colour bars and manifest). Images: display white point per figure as stated in its title; image panels use seed 1268101 and "
    "native seed 1, draw 1. Numbers in the tables average both draws.",
    "Learned seeds 1268101 and 1268102 are two independent trainings. The economics timings were taken on the owner's RTX 5080 while "
    "it was shared with the owner's interactive workload, under the duty cap: contended indications.",
]


def main(run, E):
    run, E = Path(run), Path(E)
    E.mkdir(parents=True, exist_ok=True)
    dec_path = run / "decision_stageDE.json"
    if not dec_path.exists():
        dec_path = run / "decision_dev.json"
    dec = json.loads(dec_path.read_text())
    proto = json.loads((HERE / "protocol126D.json").read_text())["stageD"]
    ident = json.loads((run / "run_identity.json").read_text())
    specs = {s["view"]: s for s in proto["views"]}
    if ident.get("dev"):
        specs = {k: R.dev_spec(s, proto) for k, s in specs.items()}
    res = {}
    for name in specs:
        r = json.loads((run / "views" / f"{name}.json").read_text())
        r["_dev"] = ident.get("dev")
        r["_floor"] = patch_mean_floor(run, name)
        res[name] = r
    views = {n: View(run, specs[n], res[n]) for n in specs}
    M = error_maps(views)
    print("M", M, flush=True)
    fig_frame(res, E / "frame_level_effect_of_cohort_component_vs_reference_precision.png")
    dotplot(comp_rows(res, "patch", "OPB_patch"), SERIES, "relative L1 of the rendered cohort component against the physical oracle (log)",
            "Cohort component through the camera readout: error against the physical oracle (patch readout)",
            E / "cohort_component_error_patch_readout_by_view.png", {"prec": ("physical half A vs half B (precision)", "-")})
    dotplot(comp_rows(res, "sub", "OPB_bin"), SERIES, "relative L1 against the physical 4 x 4 subcell oracle (log)",
            "Spatial structure inside receiver patches: subcell readout against the binned physical oracle",
            E / "cohort_component_error_subcell_readout_by_view.png",
            {"prec": ("physical half A vs half B (precision)", "-"), "floor": ("physical patch mean (floor)", ":")})
    add("cohort_component_error_patch_readout_by_view.png", "Rendered cohort component: error by view and arm (patch readout, primary gate)",
        "Each dot: one learned seed (native ECRO: one table). The grey bar is the physical oracle's own precision (half A vs half B). The "
        "G_D_component gate compares FF with SS per seed (ADVANTAGE if FF <= 0.9 x SS).")
    add("cohort_component_error_subcell_readout_by_view.png", "Rendered cohort component: subcell readout (G_D_spatial)",
        "Against the physical hits binned by 4 x 4 subcell. The dotted bar is the error of the exact physical patch mean, i.e. of a "
        "perfect readout without within-patch structure: an arm left of it resolves within-patch structure. The grey bar is the "
        "binned oracle's precision.")
    add("frame_level_effect_of_cohort_component_vs_reference_precision.png", "Frame level: is the cohort component visible in HIGH?",
        "The deviation each arm's cohort component causes in the full HIGH image (exact: rest and tail are shared), against the "
        "draw-to-draw precision of the HIGH reference. Where every dot lies left of the bar, no frame-level comparison against the "
        "reference can separate the arms (G_D_frame NOT_RESOLVED).")
    if any(k.startswith("E2_T1") for k in res):
        fig_retention(res, E / "stage_e_box_b_edit_frozen_weight_retention.png")
        add("stage_e_box_b_edit_frozen_weight_retention.png", "Stage E: retention on the moved receivers",
            "Receiver table error (patch) on the 14 cohort receivers on box B, before (E2 views) and after the edit (E2 after-edit views). "
            "After the edit the learned weights are frozen and only the geometry-dependent state is rebuilt; 'stale' reuses the "
            "before-edit chain output unchanged.")
        fig_edit(views, M, E / "stage_e_box_b_edit_component_before_after_stale.png")
        add("stage_e_box_b_edit_component_before_after_stale.png", "Stage E: cohort component before and after the edit",
            "Top: physical component before and after the edit, the rebuilt FF chain and the stale FF output (white point: after-edit "
            "physical component). Bottom: errors against the physical oracle of the same geometry.")
    fig_economics(res, E / "economics_busy_time_per_stage.png")
    add("economics_busy_time_per_stage.png", "Economics (contended indications)",
        "Intrinsic mechanism: encoding, sender, projection, receiver. Experimental dense coupling: cohort dense banks, coupling build, "
        "couple. Readout launches: 16 (E2, 256 x 256) or 64 (SSS, 512 x 512) samples per pixel per launch.")
    for name, V in views.items():
        f = FILE[name]
        fig_high(V, M, E / f"{f}_high_full_frame_reference_native_ss_ff.png")
        add(f"{f}_high_full_frame_reference_native_ss_ff.png", f"{TITLE[name]}: full-frame HIGH",
            "Top: reference and the three composites (only the cohort component differs). Bottom: absolute error maps, one scale.")
        fig_component(V, M, E / f"{f}_cohort_component_physical_native_ss_ff.png")
        add(f"{f}_cohort_component_physical_native_ss_ff.png", f"{TITLE[name]}: cohort component alone",
            "The rendered cohort component of each arm through the same camera paths, and its error against the physical oracle.")
        fig_sub(V, M, E / f"{f}_cohort_component_subcell_readout.png")
        add(f"{f}_cohort_component_subcell_readout.png", f"{TITLE[name]}: subcell readout",
            "Within-patch structure: binned physical oracle, the patch mean, and the subcell readouts of the SS and FF chains.")
        opb = lum(V.c("OPB_patch"))
        top = opb >= np.quantile(opb[opb > 0], 0.995) if (opb > 0).any() else opb > 0
        crops = [(bbox(top, 12, opb.shape), "the pixels where the physical cohort component is largest (top 0.5 %)", "component_peak")]
        if V.spec["family"] == "sss":
            m = R.AB.MX.gate_masks(R.AB.load_refs(R.D115, V.spec["registry"], dict(R.registry()[V.spec["registry"]]))[1],
                                   R.registry()[V.spec["registry"]]["g"], R.registry()[V.spec["registry"]]["l"][0]["pos"])[0]
            crops.append((bbox(np.asarray(m["near"]) | np.asarray(m["disk"]), 8, opb.shape), "the sphere-floor near-contact region", "near_contact"))
        for sl, label, tag in crops:
            if sl is None:
                continue
            fig_crop(V, M, sl, label, E / f"{f}_crop_{tag}.png")
            add(f"{f}_crop_{tag}.png", f"{TITLE[name]}: crop on {label}",
                "Nearest-neighbour enlargement. Top: HIGH (reference, native, FF) and the FF HIGH error; bottom: the cohort component.")
    outcome = (f"Stage D: {dec['stageD']['outcome']}. Stage E: {dec['stageE']['outcome']}. "
               f"Contract failures: {sum(len(v) for v in dec['contract_failures'].values())}.")
    wide = lambda fn: ' class="wide"'
    fig_html = "\n".join(f'<figure{wide(f["file"])}><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}"><figcaption><b>'
                         f'{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL126D Stage D / E reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left}}
th{{background:#f3f3f3}}
.box{{background:#f6f6f6;border-left:4px solid #257de0;padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs{{display:none}}
figure.wide{{page:wide}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL126D Stages D and E: the learned H2 chain through the actual ECRO readout</h1>
<p>Worklog: docs/worklogs/126D_WORKLOG_H2_IMPLEMENTATION_AUDIT_AND_LEARNED_OPERATOR_RECOVERY.md. Code: experiments/ecro_dft126d/render126d.py
(protocol sections stageD / stageE of protocol126D.json). Machine: local RTX 5080 (owner placement), shared with the owner's interactive
use under a duty cap. Run root: {html.escape(str(run))}.</p>
<div class="box">{html.escape(outcome)}</div>
<h2>Per-view summary (patch readout; component error against the physical oracle, mean of two draws)</h2>
{summary_table(res, dec)}
<h2>How to read the figures</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
<h2 class="figs">Figures</h2>
{fig_html}
<h2 class="newpage">Files</h2><p>manifest.json lists every file of this folder with its sha256; the decision file and the view result files are copied
next to the figures.</p>
</body></html>'''
    copies = []
    for src in [dec_path, run / "run_identity.json"] + [run / "views" / f"{n}.json" for n in specs]:
        dst = E / (src.name if src.parent.name != "views" else f"view_{src.name}")
        shutil.copyfile(src, dst)
        copies.append({"file": dst.name, "from": str(src), "sha256": sha(dst)})
    (E / "index.html").write_text(page, encoding="utf-8", newline="\n")
    pdf = (E / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix="edge126d_")
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={pdf}",
                    (E / "index.html").resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man = {"batch": "WL126D Stages D and E", "run_root": str(run), "decision": dec_path.name, "error_map_scale_M": M,
           "error_map_display": "log, [M*1e-5, M], |luminance difference| (Rec. 709 weights), one M for every error map",
           "image_panels": "seed 1268101, native seed 1, draw 1; tables average both draws", "copies": copies,
           "figures": [{"file": f["file"], "title": f["title"], "sha256": sha(E / f["file"])} for f in FIGS],
           "index_html_sha256": sha(E / "index.html"), "index_pdf_sha256": sha(pdf),
           "note": "Presentation only; no decision reads this folder."}
    (E / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8", newline="\n")
    print(len(FIGS), "figures; pdf", pdf.stat().st_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / "results/dft126d/stageD", sys.argv[2] if len(sys.argv) > 2 else REPO / "evaluation/126D")
