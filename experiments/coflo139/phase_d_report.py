"""WL139 Stage 2 Phase D reviewer package: figures, HTML and its PDF, manifest (evaluation/139/phase_d/).

Reads the frozen Phase D outputs (results/coflo139/phase_d: references, groups, sequences, dielectric, scores.json,
accounting.json) and draws them; it computes no verdict (scores.json holds the frozen scoring)."""

import argparse
import hashlib
import html
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CLIP_PCT = 99.5
GROUPS = {"coat_iid_1": ["coat:test83_iid_1_L2"], "coat_iid_0": ["coat:test83_iid_0_L2"], "coat_hard_1": ["coat:test83_hard_1_L1"],
          "near": ["near:0", "near:1"], "sss": ["sss:0", "sss:2"], "area": ["area:baseline", "area:light_moved", "area:sphere_moved"]}
TITLE = {"coat:test83_iid_1_L2": "WL84 coated scene iid_1 (I1)", "coat:test83_iid_0_L2": "WL84 coated scene iid_0 (I1)",
         "coat:test83_hard_1_L1": "WL84 coated scene hard_1 (I1)", "near:0": "WL101 near-mirror tour, state 0 (I2)",
         "near:1": "WL101 near-mirror tour, state 1 (I2)", "sss:0": "WL101 subsurface sphere tour, state 0 (I3)",
         "sss:2": "WL101 subsurface sphere tour, state 2 (I3)", "area:baseline": "WL138 area-light room, baseline (I4)",
         "area:light_moved": "WL138 area-light room, light moved (I4)", "area:sphere_moved": "WL138 area-light room, sphere moved (I4)"}
SLUG = {"coat:test83_iid_1_L2": "wl84_coated_iid1", "coat:test83_iid_0_L2": "wl84_coated_iid0", "coat:test83_hard_1_L1": "wl84_coated_hard1",
        "near:0": "wl101_near_mirror_state0", "near:1": "wl101_near_mirror_state1", "sss:0": "wl101_subsurface_sphere_state0",
        "sss:2": "wl101_subsurface_sphere_state2", "area:baseline": "wl138_area_light_room_baseline",
        "area:light_moved": "wl138_area_light_room_light_moved", "area:sphere_moved": "wl138_area_light_room_sphere_moved"}
ARM = {"prod": "production (CoFLO)", "noG": "without Global tail", "scale": "untrained generator (scale only)",
       "oracle": "physical-operator oracle", "stale": "stale pre-edit state"}
SEQ = {"diffuse_to_glossy": "diffuse → glossy (area room)", "glossy_to_diffuse": "glossy → diffuse (area room)",
       "glossy_to_glossy": "coated glossy → coated glossy (WL84 iid_1)", "near_mirror_to_glossy": "near-mirror → glossy (WL101, secondary)",
       "surface_medium_surface": "surface → medium → surface (WL101 SSS)", "transmission_to_diffuse": "glass transmission → diffuse (S128 room)"}


def sha(p):
    data = Path(p).read_bytes()
    if Path(p).suffix in (".json", ".html"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def tag(view):
    return view.replace("@", "_at").replace(":", "_")


def tone(x, exposure):
    v = np.maximum(x, 0) / max(exposure, 1e-12)
    return np.clip(v / (1 + v), 0, 1) ** (1 / 2.2)


lum = lambda x: x.sum(-1)


class Data:
    def __init__(self, root):
        self.root = root

    def ref(self, view):
        r = np.load(self.root / "reference" / f"{tag(view)}_R0.npz")["R0"].mean(0)        # [3, H, W, 3]
        return {"n1": r[0], "n2": r[1], "n3p": r[2], "total": r.sum(0)}

    def group(self, group, view):
        zs = [np.load(self.root / "groups" / group / f"{tag(view)}_h{h}.npz") for h in (0, 1)]
        out = {}
        for k in zs[0].files:
            if k.startswith("roi_"):
                out[k] = zs[0][k].astype(bool)
            else:
                out[k] = (zs[0][k] + zs[1][k]) / 2
        return out


def bands(arr):
    return {"n1": arr[0], "n2": arr[1], "n3p": arr[2], "total": arr.sum(0)}


def signed(d, M):
    return np.sign(d) * np.sqrt(np.abs(d) / M)


def colorbar(fig, axes, im, M, label):
    cb = fig.colorbar(im, ax=axes, fraction=.02, pad=.01)
    ticks = np.array([-1, -.5, -.25, 0, .25, .5, 1])
    cb.set_ticks(ticks, labels=[f"{np.sign(t) * t * t * M:.3g}" for t in ticks])
    cb.set_label(label, fontsize=8)


def panel_grid(rows, M, title, out, roi):
    """rows: list of (row label, [(panel title, image or None, kind)]) with kind 'img' (exposure of the row's first image),
    'diff' (signed luminance difference) or 'mask'."""
    ncol = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.9 * ncol, 2.95 * len(rows)), squeeze=False)
    im_d = None
    for i, (label, panels) in enumerate(rows):
        imgs = [p[1] for p in panels if p[2] == "img" and p[1] is not None]
        exposure = max(float(np.percentile(lum(imgs[0])[roi], 99.5)), 1e-12) / 3 if imgs else 1.0
        for j in range(ncol):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if j >= len(panels) or panels[j][1] is None:
                ax.axis("off")
                continue
            name, img, kind = panels[j]
            if kind == "img":
                ax.imshow(tone(img / 3, exposure / 3))
            elif kind == "mask":
                ax.imshow(np.where(img, .85, .35), cmap="gray", vmin=0, vmax=1)
            else:
                im_d = ax.imshow(signed(img, M), cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_title(name, fontsize=8.5)
        axes[i, 0].set_ylabel(label, fontsize=9)
    if im_d is not None:
        colorbar(fig, axes.ravel().tolist(), im_d, M, "luminance difference (radiance, RGB sum; signed square-root scale)")
    fig.suptitle(title, fontsize=11.5)
    fig.savefig(out, dpi=105, bbox_inches="tight")
    plt.close(fig)


def fidelity_chart(scores, out):
    rows = [r for r in scores["rows"] if r["kind"] == "primary" and r["arm"] == "prod" and r["against"] == "R0"]
    keys = []
    for r in rows:
        k = (r["view"], r["pose"])
        if k not in keys:
            keys.append(k)
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    for band, c, dx in (("n3p", "#c8553d", -.12), ("total", "#2a6f97", .12)):
        for i, k in enumerate(keys):
            r = next((x for x in rows if (x["view"], x["pose"]) == k and x["band"] == band), None)
            if r is None:
                continue
            hollow = r["verdict"] == "NOT_EVALUABLE"
            ax.errorbar(i + dx, r["eps"], yerr=2 * r["se"], fmt="o", ms=7, color=c, ecolor=c, capsize=3,
                        mfc="white" if hollow else c)
    ax.axhline(.05, color="#555", ls="--", lw=1)
    ax.set_xticks(range(len(keys)), [f"{TITLE[v].split(' (')[0]}\npose {p}" for v, p in keys], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("debiased relative L2 against the camera reference")
    ax.grid(axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ls="", color="#c8553d", label="higher-order band n ≥ 3 (state)"),
               plt.Line2D([], [], marker="o", ls="", color="#2a6f97", label="total image (n = 1 + 2 + ≥ 3)"),
               plt.Line2D([], [], marker="o", ls="", color="#777", mfc="white", label="NOT_EVALUABLE (n_eff < 20)"),
               plt.Line2D([], [], ls="--", color="#555", label="tolerance 0.05")]
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False)
    ax.set_title("Production CoFLO against the independent camera reference, surface pixels (dots ± 2 SE)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out, dpi=125)
    plt.close(fig)


def arms_chart(scores, out):
    views = [v for v in TITLE if not v.startswith("coat")]
    fig, ax = plt.subplots(figsize=(12.5, 5))
    for arm, c, dx in (("prod", "#c8553d", -.2), ("noG", "#7a7a7a", 0), ("scale", "#2a6f97", .2)):
        for i, v in enumerate(views):
            r = next((x for x in scores["rows"] if x.get("view") == v and x.get("pose") == "A" and x["arm"] == arm
                      and x["against"] == "R0" and x["roi"] == "surface" and x["band"] == "n3p"), None)
            if r:
                ax.errorbar(i + dx, r["eps"], yerr=2 * r["se"], fmt="o", ms=7, color=c, ecolor=c, capsize=3)
    ax.axhline(.05, color="#555", ls="--", lw=1)
    ax.set_xticks(range(len(views)), [TITLE[v].split(" (")[0] for v in views], rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("debiased relative L2, band n ≥ 3, against R0")
    ax.grid(axis="y", color="#e4e4e4")
    ax.set_axisbelow(True)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=ARM[a]) for a, c in
                       (("prod", "#c8553d"), ("noG", "#7a7a7a"), ("scale", "#2a6f97"))] +
              [plt.Line2D([], [], ls="--", color="#555", label="tolerance 0.05")], fontsize=8.5, frameon=False)
    ax.set_title("Global tail and generator training: higher-order band error of three arms (dots ± 2 SE)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out, dpi=125)
    plt.close(fig)


def table(rows, head):
    h = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def fmt(v, d=4):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/coflo139/phase_d")
    ap.add_argument("--out", default="evaluation/139/phase_d")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--protocol-commit", default="dc7ef390")
    a = ap.parse_args()
    root, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scores = json.loads((root / "scores.json").read_text(encoding="utf-8"))
    acc = json.loads((root / "accounting.json").read_text(encoding="utf-8"))
    D = Data(root)
    figs = []

    fidelity_chart(scores, out / "production_vs_reference_error_all_configurations.png")
    figs.append(("production_vs_reference_error_all_configurations.png",
                 "Primary fidelity rows (D1): production against R0 on surface pixels, band n ≥ 3 and total image."))
    arms_chart(scores, out / "global_tail_and_training_effect_higher_order_error.png")
    figs.append(("global_tail_and_training_effect_higher_order_error.png",
                 "D2 and D3: production, the same state without the Global tail, and the untrained (scale-only) generator."))

    # ---- collect every image panel first, so the difference scale M is shared by the whole package
    G = {g: {v: D.group(g, v) for v in vs} for g, vs in GROUPS.items()}
    R = {v: D.ref(v) for vs in GROUPS.values() for v in vs}
    RB = {v: D.ref(v + "@B") for v in ("coat:test83_iid_1_L2", "near:0", "sss:0", "area:baseline")}
    seqs = {s: np.load(root / "sequences" / f"{s}.npz") for s in SEQ}
    diel = np.load(root / "dielectric" / "S128.npz")
    pool = []

    def add(d, roi):
        pool.append(np.abs(d)[roi])
        return d

    plans = []                                       # (figure name, caption, rows, title, roi)
    for g, vs in GROUPS.items():
        for v in vs:
            x, r = G[g][v], R[v]
            roi = x["roi_surface@A"]
            prod = bands(x["prod@A"])
            row_t = [("reference R0", r["total"], "img"), (ARM["prod"], prod["total"], "img"),
                     ("production − R0", add(lum(prod["total"]) - lum(r["total"]), roi), "diff"), ("scored pixels", roi, "mask")]
            row_h = [("reference R0", r["n3p"], "img"), (ARM["prod"], prod["n3p"], "img")]
            row_d = [("", None, "img"), ("production − R0", add(lum(prod["n3p"]) - lum(r["n3p"]), roi), "diff")]
            for arm in ("noG", "scale", "oracle"):
                if f"{arm}@A" in x:
                    b = bands(x[f"{arm}@A"])
                    row_h.append((ARM[arm], b["n3p"], "img"))
                    row_d.append((f"{ARM[arm]} − R0", add(lum(b["n3p"]) - lum(r["n3p"]), roi), "diff"))
            name = f"{SLUG[v]}_reference_vs_production_and_arms.png"
            plans.append((name, f"{TITLE[v]}, camera pose A. First row: total image. Second and third rows: band n ≥ 3 of each arm "
                                f"and its difference from R0.",
                          [("total image", row_t), ("band n ≥ 3", row_h), ("difference", row_d)],
                          f"{TITLE[v]}: reference against production and diagnostic arms (pose A)", roi))
            if v in RB and "prod@B" in x:
                rb, roiB = RB[v], x["roi_surface@B"]
                pb = bands(x["prod@B"])
                rows = [("total image", [("reference R0, pose B", rb["total"], "img"), ("reused state, pose B", pb["total"], "img"),
                                         ("reused − R0", add(lum(pb["total"]) - lum(rb["total"]), roiB), "diff"), ("scored pixels", roiB, "mask")]),
                        ("band n ≥ 3", [("reference R0, pose B", rb["n3p"], "img"), ("reused state, pose B", pb["n3p"], "img"),
                                        ("reused − R0", add(lum(pb["n3p"]) - lum(rb["n3p"]), roiB), "diff")])]
                name = f"{SLUG[v]}_second_camera_pose_reference_vs_reused_state.png"
                plans.append((name, f"{TITLE[v]}: camera pose B read from the state built for pose A (no state build for pose B).",
                              rows, f"{TITLE[v]}: second camera pose, reference against the reused state", roiB))
            if "stale@A" in x:
                st = bands(x["stale@A"])
                rows = []
                for band, lab in (("total", "total image"), ("n3p", "band n ≥ 3")):
                    rows.append((lab, [("edited reference R0", r[band], "img"), ("updated state", prod[band], "img"),
                                       ("stale pre-edit state", st[band], "img"),
                                       ("updated − R0", add(lum(prod[band]) - lum(r[band]), roi), "diff"),
                                       ("stale − R0", add(lum(st[band]) - lum(r[band]), roi), "diff")]))
                src = next(s for s in vs if s != v and s in (vs[0],))
                name = f"{SLUG[v]}_edit_from_{SLUG[src].split('_')[-1]}_updated_vs_stale_state.png"
                plans.append((name, f"Edit {TITLE[src]} → {TITLE[v]}: the rebuilt state against the stale pre-edit state, both read "
                                    f"through the edited configuration's camera records. Bands n = 1, 2 are physical and recomputed in both.",
                              rows, f"Edit to {TITLE[v]}: updated against stale state", roi))
            if "phys_Yh@A" in x:
                yh = x["phys_Yh@A"]
                el = x["part_explicit@A"] + x["part_learned@A"]
                ex = x["part_explicit@A"]
                eo = x["part_explicit_orders@A"]
                es = x["part_explicit@A"] + x["part_learned_scale@A"]
                rows = [("state reading", [("light-traced b3 … b(D−1)", yh, "img"), ("explicit + learned Global", el, "img"),
                                           ("explicit + untrained generator", es, "img"), ("explicit b3 only", ex, "img"),
                                           ("explicit repeated composition", eo, "img")]),
                        ("difference", [("", None, "img"), ("− light-traced", add(lum(el) - lum(yh), roi), "diff"),
                                        ("− light-traced", add(lum(es) - lum(yh), roi), "diff"),
                                        ("− light-traced", add(lum(ex) - lum(yh), roi), "diff"),
                                        ("− light-traced", add(lum(eo) - lum(yh), roi), "diff")])]
                name = f"{SLUG[v]}_state_space_learned_global_vs_light_traced.png"
                plans.append((name, f"{TITLE[v]}: state-space control. Every panel is read through the same camera records, so camera-side "
                                    f"and reference noise do not enter.", rows,
                              f"{TITLE[v]}: higher orders in state space, learned Global against light-traced states", roi))
    for chunk, names in ((1, list(SEQ)[:3]), (2, list(SEQ)[3:])):
        rows = []
        for s in names:
            z = seqs[s]
            roi = z["roi_surface"].astype(bool)
            m = lambda k: (z[f"{k}_h0"] + z[f"{k}_h1"]) / 2
            ph, le = m("phys"), m("learned")
            p = [("light-traced state", ph, "img"), ("learned operators", le, "img"),
                 ("learned − light-traced", add(lum(le) - lum(ph), roi), "diff")]
            if "oracle_h0" in z.files:
                orc = m("oracle")
                p += [("oracle operators", orc, "img"), ("oracle − light-traced", add(lum(orc) - lum(ph), roi), "diff")]
            rows.append((SEQ[s], p))
        roi_any = np.ones_like(seqs[names[0]]["roi_surface"], dtype=bool)
        name = f"interaction_sequences_part{chunk}_learned_vs_light_traced_states.png"
        plans.append((name, "Sequence-resolved compositions (I6), state space: only the listed interaction order is allowed at each "
                            "transport order, in the learned arm and in the light-traced control.", rows,
                      f"Interaction sequences ({chunk}/2): learned against light-traced states", roi_any))
    roi = diel["roi_surface"].astype(bool)
    md = lambda k: (diel[f"{k}_h0"] + diel[f"{k}_h1"]) / 2
    rows = []
    for st, ref, lab in (("q", "phys_q", "first-order state q (b1)"), ("single", "phys_Y2", "Single-flight state (b2)"),
                         ("explicit", "phys_b3", "explicit state b3")):
        rr = md(ref)
        rows.append((lab, [("light-traced", rr, "img"), ("learned boundary (WL130B)", md(f"learn_{st}"), "img"),
                           ("physical boundary", md(f"phys_{st}"), "img"), ("uninformed split", md(f"uninformed_{st}"), "img"),
                           ("learned − light-traced", add(lum(md(f"learn_{st}")) - lum(rr), roi), "diff"),
                           ("uninformed − light-traced", add(lum(md(f"uninformed_{st}")) - lum(rr), roi), "diff")]))
    plans.append(("wl130b_glass_sphere_s128_boundary_arms_vs_light_traced_states.png",
                  "I5 S128 glass sphere room in state space: the learned WL130B boundary response, the physical boundary, and the "
                  "uninformed energy-split ablation, each against the light-traced states.", rows,
                  "WL130B glass sphere (S128): boundary arms against light-traced states", roi))
    M = float(np.percentile(np.concatenate(pool), CLIP_PCT))
    for name, cap, rows, title, roi in plans:
        panel_grid(rows, M, title, out / name, roi)
        figs.append((name, cap))

    # ---- tables
    F = scores["findings"]
    prim = [r for r in scores["rows"] if r["kind"] == "primary" and r["arm"] == "prod" and r["against"] == "R0"]
    d1_rows = [[html.escape(TITLE[r["view"]]), r["pose"], {"n3p": "n ≥ 3", "total": "total"}[r["band"]], fmt(r["eps"]), fmt(r["se"]),
                f"{r['n_eff']:.0f}", fmt(r["energy"], 3), r["verdict"]] for r in prim]
    cam_rows = [[html.escape(TITLE[r["view"]]), r["pose"], r["band"], fmt(r["eps"]), fmt(r["se"]), f"{r['n_eff']:.0f}", r["verdict"]]
                for r in scores["rows"] if r["kind"] == "secondary" and r["arm"] == "prod" and r["roi"] == "surface"
                and r["band"] in ("n1", "n2")]
    MARM = {"prod": "production (CoFLO)", "noG": "without Global tail", "scale": "untrained generator (scale only)",
            "stale": "stale pre-edit state"}
    MARM["oracle"] = "physical-response operators (oracle, no generator)"
    arm_rows = [[html.escape(TITLE[r["view"]]), r["pose"], MARM[r["arm"]], {"n3p": "n ≥ 3"}.get(r["band"], r["band"]),
                 fmt(r["eps"]), fmt(r["se"]), f"{r['n_eff']:.0f}", fmt(r["energy"], 3), r["verdict"]]
                for r in scores["rows"] if r["roi"] == "surface" and r["against"] == "R0" and r["arm"] in ("noG", "scale", "oracle")
                and r["band"] in ("n3p", "total")]
    med_rows = [[html.escape(TITLE[r["view"]]), r["pose"], MARM.get(r["arm"], r["arm"]), {"n3p": "n ≥ 3"}.get(r["band"], r["band"]),
                 fmt(r["eps"]), fmt(r["se"]), f"{r['n_eff']:.0f}", fmt(r["energy"], 3), r["verdict"]]
                for r in scores["rows"] if r["roi"] == "medium" and r["against"] == "R0"]
    d23 = [[html.escape(TITLE[v]), f"{F['D2_global_tail'][v]['delta']:+.4f} ± {F['D2_global_tail'][v]['se']:.4f}",
            F["D2_global_tail"][v]["finding"], f"{F['D3_training'][v]['delta']:+.4f} ± {F['D3_training'][v]['se']:.4f}",
            F["D3_training"][v]["finding"]] for v in F["D2_global_tail"]]
    d4 = []
    for e, d in F["D4_edit"].items():
        src, dst = e.split("->")
        def row(arm, band):
            return next((r for r in scores["rows"] if r.get("view") == dst and r["arm"] == arm and r["against"] == "R0"
                         and r["roi"] == "surface" and r["band"] == band), None)
        cells = []
        for arm in ("prod", "stale"):
            for band in ("n3p", "total"):
                r = row(arm, band)
                cells.append(f"{fmt(r['eps'])} ({r['verdict']})" if r else "—")
        d4.append([html.escape(f"{TITLE[src]} → {TITLE[dst]}"), *cells, d["update"], d["stale"]["finding"],
                   f"{d['stale']['delta']:+.4f} ± {d['stale']['se']:.4f}"])
    d5 = [[html.escape(TITLE[v]), d["verdict"], d["finding"]] for v, d in F["D5_camera_reuse"].items()]
    seq_rows = []
    for r in scores["rows"]:
        if r["band"] == "sequence":
            seq_rows.append([html.escape(SEQ[r["sequence"]]), r["arm"], fmt(r["eps"]), fmt(r["se"]), f"{r['n_eff']:.0f}",
                             fmt(r["energy"], 3), r["verdict"]])
    diel_rows = [[r["arm"], r["against"], fmt(r["eps"]), fmt(r["se"]), f"{r['n_eff']:.0f}", fmt(r["energy"], 3), r["verdict"]]
                 for r in scores["rows"] if r["kind"] == "primary" and r["band"] == "state"]
    state_rows = [[html.escape(TITLE[r["view"]]), html.escape(r["arm"]), html.escape(r["against"]), fmt(r["eps"]), fmt(r["se"]),
                   fmt(r["energy"], 3), r["verdict"]] for r in scores["rows"] if r["kind"] == "state"]
    d8 = [[html.escape(TITLE[v]), fmt(d.get("n3p_of_total"), 3), fmt(d.get("learned_of_n3p"), 3)] for v, d in F["D8_learned_share"].items()]
    acc_rows = []
    for g, vs in GROUPS.items():
        rec = json.loads((root / "groups" / g / "records.json").read_text(encoding="utf-8"))
        for v in vs:
            hs = rec["configs"][v]
            t = lambda k: np.mean([hs[h]["timing"].get(k, np.nan) for h in ("h0", "h1")])
            acc_rows.append([html.escape(TITLE[v]), str(hs["h0"]["patches"]), fmt(hs["h0"]["state_bytes"] / 1e9, 2),
                             fmt(t("state_build_total"), 1), fmt(t("peak_gb_build"), 2), fmt(t("camera_trace_A"), 1),
                             fmt(t("camera_read_A"), 2), fmt(t("edit_to_frame"), 1), fmt(t("state_arm_scale"), 1)])
    par_rows = [[k, f"{v:,}", html.escape(json.dumps(acc["training_seconds"].get(k, acc["training_seconds"].get(k + "_steps_total"))))]
                for k, v in acc["parameters"].items()]

    css = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1d2b36;line-height:1.45}
h1{font-size:22px}h2{font-size:17px;margin-top:28px}table{border-collapse:collapse;font-size:12px;margin:8px 0 16px}
td,th{border:1px solid #cfd6dc;padding:3px 7px;text-align:left}th{background:#eef2f5}
figure{margin:18px 0}figcaption{font-size:12.5px;color:#36454f}img{max-width:100%}
@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}
@media print{body{max-width:none;margin:0}figure{page:wide;break-before:page;break-inside:avoid}
img{max-height:6.4in;object-fit:contain;break-inside:avoid}h2{break-after:avoid}h2.figs{display:none}table{break-inside:auto}tr{break-inside:avoid}}"""
    fig_html = "".join(f'<figure><img src="{n}" alt="{html.escape(n)}"><figcaption><b>{html.escape(n)}</b> — {html.escape(c)}'
                       f"</figcaption></figure>" for n, c in figs)
    d7 = F["D7_dielectric"]
    body = f"""<h1>WL139 Stage 2 Phase D — evaluation of the canonical CoFLO framework</h1>
<p>Frozen protocol <code>experiments/coflo139/protocol_phase_d.json</code> (commit {html.escape(a.protocol_commit)}); package from commit
{html.escape(a.commit)}. Outputs: <code>{html.escape(root.as_posix())}</code>. All verdicts are the frozen scoring
(<code>phase_d_score.py</code> → <code>scores.json</code>); this page draws them and adds no verdict.</p>
<h2>How to read the figures</h2>
<ul><li><b>Bands</b>: n = 1 and n = 2 are physical next-event estimates at the camera-side vertices x1 and x2 (Eq. 18); n ≥ 3 is the
camera-independent CoFLO state read at x2 (single + explicit + learned Global). On the medium boundary the medium's states are read at every band.</li>
<li><b>production (CoFLO)</b>: R2 with the frozen Phase C learned components. <b>without Global tail</b>: n ≥ 3 = single + explicit.
<b>untrained generator</b>: the Phase C scale-only generator on the same source and coupling seed. <b>oracle</b>: physical-response
operators (control, not production). <b>stale</b>: the pre-edit state read through the edited configuration's camera records.</li>
<li><b>State space</b>: learned states against physical light-traced states read through the same camera records (no camera-side or reference noise).</li>
<li>Radiance panels share one display exposure per row; difference maps share one signed square-root scale over the whole package,
M = {M:.4g} ({CLIP_PCT}th percentile of the absolute luminance difference over the scored pixels of every difference panel); larger values are clipped. The scale is shared across configurations, so differences in the low-radiance WL84 coated scenes are close to zero on it; the tables carry the quantitative comparison.</li>
<li>Verdicts (stats_b): ADEQUATE (eps ≤ 0.05 and SE ≤ 0.015), INADEQUATE (eps − 2 SE &gt; 0.05), PRECISION_LIMITED otherwise,
NOT_EVALUABLE when n_eff &lt; 20. eps is the debiased relative L2 of luminance over 8 × 8 blocks of two independent halves.</li></ul>
<h2>D1 fidelity: production against R0 (primary)</h2>{table(d1_rows, ["configuration", "pose", "band", "eps", "SE", "n_eff", "energy ratio", "verdict"])}
<h2>Camera-side physical bands n = 1, 2 (secondary)</h2>{table(cam_rows, ["configuration", "pose", "band", "eps", "SE", "n_eff", "verdict"])}
<h2>Diagnostic arms against R0, surface ROI (secondary)</h2><p>The oracle arm uses operators compiled from the scene's own physical BSDFs and, as frozen, has no generator: its n ≥ 3 band is single (+ explicit b<sub>3</sub>) only and lacks the Global tail.</p>{table(arm_rows, ["configuration", "pose", "arm", "band", "eps", "SE", "n_eff", "energy ratio", "verdict"])}
<h2>Medium boundary ROI, WL101 SSS sphere (secondary)</h2><p>Pixels whose 16 jittered rays all hit the medium boundary. On this boundary every band, n = 1 included, is read from the medium's outgoing states, so these rows test the medium response itself; they are secondary in the frozen protocol and do not enter D1.</p>{table(med_rows, ["configuration", "pose", "arm", "band", "eps", "SE", "n_eff", "energy ratio", "verdict"])}
<h2>D2 Global tail and D3 training (band n ≥ 3, pose A)</h2>
<p>delta = eps(arm) − eps(production); the finding needs delta ≥ 0.05 and delta − 1.96 SE &gt; 0.</p>
{table(d23, ["configuration", "D2 delta (without Global tail)", "D2", "D3 delta (untrained generator)", "D3"])}
<h2>D4 edits</h2>{table(d4, ["edit", "updated n ≥ 3", "updated total", "stale n ≥ 3", "stale total", "update", "stale finding", "stale delta (total)"])}
<h2>D5 camera reuse (pose B from the pose-A state)</h2>{table(d5, ["configuration", "pose-B total verdict", "finding"])}
<h2>D6 interaction sequences (state space)</h2>{table(seq_rows, ["sequence", "arm", "eps", "SE", "n_eff", "energy ratio", "verdict"])}
<h2>D7 dielectric (I5)</h2><p>Stage 1 requalification: <b>{d7['requalify']['finding']}</b> (S128 {d7['requalify']['arrays']['S128']},
L132 {d7['requalify']['arrays']['L132']} arrays bitwise equal). Energy split: <b>{d7['split']}</b>.</p>
{table(diel_rows, ["arm", "against", "eps", "SE", "n_eff", "energy ratio", "verdict"])}
<h2>State-space rows (secondary)</h2>{table(state_rows, ["configuration", "state", "against", "eps", "SE", "energy ratio", "verdict"])}
<h2>D8 learned share (descriptive)</h2>{table(d8, ["configuration", "n ≥ 3 share of total", "learned share of n ≥ 3"])}
<h2>Resource accounting (local RTX 5080, mean of the two halves)</h2>
{table(acc_rows, ["configuration", "patches", "state GB (host)", "state build s", "peak GPU GB (torch)", "camera trace s", "camera read s", "edit-to-frame s", "scale-only arm s"])}
<p>Learned components (Phase C): parameters and training seconds.</p>{table(par_rows, ["component", "parameters", "training seconds"])}
<h2 class="figs">Figures</h2>{fig_html}"""
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>WL139 Phase D</title><style>{css}</style></head><body>{body}</body></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    pdf = out / "index.pdf"
    if pdf.exists():
        pdf.unlink()
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf.resolve()}", (out / "index.html").resolve().as_uri()], check=False, timeout=240)
        last = -1
        for _ in range(90):
            if pdf.exists() and pdf.stat().st_size == last:
                break
            last = pdf.stat().st_size if pdf.exists() else -1
            time.sleep(1)
    shutil.copy(root / "scores.json", out / "phase_d_scores.json")
    shutil.copy(root / "accounting.json", out / "phase_d_accounting.json")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = dict(worklog="139", part="Stage 2 Phase D", results=root.as_posix(), commit=a.commit, protocol_commit=a.protocol_commit,
                    difference_scale_M=M, difference_scale_rule=f"{CLIP_PCT}th percentile of |luminance difference| over the scored pixels "
                    "of every difference panel", checksum_convention="SHA-256 with LF newlines for JSON and HTML; byte SHA-256 otherwise",
                    files={p.name: sha(p) for p in files})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(dict(out=str(out), figures=[n for n, _ in figs], M=M)))


if __name__ == "__main__":
    main()
