"""WL129 reviewer package (presentation only, post hoc; no decision reads it).

Reads a local mirror of the LabServer69 run root (~/rest_apf129/results: analysis/, E/, G/, H/, F/, contracts/, carriers/, viz/)
and writes evaluation/129/: figures, index.html, its PDF (Edge headless, one figure per page) and manifest.json (sha256 of every
file, plus the provenance of every copied result file).

usage: python experiments/ecro_apf129/package129.py [results_mirror] [out_dir]
"""
import hashlib
import html
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROTO = json.loads((HERE / "protocol" / "apf129.json").read_text())
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
B1C, A1C, RC, B0C = "#257de0", "#f47230", "#8e5cd9", "#666666"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LUM = np.array([0.2126, 0.7152, 0.0722])
CASES = ["bmw", "lr3", "H1", "H2", "H3"]
CASE_NAME = {"bmw": "BMW27 smooth NoGlass", "lr3": "LR3 living room", "H1": "H1 synthetic: small reflectors in a room",
             "H2": "H2 synthetic", "H3": "H3 synthetic"}
ARMS = ["B1", "A1", "R_iid", "R_S", "R_A", "R_SA"]
ARM_NAME = {"B1": "B1 persistent control", "A1": "A1 adaptive partition", "R_iid": "R-Control iid", "R_S": "R-Control S",
            "R_A": "R-Control A", "R_SA": "R-Control SA"}
ARM_STYLE = {"B1": (B1C, "o"), "A1": (A1C, "D"), "R_iid": (RC, "v"), "R_S": (RC, "^"), "R_A": (RC, "s"), "R_SA": (RC, "P")}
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


def load(p):
    return json.loads(Path(p).read_text())


def add(file, title, caption, wide=False):
    FIGS.append(dict(file=file, title=title, caption=caption, wide=wide))


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ patch support
def patch_colors(n, seed=129):
    rng = np.random.default_rng(seed)
    h = rng.random(n); s = 0.45 + 0.4 * rng.random(n); v = 0.65 + 0.35 * rng.random(n)
    i = np.floor(h * 6).astype(int) % 6; f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v]); g = np.choose(i, [t, v, v, q, p, p]); b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], 1)


def support_image(pid, shade, sid, N):
    col = patch_colors(N)
    im = np.ones(pid.shape + (3,))
    hit = sid >= 0
    ok = pid >= 0
    im[hit & ~ok] = (0.15, 0.15, 0.15)                     # hit without a patch (back face of a one-sided surface)
    sh = (0.35 + 0.65 * np.clip(shade, 0, 1))[..., None]
    im[ok] = col[pid[ok]] * sh[ok]
    # patch boundaries
    e = np.zeros(pid.shape, bool)
    e[:, 1:] |= pid[:, 1:] != pid[:, :-1]; e[1:, :] |= pid[1:, :] != pid[:-1, :]
    im[e & hit] = im[e & hit] * 0.35
    return im


def fig_support(root, out):
    for case in CASES:
        p = root / "viz" / f"viz_{case}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        tags = sorted({k.split("__")[0] for k in z.files if k.endswith("__shade")})
        N = len(z["B1__area"])
        for tag in tags:
            fig, axs = plt.subplots(1, 2, figsize=(13, 4.0))
            for ax, arm in zip(axs, ("B1", "A1")):
                pid = z[f"{tag}__{arm}__pid"]
                ax.imshow(support_image(pid, z[f"{tag}__shade"], z[f"{tag}__sid"], N))
                vis = len(np.unique(pid[pid >= 0]))
                ax.set_title(f"{ARM_NAME[arm]}: {vis} patches visible (N = {N} in the scene)", fontsize=9, color=INK)
                ax.axis("off"); ax.grid(False)
            fig.suptitle(f"{CASE_NAME[case]}, camera {tag}: first-hit patch support", fontsize=11, color=INK)
            name = f"patch_support_{case}_{tag}.png"
            save(fig, out, name)
            add(name, f"Patch support, {CASE_NAME[case]}, camera {tag}",
                "Each colour is one patch (random colour per patch id, shaded by |n·d|, darkened at patch boundaries). Dark grey: a "
                "surface hit with no patch (the back of a one-sided surface). This is the geometric support of the carrier, not "
                "radiance. Both arms have exactly the same patch count N; A1 was fitted once at T0 and held fixed.", wide=True)


# ------------------------------------------------------------------------------------------------ Module E
def fig_E_primary(res, out):
    pf = PROTO["moduleE"]["primary_field"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ys = np.arange(len(CASES))[::-1]
    for y, case in zip(ys, CASES):
        if case not in res:
            continue
        s = res[case]["summary"][pf]
        ax.plot([s["ref_noise_l1"]], [y], marker="|", ms=16, color=INK2, ls="none")
        for k, arm in enumerate(ARMS):
            c, m = ARM_STYLE[arm]
            ax.plot([s[arm]["total_l1"]], [y + (k - 2.5) * 0.11], marker=m, color=c, ls="none", ms=6.5,
                    mfc=c if arm in ("B1", "A1") else "white", label=ARM_NAME[arm] if y == ys[0] else None)
    ax.plot([], [], marker="|", ms=12, color=INK2, ls="none", label="reference noise floor (half-split)")
    ax.set_yticks(ys); ax.set_yticklabels([CASE_NAME[c] for c in CASES])
    ax.set_xlabel(f"total relative L1 of E1 against the path-traced reference ({pf} field, 4096 query points)")
    ax.set_xlim(left=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5)
    ax.set_title(f"Module E, primary field ({pf}): total error per arm", fontsize=11, color=INK)
    name = "moduleE_primary_total_error_by_arm.png"
    save(fig, out, name)
    add(name, "Module E primary field: total error per arm and case",
        "Relative L1 = Σ_queries Σ_bins |E1 − reference| / Σ reference. B1 and A1 differ only in the spatial partition (same N, "
        "same 512 rays per patch, same 64 bins); the four R-Control arms keep the B1 partition and change only the placement of "
        "the 512 relation rays. All arms share the same reference rays (common random numbers).")


def fig_E_ratio(an, out):
    fields = list(next(iter(an["E"].values()))["fields"].keys())
    fig, axs = plt.subplots(1, len(CASES), figsize=(15, 3.8), sharey=True)
    for ax, case in zip(axs, CASES):
        if case not in an["E"]:
            ax.axis("off"); continue
        F = an["E"][case]["fields"]
        ys = np.arange(len(fields))[::-1]
        ax.axvspan(0.95, 1.05, color="#f0f0f0", zorder=0)
        ax.axvline(1, color=INK2, lw=1)
        for y, f in zip(ys, fields):
            r = F[f]; lo, hi = r["ci"]
            col = A1C if r["outcome"] == "IMPROVE" else B1C if r["outcome"] == "DEGRADE" else INK2
            ax.plot([lo, hi], [y, y], color=col, lw=2)
            ax.plot([r["ratio_A1_B1"]], [y], "D", color=col, ms=6)
        ax.set_yticks(ys); ax.set_yticklabels(fields)
        ax.set_title(CASE_NAME[case].split(":")[0], fontsize=9.5, color=INK)
        ax.set_xlabel("L1(A1) / L1(B1)")
    fig.suptitle("Module E: A1 / B1 total-error ratio with paired 95 % bootstrap interval (queries resampled)", fontsize=11, color=INK)
    name = "moduleE_A1_over_B1_ratio_by_field.png"
    save(fig, out, name)
    add(name, "Module E: A1 / B1 error ratio per field and case",
        "Diamond: ratio of summed per-query L1 (A1 / B1); bar: paired bootstrap 95 % interval (2000 resamples of the 4096 "
        "queries). Grey band: the frozen equivalence margin 0.95–1.05. Orange = IMPROVE (ratio ≤ 0.95 and interval below 1), "
        "blue = DEGRADE (ratio ≥ 1.05 and interval above 1), grey = EQUIVALENT, by the frozen rule.", wide=True)


def fig_E_decomp(res, out):
    pf = PROTO["moduleE"]["primary_field"]
    comps = [("total_l1", "total"), ("relation_l1", "relation (native − dense)"), ("readout_l1", "readout (dense − projected ref.)"),
             ("projection_l1", "projection (projected ref. − ref.)")]
    fig, axs = plt.subplots(1, len(comps), figsize=(15, 3.8), sharey=True)
    ys = np.arange(len(CASES))[::-1]
    for ax, (k, lab) in zip(axs, comps):
        for y, case in zip(ys, CASES):
            if case not in res:
                continue
            s = res[case]["summary"][pf]
            for arm, dy in (("B1", 0.12), ("A1", -0.12)):
                c, m = ARM_STYLE[arm]
                ax.plot([s[arm][k]], [y + dy], m, color=c, ms=6, label=ARM_NAME[arm] if (y == ys[0] and k == "total_l1") else None)
        ax.set_title(lab, fontsize=9.5, color=INK); ax.set_xlim(left=0)
        ax.set_yticks(ys); ax.set_yticklabels([c for c in CASES])
    axs[0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle(f"Module E error components ({pf} field; relative L1, each against Σ reference)", fontsize=11, color=INK)
    name = "moduleE_error_components_primary_field.png"
    save(fig, out, name)
    add(name, "Module E: error components of the primary field",
        "The per-query error splits as (native − dense relation) + (dense − projected reference) + (projected − true "
        "reference); each panel shows the L1 of one term, so the panels do not add up (triangle inequality). The readout and "
        "projection terms are those of the Amendment 2 rerun (corrected side test of the projected lookup).", wide=True)


# ------------------------------------------------------------------------------------------------ allocation / contracts
def fig_alloc(con, out):
    keys = ("p10", "p50", "p90")
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    ys = np.arange(len(CASES))[::-1]
    for y, case in zip(ys, CASES):
        c = con.get(case)
        if not c:
            continue
        for arm, dy in (("B1", 0.12), ("A1", -0.12)):
            col, m = ARM_STYLE[arm]
            al = c[arm]["alloc"]
            q = [al["patch_area_m2"][k] for k in keys]
            axs[0].plot([q[0], q[2]], [y + dy, y + dy], color=col, lw=2)
            axs[0].plot([q[1]], [y + dy], m, color=col, ms=6, label=ARM_NAME[arm] if y == ys[0] else None)
            axs[1].plot([al["mean_cos_to_patch_normal"].get("p01", np.nan)], [y + dy], m, color=col, ms=6)
            axs[2].plot([al["components_per_patch"]["frac_gt1"]], [y + dy], m, color=col, ms=6)
    axs[0].set_xscale("log"); axs[0].set_xlabel("patch area (m², p10 – p50 – p90)")
    axs[1].set_xlabel("1st percentile of mean cos(face normal, patch normal)")
    axs[2].set_xlabel("fraction of patches with > 1 connected component")
    for ax in axs:
        ax.set_yticks(ys); ax.set_yticklabels(CASES)
    axs[0].legend(fontsize=8.5)
    fig.suptitle("Allocation statistics of the held-out carriers (same N per case)", fontsize=11, color=INK)
    name = "allocation_statistics_by_case.png"
    save(fig, out, name)
    add(name, "Allocation statistics (contracts stage)",
        "Patch area spread, normal coherence and connectivity of B1 and A1 on each held-out case. A1 redistributes the same "
        "patch count: it refines where the coupling length is short and coarsens elsewhere; its connected-component count is "
        "reported (C1 does not require connectivity).", wide=True)


# ------------------------------------------------------------------------------------------------ Module F
def fig_F(root, an, out):
    F = an.get("F") or {}
    cams = F.get("cameras") or {}
    if not cams:
        return None
    vs = sorted(cams, key=int)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ys = np.arange(len(vs))[::-1]
    for y, v in zip(ys, vs):
        r = cams[v]["4"]
        for arm, dy in (("B1", 0.12), ("A1", -0.12)):
            col, m = ARM_STYLE[arm]
            x = r[arm]
            ax.plot([x - 2 * r["s"], x + 2 * r["s"]], [y + dy, y + dy], color=col, lw=2)
            ax.plot([x], [y + dy], m, color=col, ms=6, label=ARM_NAME[arm] if y == ys[0] else None)
        ax.text(1.01, y, r["outcome"], transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK, va="center")
    ax.set_yticks(ys); ax.set_yticklabels([f"camera {int(v):02d}" for v in vs])
    ax.set_xlabel("relative L1 of the oracle camera readout vs the qualified reference (full image, block scale 4)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.set_title("Module F (BMW27 smooth opaque, frozen WL118K-S pipeline): B1 vs A1", fontsize=11, color=INK)
    name = "moduleF_bmw_camera_relative_l1.png"
    save(fig, out, name)
    add(name, "Module F: camera-level physical oracle error",
        "Bars: ± 2 s, s = the summed standard errors of reference, tables and readouts (frozen WL118K-S rule). Outcome at scale "
        "4 by the frozen rule: IMPROVE if A1 − B1 < −2 s, DEGRADE if > 2 s, else EQUIVALENT. Authentication NOT MET: the B1 tables "
        "and readouts do not equal the retained WL118K-S files bitwise; the historical pipeline rerun today does not reproduce "
        "them either (see the worklog).")
    # error maps, one absolute scale over every F map
    maps = {}
    for v in vs:
        d = {}
        for arm in ("B1", "A1"):
            p = root / "F" / arm / f"cam{int(v):02d}" / "maps.npz"
            if p.exists():
                z = np.load(p); d["ref"] = z["ref_high"]; d[arm] = z["oracle_high"]
        if len(d) == 3:
            maps[v] = d
    if not maps:
        return None
    M = max(float(np.abs((d[a] - d["ref"]) @ LUM).max()) for d in maps.values() for a in ("B1", "A1"))
    for v, d in maps.items():
        ref = d["ref"]; white = float(np.quantile(ref @ LUM, 0.995))
        fig, axs = plt.subplots(2, 3, figsize=(15, 5.4), layout="constrained")
        for ax, (x, t) in zip(axs[0], ((ref, "reference (qualified, partition-independent)"), (d["B1"], "B1 oracle readout"),
                                       (d["A1"], "A1 oracle readout"))):
            ax.imshow(np.clip(np.maximum(x, 0) / max(white, 1e-30), 0, 1) ** (1 / 2.2)); ax.set_title(t, fontsize=9); ax.axis("off")
        im = None
        for ax, (a, t) in zip(axs[1][:2], (("B1", "|B1 − reference|"), ("A1", "|A1 − reference|"))):
            e = np.abs((d[a] - ref) @ LUM)
            im = ax.imshow(np.maximum(e, M * 1e-5), norm=LogNorm(M * 1e-5, M), cmap="inferno"); ax.set_title(t, fontsize=9)
            ax.axis("off")
        cb = fig.colorbar(im, ax=axs[1][:2].tolist(), fraction=.03, pad=.01)
        cb.set_label(f"|luminance error|, log scale\nM = {M:.3g}, one scale for all maps", fontsize=7.5)
        dd = (np.abs((d["A1"] - ref) @ LUM) - np.abs((d["B1"] - ref) @ LUM))
        L = max(float(np.quantile(np.abs(dd), 0.995)), 1e-30)
        im2 = axs[1][2].imshow(dd, cmap="RdBu_r", norm=TwoSlopeNorm(0, -L, L))
        axs[1][2].set_title("|A1 − ref| − |B1 − ref|\nred: A1 worse, blue: A1 better", fontsize=9); axs[1][2].axis("off")
        fig.colorbar(im2, ax=axs[1][2], fraction=.04, pad=.01).ax.tick_params(labelsize=7)
        fig.suptitle(f"Module F error maps, BMW27 camera {int(v):02d} (display white = 99.5 % luminance quantile of the reference)",
                     fontsize=11)
        name = f"moduleF_bmw_cam{int(v):02d}_error_maps.png"
        save(fig, out, name)
        add(name, f"Module F error maps, camera {int(v):02d}",
            "Top: tone-mapped reference and the two oracle readouts (mean of the four readout replicas over the four tables). "
            "Bottom: absolute luminance error on the single WL129 scale, and the per-pixel difference of absolute errors "
            "(diverging, symmetric at its 99.5 % quantile).", wide=True)
    return M


# ------------------------------------------------------------------------------------------------ tables
def fmt(x, d=4):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "NO"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return html.escape(str(x))


def table(head, rows):
    h = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{fmt(c) if not isinstance(c, str) else html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def verdict_table(an):
    v = an["verdicts"]
    rows = [["APF-H1 adaptive spatial allocation (primary)", v["APF_H1"]], ["APF-H2 persistent spatial identity", v["APF_H2"]],
            ["APF-H3 spatial vs relation allocation (attribution)", v["APF_H3"]]]
    rows += [[f"Module E primary outcome, {c}", o] for c, o in v["moduleE_primary_outcomes"].items()]
    return table(["item (frozen mapping, analysis/analysis.json)", "result"], rows)


def E_table(an, res):
    pf = PROTO["moduleE"]["primary_field"]
    rows = []
    for c in CASES:
        if c not in an["E"]:
            continue
        r = an["E"][c]["fields"][pf]; s = res[c]["summary"][pf]
        rows.append([c, s["ref_noise_l1"], s["B1"]["total_l1"], s["A1"]["total_l1"], r["ratio_A1_B1"],
                     f"[{r['ci'][0]:.4f}, {r['ci'][1]:.4f}]", r["outcome"], s["R_SA"]["total_l1"], r["gain_A1"],
                     f"[{r['gain_A1_ci'][0]:.4f}, {r['gain_A1_ci'][1]:.4f}]", r["gain_R_SA"],
                     f"[{r['gainA1_minus_gainR_ci'][0]:.4f}, {r['gainA1_minus_gainR_ci'][1]:.4f}]"])
    return table(["case", "ref. noise", "B1", "A1", "A1/B1", "95 % CI", "outcome", "R-SA", "gain A1", "CI", "gain R-SA",
                  "gain A1 − gain R-SA CI"], rows)


def contract_table(con):
    rows = []
    for c in CASES:
        r = con.get(c)
        if not r:
            continue
        rows.append([c, r["N_B1"], r["A1"]["C1_pass"], r["A1"]["C4_pass"], r["A1"]["cone_pass"], r["C5_pass"], r["B1"]["C1_pass"],
                     r["B1"]["roundtrip"]["disagree"], r["A1"]["roundtrip"]["disagree"], r["refine_coarsen"]["objects_refined"],
                     r["refine_coarsen"]["objects_coarsened"], r["C5"]["metadata_bytes"]["B1_key_tables"],
                     r["C5"]["metadata_bytes"]["A1_tree"]])
    return table(["case", "N_P", "A1 C1", "A1 C4", "A1 cone", "C5", "B1 C1", "B1 round-trip disagreements",
                  "A1 round-trip disagreements", "objects refined", "objects coarsened", "B1 key bytes", "A1 tree bytes"], rows)


def G_table(root):
    rows = []
    for c in CASES:
        p = root / "G" / f"G_{c}.json"
        if not p.exists():
            continue
        g = load(p)
        for ed in g["edits"]:
            for st in ed["steps"]:
                for arm in ("B1", "A1"):
                    a = st[arm]; rel = a["relation"]
                    rows.append([c, ed["id"], st["step"], arm, a["posed_plane_dist_max_m"], a["frame_transport_err_max"],
                                 a["area_identical"], a["lookup"]["agree"], rel["changed_frac"], rel["coverage"],
                                 rel.get("uncovered", "–"), a.get("return_to_T0", {}).get("hit_equal", "–")])
                b0 = st.get("B0") or {}
                rows.append([c, ed["id"], st["step"], "B0 (historical)", "–", "–", "–", "–", "–", "–", "–",
                             f"N {b0.get('N_T0')}→{b0.get('N_T1')}, stationary id shifts {b0.get('stationary_id_shift')}"])
    return table(["case", "edit", "step", "arm", "posed plane dist (m)", "frame err", "area identical", "GPU/CPU lookup agree",
                  "changed relation frac", "invalidation coverage", "uncovered", "return to T0 / B0 note"], rows)


def H_table(an, root):
    p = root / "H" / "H.json"
    if not p.exists():
        return "<p>Module H not available.</p>"
    h = load(p)
    rows = []
    for kind, rr in h.items():
        rows.append([kind, len(rr), min(r["A1_iou"] for r in rr), float(np.median([r["A1_iou"] for r in rr])),
                     min(r["B1_iou"] for r in rr), sorted({r["A1_family_patches"] for r in rr}).__repr__(),
                     sorted({r["B1_family_patches"] for r in rr}).__repr__(), max(r["A1_unlocated"] for r in rr)])
    return table(["family", "members", "A1 min IoU", "A1 median IoU", "B1 min IoU", "A1 patches on family", "B1 patches on family",
                  "A1 unlocated max"], rows)


def econ_table(root, con, res):
    car = load(root / "carriers" / "carriers.json") if (root / "carriers" / "carriers.json").exists() else {}
    rows = []
    for c in CASES:
        r = con.get(c)
        if not r:
            continue
        t = res.get(c, {}).get("timing_s", {})
        rows.append([c, r["N_B1"], r["C5"]["N_R"], r["C5"]["N_F"], r["C5"]["metadata_bytes"]["B1_key_tables"],
                     r["C5"]["metadata_bytes"]["A1_tree"], car.get(c, {}).get("seconds_load_and_build"),
                     t.get("B1_relations"), t.get("A1_relations"), t.get("B1_proj"), t.get("A1_proj")])
    return table(["case", "N_P", "N_R (rays)", "N_F (state floats)", "B1 key bytes", "A1 tree bytes", "A1 load + build (s)",
                  "B1 relation batch (s)", "A1 relation batch (s)", "B1 projection (s)", "A1 projection (s)"], rows)


HOWTO = [
    "B1 = the historical world-grid partition (B0) of the T0 geometry held persistently in the object frame; A1 = the adaptive "
    "object-local partition fitted once at T0 at exactly the B1 patch count; R-Control = the B1 partition with only the relation "
    "ray placement changed. Ray budget (512 per patch), angular bins (64) and every downstream operator are identical.",
    "Module E numbers are relative L1 against a path-traced reference of the same field at 4096 area-uniform query points; "
    "the reference noise floor is the half-split difference of its own two halves.",
    "Every error map uses one absolute scale M (log, [M·1e-5, M]); M is stated in the colour bar and in manifest.json.",
    "Timings are wall-clock on LabServer69 with WL129 stages running concurrently and another project sharing the GPU: they are "
    "descriptive only; no runtime claim is made.",
]


def main(root, E):
    root, E = Path(root), Path(E)
    E.mkdir(parents=True, exist_ok=True)
    for f in E.glob("*"):
        if f.is_file():
            f.unlink()
    an = load(root / "analysis" / "analysis.json")
    res = {c: load(root / "E" / f"E_{c}_T0.json") for c in CASES if (root / "E" / f"E_{c}_T0.json").exists()}
    con = {c: load(root / "contracts" / f"contracts_{c}.json") for c in CASES if (root / "contracts" / f"contracts_{c}.json").exists()}
    fig_E_primary(res, E)
    fig_E_ratio(an, E)
    fig_E_decomp(res, E)
    fig_alloc(con, E)
    M = fig_F(root, an, E)
    fig_support(root, E)
    fig_html = "\n".join(
        f'<figure{" class=wide" if f["wide"] else ""}><img src="{f["file"]}" alt="{html.escape(f["title"])}"><figcaption><b>'
        f'{html.escape(f["title"])}.</b> {html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL129 Adaptive Patch Fitting reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:11.5px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left}}
th{{background:#f3f3f3}}
.box{{background:#f6f6f6;border-left:4px solid #257de0;padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{break-inside:avoid}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figure.wide{{page:wide}} h2.newpage{{break-before:page}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL129 Adaptive Patch Fitting: persistent spatial carrier and budget-controlled geometric coupling</h1>
<p>Worklog: docs/worklogs/129_WORKLOG_ADAPTIVE_PATCH_FITTING.md. Design: docs/plans/ADAPTIVE_SPATIAL_CARRIER_WL129.md.
Protocol: experiments/ecro_apf129/protocol/apf129.json (apf129_v1) with Amendments 1 (execution) and 2 (projected-lookup side test).
Machine: LabServer69 RTX 3090 (owner placement), shared with another project. Generator training and learned inference: NOT_RUN by brief.</p>
<h2>Verdicts by the frozen mapping</h2>
{verdict_table(an)}
<h2>How to read this package</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
<h2>Module E, primary field ({PROTO["moduleE"]["primary_field"]})</h2>
{E_table(an, res)}
<h2>Contracts on the held-out carriers</h2>
{contract_table(con)}
<h2>Module G: rigid edits (persistent identity, coupling correctness)</h2>
{G_table(root)}
<h2>Module H: tessellation families (C3)</h2>
{H_table(an, root)}
<h2>Resources and measured costs</h2>
{econ_table(root, con, res)}
<h2 class="newpage">Figures</h2>
{fig_html}
<h2 class="newpage">Files</h2><p>manifest.json lists every file of this folder with its sha256 and the origin of every copied result file.</p>
</body></html>'''
    copies = []
    srcs = [root / "analysis" / "analysis.json"] + [root / "E" / f"E_{c}_T0.json" for c in res] + \
           [root / "contracts" / f"contracts_{c}.json" for c in con] + sorted((root / "G").glob("G_*.json")) + \
           [p for p in (root / "H" / "H.json", root / "F" / "F_bmw.json", root / "carriers" / "carriers.json") if p.exists()]
    for src in srcs:
        dst = E / (src.name if src.parent.name not in ("G", "E") else f"{src.parent.name}_{src.name}" if not src.name.startswith(src.parent.name) else src.name)
        shutil.copyfile(src, dst)
        copies.append({"file": dst.name, "from": str(src.relative_to(root)), "sha256": sha(dst)})
    for p in sorted((HERE / "protocol").glob("apf129*.json")):
        shutil.copyfile(p, E / p.name)
        copies.append({"file": p.name, "from": str(p.relative_to(REPO)), "sha256": sha(E / p.name)})
    (E / "index.html").write_text(page, encoding="utf-8", newline="\n")
    pdf = (E / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix="edge129_")
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={pdf}",
                    (E / "index.html").resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man = {"batch": "WL129 Adaptive Patch Fitting", "results_mirror": str(root), "server_run_root": "LabServer69:~/rest_apf129/results",
           "error_map_scale_M": M, "error_map_display": "log, [M*1e-5, M], |luminance difference| (Rec. 709 weights), one M for every error map",
           "copies": copies,
           "figures": [{"file": f["file"], "title": f["title"], "sha256": sha(E / f["file"])} for f in FIGS],
           "index_html_sha256": sha(E / "index.html"), "index_pdf_sha256": sha(pdf),
           "note": "Presentation only; no decision reads this folder."}
    (E / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8", newline="\n")
    print(len(FIGS), "figures; pdf", pdf.stat().st_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / "results/apf129", sys.argv[2] if len(sys.argv) > 2 else REPO / "evaluation/129")
