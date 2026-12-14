"""WL129A reviewer package (presentation only, post hoc; no decision reads it).

Reads a local mirror of the LabServer69 run root (~/rest_cq129a/results: primary/ = frozen evidence, diag/ = pre-freeze diagnosis)
and writes evaluation/129A/: figures, index.html, its PDF (Edge headless) and manifest.json (sha256 of every file, provenance of
every copied result file).

usage: python experiments/ecro_cq129a/package129a.py [results_mirror] [out_dir]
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
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROT = json.loads((HERE / "protocol" / "cq129a.json").read_text(encoding="utf8"))
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
HC, QC = "#f47230", "#257de0"          # B1-Historical, B1-Q (categorical slots 2, 1)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CASES = ["bmw", "lr3", "H1", "H2", "H3", "R1"]
CASE_NAME = {"bmw": "BMW27 smooth NoGlass", "lr3": "LR3 living room", "H1": "H1 synthetic", "H2": "H2 synthetic",
             "H3": "H3 synthetic", "R1": "R1 regression fixture"}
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
    return json.loads(Path(p).read_text(encoding="utf8"))


def add(file, title, caption, wide=False):
    FIGS.append(dict(file=file, title=title, caption=caption, wide=wide))


def save(fig, out, name):
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def steps(ev):
    for ed in ev["edits"]:
        for s in ed["steps"]:
            yield ed["id"], s


def step_labels(ev_all):
    lab, rows = [], []
    for c in CASES:
        for eid, s in steps(ev_all[c]):
            lab.append(f"{c} {eid} {s['step']}")
            rows.append((c, eid, s))
    return lab, rows


# ------------------------------------------------------------------------------------------------ figures
def fig_uncovered(ev_all, out):
    lab, rows = step_labels(ev_all)
    fig, axs = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
    x = np.arange(len(rows))
    for ax, md, title in ((axs[0], "consecutive", "T_prev → T_cur (stored chain state)"), (axs[1], "T0", "T0 → T_cur")):
        h = [r[2]["H"][md]["legit"]["uncovered"] for r in rows]
        q = [r[2]["Q"][md]["legit"]["uncovered"] for r in rows]
        ax.bar(x - 0.2, h, 0.38, color=HC, label="B1-Historical")
        ax.bar(x + 0.2, q, 0.38, color=QC, label="B1-Q")
        ax.set_yscale("symlog", linthresh=1); ax.set_ylabel("changed records not invalidated")
        ax.set_title(f"Legit invalidation rule, {title}", fontsize=11, loc="left")
        for i, v in enumerate(h):
            if v:
                ax.text(i - 0.2, v * 1.15, f"{v}", ha="center", va="bottom", fontsize=7.5, color=INK)
        if not any(q):
            ax.text(0.99, 0.92, "B1-Q: 0 on every step", transform=ax.transAxes, ha="right", fontsize=9.5, color=INK)
        ax.legend(loc="upper left")
    axs[1].set_xticks(x); axs[1].set_xticklabels(lab, rotation=90, fontsize=7.5)
    save(fig, out, "uncovered_changed_records_by_step.png")
    add("uncovered_changed_records_by_step.png", "Changed relation records the legit rule does not invalidate",
        "Every evaluated edit step (28 WL129 steps and 4 R1 steps). A non-zero bar is a coverage failure. B1-Q's bars are zero on "
        "every step; B1-Historical's non-zero bars are the WL129 misses (LR3 vase / sofa, BMW27 wheel).", wide=True)


def fig_utility(ev_all, out):
    lab, rows = step_labels(ev_all)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(15, 4.6))
    for md, mk, ls in (("consecutive", "o", "-"), ("T0", "s", "--")):
        inv = [r[2]["Q"][md]["legit"]["invalidated_frac"] for r in rows]
        chg = [r[2]["Q"][md]["legit"]["changed_frac"] for r in rows]
        ax.plot(x, inv, ls, marker=mk, ms=5, lw=1.6, color=QC, label=f"invalidated fraction ({md})")
        ax.plot(x, chg, ls, marker=mk, ms=5, lw=1.6, color=INK2, label=f"changed fraction ({md})")
    ax.axhline(PROT["constants"]["utility_max_invalidated_frac"], color="#ec4647", lw=1.2)
    ax.text(len(rows) - 0.5, PROT["constants"]["utility_max_invalidated_frac"] * 1.03, "predeclared bound 0.25", ha="right",
            fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=90, fontsize=7.5); ax.set_ylabel("fraction of relation records")
    ax.legend(ncol=4, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.01))
    ax.set_ylim(0, 0.28)
    save(fig, out, "b1q_invalidated_vs_changed_fraction.png")
    add("b1q_invalidated_vs_changed_fraction.png", "B1-Q selective invalidation: invalidated vs actually changed records",
        "Blue: fraction of records the legit rule recomputes; grey: fraction that changed in the full rebuild. The gap is the "
        "conservative over-invalidation. Red line: the predeclared utility bound.", wide=True)


def fig_corr(ev_all, out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    xs = np.arange(len(CASES))

    def mx(c, f):
        return max([f(ev_all[c]["T0"])] + [f(s) for _, s in steps(ev_all[c])])
    ob = [mx(c, lambda s: s["identity"]["posed_bary_excess_max"]) for c in CASES]
    re_ = [mx(c, lambda s: s["correspondence"]["max_ratio_exact"]) for c in CASES]
    rr = [mx(c, lambda s: s["correspondence"]["max_ratio_renderer"]) for c in CASES]
    axs[0].bar(xs, ob, 0.6, color=HC); axs[0].set_yscale("log"); axs[0].axhline(1e-5, color="#ec4647", lw=1.2)
    axs[0].text(-0.4, 1.4e-5, "original tolerance 1e-5", fontsize=8.5)
    axs[0].set_title("Original WL129 criterion:\nmax barycentric excess (renderer float32 triangle)", fontsize=10, loc="left")
    axs[1].bar(xs, re_, 0.6, color=QC); axs[1].set_ylim(0, 1.15); axs[1].axhline(1.0, color="#ec4647", lw=1.2)
    axs[1].set_title("Replacement (a): distance to the exactly\nposed triangle / 64·eps64·s (fails above 1)", fontsize=10, loc="left")
    axs[2].bar(xs, rr, 0.6, color=INK2); axs[2].set_ylim(0, 1.15); axs[2].axhline(1.0, color="#ec4647", lw=1.2)
    axs[2].set_title("Replacement (b): distance to the renderer triangle\n/ (its vertex rounding + 64·eps64·s) (fails above 1)",
                     fontsize=10, loc="left")
    for ax, v in ((axs[0], ob), (axs[1], re_), (axs[2], rr)):
        ax.set_xticks(xs); ax.set_xticklabels(CASES)
        for i, x in enumerate(v):
            ax.text(i, x * (1.25 if ax is axs[0] else 1) + (0 if ax is axs[0] else 0.02), f"{x:.7f}" if ax is axs[2] else f"{x:.3g}", ha="center",
                    va="bottom", fontsize=8)
    save(fig, out, "posed_correspondence_original_vs_replacement.png")
    add("posed_correspondence_original_vs_replacement.png", "Rigid correspondence: original and replacement criteria",
        "Maximum over every piece vertex at every pose (T0 and all edit steps). Left: the frozen WL129 barycentric test, reported "
        "as failed where above 1e-5. Middle: physical correspondence to the exactly posed triangle (exact rational distances where "
        "the float64 screen is not conclusive). Right: consistency with the renderer's float32 triangle; this bound is tight by "
        "construction where a piece vertex is a triangle vertex (its distance equals that vertex's float32 rounding), so values "
        "just below 1 are expected and only the 64·eps64·s term separates them from the limit.", wide=True)


def fig_qh(ev_all, out):
    keys = ["H_miss_Q_hit", "H_hit_Q_miss", "different_object", "different_patch_same_object", "same_patch_bin_differs"]
    names = ["H miss → Q hit", "H hit → Q miss", "different object", "different patch, same object", "same patch, bin differs"]
    cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#666666"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    xs = np.arange(len(CASES)); bottom = np.zeros(len(CASES))
    for k, nm, col in zip(keys, names, cols):
        v = np.array([ev_all[c]["T0"]["Q_vs_H_classes"][k] for c in CASES], float)
        ax.bar(xs, v, 0.6, bottom=bottom, color=col, label=nm, edgecolor="white", linewidth=1)
        bottom += v
    for i, c in enumerate(CASES):
        n = ev_all[c]["records"]
        ax.text(i, bottom[i] * 1.02 + 1, f"{int(bottom[i]):,} of {n:,}\n({bottom[i] / n:.2%})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([CASE_NAME[c] for c in CASES], fontsize=8.5)
    ax.set_ylabel("records where B1-Q ≠ B1-Historical at T0"); ax.legend(fontsize=8.5)
    ax.set_ylim(0, max(bottom.max() * 1.25, 1))
    save(fig, out, "b1q_vs_historical_record_differences_T0.png")
    add("b1q_vs_historical_record_differences_T0.png", "Where B1-Q's records differ from B1-Historical at T0",
        "CSA changes the receiver address only on intersection ties between coincident primitives (and residuals). The counts "
        "show how the two arms' relations differ before any edit (descriptive; not a verdict item).", wide=True)


def fig_mech_ties(diag, out):
    p = diag / "III" / "diagIII_lr3_vase_rotate.json"
    if not p.exists():
        return
    st = load(p)["steps"][0]["vs_T0"]
    recs = st.get("uncovered_records", [])
    if not recs:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    pairs = {}
    for r in recs:
        pairs.setdefault(f"object {r['T0']['sid']} → object {r['T1']['sid']}", []).append(r)
    P_all = np.array([[r["T0"]["px"], r["T0"]["py"], r["T0"]["pz"]] for r in recs])
    ax_ = int(np.argmin(np.ptp(P_all, 0)))
    a, b = [i for i in range(3) if i != ax_]
    for (k, rr), col in zip(sorted(pairs.items(), key=lambda kv: -len(kv[1])), ["#257de0", "#f47230", "#00b894", "#6a4ce2"]):
        P = np.array([[r["T0"]["px"], r["T0"]["py"], r["T0"]["pz"]] for r in rr])
        axs[0].scatter(P[:, a], P[:, b], s=12, color=col, label=f"{k} ({len(rr)} records)", edgecolors="white", linewidths=.3)
    axs[0].set_xlabel(f"world {'xyz'[a]} (m)"); axs[0].set_ylabel(f"world {'xyz'[b]} (m)")
    axs[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axs[0].legend(fontsize=8)
    axs[0].set_title(f"End points of {len(recs)} of {st['uncovered_records_total']} uncovered records", fontsize=10.5, loc="left")
    dt = np.array([abs(r["tri_tests"]["T0_prim_at_T1pose"]["t"] - r["tri_tests"]["T1_prim_at_T1pose"]["t"]) for r in recs])
    nn = np.array([r["n0_dot_n1"] for r in recs])
    bins = [("Δt = 0", dt == 0), ("(0, 1e-12] m", (dt > 0) & (dt <= 1e-12)), ("(1e-12, 1e-9] m", (dt > 1e-12) & (dt <= 1e-9)),
            ("> 1e-9 m", dt > 1e-9)]
    v = [int(m.sum()) for _, m in bins]
    axs[1].bar(range(4), v, color=QC, width=0.6)
    for i, x in enumerate(v):
        axs[1].text(i, x + 1, str(x), ha="center", va="bottom", fontsize=9)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels([n for n, _ in bins], fontsize=8.5)
    axs[1].set_ylabel("records"); axs[1].set_xlabel("|t(old primitive) − t(new primitive)| at the moved pose")
    axs[1].set_title(f"Same ray, both primitives: hit distance difference\n(normals parallel for {int((nn > 0.999999).sum())} of {len(recs)})",
                     fontsize=10.5, loc="left")
    save(fig, out, "mechanism_lr3_vase_label_flips_are_coincident_ties.png")
    add("mechanism_lr3_vase_label_flips_are_coincident_ties.png", "Mechanism (pre-freeze diagnosis): LR3 vase rotation label flips",
        "B1-Historical records that change although nothing near them moved. Each ray meets two coincident primitives of "
        "different objects (same plane, same orientation) at the same distance; the rebuilt acceleration structure reports the "
        "other one. Pre-freeze diagnosis output (diagIII_129a.py; a 200-record sample of 898), not frozen evidence.", wide=True)


def fig_mech_slivers(diag, out):
    q = diag / "diagI_exact.json"
    if not q.exists():
        return
    recs = load(q)["bmw"]["records"]
    area = np.array([r["float64_piece_area_m2"] for r in recs])
    off = np.array([max(abs(x) for x in r["piece_vertex_offsets_from_plane_m"]) for r in recs])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.scatter(np.maximum(area, 1e-34), np.maximum(off, 1e-18), s=30, color=HC, edgecolors="white", linewidths=.4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("float64 piece area (m²)"); ax.set_ylabel("max |piece vertex − separating cell plane| (m)")
    n_ex = sum(1 for r in recs if not r["piece_has_exact_counterpart"])
    ax.set_title(f"BMW27 round-trip disagreements: {len(recs)} pieces, {n_ex} without an exact counterpart", fontsize=10.5, loc="left")
    save(fig, out, "mechanism_bmw_roundtrip_disagreements_are_clip_slivers.png")
    add("mechanism_bmw_roundtrip_disagreements_are_clip_slivers.png", "Mechanism (pre-freeze diagnosis): BMW27 round-trip disagreements",
        "Each point whose lookup disagrees lies on a float64 clip piece of the large Floor triangles with near-zero area whose "
        "vertices sit within ~1e-15 m of a 25 cm cell plane; an exact rational re-clip has no counterpart piece. Pre-freeze "
        "diagnosis output (diagI_129a.py / diagI_exact129a.py).")


def fig_timing(ev_all, out):
    lab, rows = step_labels(ev_all)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(15, 4.2))
    full = [r[2]["timing_s"]["Q_full"] for r in rows]
    part = [r[2]["Q"]["consecutive"]["partial_s"] for r in rows]
    dinc = [r[2]["timing_s"]["detect_incremental"] for r in rows]
    ax.plot(x, full, "-o", ms=4, color=INK2, label="B1-Q full relation rebuild (GPU)")
    ax.plot(x, part, "-o", ms=4, color=QC, label="B1-Q partial recompute of invalidated records (GPU)")
    ax.plot(x, dinc, "-s", ms=4, color=HC, label="incremental coincidence update (CPU, numpy)")
    ax.set_yscale("log"); ax.set_ylabel("seconds (wall clock)")
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=90, fontsize=7.5); ax.legend(fontsize=8.5)
    save(fig, out, "b1q_update_timing_by_step.png")
    add("b1q_update_timing_by_step.png", "Measured update times (descriptive only)",
        "Wall clock on a shared RTX 3090 with three evaluation lanes running concurrently; the first call of a kernel includes "
        "JIT compilation. No runtime claim is made.", wide=True)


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
    b = "".join("<tr>" + "".join(f"<td>{fmt(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def verdict_table(an):
    v = an["verdicts"]; s = an["statements"]
    rows = [[k.replace("_", " "), x] for k, x in v.items()]
    rows += [["original WL129 contract closed as written", s["original_wl129_contract_closed"]],
             ["B1-Q qualified as a spatial research baseline", s["B1_Q_qualified_spatial_baseline"]],
             ["selective validity separately qualified", s["selective_validity_qualified"]],
             ["production adoption", s["production_adoption"]]]
    return table(["item (frozen mapping, analysis.json)", "result"], rows)


def repro_table(an):
    rows = []
    for c, v in an["A_reproduction"].items():
        unc = [(r["wl129_uncovered"], r["wl129a_uncovered"]) for r in v["steps"] if r["wl129_uncovered"] or r["wl129a_uncovered"]]
        rows.append([c, v["roundtrip_wl129"], v["roundtrip_wl129a"], max(r["wl129_bary"] for r in v["steps"]),
                     max(r["wl129a_bary"] for r in v["steps"]), "; ".join(f"{a}/{b}" for a, b in unc) or "0",
                     all(r["relation_equal"] for r in v["steps"]), all(r["lookup_equal"] for r in v["steps"]),
                     v["all_reproduced"]])
    return table(["case", "round-trip disagreements WL129", "WL129A", "max bary excess WL129", "WL129A",
                  "frozen-rule uncovered WL129/WL129A (steps with any)", "relation counts equal", "step lookups equal",
                  "all reproduced"], rows)


def addressing_table(ev_all):
    rows = []
    for c in CASES:
        a = ev_all[c]["addressing"]; t = ev_all[c]["T0"]
        csa = [t["csa_reference"]] + [s["csa_reference"] for _, s in steps(ev_all[c])]
        rows.append([c, a["roundtrip"]["points"], a["roundtrip"]["disagree"], a["exact_reclip"]["artifact_pieces"],
                     a["exact_reclip"]["same_object_and_class"], a["gpu_lookup_T0_H"]["agree"], a["gpu_lookup_T0_Q"]["agree"],
                     ev_all[c]["coincidence_T0"]["pairs"], sum(r["ties"] for r in csa), sum(r["residual"] for r in csa),
                     sum(r["canon_disagree"] for r in csa), sum(r["canon_disagree_in_margin"] for r in csa),
                     sum(r["address_disagree"] for r in csa)])
    return table(["case", "round-trip points", "disagreements", "exact-clip artifacts", "same object & class", "lookup agree H (T0)",
                  "lookup agree Q (T0)", "coincident pairs T0", "tie records (all poses)", "residual records",
                  "CSA canonical CPU≠GPU", "of which in margin", "CSA address CPU≠GPU"], rows)


def step_table(ev_all):
    rows = []
    for c in CASES:
        for eid, s in steps(ev_all[c]):
            q, h = s["Q"], s["H"]
            rows.append([c, eid, s["step"], s["identity"]["N"] == s["identity"]["N_T0"] and s["identity"]["ids_equal"]
                         and s["identity"]["area_identical"], s["B0"]["stationary_id_shift"],
                         h["consecutive"]["legit"]["uncovered"], h["T0"]["legit"]["uncovered"],
                         q["consecutive"]["legit"]["uncovered"], q["T0"]["legit"]["uncovered"],
                         q["consecutive"]["reconstruction_vs_full"]["record_exact"] and q["consecutive"]["reconstruction_vs_full"]["operator_equal"],
                         q["T0"]["reconstruction_vs_full"]["record_exact"] and q["T0"]["reconstruction_vs_full"]["operator_equal"],
                         h["consecutive"]["reconstruction_vs_full"]["records_diff"],
                         h["stability_vs_prev_full"]["unexplained"], q["stability_vs_prev_full"]["unexplained"],
                         s["Q_flags"]["residual"], q["consecutive"]["legit"]["invalidated_frac"], q["T0"]["legit"]["invalidated_frac"],
                         s["correspondence"]["fail_exact"] + s["correspondence"]["fail_renderer"],
                         s["coincidence"]["incremental_equals_full"]])
    return table(["case", "edit", "step", "identity", "B0 stationary id shifts", "H uncovered (consec.)", "H uncovered (T0)",
                  "Q uncovered (consec.)", "Q uncovered (T0)", "Q recon exact (consec.)", "Q recon exact (T0)",
                  "H recon records ≠ full (consec.)", "H unexplained", "Q unexplained", "Q residual", "Q invalidated (consec.)",
                  "Q invalidated (T0)", "correspondence failures", "incremental pairs = full"], rows)


def repro7_table(an):
    rows = []
    for c, rr in an["repro"].items():
        for k, r in enumerate(rr):
            rows.append([c, k, r["tables"], r["step0_pairs"], r["Q"], r["H"], r["Q_flags_all_equal_T0"]])
    return table(["case", "process", "tables + pairs", "step-0 pairs", "B1-Q records (T0, step 0, return, reload)",
                  "B1-Historical records", "all B1-Q flag bits equal (T0 / return / reload)"], rows)


HOWTO = [
    "B1-Historical = the WL129 B1 persistent carrier, unchanged. B1-Q = B1 with coincident-surface canonical addressing (CSA) of "
    "the receiver on intersection ties; tables, lookup, ray budget (512 per patch), bins (64) are identical.",
    "A record is (receiver patch, bin on a hit record, segment). 'Changed' is the WL129 definition. 'Uncovered' = changed and not "
    "invalidated. The legit rule reads only the stored state and the mover poses; the WL129 frozen rule (also reading the full "
    "rebuild) is shown only as a reference.",
    "'Consecutive' runs the reconstructed chain state step by step (what an incremental update holds); 'T0' reconstructs from the "
    "T0 state. Record-exact and operator-numeric (a seeded random radiance table read through the relation) equality are checked "
    "separately.",
    "Pre-freeze diagnosis figures are marked as such; every table and the verdicts come from the frozen run (protocol cq129a_v1, "
    "commit cb933bb0).",
]


def main(root, E):
    root, E = Path(root), Path(E)
    prim, diag = root / "primary", root / "diag"
    E.mkdir(parents=True, exist_ok=True)
    for f in E.glob("*"):
        if f.is_file():
            f.unlink()
    an = load(prim / "analysis.json")
    ev_all = {c: load(prim / f"eval_{c}.json") for c in CASES}
    fig_uncovered(ev_all, E); fig_utility(ev_all, E); fig_corr(ev_all, E); fig_qh(ev_all, E)
    fig_mech_ties(diag, E); fig_mech_slivers(diag, E); fig_timing(ev_all, E)
    fig_html = "\n".join(
        f'<figure{" class=wide" if f["wide"] else ""}><img src="{f["file"]}" alt="{html.escape(f["title"])}"><figcaption><b>'
        f'{html.escape(f["title"])}.</b> {html.escape(f["caption"])}</figcaption></figure>' for f in FIGS)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL129A Persistent Carrier Qualification reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:11px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left}}
th{{background:#f3f3f3}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{font-size:8px}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figure.wide{{page:wide}} h2.newpage{{break-before:page}} .widetab{{page:wide}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL129A Persistent Spatial Carrier and Relation Addressing Qualification</h1>
<p>Worklog: docs/worklogs/129A_WORKLOG_PERSISTENT_CARRIER_QUALIFICATION.md. Design: docs/plans/ADAPTIVE_SPATIAL_CARRIER_WL129.md §6.
Protocol: experiments/ecro_cq129a/protocol/cq129a.json (cq129a_v1, frozen at commit cb933bb0 before the primary run).
Machine: LabServer69 RTX 3090, shared with another project (TransGI) under its admission lock. A1: archived, NOT_RUN.</p>
<h2>Verdicts by the frozen mapping</h2>
{verdict_table(an)}
<h2>How to read this package</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
<h2>Experiment A: reproduction of the WL129 failures (B1-Historical)</h2>
{repro_table(an)}
<h2>Surface addressing (round trip, exact re-clip, lookups, CSA reference)</h2>
{addressing_table(ev_all)}
<h2 class="newpage">Per step: identity, validity, reconstruction, stability, utility, correspondence</h2>
<div class="widetab">{step_table(ev_all)}</div>
<h2>Cross-process reproducibility</h2>
{repro7_table(an)}
<h2 class="newpage">Figures</h2>
{fig_html}
<h2 class="newpage">Files</h2><p>manifest.json lists every file of this folder with its sha256 and the origin of every copied result file.</p>
</body></html>'''
    copies = []
    srcs = [prim / "analysis.json"] + [prim / f"eval_{c}.json" for c in CASES] + sorted(prim.glob("repro_*.json"))
    srcs += [p for p in (diag / "diagI.json", diag / "diagI_exact.json", diag / "diagII.json", diag / "diagC.json",
                         diag / "compsize.json") if p.exists()]
    for src in srcs:
        dst = E / (("diag_" if src.parent == diag else "") + src.name)
        shutil.copyfile(src, dst)
        copies.append({"file": dst.name, "from": str(src.relative_to(root)), "sha256": sha(dst)})
    shutil.copyfile(HERE / "protocol" / "cq129a.json", E / "cq129a.json")
    copies.append({"file": "cq129a.json", "from": "experiments/ecro_cq129a/protocol/cq129a.json", "sha256": sha(E / "cq129a.json")})
    (E / "index.html").write_text(page, encoding="utf-8", newline="\n")
    pdf = (E / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix="edge129a_")
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={pdf}",
                    (E / "index.html").resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man = {"batch": "WL129A Persistent Spatial Carrier and Relation Addressing Qualification", "results_mirror": str(root),
           "server_run_root": "LabServer69:~/rest_cq129a/results", "protocol": PROT["id"], "freeze_commit": "cb933bb0",
           "copies": copies,
           "figures": [{"file": f["file"], "title": f["title"], "sha256": sha(E / f["file"])} for f in FIGS],
           "index_html_sha256": sha(E / "index.html"), "index_pdf_sha256": sha(pdf),
           "note": "Presentation only; no decision reads this folder. Files prefixed diag_ are pre-freeze diagnosis outputs."}
    (E / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8", newline="\n")
    print(len(FIGS), "figures; pdf", pdf.stat().st_size, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / "results/cq129a", sys.argv[2] if len(sys.argv) > 2 else REPO / "evaluation/129A")
