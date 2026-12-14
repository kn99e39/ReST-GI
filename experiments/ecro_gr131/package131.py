"""WL131 reviewer package (presentation only, post hoc; no decision reads it).

Reads the local mirror of LabServer69 ~/rest_gr131/results/primaryA1 (Amendment 1 rerun) and analysis.json (analyze131.py), writes evaluation/131/:
figures (figs131.py), index.html, its PDF (Edge headless), manifest.json (sha256 of every file, provenance of copies).
usage: python package131.py RESULTS_PRIMARY_MIRROR ANALYSIS_JSON OUT_DIR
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

import figs131 as F

HERE = Path(__file__).resolve().parent
PROT = json.loads((HERE / "protocol" / "gr131.json").read_text(encoding="utf8"))
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
FREEZE = "d3b5fbba"
AMEND = "8a7c89e6"
CASE_NAME = {"bmw": "BMW27 smooth NoGlass (real)", "lr3": "LR3 living room (real)", "H1": "H1 synthetic", "H2": "H2 synthetic",
             "H3": "H3 synthetic", "R1": "R1 regression fixture", "N5": "WL86 N5", "N7": "WL86 N7", "E2_T0": "WL86 E2 at T0",
             "E2_T1": "WL86 E2 at T1"}

FIG_TEXT = {
    "fig01_static_error_vs_budget_all_cases": ("Static first-bounce error against the ray budget, all cases",
        "Total L1 of the physical first-bounce field E1 against the dense reference, divided by the reference total, at 128 / 256 / "
        "512 rays per receiver. Points are the mean over the 8 primary seeds with +/- 2 SE bars. The dashed line is the native relation "
        "R0 (fixed budget). The grey band is the dense reference precision (half-split / 2); a case is qualified only if that precision "
        "is at most one third of the best candidate total at 512.", True),
    "fig02_coverage_decomposition_K512": ("Coverage decomposition at 512 rays: missing, within-coverage and total error",
        "WL126 decomposition with A = dense E1 restricted to the keys an arm observed: missing share = (D - A) / D, within-coverage "
        "L1 = |N - A| / D, total = |N - D| / D. The difference between missing + within and total is the cancellation between the two.", True),
    "fig04_frozen_H2_consumer_error_by_view": ("Frozen WL126D H2 consumer: response error with each relation bank substituted",
        "Relative error of the unchanged H2 response (no retraining) against the held-out physical half B, per WL126D view, for the "
        "far-field (FF) and subsurface (SS) senders at the primary C1 seed 1268101. R2 is the dense bank. Red line = precision of the "
        "physical target (half A vs half B); a view is qualified only if that precision is at most half of R1_SA's error. The SS panel "
        "uses a log scale because the E2_T1 views are an order of magnitude above the others for every bank, including the dense R2.", True),
    "fig05_lifecycle_retrace_fractions_per_step": ("Persistent relation lifecycle under rigid edits: retraced rays per step",
        "For every edit step the fraction of R3 rays and R4 pass-1 / pass-2 rays the selective update retraced, and the fraction of "
        "receivers whose relation was rediscovered (dots). A MISMATCH label would mark a step where the selective state differs from "
        "a fresh rebuild in any field; the equality test is bitwise.", True),
    "fig06_coupling_economics_time_at_equal_fidelity": ("Coupling economics: candidate time at 512 rays against R1_SA at equal fidelity",
        "Stacked candidate seconds at K = 512 for the evaluation receivers (trace, allocation, discovery, hierarchy build; left R3, "
        "hatched R4; R4 allocation includes its pilot trace, and the pilot rays are traced again in the measured trace, so R4 time is "
        "conservative), against R1_SA's measured trace time scaled to the equal-fidelity budget K_eq. Times are wall clock measured in "
        "an uncontended window (the other project on this GPU paused; only the WL131 B1 processes held the GPU, 06:32-06:55 UTC). "
        "The WL86 fixtures are counts only and are not shown.", True),
    "fig07_R4_relation_local_techniques": ("R4 relation-local candidates per case",
        "Mean per evaluation set over the 8 seeds at K = 512: relation candidates considered, observed by the pilot, refuted, "
        "unobserved, and the number that became footprint techniques.", True),
}
HEMI = ("Hemisphere error maps of the first-bounce field, {name}",
        "Equal-area hemisphere (centre = receiver normal; 4 rings of equal solid angle x 16 azimuth sectors = the 64 native bins). "
        "Left: dense reference E1 averaged over the evaluation receivers. Right: mean absolute E1 error per bin of each arm at 512 "
        "rays (seed 1310001), all on one sqrt colour scale per case in the same physical units as the reference; the panel title "
        "gives the error total as a fraction of the reference total.")

HOWTO = [
    "R0 = native WL126 relation (64 bins x kappa 8). R1_SA / R1_A = WL129 control relations (stratified-adaptive / adaptive) at the "
    "same budget. R2 = dense relation (only in the H2 consumer test). R3 = geometry-driven discovery plus equal-measure bin "
    "allocation. R4 = R3 plus conditional relation-local quadrature (pilot pass, footprint techniques, balance heuristic).",
    "Static error is measured on the physical first-bounce field E1 (and on diffuse / lobe parts in the tables). 8 primary seeds; "
    "comparisons are Welch on seed means: improvement = lower by more than 2 SE and at least 5 %; regression = higher by more than "
    "2 SE and at least 10 %; non-inferior = difference at most 2 SE + 5 %.",
    "All verdicts come from analyze131.py (committed before the primary results) applying protocol gr131_v1 (frozen at commit "
    f"{FREEZE}) with Amendment 1 (commit {AMEND}, frozen before the rerun). Figures are presentation only.",
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt(v, d=4):
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{d}g}"
    return html.escape(str(v))


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>" +
            "".join("<tr>" + "".join(f"<td>{fmt(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


def ms(e):
    return f"{e['mean']:.4g} ± {e['se']:.2g}" if e and e.get("mean") is not None else "–"


def verdict_table(A):
    rows = []
    for k, v in A["verdicts"].items():
        if k == "GR-H6":
            rows.append([k, "per item", json.dumps(v["K2"])[:300]])
            continue
        det = {kk: vv for kk, vv in v.items() if kk not in ("verdict", "units")}
        rows.append([k, v["verdict"], json.dumps(det, default=float)[:400]])
    return table(["hypothesis", "verdict", "basis"], rows)


def static_table(A):
    rows = []
    for c, s in A["static"].items():
        a = s["arms"]
        rows.append([CASE_NAME.get(c, c), s["lineage"], s["qualified"], s["dense_pooled"], a["R0"]["total_l1"], ms(a["R1_SA_512"]["total"]),
                     ms(a["R1_A_512"]["total"]), ms(a["R3_512"]["total"]), ms(a["R4_512"]["total"]),
                     s["R3_vs_R1SA"]["cls"], s["R4_vs_R3"]["cls"], s["R4_vs_R1SA"]["cls"], s["R3_vs_R1A"]["cls"]])
    return table(["case", "lineage", "qualified", "dense precision", "R0 total", "R1_SA 512", "R1_A 512", "R3 512", "R4 512",
                  "R3 vs R1_SA (H1)", "R4 vs R3 (H2)", "R4 vs R1_SA", "R3 vs R1_A"], rows)


def ladder_table(A):
    rows = []
    for c, s in A["static"].items():
        a = s["arms"]
        for K in F.LADDER:
            rows.append([c, K] + [ms(a[f"{b}_{K}"]["total"]) for b in ("R1_SA", "R1_A", "R3", "R4")] +
                        [ms(a[f"{b}_{K}"]["missing"]) for b in ("R1_SA", "R3", "R4")])
    return table(["case", "K", "R1_SA total", "R1_A total", "R3 total", "R4 total", "R1_SA missing", "R3 missing", "R4 missing"], rows)


def h3_table(A):
    rows = []
    for v, vr in A["h2sub"]["views"].items():
        for key, u in vr["units"].items():
            rows.append([v, key, vr["qualified"], vr["precision"], u["R0"], u["R2"], ms(u["R1_SA"]), ms(u["R1_A"]), ms(u["R3"]), ms(u["R4"]),
                         u["R3_vs_R1SA"]["non_inferior"], u["R4_vs_R1SA"]["non_inferior"], u.get("recovery_R3"), u.get("recovery_R4")])
    return table(["view", "sender / C1 seed", "qualified", "target precision", "R0", "R2", "R1_SA", "R1_A", "R3", "R4",
                  "R3 non-inferior", "R4 non-inferior", "R3 recovery", "R4 recovery"], rows)


def econ_table(A):
    rows = []
    for c, e in A["economics"].items():
        for cand in ("R3", "R4"):
            x = e[cand]
            rows.append([c, cand, e["qualified"], x.get("K_eq"), x.get("extrapolated"), x.get("slope"), x.get("t_candidate_s"),
                         x.get("t_R1_at_Keq_s"), x.get("cheaper"), "counts only" if e.get("counts_only") else "timed"])
    return table(["case", "candidate", "qualified", "R1_SA K_eq", "extrapolated", "R1_SA log-log slope", "candidate s",
                  "R1_SA s at K_eq", "cheaper", "basis"], rows)


def life_table(A):
    rows = []
    for c, v in A["lifecycle"]["cases"].items():
        for e, sts in v["edits"].items():
            for st in sts:
                rows.append([c, e, st["step"], st["op"], st["exact"], st["return_exact"], st["D_frac"], st["retraced"]["r3"],
                             st["retraced"]["p1"], st["retraced"]["p2"], st["changed_vs_prev"]["r3"], st["fresh_s"], st["selective_s"]])
    return table(["case", "edit", "step", "operation", "selective = fresh", "return to T0 exact", "rediscovered frac",
                  "R3 retraced", "R4 p1 retraced", "R4 p2 retraced", "R3 rays changed vs previous", "fresh s", "selective s"], rows)


def life_raw_table(A):
    rows = []
    for c, v in A["lifecycle"]["cases"].items():
        for e, sts in v["edits"].items():
            for st in sts:
                rd = st.get("raw_diagnostic") or {}
                rows.append([c, e, st["step"]] + [rd.get(p, {}).get(k) for p in ("r3", "p1", "p2")
                                                  for k in ("raw_hbin_on_miss", "raw_hbin_on_hit", "diag_bit1")])
    head = ["case", "edit", "step"] + [f"{p} {k}" for p in ("R3", "R4 p1", "R4 p2") for k in ("raw bin on misses", "raw bin on hits", "flags bit 1")]
    return table(head, rows)


def csa_table(A):
    rows = []
    for name, r in A["csa"].items():
        for arm, x in r["arms"].items():
            c = x["classes"]
            rows.append([name, arm, c["rays"], c["any_change_frac"], c["miss_to_hit"], c["hit_to_miss"], c["patch_change_same_object"],
                         c["object_change"], c["optical_side_change"], c["bin_only_change"], c["tie"],
                         x["physical"]["rel_l1_Q_vs_H"], x["physical"]["total_l1_vs_dense_Q"], x["physical"]["total_l1_vs_dense_H"]])
    return table(["case / pose", "arm", "rays", "any address change", "miss→hit", "hit→miss", "patch (same object)", "object change",
                  "optical side", "bin only", "tie records", "E1 rel L1 Q vs H", "total vs dense (Q)", "total vs dense (H)"], rows)


def witness_table(A):
    rows = []
    for v, vr in A["h2sub"]["views"].items():
        for k, w in vr["witness"].items():
            rows.append([v, k, w.get("receiver_pairs"), w.get("receiver_sep_functional"), w.get("receiver_sep_pointwise"),
                         w.get("sender_pairs"), w.get("sender_sep_functional"), w.get("sender_sep_pointwise")])
    return table(["view", "bank", "receiver pairs", "receiver separation (functional)", "receiver separation (pointwise)",
                  "sender pairs", "sender separation (functional)", "sender separation (pointwise)"], rows)


def main(P, Aj, E):
    P, Aj, E = Path(P), Path(Aj), Path(E)
    E.mkdir(parents=True, exist_ok=True)
    for f in E.glob("*"):
        if f.is_file():
            f.unlink()
    A = json.loads(Aj.read_text(encoding="utf8"))
    figs = [F.fig_ladder(A, E), F.fig_decomp(A, E)]
    for c in [c for c in A["static"] if A["static"][c]["lineage"] == "B1-Q"]:
        figs.append(F.fig_hemis(P, E, c, 1310001))
    figs += [F.fig_h2(A, E), F.fig_life(A, E), F.fig_econ(A, E), F.fig_r4(A, E)]
    items = []
    for f in [x for x in figs if x]:
        if f.startswith("fig03_hemisphere"):
            c = f.replace("fig03_hemisphere_E1_error_", "")
            t, cap = HEMI[0].format(name=CASE_NAME.get(c, c)), HEMI[1]
            wide = True
        else:
            t, cap, wide = FIG_TEXT[f]
        items.append(dict(file=f + ".png", title=t, caption=cap, wide=wide))
    fig_html = "\n".join(
        f'<figure{" class=wide" if f["wide"] else ""}><img src="{f["file"]}" alt="{html.escape(f["title"])}"><figcaption><b>'
        f'{html.escape(f["title"])}.</b> {html.escape(f["caption"])}</figcaption></figure>' for f in items)
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL131 Geometry-driven Relation Discovery reviewer package</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;background:#fff;color:#191919;line-height:1.45}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:11px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:3px 6px;text-align:left}}
th{{background:#f3f3f3}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:13px;margin-top:6px}}
.defs{{font-size:13px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4;margin:12mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} table{{font-size:7px}}
figure{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figure.wide{{page:wide}} h2.newpage{{break-before:page}} section.widetab{{page:wide;break-before:page}} section.widetab h2{{margin-top:0}} tr{{break-inside:avoid}}}}
@page wide{{size:A4 landscape;margin:10mm}}
</style></head><body>
<h1>WL131 Geometry-driven Relation Discovery and Relation-local Adaptive Quadrature</h1>
<p>Worklog: docs/worklogs/131_WORKLOG_GEOMETRY_DRIVEN_RELATION_DISCOVERY.md. Design: docs/plans/GEOMETRY_DRIVEN_RELATION_ARCHITECTURE_WL131.md.
Protocol: experiments/ecro_gr131/protocol/gr131.json (gr131_v1, frozen at commit {FREEZE} before the primary run) and
experiments/ecro_gr131/protocol/gr131_amendment1.json (Amendment 1, commit {AMEND}, frozen and committed before the rerun).
Machine: LabServer69 RTX 3090 (Mitsuba 3.8), shared with another project (TransGI) under its admission lock; the B1 timing stages ran
in an uncontended window; reproduced historical numbers are labelled, not bitwise.</p>
<h2>Original run and Amendment 1</h2>
<ul class="defs">
<li>The first primary run (gr131_v1, results/primary) stopped at its frozen completeness gate C6: in LR3, 69 native hit rays had a
sender outside every discovery record (67 outside every record subtree). That failure is preserved; no other evidence was produced.</li>
<li>Cause: an upstream B1-Q addressing defect. For a coincident-surface tie, B1-Q looks up the cell of the reconstructed canonical end
point o + w t_c (float32). On LR3 object 7 a +z face lies exactly on a 25 cm cell boundary; the end point falls 3e-8 m into the lower
cell, which belongs to another surface of the same object 1.7-18 cm lower, so the ray was addressed to the wrong patch. Whole-bank
audit at T0: historical address 0 ownership failures in all cases; B1-Q 599, all in LR3.</li>
<li>Correction (B1-QP, isolated subclass; B1-Q and WL129A unchanged): the canonical address is the patch owning the B1 piece of the
canonical primitive and side that contains the end point. Qualification: 0 ownership failures in all six cases and 38 poses; the
address changes exactly on the 5,982 B1-Q failures; the relation statement equals the B1-QP context record for record.</li>
<li>Item 2 (owner-approved): the lifecycle's persistent ray trace excludes two non-semantic fields found during qualification, identical
under B1-Q: the bin of rays without a patch hit (B1-Q bins them in patch 0's frame) is stored as the sentinel 255, and flags bit 1
(which coincident triangle the rebuilt BVH reported) is a separate diagnostic field. Their raw differences are reported per step
below; every persistent field is still compared bitwise.</li>
<li>The rerun (results/primaryA1) passed C6 unchanged: 0 uncovered native hit rays in every case.</li>
</ul>
<h2>Verdicts by the frozen mapping</h2>
{verdict_table(A)}
<h2>How to read this package</h2>
<ul class="defs">{''.join(f'<li>{html.escape(x)}</li>' for x in HOWTO)}</ul>
<section class="widetab"><h2>Static coverage and quadrature (GR-H1, GR-H2)</h2>{static_table(A)}{ladder_table(A)}</section>
<section class="widetab"><h2>Frozen H2 consumer (GR-H3)</h2>{h3_table(A)}<h2>Functional vs pointwise separation witness (GR-H6 K2)</h2>{witness_table(A)}</section>
<section class="widetab"><h2>Lifecycle (GR-H4)</h2>{life_table(A)}<h2>Lifecycle raw diagnostic fields (Amendment 1 item 2; not persistent state)</h2>{life_raw_table(A)}</section>
<section class="widetab"><h2>Economics (GR-H5)</h2>{econ_table(A)}<h2>Coincident-surface addressing (Task C)</h2>{csa_table(A)}</section>
{fig_html}
<h2 class="newpage">Files</h2><p>manifest.json lists every file of this folder with its sha256 and the origin of every copied result file.</p>
</body></html>'''
    copies = []
    shutil.copyfile(Aj, E / "analysis.json")
    copies.append({"file": "analysis.json", "from": str(Aj), "sha256": sha(E / "analysis.json")})
    shutil.copyfile(HERE / "protocol" / "gr131.json", E / "gr131.json")
    copies.append({"file": "gr131.json", "from": "experiments/ecro_gr131/protocol/gr131.json", "sha256": sha(E / "gr131.json")})
    shutil.copyfile(HERE / "protocol" / "gr131_amendment1.json", E / "gr131_amendment1.json")
    copies.append({"file": "gr131_amendment1.json", "from": "experiments/ecro_gr131/protocol/gr131_amendment1.json",
                   "sha256": sha(E / "gr131_amendment1.json")})
    (E / "index.html").write_text(page, encoding="utf-8", newline="\n")
    pdf = (E / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix="edge131_")
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={pdf}",
                    (E / "index.html").resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        n = pdf.stat().st_size if pdf.exists() else -1
        if n > 0 and n == last:
            break
        last = n
    man = {"batch": "WL131 Geometry-driven Relation Discovery and Relation-local Adaptive Quadrature",
           "server_run_root": "LabServer69:~/rest_gr131/results/primaryA1", "original_stopped_run_root": "LabServer69:~/rest_gr131/results/primary", "results_mirror": str(P), "protocol": PROT.get("protocol", "gr131_v1"),
           "freeze_commit": FREEZE, "amendment_commit": AMEND, "copies": copies,
           "figures": [{"file": f["file"], "title": f["title"], "sha256": sha(E / f["file"])} for f in items],
           "error_scale": "hemisphere maps: one sqrt scale per case across all arms, physical E1 units; [0, max over arms of that case]",
           "index_html_sha256": sha(E / "index.html"), "index_pdf_sha256": sha(pdf),
           "note": "Presentation only; no decision reads this folder."}
    (E / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8", newline="\n")
    print(len(items), "figures; pdf", pdf.stat().st_size, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
