"""WL142B Amendment 1: the atlas arm on an object with usable texture coordinates. Adds to the package evaluation/142B:
09_edits_X.png, amendment1.html, amendment1.pdf, amendment1_summary.json, and their entries in manifest.json.

    python report_amend1.py --raw results/coflo142b/amend1 --out evaluation/142B

Criteria B0 to B3 of the protocol (worklog 142B, section 3.4), evaluated by analyze142b.arm unchanged.

Amendment 2 (report layout only, worklog section 6): the primary figures 01, 02 and 05 to 08 are drawn again from the
same raw data with the figure saved to its full extent (the colour-bar labels and the long titles of 05 to 08 were cut
off), and index.pdf is printed again from the unchanged index.html.
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze142b as AN                                          # noqa: E402
import report142b as RB                                           # noqa: E402
from report142b import table, pct, mark, mean                     # noqa: E402
from matplotlib.figure import Figure                              # noqa: E402

_savefig = Figure.savefig


def _save_whole(self, *a, **k):
    k.setdefault("bbox_inches", "tight")
    k.setdefault("pad_inches", 0.25)
    return _savefig(self, *a, **k)


Figure.savefig = _save_whole                                      # every figure of this script is saved to its full extent

ARM, LABEL = "X", "UV atlas on a UV sphere in the cushion's place"
EDITS = (("nudge", "UV sphere moved by 0.11"), ("far", "UV sphere to its far pose"), ("cube_turn", "cube turned in place"), ("both", "both objects"))
KINDS = ("uv", "uv_part", "uv_axis", "geometry", "packed")
CLEAN = 142002                                                    # the record seed of arm X that ran alone on the GPU


def edit_figure(raw, out):
    """The edit figure of report142b (same rows, same error scale) for arm X."""
    P, d = RB.P, np.load(raw / f"images_{ARM}.npz")
    w = RB.side(d)
    rows = [[], [], [], [], [], []]
    for e, _ in EDITS:
        adr, sto, stale = (RB.full_image(d, f"{k}_{e}", RB.READOUT) for k in ("address", "stored", "stale"))
        pm = P.filled(d[f"patch_{e}|map"].reshape(w, w).astype(np.int64))
        rows[0].append(RB.per_patch(pm, d[f"patch_{e}|traced"], 0, 1))
        rows[1].append(RB.tone(RB.image(adr, w, w)))
        rows[2].append(RB.tone(RB.image(sto, w, w)))
        rows[3].append(np.abs(RB.image(sto - adr, w, w)).mean(-1))
        rows[4].append(RB.tone(RB.image(stale, w, w)))
        rows[5].append(np.abs(RB.image(stale - sto, w, w)).mean(-1))
    file = f"09_edits_{ARM}.png"
    P.grid(rows, [t for _, t in EDITS], ["patches; colour: share of the patch's\ncoupling records traced again", "full rebuild at the edited state\n(evaluated rays)",
                                         "selective update\n(kept rays)", "abs difference of rows 2 and 3", "stale: the rest state read after the edit", "abs difference stale - row 3"],
           out / file, f"Amendment 1, arm {ARM} ({LABEL}): the room after each edit, readout {RB.READOUT}", error_rows=(3, 5), vmax=RB.TRANSPORT_ERROR_MAX, cell=2.9,
           caption=f"One record seed, one camera pass, {w} x {w}, exposure {RB.EXPOSURE}. Error scale 0 to {RB.TRANSPORT_ERROR_MAX} radiance units (the scale of every transport figure).\n"
                   "Row 1: viridis, 0 (dark blue) to 1 (yellow); black lines are patch boundaries. Rows 2 and 3 come from different tables and different amounts of tracing.")
    return file


def redraw(primary, out):
    """Amendment 2: figures 01, 02 and 05 to 08 of the primary package again, same data and scales."""
    files = []
    for n, (arm, label) in enumerate(RB.ARMS, 1):
        files.append(RB.edit_figure(primary, out, arm, label, n))
    n = 5
    for arm, label in RB.ARMS:
        columns = [("K" + arm, RB.READOUT, "mesh", "canonical control\n(same response)"), ("S" + arm, RB.READOUT, "mesh", "records, kept rays")]
        for pose, text in (("rest", "rest pose"), ("edit", "after the edit of both objects (records: selective update)")):
            files += RB.P.transport_figure(primary / "units", out, columns, pose, ("mesh",), n,
                                           f"Arm {arm} ({label}): records against the path-traced reference,\n{text}", f"transport_{arm}_{pose}")
            n += 1
    return files


def print_pdf(html, pdf):
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = pdf.resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl142b_a1_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    html.resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(180):
        time.sleep(1)
        size = pdf.stat().st_size if pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError(f"{pdf.name} was not written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary", default="results/coflo142b/primary")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    s = AN.arm(raw, ARM)
    charts = json.loads((raw / "charts.json").read_text())
    c = s["criteria"]
    yes = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    verdicts = dict(X1=yes(c["B0"] and c["B1"] and c["B2"]), X2=yes(c["B3"]))
    (out / "amendment1_summary.json").write_text(json.dumps(dict(arm=s, charts=charts, verdicts=verdicts), indent=1))
    figure = edit_figure(raw, out)
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL142B Amendment 1</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "figure{break-before:page;break-inside:avoid;margin:0}figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}}</style></head><body>",
         "<h1>WL142B, Amendment 1: the atlas arm on an object whose charts come from its texture coordinates</h1>",
         "<p>Read with index.html. On the cushion of the primary run the atlas of WL141A does not use the asset's texture coordinates: they are a "
         "per-quad unwrap that the atlas rejects, so the cushion is covered by geometry charts (table below). The primary arm U therefore speaks "
         "for the atlas's geometry charts. This amendment, recorded in section 4 of the worklog before its run, repeats the record experiment E1 "
         "with a latitude-longitude UV sphere (radius 0.3, 64 x 128 segments, 16,128 triangles) in the cushion's place, where the atlas keeps the "
         "texture coordinates. Same edits, budgets, seeds and criteria B0 to B3; no fidelity units (B4) were built for it. The verdicts of the "
         "primary mapping are not changed by it.</p>"]
    h.append("<h2>Chart kinds of the atlas (share of the object's area)</h2>")
    h.append(table(["Object", "Triangles", "Patches"] + [f"{k}" for k in KINDS],
                   [[name, f"{v['triangles']:,}", v["patches"]] + [pct(v["area_share"][k], 1) for k in KINDS] for name, v in charts.items()]))
    h.append("<p>uv: a whole island of the asset's unwrap used as a chart; uv_part: part of an island; uv_axis: an island used along one axis; "
             "geometry: a chart built from the geometry; packed: small pieces packed together.</p>")
    h.append("<h2>Outcome for arm X</h2>")
    h.append(table(["Item", "Outcome"], [["X1: validity rule sound, states equal (B0, B1, B2)", verdicts["X1"]], ["X2: the kept ray is the address's ray (B3)", verdicts["X2"]]]
                   + [[k, mark(c[k])] for k in ("B0", "B1", "B2", "B3")]))
    x, b = s, [r for k, r in enumerate(s["rest"]) if s["seeds"][k] == CLEAN]     # seconds: the seed that ran alone on the GPU
    m = lambda k: f"{np.mean([r['build'][k] for r in b]):.2f} s"
    h.append(table(["Patches", "on the UV sphere", "on the cube", "Source records", "Coupling records", "First build, evaluated rays", "First build, kept rays", "Every record again, kept rays"],
                   [[x["patches"], x["per_surface"]["uvsphere"], x["per_surface"]["cube"], f"{x['records']['source']:,}", f"{x['records']['coupling']:,}",
                     m("address_s"), m("stored_first_s"), m("stored_again_s")]]))
    rows, rows3, rows5 = [], [], []
    f = lambda t: f"{t['identical']:,} / {t['same_point']:,} / {t['different']:,}"
    for k, r in enumerate(s["rest"]):
        v = r["stored_against_address"]
        rows3.append(["rest", s["seeds"][k], f"{r['rays']['origin']:.1e}", f"{r['rays']['direction']:.1e}", f"{v['different']:,}", f"{v['different'] / v['records']:.1e}",
                      f"{max(v['state_relative_l2'].values()):.1e}", ""])
    for e, _ in EDITS:
        rr = s["edits"][e]
        for r in rr:
            so, st, ad, v = r["source"], r["stored"], r["address"], r["stored_against_address"]
            rows.append([e, r["seed"], pct(so["traced"], 1), f(so), pct(st["traced"], 1), f(st), f(ad), so["kept_different"] + st["kept_different"] + ad["kept_different"],
                         f"{r['ret']['source']['different']} / {r['ret']['coupling']['different']}", f"{max(r['state_relative_l2'].values()):.1e}", mark(r["B1"]), mark(r["B2"])])
            rows3.append([e, r["seed"], f"{r['rays']['origin']:.1e}" if r["rays"] else "", f"{r['rays']['direction']:.1e}" if r["rays"] else "", f"{v['different']:,}",
                          f"{v['different'] / v['records']:.1e}", f"{max(v['state_relative_l2'].values()):.1e}", mark(r["B3"])])
        rc = [r for r in rr if r["seed"] == CLEAN]
        cell = lambda k: f"{mean(rc, lambda r: r[k]['test_s']):.2f} / {mean(rc, lambda r: r[k]['trace_s']):.2f} / {mean(rc, lambda r: r[k]['full_s']):.2f}"
        rows5.append([e, pct(mean(rr, lambda r: r["source"]["traced"]), 1), cell("source"), pct(mean(rr, lambda r: r["stored"]["traced"]), 1), cell("address"), cell("stored")])
    h.append("<h2>B0 to B2: selective update against tracing every record again</h2>")
    h.append(table(["Edit", "Record seed", "Source traced again", "Source: identical / same point / different", "Coupling traced again", "Coupling, kept rays: identical / same point / different",
                    "Coupling, evaluated rays: identical / same point / different", "Kept records that differ (all tables)", "Return to rest, different: source / coupling",
                    "Largest relative L2 of a state (selective - full)", "B1", "B2"], rows))
    h.append("<p>Chain rest - nudge - far - both against the full tables at \"both\": "
             + ", ".join(f"seed {c_['seed']}: source {c_['source']['different']} different, coupling {c_['coupling']['different']} different" for c_ in s["chain"]) + ".</p>")
    h.append("<h2>B3: the kept ray against the evaluated ray</h2>")
    h.append(table(["Pose", "Record seed", "Largest ray difference: origin (world units)", "direction", "Different receiver", "Share different",
                    "Largest relative L2 of a state (kept - evaluated)", "B3"], rows3))
    h.append(f"<h2>Seconds (record seed {CLEAN} only)</h2>")
    h.append(f"<p>Record seed 142001 ran while a diagnostic of this batch used the same GPU (worklog 142B, section 13), so its seconds are not "
             f"shown here; the seconds in this table and in the table of the outcome above are those of record seed {CLEAN}, which ran alone. "
             "No criterion depends on a time.</p>")
    h.append(table(["Edit", "Source traced again", "Source: validity test / tracing / full rebuild s", "Coupling traced again", "Coupling, evaluated rays: test / tracing / full s",
                    "Coupling, kept rays: test / tracing / full s"], rows5))
    h.append(f"<figure><img src='{figure}'><figcaption>{figure}. Row 1 shows the partition and what the validity rule selects; rows 2 and 3 must agree; "
             "row 4 is their difference on the common error scale of the package.</figcaption></figure>")
    h.append("</body></html>")
    (out / "amendment1.html").write_text("\n".join(h), encoding="utf-8")
    redrawn = redraw(Path(args.primary), out)
    print_pdf(out / "amendment1.html", out / "amendment1.pdf")
    print_pdf(out / "index.html", out / "index.pdf")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["files"] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"}
    manifest["amendment2"] = dict(redrawn=redrawn, note="figures drawn again from the same raw data, saved to their full extent; index.pdf printed again")
    manifest["amendment1"] = dict(raw=str(raw).replace("\\", "/"),
                                  sources={str(p.relative_to(raw)).replace("\\", "/"): sha(p) for p in sorted(raw.glob("*")) if p.is_file() and p.suffix in (".json", ".npz")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(dict(criteria=c, verdicts=verdicts)))


if __name__ == "__main__":
    main()
