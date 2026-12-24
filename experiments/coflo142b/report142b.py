"""WL142B reviewer package: figures, index.html, index.pdf and manifest.json under evaluation/142B.

    python report142b.py --raw results/coflo142b/primary --out evaluation/142B

Every image of a transport error uses one absolute scale (TRANSPORT_ERROR_MAX of the WL141 package, radiance units).
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo141"), str(HERE.parent / "coflo142")]
import report141 as P                                             # noqa: E402
from report141 import TRANSPORT_ERROR_MAX, EXPOSURE, BAND_GAIN, tone, image, table, pct, mark   # noqa: E402
from report142 import full_image, side, per_patch                 # noqa: E402

ARMS = (("C", "grid partition (WL141 candidate)"), ("U", "UV atlas (WL141A candidate)"))
EDITS = (("nudge", "cushion moved by 0.11"), ("far", "cushion to its far pose"), ("cube_turn", "cube turned in place"), ("both", "both objects"))
GROUPS = ("cushion", "cube", "walls")
READOUT = "R"
FULL_A, SEL_A, FULL_S, SEL_S, SOURCE_F, SOURCE_S = "#c9c9c9", "#7d7d7d", "#a9cbe8", "#2a78b5", "#f0d39a", "#e0a12b"


def mean(rows, f):
    return float(np.mean([f(r) for r in rows]))


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def edit_figure(raw, out, arm, label, number):
    d = np.load(raw / f"images_{arm}.npz")
    w = side(d)
    rows = [[], [], [], [], [], []]
    for e, _ in EDITS:
        adr, sto, stale = (full_image(d, f"{k}_{e}", READOUT) for k in ("address", "stored", "stale"))
        pm = P.filled(d[f"patch_{e}|map"].reshape(w, w).astype(np.int64))
        rows[0].append(per_patch(pm, d[f"patch_{e}|traced"], 0, 1))
        rows[1].append(tone(image(adr, w, w)))
        rows[2].append(tone(image(sto, w, w)))
        rows[3].append(np.abs(image(sto - adr, w, w)).mean(-1))
        rows[4].append(tone(image(stale, w, w)))
        rows[5].append(np.abs(image(stale - sto, w, w)).mean(-1))
    file = f"{number:02d}_edits_{arm}.png"
    P.grid(rows, [t for _, t in EDITS], ["patches; colour: share of the patch's\ncoupling records traced again", "full rebuild at the edited state\n(evaluated rays)",
                                         "selective update\n(kept rays)", "abs difference of rows 2 and 3", "stale: the rest state read after the edit", "abs difference stale - row 3"],
           out / file, f"Arm {arm} ({label}): the cushion room after each edit, readout {READOUT}", error_rows=(3, 5), vmax=TRANSPORT_ERROR_MAX, cell=2.9,
           caption=f"One record seed, one camera pass, {w} x {w}, exposure {EXPOSURE}. Error scale 0 to {TRANSPORT_ERROR_MAX} radiance units (the scale of every transport figure).\n"
                   "Row 1: viridis, 0 (dark blue) to 1 (yellow); black lines are patch boundaries. Rows 2 and 3 come from different tables and different amounts of tracing.")
    return file


def seconds_figure(s, out, number):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, (arm, label) in zip(axes, ARMS):
        x = np.arange(len(EDITS))
        series = (("source", "full_s", SOURCE_F, "source table: full rebuild"), ("source", "selective_s", SOURCE_S, "source table: selective update"),
                  ("address", "full_s", FULL_A, "coupling, evaluated rays: full rebuild"), ("address", "selective_s", SEL_A, "coupling, evaluated rays: selective"),
                  ("stored", "full_s", FULL_S, "coupling, kept rays: full rebuild"), ("stored", "selective_s", SEL_S, "coupling, kept rays: selective"))
        for k, (mode, key, colour, name) in enumerate(series):
            v = [mean(s["arms"][arm]["edits"][e], lambda r: r[mode][key]) for e, _ in EDITS]
            ax.bar(x + (k - 2.5) * 0.14, v, 0.125, color=colour, label=name)
            for i in range(len(EDITS)):
                ax.text(x[i] + (k - 2.5) * 0.14, v[i], f"{v[i]:.2f}" if v[i] < 10 else f"{v[i]:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x, [e for e, _ in EDITS])
        ax.set_title(f"arm {arm}: {label}", fontsize=9)
        ax.margins(y=0.2)
        clean(ax)
    axes[0].set_ylabel("seconds", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("Record tables after an edit: tracing every record against the selective update (validity test + tracing), mean of the record seeds", fontsize=10)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    file = f"{number:02d}_seconds.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def cost_figure(cost, out, number):
    parts = (("rays", "#e0a12b", "sender rays"), ("trace_s", "#7d7d7d", "tracing"), ("address", "#2a78b5", "receiver addresses"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), sharex=True)
    for ax, (arm, label) in zip(axes, ARMS):
        labels, y = [], 0
        for g in GROUPS:
            r = cost[arm]["groups"][g]
            scale = (1 << 20) / r["records"]
            for mode, key in (("evaluated rays", "evaluated_rays_s"), ("kept rays", "kept_rays_s")):
                left = 0.0
                for part, colour, name in parts:
                    v = scale * (r[key] if part == "rays" else r["trace_s"] if part == "trace_s" else sum(r[f"address_{k}_s"] for k in GROUPS))
                    ax.barh(y, v, 0.7, left=left, color=colour, edgecolor="white", linewidth=1, label=name if y == 0 else None)
                    left += v
                ax.text(left, y, f" {left:.3f} s", va="center", fontsize=8)
                labels.append(f"{g} senders, {mode}")
                y += 1
            y += 0.4
        ax.set_yticks([i + 0.4 * (i // 2) for i in range(len(labels))], labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"arm {arm}: {label}", fontsize=9)
        ax.set_xlabel("seconds per 2^20 records", fontsize=9)
        ax.margins(x=0.16)
        clean(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("Where the seconds of tracing 2^20 coupling records go, by the surface the records leave (rest pose)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    file = f"{number:02d}_cost_parts.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def build_html(s, cost, figures, out):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL142B joint endpoint records on the UV atlas</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.2in}}</style></head><body>",
         "<h1>WL142B (provisional number): joint endpoint records on the UV atlas and an asset mesh</h1>",
         "<p>Reviewer package. Follow-up of WL142 and WL142A. Those batches qualified the records (source and coupling tables, the validity rule "
         "A / B / C, kept sender rays) on an analytic carrier and on the grid partition of WL141, with an icosphere. Here the same mechanism runs "
         "on the cushion room of WL141A: a cushion from the LR3 scene (65,472 triangles, with the asset's texture coordinates) and the cube, with the "
         "two partitions that await a decision: C = the grid partition of WL141, U = the UV atlas of WL141A. Edits: the cushion nudged, the cushion "
         "moved far and turned, the cube turned in place, both objects. Budgets and seeds are those of WL142. Criteria are those of section 3 of the "
         "worklog, declared before these runs. The canonical coupling is unchanged; nothing here is adopted.</p>"]

    def fig(name, text):
        from PIL import Image
        width, height = Image.open(out / name).size
        h.append(f"<figure class='{'wide' if width > 1.3 * height else 'tall'}'><img src='{name}'><figcaption>{name}. {text}</figcaption></figure>")
    arms = [a for a, _ in ARMS]
    h.append("<h2>Verdicts and criteria</h2>")
    h.append(table(["Verdict", "Outcome of the declared mapping"], list(s["verdicts"].items())))
    h.append(table(["Criterion"] + [f"arm {a}" for a in arms] + ["all"],
                   [[k] + [mark(s["arms"][a]["criteria"][k]) for a in arms] + [mark(s["criteria"][k])] for k in ("B0", "B1", "B2", "B3")]
                   + [["B4"] + [mark(s["fidelity"][a]["B4"]) for a in arms] + [mark(s["criteria"]["B4"])], ["focused tests", "", "", mark(s["criteria"]["tests"])]]))
    h.append("<h2>Carriers and tables</h2>")
    rows = []
    for a in arms:
        x, b = s["arms"][a], s["arms"][a]["rest"]
        m = lambda k: f"{np.mean([r['build'][k] for r in b]):.2f} s"
        rows.append([a, x["patches"], x["per_surface"]["cushion"], x["per_surface"]["cube"], f"{x['records']['source']:,}", f"{x['records']['coupling']:,}",
                     f"{x['records']['address_bytes'] / 2 ** 20:.0f} MiB", f"{x['records']['stored_bytes'] / 2 ** 20:.0f} MiB", m("source_s"), m("address_s"),
                     m("stored_first_s"), m("stored_again_s"), f"{np.mean([r['apply_s'] for r in b]):.1f} s"])
    h.append(table(["Arm", "Patches", "on the cushion", "on the cube", "Source records", "Coupling records", "Coupling table, evaluated rays", "kept rays", "Trace source at rest",
                    "First build, evaluated rays", "First build, kept rays", "Every record again, kept rays", "Apply (all orders)"], rows))
    h.append("<h2>B0 to B2: selective update against tracing every record again</h2>")
    rows = []
    for a in arms:
        for e, _ in EDITS:
            for r in s["arms"][a]["edits"][e]:
                so, st, ad = r["source"], r["stored"], r["address"]
                f = lambda t: f"{t['identical']:,} / {t['same_point']:,} / {t['different']:,}"
                rows.append([a, e, r["seed"], pct(so["traced"], 1), f(so), pct(st["traced"], 1), f(st), f(ad), so["kept_different"] + st["kept_different"] + ad["kept_different"],
                             f"{r['ret']['source']['different']} / {r['ret']['coupling']['different']}", f"{max(r['state_relative_l2'].values()):.1e}", mark(r["B1"]), mark(r["B2"])])
    h.append(table(["Arm", "Edit", "Record seed", "Source traced again", "Source: identical / same point / different (selective against full)", "Coupling traced again",
                    "Coupling, kept rays: identical / same point / different", "Coupling, evaluated rays: identical / same point / different", "Kept records that differ (all tables)",
                    "Return to rest, different: source / coupling", "Largest relative L2 of a state (selective - full)", "B1", "B2"], rows))
    h.append("<p>" + " ".join(f"Arm {a}, chain rest - nudge - far - both against the full tables at \"both\": "
                              + ", ".join(f"seed {c['seed']}: source {c['source']['different']} different, coupling {c['coupling']['different']} different" for c in s["arms"][a]["chain"]) + "."
                              for a in arms) + "</p>")
    for name, text in figures["edits"]:
        fig(name, text)
    h.append("<h2>B3: the kept ray against the evaluated ray</h2>")
    rows = []
    for a in arms:
        for k, r in enumerate(s["arms"][a]["rest"]):
            v = r["stored_against_address"]
            rows.append([a, "rest", s["arms"][a]["seeds"][k], f"{r['rays']['origin']:.1e}", f"{r['rays']['direction']:.1e}", f"{v['identical']:,}", f"{v['same_point']:,}",
                         f"{v['different']:,}", f"{v['different'] / v['records']:.1e}", f"{max(v['state_relative_l2'].values()):.1e}", ""])
        for e, _ in EDITS:
            for r in s["arms"][a]["edits"][e]:
                v = r["stored_against_address"]
                rows.append([a, e, r["seed"], f"{r['rays']['origin']:.1e}" if r["rays"] else "", f"{r['rays']['direction']:.1e}" if r["rays"] else "", f"{v['identical']:,}",
                             f"{v['same_point']:,}", f"{v['different']:,}", f"{v['different'] / v['records']:.1e}", f"{max(v['state_relative_l2'].values()):.1e}", mark(r["B3"])])
    h.append(table(["Arm", "Pose", "Record seed", "Largest ray difference: origin (world units)", "direction", "Records with a bitwise identical receiver",
                    "Same receiver point within 1e-4", "Different receiver", "Share different", "Largest relative L2 of a state (kept - evaluated)", "B3"], rows))
    h.append("<p>Bounds of B3: rays 1e-5, share of different receivers 1e-4, states 1e-3.</p>")
    h.append("<h2>Seconds</h2>")
    rows = []
    for a in arms:
        for e, _ in EDITS:
            rr = s["arms"][a]["edits"][e]
            m = lambda f: mean(rr, f)
            cell = lambda k: f"{m(lambda r: r[k]['test_s']):.2f} / {m(lambda r: r[k]['trace_s']):.2f} / {m(lambda r: r[k]['full_s']):.2f}"
            rows.append([a, e, pct(m(lambda r: r["source"]["traced"]), 1), cell("source"), pct(m(lambda r: r["stored"]["traced"]), 1), cell("address"), cell("stored"),
                         f"{m(lambda r: r['stored']['ratio']):.2f}", f"{m(lambda r: r['apply_s']):.1f}"])
    h.append(table(["Arm", "Edit", "Source traced again", "Source: validity test / tracing / full rebuild s", "Coupling traced again",
                    "Coupling, evaluated rays: test / tracing / full s", "Coupling, kept rays: test / tracing / full s", "kept rays: selective / full", "Apply all orders s"], rows))
    fig(figures["seconds"], "Orange: source table. Grey: coupling table with sender rays evaluated from the addresses. Blue: coupling table with kept rays. Light: every record traced again. Dark: selective update.")
    rows = []
    for a in arms:
        for g in GROUPS:
            r = cost[a]["groups"][g]
            k = (1 << 20) / r["records"]
            rows.append([a, g, f"{r['group_records']:,}", f"{k * r['evaluated_rays_s']:.3f}", f"{k * r['kept_rays_s']:.3f}", f"{k * r['trace_s']:.3f}"]
                        + [f"{r[f'address_{x}_s']:.3f} ({pct(r[f'hits_{x}'] / r['records'], 1)}; {1e6 * r[f'address_{x}_s'] / max(r[f'hits_{x}'], 1):.2f} us per hit)" for x in GROUPS])
    h.append(table(["Arm", "Sender group", "Records of the group", "Per 2^20 records: evaluating the sender rays s", "reading the kept rays s", "tracing s"]
                   + [f"addressing receivers on {x} s (share of the records; per hit)" for x in GROUPS], rows))
    fig(figures["parts"], "Per sender group the two bars differ only in where the sender rays come from. Smallest of three repetitions.")
    h.append("<h2>B4: fidelity against the canonical control and the path-traced reference</h2>")
    rows = []
    for a in arms:
        for pose, crit in s["fidelity"][a]["criteria"].items():
            for region, r in crit["regions"].items():
                rows.append([a, pose, region, pct(r["candidate"], 2), pct(r["baseline"], 2), pct(r["floor"], 2), pct(r["bound"], 2), mark(r["holds"])])
            rows.append([a, pose, "flux of the orders, records / control - 1", " ".join(f"{100 * v:+.2f}" for v in crit["flux"].values()) + " %", "", "", "1 %", mark(crit["flux_holds"])])
    h.append(table(["Arm", "Pose", "Region", "Records (kept rays): RMSE of the H band against the reference", "Canonical control (same response)",
                    "Seed floor of the first", "Bound 1.10 x control + floor", ""], rows))
    h.append("<p>The record state at the edit pose is built from the selectively updated tables. The canonical control is the canonical "
             "explicit-order state built in this batch with the same compiled response.</p>")
    for name, text in figures["transport"]:
        fig(name, text)
    h.append("</body></html>")
    (out / "index.html").write_text("\n".join(h), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((raw / "summary.json").read_text())
    cost = {a: json.loads((raw / f"cost_{a}.json").read_text()) for a, _ in ARMS}
    figures = dict(edits=[], transport=[])
    n = 1
    for arm, label in ARMS:
        figures["edits"].append((edit_figure(raw, out, arm, label, n), "Row 1 shows the partition and what the validity rule selects; rows 2 and 3 must agree; row 4 is their difference on the common error scale."))
        n += 1
    figures["seconds"] = seconds_figure(s, out, n); n += 1
    figures["parts"] = cost_figure(cost, out, n); n += 1
    for arm, label in ARMS:
        columns = [("K" + arm, READOUT, "mesh", "canonical control\n(same response)"), ("S" + arm, READOUT, "mesh", "records, kept rays")]
        for pose, text in (("rest", "rest pose"), ("edit", "after the edit of both objects (records: selective update)")):
            name = P.transport_figure(raw / "units", out, columns, pose, ("mesh",), n, f"Arm {arm} ({label}): records against the path-traced reference, {text}",
                                      f"transport_{arm}_{pose}")[0]
            figures["transport"].append((name, "Reference: Mitsuba path integrator, 4096 spp, mean of two seeds."))
            n += 1
    build_html(s, cost, figures, out)
    (out / "summary.json").write_text(json.dumps(dict(s, cost=cost), indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl142b_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    (out / "index.html").resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(180):
        time.sleep(1)
        size = pdf.stat().st_size if pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = {str(p.relative_to(raw)).replace("\\", "/"): sha(p) for p in sorted(raw.rglob("*")) if p.is_file() and p.suffix in (".json", ".npz")}
    manifest = dict(worklog="docs/worklogs/142B_WORKLOG_JOINT_ENDPOINT_RECORDS_ON_THE_UV_ATLAS.md", raw=str(raw).replace("\\", "/"),
                    scales=dict(transport_error_max=TRANSPORT_ERROR_MAX, exposure=EXPOSURE, band_gain=BAND_GAIN),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources=sources)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
