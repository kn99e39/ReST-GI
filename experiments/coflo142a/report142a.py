"""WL142A reviewer package: figures, index.html, index.pdf and manifest.json under evaluation/142A.

    python report142a.py --raw results/coflo142a/primary --out evaluation/142A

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
from report142 import full_image, side                            # noqa: E402

ARMS = (("P", "A", "primitive", "analytic sphere and box"), ("C", "R", "mesh", "mesh carrier (WL141 candidate)"))
EDITS = (("nudge", "sphere moved by 0.11"), ("sphere_far", "sphere to its far pose"), ("cube_turn", "cube turned in place"), ("both", "both objects (WL141 edit)"))
GROUPS = ("sphere", "cube", "walls")
FULL_A, SEL_A, FULL_S, SEL_S, SHARE = "#c9c9c9", "#7d7d7d", "#a9cbe8", "#2a78b5", "#e0a12b"
COST_MARGIN = 0.15


def mean(rows, f):
    return float(np.mean([f(r) for r in rows]))


def clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def edit_figure(raw, out, arm, readout, label, number):
    d = np.load(raw / f"images_{arm}.npz")
    w = side(d)
    rows = [[], [], [], [], []]
    for e, _ in EDITS:
        adr, sto, stale = (full_image(d, f"{k}_{e}", readout) for k in ("address", "stored", "stale"))
        rows[0].append(tone(image(adr, w, w)))
        rows[1].append(tone(image(sto, w, w)))
        rows[2].append(np.abs(image(sto - adr, w, w)).mean(-1))
        rows[3].append(tone(image(stale, w, w)))
        rows[4].append(np.abs(image(stale - sto, w, w)).mean(-1))
    file = f"{number:02d}_edits_{arm}.png"
    P.grid(rows, [t for _, t in EDITS], ["evaluated rays (WL142 table):\nfull rebuild at the edited state", "kept rays:\nselective update", "abs difference of rows 1 and 2",
                                         "stale: the rest state read after the edit", "abs difference stale - row 2"],
           out / file, f"Arm {arm} ({label}): camera images after each edit, readout {readout}", error_rows=(2, 4), vmax=TRANSPORT_ERROR_MAX, cell=2.9,
           caption=f"One record seed, one camera pass, {w} x {w}, exposure {EXPOSURE}. Error scale 0 to {TRANSPORT_ERROR_MAX} radiance units (the scale of every transport figure).\n"
                   "Rows 1 and 2 use the same record addresses; row 2 traced only the records the validity rule selected, with sender rays kept in the object frames.")
    return file


def seconds_figure(s, out, number):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, (arm, *_) in zip(axes, ARMS):
        x = np.arange(len(EDITS))
        series = (("address", "full_s", FULL_A, "evaluated rays: full rebuild"), ("address", "selective_s", SEL_A, "evaluated rays: selective update"),
                  ("stored", "full_s", FULL_S, "kept rays: full rebuild"), ("stored", "selective_s", SEL_S, "kept rays: selective update"))
        for k, (mode, key, colour, name) in enumerate(series):
            v = [mean(s["arms"][arm]["edits"][e], lambda r: r[mode][key]) for e, _ in EDITS]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.18, color=colour, label=name)
            for i in range(len(EDITS)):
                ax.text(x[i] + (k - 1.5) * 0.2, v[i], f"{v[i]:.2f}" if v[i] < 10 else f"{v[i]:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x, [e for e, _ in EDITS])
        ax.set_title(f"arm {arm}: coupling table, seconds after an edit", fontsize=9)
        ax.set_ylabel("seconds", fontsize=9)
        ax.margins(y=0.18)
        clean(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=4)
    fig.suptitle("Coupling records after an edit: tracing every record against the selective update (validity test + tracing), mean of the record seeds", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    file = f"{number:02d}_seconds.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def ratio_figure(s, out, number):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, (arm, *_) in zip(axes, ARMS):
        x = np.arange(len(EDITS))
        share = [mean(s["arms"][arm]["edits"][e], lambda r: r["traced"]) for e, _ in EDITS]
        series = ((share, SHARE, "share of the records traced again"),
                  ([mean(s["arms"][arm]["edits"][e], lambda r: r["stored"]["ratio"]) for e, _ in EDITS], SEL_S, "kept rays: selective seconds / full seconds"),
                  ([mean(s["arms"][arm]["edits"][e], lambda r: r["address"]["ratio"]) for e, _ in EDITS], SEL_A, "evaluated rays: selective seconds / full seconds"))
        for k, (v, colour, name) in enumerate(series):
            ax.bar(x + (k - 1) * 0.26, v, 0.24, color=colour, label=name)
            for i in range(len(EDITS)):
                ax.text(x[i] + (k - 1) * 0.26, v[i], f"{v[i]:.2f}", ha="center", va="bottom", fontsize=7.5)
        for i in range(len(EDITS)):
            ax.plot([x[i] - 0.13, x[i] + 0.13], [share[i] + COST_MARGIN] * 2, color="#1a1a1a", linewidth=1.6,
                    label="bound of J5: share + 0.15" if i == 0 else None)
        ax.set_xticks(x, [e for e, _ in EDITS])
        ax.set_title(f"arm {arm}" + (" (J5 is declared for this arm)" if arm == "C" else " (reported)"), fontsize=9)
        ax.margins(y=0.12)
        clean(ax)
    axes[0].set_ylabel("ratio", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=4)
    fig.suptitle("Does the cost of a selective update follow what it traces? (mean of the record seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    file = f"{number:02d}_cost_ratio.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def cost_figure(cost, out, number):
    parts = (("rays", "#e0a12b", "sender rays"), ("trace_s", "#7d7d7d", "tracing"), ("address", "#2a78b5", "receiver addresses"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharex=True)
    for ax, (arm, *_) in zip(axes, ARMS):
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
        ax.set_title(f"arm {arm}", fontsize=9)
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
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL142A coupling records with kept sender rays</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.2in}}</style></head><body>",
         "<h1>WL142A (provisional number): coupling records that keep their sender rays</h1>",
         "<p>Reviewer package. Follow-up of WL142. There, a coupling record kept only its sender address, and every use evaluated the sender ray "
         "from the address; on the mesh carrier that evaluation cost more than the tracing, so a selective update after an edit of the sphere "
         "cost as much as tracing everything again. Here the record also keeps its sender ray in the object frame of its surface (24 more bytes); "
         "a rigid edit maps it to the world with the surface's pose. Fixture, arms, edits, record counts and seeds are those of WL142. "
         "\"Evaluated rays\" is the table of WL142, traced again in the same process. Criteria are those of section 3 of the worklog, declared "
         "before these runs. The canonical coupling is unchanged; nothing here is adopted.</p>"]

    def fig(name, text):
        from PIL import Image
        width, height = Image.open(out / name).size
        h.append(f"<figure class='{'wide' if width > 1.3 * height else 'tall'}'><img src='{name}'><figcaption>{name}. {text}</figcaption></figure>")
    arms = [a for a, *_ in ARMS]
    h.append("<h2>Verdicts and criteria</h2>")
    h.append(table(["Verdict", "Outcome of the declared mapping"], list(s["verdicts"].items())))
    h.append(table(["Criterion"] + [f"arm {a}" for a in arms] + ["all"],
                   [[k] + [mark(s["arms"][a]["criteria"][k]) for a in arms] + [mark(s["criteria"][k])] for k in ("J0", "J1", "J2", "J3")]
                   + [["J4"] + [mark(s["fidelity"][a]["J4"]) for a in arms] + [mark(s["criteria"]["J4"])],
                      ["J5", "reported", mark(s["arms"]["C"]["criteria"]["J5"]), mark(s["criteria"]["J5"])],
                      ["focused tests", "", "", mark(s["criteria"]["tests"])]]))
    h.append("<h2>Tables</h2>")
    rows = []
    for a in arms:
        x, b = s["arms"][a], s["arms"][a]["rest"]
        m = lambda k: f"{np.mean([r['build'][k] for r in b]):.2f} s"
        rows.append([a, x["patches"], f"{x['records']['coupling']:,}", f"{x['records']['address_bytes'] / 2 ** 20:.0f} MiB", f"{x['records']['stored_bytes'] / 2 ** 20:.0f} MiB",
                     m("address_s"), m("stored_first_s"), m("hold_s"), m("address_again_s"), m("stored_again_s")])
    h.append(table(["Arm", "Patches", "Coupling records", "Table, evaluated rays", "Table, kept rays", "First build, evaluated rays", "First build, kept rays",
                    "of which evaluating and keeping the rays", "Every record again at rest, evaluated rays", "Every record again at rest, kept rays"], rows))
    h.append("<h2>J0 to J2: selective update against tracing every record again (kept rays)</h2>")
    rows = []
    for a in arms:
        for e, _ in EDITS:
            for r in s["arms"][a]["edits"][e]:
                t = r["stored"]
                rows.append([a, e, r["seed"], pct(r["traced"], 1), f"{t['identical']:,} / {t['same_point']:,} / {t['different']:,}", t["kept_different"],
                             f"{r['ret']['identical']:,} / {r['ret']['different']:,}", f"{max(t['state_relative_l2'].values()):.1e}", mark(r["J1"]), mark(r["J2"])])
    h.append(table(["Arm", "Edit", "Record seed", "Traced again", "Records identical / same point / different (selective against full)", "Kept records that differ",
                    "Return to rest: identical / different", "Largest relative L2 of a state (selective - full)", "J1", "J2"], rows))
    h.append("<p>" + " ".join(f"Arm {a}, chain rest - nudge - sphere_far - both against the full table at \"both\": "
                              + ", ".join(f"seed {c['seed']}: {c['identical']:,} identical, {c['different']} different" for c in s["arms"][a]["chain"]) + "."
                              for a in arms) + "</p>")
    for name, text in figures["edits"]:
        fig(name, text)
    h.append("<h2>J3: the kept ray against the evaluated ray</h2>")
    rows = []
    for a in arms:
        for k, r in enumerate(s["arms"][a]["rest"]):
            v = r["stored_against_address"]
            rows.append([a, "rest", s["arms"][a]["seeds"][k], f"{r['rays']['origin']:.1e}", f"{r['rays']['direction']:.1e}", f"{v['identical']:,}", f"{v['same_point']:,}",
                         f"{v['different']:,}", f"{v['different'] / v['records']:.1e}", f"{v['state_relative_l2']['b2']:.1e}", f"{v['state_relative_l2']['R']:.1e}", ""])
        for e, _ in EDITS:
            for r in s["arms"][a]["edits"][e]:
                v = r["stored_against_address"]
                rows.append([a, e, r["seed"], f"{r['rays']['origin']:.1e}" if r["rays"] else "", f"{r['rays']['direction']:.1e}" if r["rays"] else "", f"{v['identical']:,}",
                             f"{v['same_point']:,}", f"{v['different']:,}", f"{v['different'] / v['records']:.1e}", f"{v['state_relative_l2']['b2']:.1e}",
                             f"{v['state_relative_l2']['R']:.1e}", mark(r["J3"])])
    h.append(table(["Arm", "Pose", "Record seed", "Largest ray difference: origin (world units)", "direction", "Records with a bitwise identical receiver",
                    "Same receiver point within 1e-4", "Different receiver", "Share different", "Relative L2 of b2 (kept - evaluated)", "of R", "J3"], rows))
    h.append("<p>The two tables hold the same addresses. Their rays differ by the rounding of the kept ray (float32); a different receiver appears where "
             "that rounding moves a ray across a silhouette or a patch boundary. Bounds of J3: rays 1e-5, share of different receivers 1e-4, states 1e-3.</p>")
    rows = []
    for a in arms:
        for r in s["arms"][a]["edits"]["both"]:
            f = r["fresh"]["against_selective"]
            rows.append([a, r["seed"], f"{f['identical']:,}", f"{f['same_point']:,}", f"{f['different']:,}", f"{r['fresh']['build_s']:.2f} s"])
    h.append(table(["Arm", "Record seed", "Table started at the edited pose against the selectively updated table: identical", "Same point", "Different", "Its build"], rows))
    h.append("<h2>J5 and the seconds</h2>")
    rows = []
    for a in arms:
        for e, _ in EDITS:
            rr = s["arms"][a]["edits"][e]
            m = lambda f: mean(rr, f)
            rows.append([a, e, pct(m(lambda r: r["traced"]), 1), f"{m(lambda r: r['address']['test_s']):.2f}", f"{m(lambda r: r['address']['trace_s']):.2f}",
                         f"{m(lambda r: r['address']['full_s']):.2f}", f"{m(lambda r: r['address']['ratio']):.2f}",
                         f"{m(lambda r: r['stored']['test_s']):.2f}", f"{m(lambda r: r['stored']['trace_s']):.2f}", f"{m(lambda r: r['stored']['full_s']):.2f}",
                         " / ".join(f"{r['stored']['ratio']:.2f}" for r in rr), f"{m(lambda r: r['traced']) + COST_MARGIN:.2f}",
                         mark(all(r["J5"] for r in rr)) if a == "C" else "reported"])
    h.append(table(["Arm", "Edit", "Records traced again", "Evaluated rays: validity test s", "tracing s", "full rebuild s", "selective / full",
                    "Kept rays: validity test s", "tracing s", "full rebuild s", "selective / full (each seed)", "Bound: share + 0.15", "J5"], rows))
    h.append("<p>Seconds are means of the two record seeds, coupling table only. The source table and applying the tables to rebuild the states are "
             "the same as in WL142 and are not repeated here.</p>")
    fig(figures["seconds"], "Grey: the table of WL142 (sender rays evaluated from the addresses). Blue: the same records with kept rays. Light: every record traced again. Dark: selective update.")
    fig(figures["ratio"], "Orange: the share of records the validity rule selects. Blue and grey: selective seconds over full seconds of the same table. Black mark: the bound declared for J5.")
    rows = []
    for a in arms:
        for g in GROUPS:
            r = cost[a]["groups"][g]
            k = (1 << 20) / r["records"]
            rows.append([a, g, f"{r['group_records']:,}", f"{k * r['sender_s']:.3f}", f"{k * r['evaluated_rays_s']:.3f}", f"{k * r['kept_rays_s']:.3f}", f"{k * r['trace_s']:.3f}"]
                        + [f"{r[f'address_{x}_s']:.3f} ({pct(r[f'hits_{x}'] / r['records'], 1)})" for x in GROUPS])
    h.append(table(["Arm", "Sender group", "Records of the group", "Per 2^20 records: drawing the addresses s", "evaluating the sender rays s", "reading the kept rays s", "tracing s"]
                   + [f"addressing receivers on {x} s (share of the records)" for x in GROUPS], rows))
    fig(figures["parts"], "Per sender group the two bars differ only in where the sender rays come from. Smallest of three repetitions.")
    h.append("<h2>J4: fidelity against the canonical control and the path-traced reference</h2>")
    rows = []
    for a in arms:
        for pose, crit in s["fidelity"][a]["criteria"].items():
            for region, r in crit["regions"].items():
                rows.append([a, pose, region, pct(r["candidate"], 2), pct(r["baseline"], 2), pct(r["floor"], 2), pct(r["bound"], 2), mark(r["holds"])])
            rows.append([a, pose, "flux of the orders, records / control - 1", " ".join(f"{100 * v:+.2f}" for v in crit["flux"].values()) + " %", "", "", "1 %", mark(crit["flux_holds"])])
    h.append(table(["Arm", "Pose", "Region", "Records with kept rays: RMSE of the H band against the reference", "Canonical control (same response)",
                    "Seed floor of the first", "Bound 1.10 x control + floor", ""], rows))
    h.append("<p>The state at the edit pose is the one built from the selectively updated table. The canonical control and the record units with "
             "evaluated rays are the stored units of WL142.</p>")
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
    cost = {a: json.loads((raw / f"cost_{a}.json").read_text()) for a, *_ in ARMS}
    figures = dict(edits=[], transport=[])
    n = 1
    for arm, readout, kind, label in ARMS:
        figures["edits"].append((edit_figure(raw, out, arm, readout, label, n), "Rows 1 and 2 come from different tables and different amounts of tracing; row 3 is their difference on the common error scale."))
        n += 1
    figures["seconds"] = seconds_figure(s, out, n); n += 1
    figures["ratio"] = ratio_figure(s, out, n); n += 1
    figures["parts"] = cost_figure(cost, out, n); n += 1
    for arm, readout, kind, label in ARMS:
        columns = [("K" + arm, readout, kind, "canonical control\n(WL142, same response)"), ("R" + arm, readout, kind, "records, evaluated rays\n(WL142 units)"),
                   ("S" + arm, readout, kind, "records, kept rays")]
        for pose, text in (("rest", "rest pose"), ("edit", "after the edit of both objects (kept rays: selective update)")):
            name = P.transport_figure(raw / "units", out, columns, pose, (kind,), n, f"Arm {arm} ({label}): records against the path-traced reference, {text}",
                                      f"transport_{arm}_{pose}")[0]
            figures["transport"].append((name, "Reference: Mitsuba path integrator, 4096 spp, mean of two seeds."))
            n += 1
    build_html(s, cost, figures, out)
    (out / "summary.json").write_text(json.dumps(dict(s, cost=cost), indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl142a_"))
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
    manifest = dict(worklog="docs/worklogs/142A_WORKLOG_COUPLING_RECORDS_WITH_KEPT_SENDER_RAYS.md", raw=str(raw).replace("\\", "/"),
                    scales=dict(transport_error_max=TRANSPORT_ERROR_MAX, exposure=EXPOSURE, band_gain=BAND_GAIN),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources=sources)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
