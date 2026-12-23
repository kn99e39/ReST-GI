"""WL142 reviewer package: figures, index.html, index.pdf and manifest.json under evaluation/142.

    python report142.py --raw results/coflo142/primary --out evaluation/142

Every image of a transport error uses one absolute scale (TRANSPORT_ERROR_MAX of the WL141 package, radiance units).
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo141")]
import report141 as P                                             # noqa: E402
from report141 import TRANSPORT_ERROR_MAX, EXPOSURE, BAND_GAIN, tone, image, table, pct, mark   # noqa: E402

ARMS = (("P", "P0", "A", "primitive", "analytic sphere and box"), ("C", "C", "R", "mesh", "mesh carrier (WL141 candidate)"))
EDITS = (("nudge", "sphere moved by 0.11"), ("sphere_far", "sphere to its far pose"), ("cube_turn", "cube turned in place"), ("both", "both objects (WL141 edit)"))
CHANGE_MAX = 0.2
KEPT, UNCHANGED, CHANGED = "#b8b8b8", "#e0a12b", "#d1603d"


def per_patch(patch_map, values, vmin, vmax, cmap="viridis"):
    p = np.asarray(patch_map).astype(np.int64)
    v = np.asarray(values, np.float64)[np.clip(p, 0, len(values) - 1)]
    rgb = plt.get_cmap(cmap)(np.clip((v - vmin) / max(vmax - vmin, 1e-12), 0, 1))[..., :3]
    rgb[p < 0] = 1.0
    edge = np.zeros(p.shape, bool)
    edge[:, 1:] |= p[:, 1:] != p[:, :-1]
    edge[1:, :] |= p[1:, :] != p[:-1, :]
    rgb[edge & (p >= 0)] = 0.1
    return rgb


def side(d):
    n = d["rest|EMIT"].shape[0]
    return int(round(np.sqrt(n)))


def full_image(d, key, readout):
    return d[f"{key}|EMIT"].astype(np.float64) + d[f"{key}|L1"] + d[f"{key}|L2"] + d[f"{key}|H_{readout}"]


def edit_figure(raw, out, arm, readout, label, number):
    """Rendered images of every edit: full rebuild, selective update, their difference, and the stale state."""
    d = np.load(raw / f"images_{arm}.npz")
    w = side(d)
    rows = [[], [], [], [], []]
    for e, _ in EDITS:
        full, sel, stale = (full_image(d, f"{k}_{e}", readout) for k in ("full", "selective", "stale"))
        rows[0].append(tone(image(full, w, w)))
        rows[1].append(tone(image(sel, w, w)))
        rows[2].append(np.abs(image(sel - full, w, w)).mean(-1))
        rows[3].append(tone(image(stale, w, w)))
        rows[4].append(np.abs(image(stale - full, w, w)).mean(-1))
    file = f"{number:02d}_edits_{arm}.png"
    P.grid(rows, [t for _, t in EDITS], ["full rebuild at the edited state", "selective update", "abs difference selective - full",
                                         "stale: the rest state read after the edit", "abs difference stale - full"],
           out / file, f"Arm {arm} ({label}): camera images after each edit, records, readout {readout}", error_rows=(2, 4), vmax=TRANSPORT_ERROR_MAX, cell=2.9,
           caption=f"One record seed, one camera pass, {w} x {w}, exposure {EXPOSURE}. Error scale 0 to {TRANSPORT_ERROR_MAX} radiance units (the scale of every transport figure).\n"
                   "The stale state keeps its addresses, so it moves with the objects; its light transport is that of the rest pose.")
    return file


def record_figure(raw, out, arm, label, number):
    """Per sender patch: the share of its coupling records traced again by the rule, and the share that changed."""
    d = np.load(raw / f"images_{arm}.npz")
    w = side(d)
    rows = [[], []]
    for e, _ in EDITS:
        pm = P.filled(d[f"patch_{e}"].reshape(w, w).astype(np.int64))
        rows[0].append(per_patch(pm, d[f"traced_{e}"], 0, 1))
        rows[1].append(per_patch(pm, d[f"changed_{e}"], 0, 1))
    file = f"{number:02d}_records_{arm}.png"
    P.grid(rows, [t for _, t in EDITS], ["share of the patch's records traced again", "share whose receiver endpoint changed"], out / file,
           f"Arm {arm} ({label}): coupling records per sender patch after each edit", cell=2.9,
           caption="Colour: 0 (dark blue) to 1 (yellow), viridis. Seen by the fixture camera at the edited pose. Edited objects trace all their records (cause A).")
    return file


def change_figure(raw, out, arm, label, number):
    """Per patch: change of the state between rest and the edited state, relative to the mean patch flux."""
    d = np.load(raw / f"images_{arm}.npz")
    w = side(d)
    names = (("change_s", "source state s (records)"), ("change_b2", "b2 (records)"), ("canonical_change_b2", "b2 (canonical coupling, same seed)"),
             ("change_R", "R = b2 + ... + b7 (records)"))
    rows = [[] for _ in names]
    for e, _ in EDITS:
        pm = P.filled(d[f"patch_{e}"].reshape(w, w).astype(np.int64))
        for k, (key, _) in enumerate(names):
            rows[k].append(per_patch(pm, d[f"{key}_{e}"], 0, CHANGE_MAX, "magma"))
    file = f"{number:02d}_value_change_{arm}.png"
    P.grid(rows, [t for _, t in EDITS], [t for _, t in names], out / file,
           f"Arm {arm} ({label}): how much each patch's state changes with the edit", cell=2.9,
           caption=f"Per patch: L1 difference of the state's moments between rest and the edited state / mean patch L1 at rest. Colour 0 (black) to {CHANGE_MAX} (bright), magma. "
                   "The records use the same record seed at both poses; the canonical coupling uses the same seed at both poses.")
    return file


def share_figure(s, out, number):
    """Stacked bars: kept / traced but unchanged / changed shares of the records, per arm, table and edit."""
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), sharey=True)
    k = 0
    for arm, *_ in ARMS:
        for tab in ("source", "coupling"):
            ax = axes[k]; k += 1
            kept, same, changed = [], [], []
            for e, _ in EDITS:
                rows = [r["share"][tab] for r in s["arms"][arm]["edits"][e]]
                kept.append(np.mean([r["kept"] for r in rows])); same.append(np.mean([r["traced_unchanged"] for r in rows]))
                changed.append(np.mean([r["traced"] - r["traced_unchanged"] for r in rows]))
            x = np.arange(len(EDITS))
            ax.bar(x, kept, 0.62, color=KEPT, label="kept (certified unchanged)", edgecolor="white", linewidth=1)
            ax.bar(x, same, 0.62, bottom=kept, color=UNCHANGED, label="traced again, unchanged", edgecolor="white", linewidth=1)
            ax.bar(x, changed, 0.62, bottom=np.add(kept, same), color=CHANGED, label="traced again, changed", edgecolor="white", linewidth=1)
            for i in range(len(EDITS)):
                ax.text(x[i], kept[i] / 2, f"{100 * kept[i]:.0f} %", ha="center", va="center", fontsize=8, color="#1a1a1a")
            ax.set_xticks(x, [e for e, _ in EDITS], fontsize=8)
            ax.set_title(f"arm {arm}, {tab} records", fontsize=9)
            ax.set_ylim(0, 1)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("share of records", fontsize=9)
    axes[-1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Records after each edit: kept by the validity rule, traced again without change, traced again and changed (mean of the record seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    file = f"{number:02d}_record_shares.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def time_figure(s, out, number):
    """Seconds of the geometry-dependent work: full rebuild of both tables against the selective update (test + trace)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, (arm, *_ ) in zip(axes, ARMS):
        full, sel = [], []
        for e, _ in EDITS:
            rows = s["arms"][arm]["edits"][e]
            full.append(np.mean([sum(r["share"][t]["full_s"] for t in ("source", "coupling")) for r in rows]))
            sel.append(np.mean([sum(r["share"][t]["test_s"] + r["share"][t]["trace_s"] for t in ("source", "coupling")) for r in rows]))
        x = np.arange(len(EDITS))
        ax.bar(x - 0.2, full, 0.38, color=KEPT, label="full rebuild of the tables")
        ax.bar(x + 0.2, sel, 0.38, color="#2a78b5", label="selective update (validity test + tracing)")
        for i in range(len(EDITS)):
            ax.text(x[i] - 0.2, full[i], f"{full[i]:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(x[i] + 0.2, sel[i], f"{sel[i]:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [e for e, _ in EDITS], fontsize=8)
        ax.set_title(f"arm {arm}", fontsize=9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("seconds", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Geometry-dependent work after an edit (mean of the record seeds); applying the tables to rebuild the states is the same in both", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    file = f"{number:02d}_seconds.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def build_html(s, figures, out):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL142 relation validity under rigid edits</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.2in}}</style></head><body>",
         "<h1>WL142 (provisional number): relation validity under rigid edits, joint endpoint records</h1>",
         "<p>Reviewer package. The free-space coupling and the source projection are kept as records whose sender endpoint is fixed in the "
         "carrier's object-local addresses and whose receiver endpoint is found by tracing the current geometry. After a rigid edit the "
         "records that can have changed (sender on an edited surface, hit on an edited surface, or segment through the edited surface's "
         "box at the new pose) are traced again; the others are kept. Fixture: the WL141 room (closed diffuse room, area light, sphere and "
         "cube), physical Lambert response, depth 8. Arms: P = analytic sphere and box; C = the mesh carrier of the WL141 candidate. "
         "Criteria are those of section 4 of the worklog, declared before these runs. The canonical coupling is unchanged; nothing here "
         "is adopted.</p>"]

    def fig(name, text):
        from PIL import Image
        width, height = Image.open(out / name).size
        h.append(f"<figure class='{'wide' if width > 1.3 * height else 'tall'}'><img src='{name}'><figcaption>{name}. {text}</figcaption></figure>")
    h.append("<h2>Verdicts and criteria</h2>")
    h.append(table(["Verdict", "Outcome of the declared mapping"], list(s["verdicts"].items())))
    h.append(table(["Criterion"] + [f"arm {a}" for a, *_ in ARMS] + ["all"],
                   [[k] + [mark(s["arms"][a]["criteria"][k]) for a, *_ in ARMS] + [mark(s["criteria"][k])] for k in ("K0", "K1", "K2", "K3")]
                   + [["K4"] + [mark(s["fidelity"][a]["K4"]) for a, *_ in ARMS] + [mark(s["criteria"]["K4"])],
                      ["focused tests", "", "", mark(s["criteria"]["tests"])]]))
    h.append("<h2>Record tables</h2>")
    h.append(table(["Arm", "Patches", "Source records", "Coupling records", "Coupling records per patch", "Source table", "Coupling table",
                    "Trace source at rest", "Trace coupling at rest", "Apply (all orders)"],
                   [[a, s["arms"][a]["patches"], f"{s['arms'][a]['records']['source']:,}", f"{s['arms'][a]['records']['coupling']:,}",
                     f"{s['arms'][a]['records']['per_patch']:,}", f"{s['arms'][a]['records']['source_bytes'] / 2 ** 20:.0f} MiB",
                     f"{s['arms'][a]['records']['coupling_bytes'] / 2 ** 20:.0f} MiB",
                     f"{np.mean([r['build']['source_s'] for r in s['arms'][a]['rest']]):.1f} s", f"{np.mean([r['build']['coupling_s'] for r in s['arms'][a]['rest']]):.1f} s",
                     f"{np.mean([r['build']['apply_s'] for r in s['arms'][a]['rest']]):.1f} s"] for a, *_ in ARMS]))
    h.append("<h2>K0 to K3: selective update against the full rebuild</h2>")
    rows = []
    for a, *_ in ARMS:
        for e, _ in EDITS:
            for r in s["arms"][a]["edits"][e]:
                c, so = r["share"]["coupling"], r["share"]["source"]
                rows.append([a, e, r["seed"], pct(so["kept"], 1), so["kept_different"], pct(c["kept"], 1), c["kept_different"],
                             f"{c['identical']:,} / {c['same_point']:,} / {c['different']:,}", f"{max(r['state_relative_l2'].values()):.1e}",
                             mark(r["K1"]), mark(r["K2"]), mark(r["K3"])])
    h.append(table(["Arm", "Edit", "Record seed", "Source kept", "Kept source records that differ from the full rebuild", "Coupling kept",
                    "Kept coupling records that differ", "Coupling records identical / same point / different", "Largest relative L2 of a state (selective - full)",
                    "K1", "K2", "K3 (return to rest)"], rows))
    h.append("<p>K1: no record differs between the selectively updated tables and the full rebuild at the edited state (same receiver surface "
             "point within 1e-4), also after three consecutive edits. K2: every state (s, b1, b2, R) of the selective update equals the full "
             "rebuild within a relative L2 of 1e-6. K3: undoing the edit by another selective update gives the rest tables. K0: an edit that "
             "changes no pose traces nothing.</p>")
    for name, text in figures["edits"]:
        fig(name, text)
    h.append("<h2>What is invalidated, and why</h2>")
    rows = []
    for a, *_ in ARMS:
        for e, _ in EDITS:
            for tab in ("source", "coupling"):
                rr = [r["share"][tab] for r in s["arms"][a]["edits"][e]]
                m = lambda k: float(np.mean([x[k] for x in rr]))
                rows.append([a, e, tab, pct(m("A"), 1), pct(m("B"), 1), pct(m("C"), 1), pct(m("traced"), 1), pct(m("changed"), 1), pct(m("traced_unchanged"), 1),
                             f"{m('test_s'):.2f}", f"{m('trace_s'):.2f}", f"{m('full_s'):.2f}"])
    h.append(table(["Arm", "Edit", "Table", "A sender edited", "B hit on an edited surface", "C segment through the edited box", "Traced again",
                    "Receiver endpoint changed", "Traced again, unchanged", "Validity test s", "Tracing s", "Full rebuild s"], rows))
    for name, text in figures["records"]:
        fig(name, text)
    fig(figures["shares"], "Shares of all records. Grey: kept without tracing. Orange: traced again by the rule but found unchanged (the rule's conservatism). Red: traced again and changed.")
    fig(figures["seconds"], "Tracing and addressing only. The states are rebuilt from the tables in both cases, without tracing.")
    h.append("<h2>How much the transport values change</h2>")
    rows = []
    for a, *_ in ARMS:
        for e, _ in EDITS:
            r = s["arms"][a]["edits"][e][0]
            v, cb = r["value_change"], r["canonical_b2_change"]
            g = lambda x, k="above_0.01": pct(x["stationary"][k], 1)
            rows.append([a, e, g(v["s"]), g(v["b1"]), g(v["b2"]), g(cb) if cb else "n/a", g(v["R"]), pct(v["b2"]["total"], 2), pct(cb["total"], 2) if cb else "n/a", pct(v["R"]["total"], 2)])
    h.append(table(["Arm", "Edit", "s: stationary patches changed by more than 1 %", "b1", "b2 (records)", "b2 (canonical, same seed)", "R (records)",
                    "b2 total change (records)", "b2 total change (canonical)", "R total change (records)"], rows))
    fl = {a: s["arms"][a]["floors"] for a, *_ in ARMS}
    h.append(table(["Arm", "Canonical b2, two seeds at rest: total difference", "patches above 1 %", "Records b2, two record seeds at rest: total difference", "patches above 1 %"],
                   [[a, pct(fl[a]["canonical"]["total"], 2), pct(fl[a]["canonical"]["all"]["above_0.01"], 1),
                     pct(fl[a]["records"]["total"], 2) if fl[a]["records"] else "n/a", pct(fl[a]["records"]["all"]["above_0.01"], 1) if fl[a]["records"] else "n/a"] for a, *_ in ARMS]))
    h.append("<p>Change of a patch: L1 difference of its state between rest and the edited state / mean patch L1 at rest. Stationary patches are "
             "the patches of the surfaces that were not edited. The second table is the difference of two builds of the same geometry with "
             "different seeds, that is, the sampling noise of each estimator on this measure.</p>")
    for name, text in figures["change"]:
        fig(name, text)
    h.append("<h2>K4: the records against the canonical coupling and the path-traced reference</h2>")
    h.append("<p>The canonical control of K4 is the canonical explicit-order state built on this batch's fixture, that is, with the same "
             "compiled response as the record states. The stored canonical units of WL141 carry another instance of the compiled response "
             "(it was compiled from unseeded draws); the same comparison against them and the difference of the two canonical sets are "
             "reported below the criterion.</p>")

    def fidelity_rows(key, candidate):
        rows = []
        for a, *_ in ARMS:
            for pose, crit in s["fidelity"][a][key].items():
                for region, r in crit["regions"].items():
                    rows.append([a, pose, region, pct(r["candidate"], 2), pct(r["baseline"], 2), pct(r["floor"], 2), pct(r["bound"], 2), mark(r["holds"])])
                rows.append([a, pose, f"flux of the orders, {candidate} / baseline - 1", " ".join(f"{100 * v:+.2f}" for v in crit["flux"].values()) + " %", "", "", "1 %", mark(crit["flux_holds"])])
        return rows
    head = lambda cand, base: ["Arm", "Pose", "Region", f"{cand}: RMSE of the H band against the reference", base, "Seed floor of the first", "Bound 1.10 x baseline + floor", ""]
    h.append("<h3>K4 (criterion): records against the canonical control with the same response</h3>")
    h.append(table(head("Records", "Canonical control (same response)"), fidelity_rows("criteria", "records")))
    h.append("<h3>Reported: records against the stored canonical units of WL141</h3>")
    h.append(table(head("Records", "Canonical, stored WL141 units"), fidelity_rows("against_stored", "records")))
    h.append("<h3>Reported: the canonical control against the stored canonical units of WL141 (response instance)</h3>")
    h.append(table(head("Canonical control (same response)", "Canonical, stored WL141 units"), fidelity_rows("response_instance", "control")))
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
    figures = dict(edits=[], records=[], change=[], transport=[])
    n = 1
    for arm, canonical, readout, kind, label in ARMS:
        figures["edits"].append((edit_figure(raw, out, arm, readout, label, n), "Rows 1 and 2 are built from different record tables (full rebuild, selective update) and must agree; row 3 is their difference on the common error scale."))
        n += 1
    for arm, canonical, readout, kind, label in ARMS:
        figures["records"].append((record_figure(raw, out, arm, label, n), "Top: the validity rule's selection. Bottom: the records that actually changed. Their difference is the rule's conservatism."))
        n += 1
    figures["shares"] = share_figure(s, out, n); n += 1
    figures["seconds"] = time_figure(s, out, n); n += 1
    for arm, canonical, readout, kind, label in ARMS:
        figures["change"].append((change_figure(raw, out, arm, label, n), "Rows 2 and 3 compare the records with the canonical state-sampled coupling on the same quantity."))
        n += 1
    for arm, canonical, readout, kind, label in ARMS:
        columns = [(canonical, readout, kind, "canonical, stored WL141 unit"), ("K" + arm, readout, kind, "canonical control\n(same response as the records)"),
                   ("R" + arm, readout, kind, "records")]
        for pose, text in (("rest", "rest pose"), ("edit", "after the edit of both objects (records: full rebuild at the edited state)")):
            name = P.transport_figure(raw / "units", out, columns, pose, (kind,), n, f"Arm {arm} ({label}): records and canonical coupling against the path-traced reference, {text}",
                                      f"transport_{arm}_{pose}")[0]
            figures["transport"].append((name, "Reference: Mitsuba path integrator, 4096 spp, mean of two seeds."))
            n += 1
    build_html(s, figures, out)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl142_"))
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
    manifest = dict(worklog="docs/worklogs/142_WORKLOG_RELATION_VALIDITY_JOINT_ENDPOINT_RECORDS.md", raw=str(raw).replace("\\", "/"),
                    scales=dict(transport_error_max=TRANSPORT_ERROR_MAX, exposure=EXPOSURE, band_gain=BAND_GAIN, value_change_max=CHANGE_MAX),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources=sources)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
