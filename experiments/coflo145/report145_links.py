"""WL145 reviewer package of the link relation's development stage: figures, index.html, index.pdf, summary.json and
manifest.json under evaluation/145. Development results (nothing here was run under a frozen protocol).

    python report145_links.py --raw results/coflo145/links_dev --references results/coflo145/dev3/images --out evaluation/145
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                 # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coflo141"))
from report141 import table, tone                                               # noqa: E402

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
POSES = (("rest", "rest pose"), ("test002", "held placement 2 (both objects high, near the light)"),
         ("test005", "held placement 5"), ("test006", "held placement 6"))
BAND_GAIN = 4.0
LUM = np.array([.2126, .7152, .0722])
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False})


def load_images(raw, references):
    out = {}
    for pose, _ in POSES:
        z = np.load(raw / "images2" / f"links_{pose}.npz")
        r = np.load(references / f"images_{pose}.npz") if (references / f"images_{pose}.npz").exists() else np.load(raw / "images2" / f"reference_{pose}.npz")
        ref = .5 * (r["reference"].astype(np.float64) + r["reference_b"].astype(np.float64))        # [4, pixels, 3]
        side = int(round(ref.shape[1] ** .5))
        im = lambda a: np.asarray(a, np.float64).reshape(side, side, 3)
        out[pose] = dict(reference_band=im(ref[3]), lower=im(ref[0] + ref[1] + ref[2]), records=im(z["H_fixed_records"]), links=im(z["H_fixed_links"]),
                         noise=float(np.sqrt((((r["reference"][3] - r["reference_b"][3]) @ LUM) ** 2).mean()) / 2 / (ref[3] @ LUM).mean()))
    return out


def band_figure(images, out, scale):
    fig, ax = plt.subplots(len(POSES), 5, figsize=(13.2, 2.75 * len(POSES)), constrained_layout=True)
    titles = ("Path-traced reference", "Fixed factors on traced records", "Fixed factors on the link relation",
              "Absolute error, traced records", "Absolute error, link relation")
    for r, (pose, label) in enumerate(POSES):
        d = images[pose]
        for c, key in enumerate(("reference_band", "records", "links")):
            ax[r, c].imshow(tone(d[key] * BAND_GAIN))
        for c, key in ((3, "records"), (4, "links")):
            e = np.abs((d[key] - d["reference_band"]) @ LUM)
            m = ax[r, c].imshow(np.sqrt(e / scale), cmap="magma", vmin=0, vmax=1)
        for c in range(5):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(titles[c], fontsize=9.5)
        ax[r, 0].set_ylabel(label, fontsize=8.5)
    ticks = np.array([0, .05, .2, .5, 1.])
    bar = fig.colorbar(m, ax=ax[:, 3:], location="bottom", shrink=.8, pad=.015, ticks=np.sqrt(ticks))
    bar.ax.set_xticklabels([f"{t * scale:.4f}" for t in ticks])
    bar.set_label("absolute luminance error (radiance units, square-root display, one scale)")
    name = "01_rendered_multibounce_band_reference_vs_traced_records_vs_link_relation.png"
    fig.suptitle(f"Multi-bounce band (third bounce and later) of the camera image, shown at {BAND_GAIN:g}x", fontsize=11)
    fig.savefig(out / name, dpi=110); plt.close(fig)
    return name


def total_figure(images, out, scale):
    fig, ax = plt.subplots(len(POSES), 3, figsize=(8.6, 2.9 * len(POSES)), constrained_layout=True)
    titles = ("Path-traced reference, all bounces", "Reference bounces 0 to 2 + link-relation band", "Absolute error")
    for r, (pose, label) in enumerate(POSES):
        d = images[pose]
        a, b = d["lower"] + d["reference_band"], d["lower"] + d["links"]
        ax[r, 0].imshow(tone(a)); ax[r, 1].imshow(tone(b))
        m = ax[r, 2].imshow(np.sqrt(np.abs((b - a) @ LUM) / scale), cmap="magma", vmin=0, vmax=1)
        for c in range(3):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(titles[c], fontsize=9.5)
        ax[r, 0].set_ylabel(label, fontsize=8.5)
    ticks = np.array([0, .05, .2, .5, 1.])
    bar = fig.colorbar(m, ax=ax[:, 2], location="bottom", shrink=.95, pad=.015, ticks=np.sqrt(ticks))
    bar.ax.set_xticklabels([f"{t * scale:.4f}" for t in ticks])
    bar.set_label("absolute luminance error (same scale as figure 1)")
    name = "02_total_image_reference_vs_link_relation_band.png"
    fig.savefig(out / name, dpi=110); plt.close(fig)
    return name


def accuracy_figure(rows, out):
    poses = list(dict.fromkeys(r["pose"] for r in rows))
    arm = lambda r: "records" if r["arm"].startswith("records") else ("cheap" if "4.0,2" in r["arm"] else "fine")
    get = lambda key, a: [next(r[key] for r in rows if r["pose"] == p and arm(r) == a) for p in poses]
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.2), constrained_layout=True, sharex=True)
    x = np.arange(len(poses))
    series = (("records", "Traced records, 64 per address (stored relation)", BLUE), ("cheap", "Link relation, cheap setting", ORANGE),
              ("fine", "Link relation, fine setting", AQUA))
    for a, (key, label) in zip(ax, (("incident_bin", "per (patch, direction bin)"), ("incident_patch", "per patch"))):
        for k, (name, text, colour) in enumerate(series):
            a.bar(x + (k - 1) * .27, get(key, name), .25, color=colour, label=text)
        a.set_ylabel(f"relative error, {label} (%)")
        a.grid(axis="y", color="#e4e4e4", linewidth=.6); a.set_axisbelow(True)
    noise = get("reference_noise_bin", "records")
    ax[0].plot(x, noise, color=INK, linewidth=0, marker="_", markersize=22, markeredgewidth=1.6, label="Noise left in the reference")
    ax[0].legend(frameon=False, ncols=2, fontsize=8.5, loc="upper left")
    ax[1].set_xticks(x, [p.replace("test00", "held ") for p in poses])
    ax[0].set_title("Incident Global radiance against the mean of eight traced references, fixed Lambert factors", fontsize=10.5)
    name = "03_relation_error_13_poses_link_relation_vs_traced_records.png"
    fig.savefig(out / name, dpi=120); plt.close(fig)
    return name


def cost_figure(scale_rows, fixture, out):
    rows = [r for r in scale_rows if r["moved"].startswith("box")]
    labels = ["fixture room\n288 patches"] + [f"{r['objects']} objects\n{r['patches']} patches" for r in rows]
    full = [min(fixture["full_target_s"])] + [min(r["full_s"]) for r in rows]
    update = [min(fixture["update_warm_s"])] + [min(r["update_s"], r["update_back_s"]) for r in rows]
    kept = [fixture["update_entries_kept"] / fixture["update_entries"]] + [r["entries_kept_share"] for r in rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    ax[0].bar(x - .2, full, .38, color=BLUE, label="Build from nothing")
    ax[0].bar(x + .2, update, .38, color=ORANGE, label="Update after one object moved")
    for i, (f, u) in enumerate(zip(full, update)):
        ax[0].text(i - .2, f, f"{f:.2f}", ha="center", va="bottom", fontsize=8)
        ax[0].text(i + .2, u, f"{u:.2f}", ha="center", va="bottom", fontsize=8)
    ax[0].set_ylabel("seconds"); ax[0].set_xticks(x, labels); ax[0].legend(frameon=False, fontsize=8.5)
    ax[0].set_title("Wall time (RTX 5080, probe code with Dr.Jit kernels)", fontsize=10)
    ax[1].bar(x, [100 * k for k in kept], .5, color=BLUE)
    for i, k in enumerate(kept):
        ax[1].text(i, 100 * k, f"{100 * k:.0f} %", ha="center", va="bottom", fontsize=8)
    ax[1].set_ylim(0, 100); ax[1].set_ylabel("entries kept as stored (%)"); ax[1].set_xticks(x, labels)
    ax[1].set_title("Share of the relation that the update does not touch", fontsize=10)
    for a in ax:
        a.grid(axis="y", color="#e4e4e4", linewidth=.6); a.set_axisbelow(True)
    name = "04_update_cost_build_from_nothing_vs_update_after_one_object_moved.png"
    fig.savefig(out / name, dpi=120); plt.close(fig)
    return name


def build_html(s, figures, out):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL145 link relation, development stage</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.7in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.1in}}</style></head><body>",
         "<h1>WL145: a relation between surface patches that is built and updated without tracing rays (development stage)</h1>",
         "<p><b>Status.</b> Development measurements on the WL141 room (two objects, 288 patches) and on a synthetic room. No protocol "
         "was frozen for them, nothing is adopted, and the factors of the generator are the fixed Lambert control (no training) unless a "
         "row says otherwise.</p>",
         "<p><b>What is tested.</b> The Global generator needs, for every patch and direction bin, how much of every other patch's "
         "outgoing light arrives there. Until now that table was made from traced rays (64 per address) and had to be traced again "
         "after an edit. Here it is made from links between surface elements: the exact projected solid angle of the sender element "
         "(closed form) times the share of 16 straight segments that pass the other objects (each object answers with one formula). "
         "After an object moves, only the links that have the object at one end, and the links that pass its bounding sphere, are "
         "computed again.</p>",
         "<h2>How to read the figures</h2><ul>"
         "<li><i>Traced records</i>: the stored relation of 64 traced records per address (what the pipeline used before).</li>"
         "<li><i>Link relation, cheap setting</i>: sender elements split above one direction bin (to level 6), receiver elements above "
         "four bins (to level 2), partly blocked links split to level 2. <i>Fine setting</i>: half a bin on both sides, levels 6 / 4 / 3.</li>"
         "<li><i>Multi-bounce band</i>: the part of the camera image from the third bounce on, the part the Global generator supplies.</li>"
         f"<li>All error maps share one absolute scale (largest value {s['error_scale']:.4f} radiance units, square-root display).</li></ul>"]

    def fig(name, text, wide=False):
        h.append(f"<figure class='{'wide' if wide else ''}'><img src='{name}'><figcaption><b>{name}</b><br>{text}</figcaption></figure>")

    h.append("<h2>1. Rendered result</h2>")
    h.append(table(["Pose", "Fixed factors on traced records: RMSE / bias", "Fixed factors on link relation (cheap): RMSE / bias",
                    "Link relation (fine)", "Noise of the reference"],
                   [[label, *(f"{100 * s['rendered'][pose][k][0]:.2f} % / {100 * s['rendered'][pose][k][1]:+.2f} %" for k in ("fixed_records", "fixed_links", "fixed_links_fine")),
                     f"{100 * s['rendered'][pose]['reference_noise']:.2f} %"] for pose, label in POSES]))
    gap = max(abs(s["rendered"][pose]["fixed_links"][0] - s["rendered"][pose]["fixed_records"][0]) for pose, _ in POSES)
    h.append("<p>Relative RMSE and bias of the multi-bounce band's luminance against a path-traced reference (two images of 4,096 samples "
             f"per pixel). The RMSE with the link relation differs from the RMSE with the traced records by at most {100 * gap:.2f} points over these poses.</p>")
    fig(figures["band"], "Rows: four object placements. Columns: reference, the band with the traced records, the band with the link relation, "
        "and the two absolute error maps.", True)
    fig(figures["total"], "The full image when the multi-bounce band comes from the link relation (bounces 0 to 2 taken from the reference).")
    h.append("<h2>2. Error of the relation itself</h2>")
    h.append(table(["Pose", "Records: per bin / per patch", "Links cheap: per bin / per patch / flux / entries", "Links fine: per bin / per patch / flux / entries"],
                   [[p, f"{r['records'][0]:.2f} % / {r['records'][1]:.2f} %", f"{r['cheap'][0]:.2f} % / {r['cheap'][1]:.2f} % / {r['cheap'][2]:.4f} / {r['cheap'][3] / 1e6:.2f} M",
                     f"{r['fine'][0]:.2f} % / {r['fine'][1]:.2f} % / {r['fine'][2]:.4f} / {r['fine'][3] / 1e6:.1f} M"] for p, r in s["accuracy"].items()]))
    h.append("<p>Incident Global radiance against the mean of eight independent traced references (256 records per address each). "
             "Flux is the ratio of total outgoing flux to the reference's. One traced reference alone is too noisy at the hard "
             "placements: two of them differ by 5.4 % per bin at held placement 2.</p>")
    acc = s["accuracy"]
    below = lambda i: [p for p, r in acc.items() if r["cheap"][i] <= r["records"][i]]
    fig(figures["accuracy"], f"Cheap setting against the traced records: per (patch, bin) equal or lower at {len(below(0))} of {len(acc)} poses "
        f"({', '.join(below(0)).replace('test00', 'held ') or 'none'}), per patch at {len(below(1))} of {len(acc)}. Short black marks: the noise left in the "
        "averaged reference. 'held n' is placement test00n of the tables.", True)
    h.append("<h2>3. Update after an edit</h2>")
    f = s["fixture_update"]
    h.append(f"<p>Fixture room, the cube turned: {f['update_leaves_rebuilt']:,} links rebuilt, {f['update_leaves_reevaluated']:,} evaluated again, "
             f"{f['update_leaves_kept']:,} kept; {f['update_entries_kept']:,} of {f['update_entries']:,} table entries kept as stored. "
             f"The updated table equals a table built from nothing at the new pose in every entry, bit for bit (also after six more edits there and back).</p>")
    h.append(table(["Scene", "Patches", "Table entries", "Build from nothing", "Update, one object moved", "Update / build", "Entries kept", "Equal to a fresh build"],
                   [[r["scene"], r["patches"], f"{r['entries'] / 1e6:.2f} M", f"{r['full_s']:.3f} s", f"{r['update_s']:.3f} s", f"{100 * r['update_s'] / r['full_s']:.0f} %",
                     f"{100 * r['kept']:.0f} %", "yes" if r["same"] else "<b>no</b>"] for r in s["update_rows"]]))
    h.append("<p>Build times of the synthetic room are those at the start pose, with one table in memory; with the updated table and a second, "
             "fresh table in memory together the 16-object scene exceeds the 16 GB of the card and a build takes 4.7 to 10 s.</p>")
    h.append(f"<p>Time inside GPU kernels on the fixture room: {1e3 * s['kernel_ms']['full']:.0f} ms for a build and {1e3 * s['kernel_ms']['update']:.0f} ms for an update; "
             "the rest of the wall time is Python-side kernel tracing (Dr.Jit 0.4.6 has no frozen kernels) and tensor bookkeeping of the probe code. "
             "The first probe took 2.8 s per build on the fixture room; tracing the 64-per-address records takes about 0.1 s there.</p>")
    fig(figures["cost"], "Synthetic room of 6 x 6 x 2.4 m with boxes and spheres on a grid; one box is moved inside its slot. Left bars per scene: build from nothing; right bars: update.", True)
    h.append("<h2>4. What is not shown here</h2><ul>"
             "<li>No frozen protocol and no confirmatory run on placements unseen in development.</li>"
             "<li>Objects are analytic (rectangles, a box, spheres). Triangle meshes need the per-object test on their own triangles; not written.</li>"
             "<li>The number of links grows about with the square of the patch count; a coarser tier for far patches is not written.</li>"
             "<li>The other sampled parts of the pipeline (source state, single-bounce couplings, camera read) still trace rays; the time from an edit "
             "to an image has not been measured against a path tracer.</li>"
             "<li>Learned factors were not retrained on the link relation.</li></ul>")
    h.append("</body></html>")
    (out / "index.html").write_text("\n".join(h), encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--references", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, references, out = Path(args.raw), Path(args.references), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = load_images(raw, references)
    scale = max(float(np.abs((d[k] - d["reference_band"]) @ LUM).max()) for d in images.values() for k in ("records", "links"))
    acc_rows = json.loads((raw / "all13_final_ref8.json").read_text())["rows"]
    arm = lambda r: "records" if r["arm"].startswith("records") else ("cheap" if "4.0,2" in r["arm"] else "fine")
    accuracy = {}
    for r in acc_rows:
        accuracy.setdefault(r["pose"], {})[arm(r)] = (r["incident_bin"], r["incident_patch"], r["flux"], r.get("entries", 0))
    rendered = {}
    for name in ("links_images_rest_test002_test005_test006.json",):
        for pose, row in json.loads((raw / "images2" / name).read_text()).items():
            rendered[pose] = {k: ((v["rmse"], v["bias"]) if isinstance(v, dict) and "rmse" in v else v) for k, v in row.items() if k != "relations"}
    fixture = json.loads((raw / "fused_final.json").read_text())["rows"][0]
    scale_files = [raw / f"scale_fused_{n}.json" for n in (2, 4, 8, 16)]      # one process per scene (memory of one scene at a time)
    scale_rows = [r for f in scale_files for r in json.loads(f.read_text())["rows"]]
    update_rows = [dict(scene="fixture room, cube turned", patches=288, entries=fixture["update_entries"], full_s=min(fixture["full_target_s"]),
                        update_s=min(fixture["update_warm_s"]), kept=fixture["update_entries_kept"] / fixture["update_entries"],
                        same=fixture["same_as_full_rebuild"] and fixture["same_after_six_more_updates"])]
    for r in scale_rows:
        update_rows.append(dict(scene=f"synthetic room, {r['objects']} objects, a {r['moved'].rstrip('0123456789')} moved",
                                patches=r["patches"], entries=r["entries"], full_s=min(r["full_s"]), update_s=min(r["update_s"], r["update_back_s"]),
                                kept=r["entries_kept_share"], same=r["same_as_full_rebuild"]))
    kernel = json.loads((raw / "fused_kernel_time.json").read_text())
    s = dict(status="development, no frozen protocol", error_scale=scale, band_gain=BAND_GAIN, rendered=rendered, accuracy=accuracy,
             fixture_update={k: fixture[k] for k in ("update_leaves_rebuilt", "update_leaves_reevaluated", "update_leaves_kept", "update_entries_kept", "update_entries")},
             update_rows=update_rows, kernel_ms=kernel)
    figures = dict(band=band_figure(images, out, scale), total=total_figure(images, out, scale), accuracy=accuracy_figure(acc_rows, out),
                   cost=cost_figure(scale_rows, fixture, out))
    build_html(s, figures, out)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl145_"))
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
    sources = [raw / "all13_final_ref8.json", raw / "fused_final.json", *scale_files, raw / "fused_kernel_time.json",
               *sorted((raw / "images2").glob("*.npz")), *sorted((raw / "images2").glob("*.json"))]
    manifest = dict(worklog="docs/worklogs/145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md", status="development, no frozen protocol",
                    raw=str(raw).replace("\\", "/"), scales=dict(error_max=scale, band_gain=BAND_GAIN, error_display="sqrt"),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources={str(p.relative_to(raw)).replace("\\", "/"): sha(p) for p in sources})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("package written:", out)


if __name__ == "__main__":
    main()
