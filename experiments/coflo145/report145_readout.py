"""WL145: reviewer package of first_hit_readout.py (evaluation/145/first_hit_readout).

    python report145_readout.py --run <run folder> [<run folder> ...] --out evaluation/145/first_hit_readout
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                 # noqa: E402

EXPOSURE = 1.5
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "text.color": INK})
CASE = {"diffuse": "all surfaces diffuse", "glossy_floor_0.20": "glossy floor, GGX roughness 0.20", "glossy_floor_0.05": "glossy floor, GGX roughness 0.05",
        "glossy_cube_0.10": "glossy cube, GGX roughness 0.10", "mirror_floor": "mirror floor", "mirror_cube": "mirror cube",
        "glass_sphere": "glass sphere (dielectric, IOR 1.5)"}
READ = {"second": "state read at the second hit", "first": "state read at the first hit",
        "firstx": "first hit, narrow lobes continued"}
ARMS = {"traced": "traced coupling and source", "level2_fast": "links (fine), no rays", "level1_fast": "links (medium), no rays",
        "learned_level1_fast": "learned Global part, links (medium), no rays"}
# table columns: (arm, readout)
PAIRS = [("traced", "second"), ("traced", "first"), ("traced", "firstx"), ("level2_fast", "first"), ("level2_fast", "firstx"),
         ("level1_fast", "first"), ("level1_fast", "firstx"), ("learned_level1_fast", "first")]


def columns(row):
    """Figure columns of one case: (arm, readout); the continued readout stands for the links where the case has one."""
    x = "firstx" if "firstx" in row["arms"].get("traced", {}) else "first"
    cols = [("traced", "second"), ("traced", "first")] + ([("traced", "firstx")] if x == "firstx" else [])
    cols += [("level2_fast", x), ("learned_level1_fast", "first")]
    return [(arm, ro) for arm, ro in cols if ro in row["arms"].get(arm, {})]


lum = lambda x: x @ np.array([.2126, .7152, .0722])


def arm_label(row, arm):
    """An arm's name, with its launches where they are not the full setting."""
    n = row["arms"][arm].get("launches", 32)
    return ARMS[arm] + (f" ({n} launches)" if arm == "traced" and n != 32 else "")


def tone(x):
    x = np.clip(np.nan_to_num(x), 0, None) * EXPOSURE
    return np.clip(x / (1 + x), 0, 1) ** (1 / 2.2)


class Run:
    def __init__(self, folders):
        self.rows, self.folder = {}, {}
        for f in map(Path, folders):
            data = json.loads((f / "first_hit_readout.json").read_text())
            for row in data["rows"]:
                tag = f"{row['case']}_{row['pose']}"
                launches = data.get("args_by_case", {}).get(row["case"], data["args"]).get("launches", 32)
                for arm in row["arms"].values():
                    arm.setdefault("launches", launches)
                if tag in self.rows:
                    self.rows[tag]["arms"].update(row["arms"])
                    self.folder[tag].append(f)
                else:
                    self.rows[tag], self.folder[tag] = row, [f]

    def bands(self, tag):
        out = {}
        for f in self.folder[tag]:
            out.update(np.load(f / f"bands_{tag}.npz"))
        return out

    def reference(self, tag):
        row = self.rows[tag]
        depth = 64 if row["delta_surfaces"] else row["orders"]
        for f in self.folder[tag]:
            for name in (f"reference_{tag}_depth{depth}.npz", f"reference_{tag}.npz"):
                if (f / name).exists():
                    r = np.load(f / name)["reference"].astype(np.float64)
                    return (r[0, 0] + r[1, 0]) / 2
        raise FileNotFoundError(tag)


def case_figure(run, tag, out, index, scale):
    row, bands, ref = run.rows[tag], run.bands(tag), run.reference(tag)
    size = int(round(np.sqrt(len(ref))))
    shape = (size, size, 3)
    cols = columns(row)
    fig, ax = plt.subplots(2, len(cols) + 1, figsize=(3.3 * (len(cols) + 1), 7.4), constrained_layout=True)
    ax[0, 0].imshow(tone(ref.reshape(shape)))
    ax[0, 0].set_title("Path-traced reference\n ", fontsize=9)
    ax[1, 0].axis("off")
    m = None
    for c, (arm, ro) in enumerate(cols, 1):
        img = bands[f"{ro}_{arm}"].astype(np.float64)
        kind = "second" if ro == "second" else "first"
        target = bands[f"reference_{kind}_{arm}"].astype(np.float64) if f"reference_{kind}_{arm}" in bands else ref
        ax[0, c].imshow(tone(img.reshape(shape)))
        ax[0, c].set_title(f"CoFLO, {READ[ro]}\n{arm_label(row, arm)}", fontsize=8.5)
        e = (lum(img) - lum(target)) / scale
        m = ax[1, c].imshow((np.sign(e) * np.sqrt(np.clip(np.abs(e), 0, 1))).reshape(size, size), cmap="RdBu_r", vmin=-1, vmax=1)
        v = row["arms"][arm][ro]["image"]
        ax[1, c].set_title(f"CoFLO - reference; relative RMSE {100 * v['rmse_without_reference_noise']:.1f} %, mean {100 * v['mean']:+.1f} %", fontsize=8.5)
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    ticks = [-1, -.75, -.5, -.25, 0, .25, .5, .75, 1]
    bar = fig.colorbar(m, ax=ax[1, :], shrink=.8, pad=.01, ticks=ticks)
    bar.ax.set_yticklabels([f"{np.sign(v) * scale * v * v:+.3f}" for v in ticks])
    bar.set_label("luminance difference (blue: CoFLO darker)")
    fig.suptitle(f"{CASE[row['case']]} (pose {row['pose']})", fontsize=11)
    name = f"{index:02d}_{row['case']}_{row['pose']}_reference_vs_coflo_read_at_second_hit_and_at_first_hit.png"
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def summary_figure(run, tags, out, index):
    """Relative RMSE of the image by case: the read at the second hit, the read at the first hit, with and without rays."""
    series = [("traced", "second", "state read at the second hit, traced coupling and source", GREY),
              ("traced", "x", "state read at the first hit, traced coupling and source", BLUE),
              ("level2_fast", "x", "first hit, links (fine), no rays", ORANGE), ("level1_fast", "x", "first hit, links (medium), no rays", AQUA)]
    fig, ax = plt.subplots(figsize=(11.5, .95 * len(tags) + 1.6), constrained_layout=True)
    h = .19
    for i, tag in enumerate(tags):
        arms = run.rows[tag]["arms"]
        for s, (arm, ro, _, colour) in enumerate(series):
            if arm not in arms:
                continue
            if ro == "x":                       # the continued readout where the case has narrow lobes
                ro = "firstx" if "firstx" in arms[arm] else "first"
            v = 100 * arms[arm][ro]["image"]["rmse_without_reference_noise"]
            y = i + (s - 1.5) * (h + .02)
            ax.barh(y, v, height=h, color=colour)
            ax.text(v, y, f"  {v:.1f} %", va="center", fontsize=8)
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([f"{CASE[run.rows[t]['case']]}\n{run.rows[t]['pose']}" for t in tags], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("relative RMSE of the image against the path-traced reference (reference noise taken out), per cent")
    ax.grid(axis="x", color="#dddddd", linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # above the plot: inside it the legend would cover the longest bars
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in series], labels=[t for _, _, t, _ in series], loc="outside upper center",
               ncols=2, fontsize=8.5, frameon=False)
    low = [CASE[run.rows[t]["case"]] for t in tags if run.rows[t]["arms"].get("traced", {}).get("launches", 32) != 32]
    if low:
        ax.text(1., -.11, "; ".join(low) + ": the traced arm uses " + ", ".join(str(run.rows[t]["arms"]["traced"]["launches"]) for t in tags
                                                                                 if run.rows[t]["arms"].get("traced", {}).get("launches", 32) != 32)
                + " launches in place of 32 (the full setting did not finish)", transform=ax.transAxes, ha="right", fontsize=8)
    name = f"{index:02d}_relative_rmse_by_case_second_hit_vs_first_hit_traced_vs_links.png"
    fig.savefig(out / name, dpi=140)
    plt.close(fig)
    return name


def at_time(points, t):
    """The path tracer's error at t seconds per image, between its measured (seconds, error) points in log-log. Points
    that take as long as one with more samples are left out (at a few samples the time is the call's overhead)."""
    kept = []
    for q in sorted(points, key=lambda q: q[1]):            # from the lowest error
        if not kept or q[0] < kept[-1][0]:
            kept.append(q)
    points = kept[::-1]
    x, y = np.log([q[0] for q in points]), np.log([q[1] for q in points])
    if t < points[0][0]:
        return None, "no image in that time"
    if t > points[-1][0]:
        return points[-1][1], f"below {100 * points[-1][1]:.2f} % (beyond the measured range)"
    v = float(np.exp(np.interp(np.log(t), x, y)))
    return v, f"{100 * v:.2f} %"


def equal_time(folder, out, index):
    """Error against seconds per image (equal_time.py): the figure, image crops at about equal time, and the tables."""
    folder = Path(folder)
    d = json.loads((folder / "equal_time.json").read_text())
    edit = d["edit"]["median_total"]
    res_list = list(d["resolutions"])
    names, html = [], []
    fig, axes = plt.subplots(1, len(res_list), figsize=(6.4 * len(res_list), 5.0), constrained_layout=True, squeeze=False)
    for ax, res in zip(axes[0], res_list):
        row = d["resolutions"][res]
        by_samples = lambda q: q[2]
        pt = sorted(((v["seconds"], v["rmse"], int(k), v["mean"]) for k, v in row["path_tracer"].items()), key=by_samples)
        camera = lambda key: sorted(((v["seconds"], v["rmse"], int(k), v["mean"], v["seconds_trace"], v["seconds_read"])
                                     for k, v in row.get(key, {}).items()), key=by_samples)
        cam, few = camera("camera"), camera("camera_reads")
        reads = next(iter(row.get("camera_reads", {}).values()), {}).get("reads", 1)
        last = few or cam                       # the series that is also shown after an edit
        series = [("path tracer", GREY, [(q[0], q[1], q[2]) for q in pt], (-3, -12)),
                  ("CoFLO, held state: a read for every camera sample", BLUE, [(q[0], q[1], q[2]) for q in cam], (4, 5))]
        if few:
            series.append((f"CoFLO, held state: {reads} read a pixel", AQUA, [(q[0], q[1], q[2]) for q in few], (5, -11)))
        series.append(("CoFLO, first image after a rigid edit" + (f" ({reads} read a pixel)" if few else ""), ORANGE,
                       [(q[0] + edit, q[1], q[2]) for q in last], None))
        for label, colour, pts, offset in series:
            ax.plot([1000 * q[0] for q in pts], [100 * q[1] for q in pts], "-o", color=colour, linewidth=2, markersize=5.5,
                    markeredgecolor="white", markeredgewidth=.8, label=label)
            if colour != GREY and few:          # two camera series in the plot: their ends only (the tables hold the rest)
                pts = [pts[0], pts[-1]]
            for i, q in enumerate(pts if offset else ()):
                at = (-6, 4) if (colour == AQUA and i == 0) else offset     # the first point of this series: to its left
                ax.annotate(str(q[2]), (1000 * q[0], 100 * q[1]), textcoords="offset points", xytext=at, fontsize=7.5,
                            color=INK if colour == GREY else colour, fontweight="normal" if colour == GREY else "bold",
                            ha="right" if at[0] < 0 else "left")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_title(f"{res} x {res} pixels", fontsize=10)
        ax.set_xlabel("milliseconds per image")
        ax.set_ylabel("relative RMSE of the image against the reference, per cent")
        ax.grid(which="both", color="#e3e3e3", linewidth=.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        rows = [["path tracer", k, "", "", f"{1000 * t:.1f}", f"{100 * e:.2f} %", f"{100 * m:+.2f} %", "", ""] for t, e, k, m in pt]
        for label, points in (("CoFLO, a read for every sample", cam), (f"CoFLO, {reads} read a pixel", few)):
            for t, e, k, m, tt, tr in points:
                rows.append([label, k, f"{1000 * tt:.1f}", f"{1000 * tr:.1f}", f"{1000 * t:.1f}", f"{100 * e:.2f} %", f"{100 * m:+.2f} %",
                             at_time(pt, t)[1], at_time(pt, t + edit)[1]])
        rows += [["path tracer limited to direct light (compare with the Trace column)", k, "", "", f"{1000 * t:.1f}", "", "", "", ""]
                 for k, t in sorted(((int(k), t) for k, t in row.get("direct_only", {}).items()))]
        html += [f"<div class='keep'><p>{res} x {res} pixels:</p>"
                 + table(["Renderer", "Samples a pixel", "Trace, ms", "Read, ms", "Image, ms", "Relative RMSE", "Mean",
                          "Path tracer in the same time", f"Path tracer in that time + the edit ({1000 * edit:.0f} ms)"], rows) + "</div>"]
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper center", ncols=2, fontsize=8.5, frameon=False)
    fig.supxlabel("numbers at the points: samples a pixel (CoFLO series: first and last point; orange: the points of the series named in its label, later by the time of the edit)",
                  x=.995, ha="right", fontsize=8, color=GREY)
    name = f"{index:02d}_image_error_against_milliseconds_per_image_path_tracer_vs_coflo_first_hit_camera.png"
    fig.savefig(out / name, dpi=140)
    plt.close(fig)
    names.append(name)
    # crops at full resolution: the camera at its smallest and largest setting next to the path tracer nearest in time
    res = res_list[-1]
    row, images = d["resolutions"][res], np.load(folder / f"images_{res}.npz")
    size = int(res)
    crop = min(size, 420)
    y0, x0 = int(.52 * size), int(.18 * size)
    y0, x0 = min(y0, size - crop), min(x0, size - crop)
    cut = lambda key: tone(images[key].astype(np.float64).reshape(size, size, 3)[y0:y0 + crop, x0:x0 + crop])
    cams = sorted(row["camera"], key=int)
    picks = [("camera", cams[0], f"coflo_{cams[0]}", "")]
    few = sorted(row.get("camera_reads", {}), key=int)
    if few:                                     # the setting with fewer reads that is nearest to 16 samples a pixel
        k = min(few, key=lambda j: abs(np.log(int(j) / 16)))
        reads = row["camera_reads"][k]["reads"]
        picks.append(("camera_reads", k, f"coflo_{k}_reads{reads}", f", {reads} read"))
    elif len(cams) > 1:
        picks.append(("camera", cams[-1], f"coflo_{cams[-1]}", ""))
    panels = [("reference", "Path-traced reference\n ")]
    for key, k, image, note in picks:
        t = row[key][k]["seconds"]
        near = min(row["path_tracer"], key=lambda j: abs(np.log(row["path_tracer"][j]["seconds"] / t)))
        v, w = row[key][k], row["path_tracer"][near]
        panels += [(image, f"CoFLO, first hit, {k} samples a pixel{note}\n{1000 * v['seconds']:.0f} ms, relative RMSE {100 * v['rmse']:.1f} %"),
                   (f"path_{near}", f"Path tracer, {near} samples a pixel\n{1000 * w['seconds']:.0f} ms, relative RMSE {100 * w['rmse']:.1f} %")]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.2), constrained_layout=True)
    for a_, (key, title) in zip(ax, panels):
        a_.imshow(cut(key), interpolation="nearest")
        a_.set_title(title, fontsize=8.5)
        a_.set_xticks([]), a_.set_yticks([])
    fig.suptitle(f"all surfaces diffuse, {res} x {res} pixels: a {crop} x {crop} pixel crop at full resolution (floor below the sphere and the cube)", fontsize=10)
    name = f"{index + 1:02d}_crops_at_about_equal_time_path_tracer_vs_coflo_first_hit_camera_{res}.png"
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    names.append(name)
    return names, html, d


def table(head, rows, short=False):
    h = ("<table class='short'><tr>" if short else "<table><tr>") + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=None, help="HTML fragment with the reading of the results, placed after the tables")
    ap.add_argument("--text-source", nargs="*", default=[], help="result files the fragment was made from (report145_readout_text.py), for the manifest")
    ap.add_argument("--equal-time", default=None, help="folder of equal_time.py: image error against the time per image")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(a.run)
    tags = [t for c in CASE for t in run.rows if run.rows[t]["case"] == c]
    # one absolute error scale for every figure
    worst = []
    for tag in tags:
        b, ref = run.bands(tag), run.reference(tag)
        worst += [float(np.percentile(np.abs(lum(b[f"{ro}_{arm}"].astype(np.float64)) - lum(ref)), 99.5)) for arm, ro in columns(run.rows[tag])]
    scale = float(np.median(worst) * 2)
    names = {tag: case_figure(run, tag, out, i, scale) for i, tag in enumerate(tags, 2)}
    names["summary"] = summary_figure(run, tags, out, 1)
    eq = None
    if a.equal_time:
        (names["equal_time"], names["equal_crops"]), eq_tables, eq = equal_time(a.equal_time, out, len(tags) + 2)
    cell = lambda v: f"{100 * v['rmse_without_reference_noise']:.1f} % ({100 * v['mean']:+.1f} %)"

    def get(tag, arm, ro, part):
        v = run.rows[tag]["arms"].get(arm, {}).get(ro, {}).get(part)
        return cell(v) if v else "-"
    head = ["Case"] + [f"{READ[ro]}; {ARMS[arm]}" for arm, ro in PAIRS]
    label = lambda tag: f"{CASE[run.rows[tag]['case']]}, {run.rows[tag]['pose']}"
    image_table = table(head, [[label(t)] + [get(t, arm, ro, "image") for arm, ro in PAIRS] for t in tags])
    indirect_table = table(head, [[label(t)] + [get(t, arm, ro, "indirect") for arm, ro in PAIRS] for t in tags])
    region_rows = []
    for t in tags:
        for region in ("room", "sphere", "cube"):
            cells = []
            for arm, ro in PAIRS:
                r = run.rows[t]["arms"].get(arm, {}).get(ro, {}).get("regions", {}).get(region)
                cells.append(cell(r) if r else "-")
            region_rows.append([label(t), region] + cells)
    region_table = table(["Case", "Pixels whose first surface is"] + head[1:], region_rows)
    time_rows = []
    for t in tags:
        r = run.rows[t]
        for arm in ARMS:
            if arm not in r["arms"]:
                continue
            v = r["arms"][arm]
            s = v["state_seconds"]
            time_rows.append([label(t), arm_label(r, arm), f"{v.get('entries', '-')}", f"{1000 * s['source']:.0f}", f"{1000 * s['couple_E1']:.0f}",
                              f"{1000 * s['response_single']:.0f}", f"{s['total']:.2f}"])
    time_table = table(["Case", "Arm", "Relation entries", "Source state, ms", "One coupling, ms", "One response S, ms", "Whole state, s"], time_rows)
    lobe_table = table(["Case"] + ["floor", "sphere", "cube", "walls"],
                       [[label(t)] + [("-" if run.rows[t]["lobe_half_angle_degrees"].get(k) is None else f"{run.rows[t]['lobe_half_angle_degrees'][k]:.1f}")
                                      for k in ("floor", "sphere", "cube", "back")] for t in tags])
    any_row = run.rows[tags[0]]
    text = Path(a.text).read_text(encoding="utf8") if a.text else ""
    fig = lambda key: f"<figure><img src='{names[key]}'><figcaption><b>{names[key]}</b></figcaption></figure>"
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL145 first-hit readout of the canonical camera</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1240px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:30px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4 landscape;margin:10mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8px}"
         "h2{break-after:avoid}h2.images{break-before:page;margin-top:0}figure{break-before:page;break-inside:avoid;margin:0}h2.images+figure{break-before:avoid}"
         "figure img{display:block;max-height:6.5in;max-width:100%;object-fit:contain;margin:0 auto 6px}h2.images+figure img{max-height:6.0in}"
         "table.short,div.keep{break-inside:avoid}}"
         "</style></head><body>",
         "<h1>WL145: the state read at the first hit, in the canonical CoFLO camera (development)</h1>",
         "<p><b>Status.</b> Canonical CoFLO code (<code>coflo/</code>): the camera's first-hit readout, the link coupling and the source state from "
         "the link relation. Development runs; no protocol was frozen and no threshold is applied. The quality is for the reviewer to judge.</p>",
         "<p><b>What is compared.</b> The room fixture (two objects, one ceiling light, 256 x 256 pixels) with the floor, the cube or the sphere made "
         "glossy, mirror or glass. The functional states keep their spatial and angular lattices; the higher orders are built by the "
         f"composition's explicit orders up to order {any_row['orders']} (compiled operators, no learned generator: the physical control), except in the "
         "column with the learned Global part. <i>Second hit</i>: the camera computes the direct light at the first and at the second hit and reads "
         "the state at the second hit (the earlier structure). <i>First hit</i>: the camera computes the direct light at the first hit and reads "
         "the state there; at an ideal mirror or a smooth glass boundary the camera path is continued physically to the first surface that is "
         "not of that kind, and the state is read there. <i>Traced</i>: the coupling and the source state are traced with rays. <i>Links</i>: both "
         "come from the link relation, without rays.</p>",
         "<p><b>Numbers.</b> Relative RMSE of the luminance against the path-traced reference, with the reference's noise taken out (two "
         "independent halves), and in brackets the mean difference; both relative to the reference's mean luminance. The camera's own direct "
         f"light (256 samples a pixel) is part of every image. Difference maps of all figures share one absolute scale (full scale {scale:.3f}, "
         "square-root spacing of the colours, blue where CoFLO is darker than the reference). "
         f"Images are shown with exposure {EXPOSURE} and x / (1 + x), gamma 2.2.</p>",
         "<h2>1. Whole image</h2>", image_table, fig("summary"),
         "<h2>2. Indirect part only (image minus emitters and direct light at the first visible surface)</h2>", indirect_table,
         "<p>Not given where the camera continues a path (mirror, glass, narrow lobes): there the camera's part also holds light seen "
         "through those surfaces, so the two splits are not the same quantity.</p>",
         "<h2>3. By the first visible surface</h2>", region_table,
         "<h2>4. Measured lobe half-angle of the surfaces, degrees (dielectric domain: none)</h2>", lobe_table,
         "<p>A lobe below 22.5 degrees (one direction bin) that is not a delta response is continued in the readout "
         "&quot;first hit, narrow lobes continued&quot;.</p>",
         "<h2>4b. Time to build the state (same machine, not an edit-to-image time)</h2>", time_table, text]
    if eq is not None:
        one_state = " as one state (R = S (E1 + C G), compose.coflo_total)" if eq["args"].get("composition") == "one_state" else ""
        h += ["<h2>4d. Image error against the time per image (all-diffuse scene, production composition)</h2>",
              "<p>The question behind the first-hit readout: what does an image cost, and how good is it, against a path tracer given the same "
              "time on the same machine. <i>CoFLO</i>: the state of the production composition on the link relation (link coupling, responses "
              "in rotation form, the trained Global generator), built once" + one_state + "; an image is the camera's first-hit pass (visible surface, direct "
              "light with one light sample per camera sample) plus the read of the state. <i>Path tracer</i>: Mitsuba's path integrator on "
              f"the same scene and view, light paths of the same length (orders up to {eq['reference_depth']}), no denoiser on either side. "
              "Times are medians of three images after a warm-up image, errors the mean over those images, against a reference of 2 x "
              f"{eq['args']['reference_spp']:,} samples with its noise taken out. One rigid edit (the sphere and the cube move) to the new state "
              f"took {1000 * eq['edit']['median_total']:.0f} ms (median of {len(eq['edit']['edits']) - 1} edits; relation "
              f"{eq['entries']:,} entries). The last two columns give the error the path tracer reaches in the time of the CoFLO image "
              "(between its measured points), with the state held and for the first image after an edit. "
              "<i>A read for every sample</i>: every camera sample reads the state (the camera as it was; at most 2<sup>24</sup> records an "
              "image fit the 16 GB card). <i>1 read a pixel</i> (<code>trace_first(reads=1)</code>): one sample of each pixel reads the state, "
              "all of them estimate the camera's own part; the image keeps its expectation. <i>Path tracer limited to direct light</i>: the "
              "time of Mitsuba's path integrator with emitters and direct light only (max_depth 2), the same light transport as the "
              "camera's own part; a point of comparison for the Trace column, not a CoFLO result.</p>"] + eq_tables + \
             [fig("equal_time"), fig("equal_crops")]
    h += ["<h2 class='images'>5. Images</h2>"] + [fig(t) for t in tags] + ["</body></html>"]
    (out / "index.html").write_text("\n".join(h), encoding="utf8")
    summary = dict(status="development, no frozen protocol", runs=[str(Path(r)).replace("\\", "/") for r in a.run], rows=[run.rows[t] for t in tags],
                   figures=names, error_scale=scale, error_display="sqrt", exposure=EXPOSURE, tone="x / (1 + x), gamma 2.2")
    if eq is not None:
        summary["equal_time"] = eq
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl145_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    (out / "index.html").resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(120):
        time.sleep(1)
        size_ = pdf.stat().st_size if pdf.exists() else -1
        if size_ > 0 and size_ == last:
            break
        last = size_
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [p for r in a.run + ([a.equal_time] if a.equal_time else []) for p in sorted(Path(r).iterdir()) if p.suffix in (".json", ".npz")]
    sources += [Path(p) for p in a.text_source]
    manifest = dict(worklog="docs/worklogs/145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md", status="development, no frozen protocol",
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources={"/".join(p.parts[-3:] if p in map(Path, a.text_source) else p.parts[-2:]): sha(p) for p in sources})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("package written:", out, "error scale", scale)


if __name__ == "__main__":
    main()
