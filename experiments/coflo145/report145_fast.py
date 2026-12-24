"""WL145 reviewer package of the edit-to-image path (development, no frozen protocol): figures, full-size images,
index.html, index.pdf, summary.json and manifest.json under evaluation/145/fast_path.

    python report145_fast.py --raw results/coflo145/fast/run1 --out evaluation/145/fast_path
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
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                 # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coflo141"))
from report141 import table                                                     # noqa: E402

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
SETTING = {"level2": ("fine relation", BLUE), "level1": ("medium relation", AQUA), "coarse": ("coarse relation", ORANGE)}
POSE = {"cube_turn": "cube turned in place", "sphere_far": "sphere moved across the room", "both": "both objects moved",
        "test002": "both objects lifted towards the light"}
LUM = np.array([.2126, .7152, .0722])
EXPOSURE = 1.5
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False})


def tone(x):
    x = np.clip(np.nan_to_num(x), 0, None) * EXPOSURE
    return np.clip(x / (1 + x), 0, 1) ** (1 / 2.2)


def lum(x):
    return np.asarray(x, np.float64) @ LUM


class Raw:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.rows = json.loads((self.folder / "fast_edit.json").read_text())["rows"]
        self.traced = {p: json.loads((self.folder / f"path_traced_{p}.json").read_text()) for p in dict.fromkeys(r["to"] for r in self.rows)}

    def row(self, pose, setting):
        return next(r for r in self.rows if r["to"] == pose and r["setting"] == setting)

    def seconds(self, pose, setting, size, aa):
        """Edit to image: relation update, state, reading the poses, pixel pass."""
        r = self.row(pose, setting)
        parts = dict(update=r["seconds"]["update"]["median"], state=r["seconds"]["state"]["median"] + r["seconds"]["refresh"]["median"],
                     pixels=r["sizes"][size][f"aa{aa}"]["pixels_s"]["median"])
        return parts, sum(parts.values())

    def fast(self, pose, setting, size, aa):
        return np.load(self.folder / f"{pose}_{size}_fast_{setting}_aa{aa}.npz")["fast"]

    def reference(self, pose, size):
        return np.load(self.folder / f"{pose}_{size}_reference.npz")["reference"]

    def path(self, pose, size, spp):
        return np.load(self.folder / f"{pose}_{size}_path_traced.npz")[f"pt_{spp}"]

    def equal_time(self, pose, size, seconds, stored):
        """The stored path-traced sample count whose time is nearest (in ratio) to ``seconds``."""
        pt = self.traced[pose][size]["path_tracer"]
        return min(stored, key=lambda n: abs(np.log(pt[str(n)]["seconds"] / seconds)))


def error_scale(raw, pose, size, arms):
    ref = raw.reference(pose, size)
    return max(float(np.percentile(np.abs(lum(img) - lum(ref)), 99.9)) for img in arms)


def error_map(ax, img, ref, scale):
    return ax.imshow(np.sqrt(np.clip(np.abs(lum(img) - lum(ref)) / scale, 0, 1)), cmap="magma", vmin=0, vmax=1)


def rel(img, ref):
    e = (lum(img) - lum(ref)) / lum(ref).mean()
    return float(np.sqrt((e ** 2).mean())), float(e.mean())


def main_figure(raw, out, pose, size, stored, scale):
    """Reference, the fast path (two relation settings), the path tracer at the nearest time; error maps below."""
    ref = raw.reference(pose, size)
    cols = [("Path-traced reference", ref, None)]
    for setting in ("level1", "level2"):
        _, t = raw.seconds(pose, setting, size, 2)
        cols.append((f"Fast path, {SETTING[setting][0]}\n{1000 * t:.0f} ms after the edit", raw.fast(pose, setting, size, 2), t))
    _, t = raw.seconds(pose, "level1", size, 2)
    n = raw.equal_time(pose, size, t, stored)
    cols.append((f"Path tracer, {n} samples per pixel\n{1000 * raw.traced[pose][size]['path_tracer'][str(n)]['seconds']:.0f} ms", raw.path(pose, size, n), None))
    h, w = ref.shape[:2]
    fig, ax = plt.subplots(2, len(cols), figsize=(3.4 * len(cols), 3.4 * h / w * 2 + .9), constrained_layout=True)
    for c, (title, img, _) in enumerate(cols):
        ax[0, c].imshow(tone(img))
        ax[0, c].set_title(title, fontsize=9)
        if c:
            m = error_map(ax[1, c], img, ref, scale)
            r, b = rel(img, ref)
            ax[1, c].set_title(f"absolute error; relative RMSE {100 * r:.1f} %, mean {100 * b:+.1f} %", fontsize=8.5)
        for a in ax[:, c]:
            a.set_xticks([]), a.set_yticks([])
    ax[1, 0].axis("off")
    bar = fig.colorbar(m, ax=ax[1, :], shrink=.8, pad=.01, ticks=[0, .25, .5, .75, 1])
    bar.ax.set_yticklabels([f"{scale * v * v:.3f}" for v in (0, .25, .5, .75, 1)])
    bar.set_label("absolute luminance error")
    name = f"01_image_{size}_{pose}_reference_vs_fast_path_vs_path_tracer_at_equal_time.png"
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    return name, n


def crops_figure(raw, out, pose, size, n, boxes):
    """Enlarged parts of the full-size images: reference, fast path (two settings), path tracer at the nearest time."""
    ref = raw.reference(pose, size)
    arms = [("reference", ref), ("fast path, medium relation", raw.fast(pose, "level1", size, 2)), ("fast path, fine relation", raw.fast(pose, "level2", size, 2)),
            (f"path tracer, {n} samples per pixel", raw.path(pose, size, n))]
    fig, ax = plt.subplots(len(boxes), len(arms), figsize=(3.3 * len(arms), 2.5 * len(boxes) + .3), constrained_layout=True)
    for r, (label, (x0, y0, x1, y1)) in enumerate(boxes):
        for c, (title, img) in enumerate(arms):
            ax[r, c].imshow(tone(img[y0:y1, x0:x1]), interpolation="nearest")
            ax[r, c].set_xticks([]), ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(title, fontsize=9)
        ax[r, 0].set_ylabel(label, fontsize=8.5)
    name = f"02_enlarged_parts_{size}_{pose}_reference_vs_fast_path_vs_path_tracer.png"
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    return name


def poses_figure(raw, out, poses, size, stored, scale):
    """Every edit at one size: reference, fast path, path tracer at the nearest time, and the two error maps."""
    fig, ax = plt.subplots(len(poses), 5, figsize=(13.4, 2.72 * len(poses)), constrained_layout=True)
    picked = {}
    for r, pose in enumerate(poses):
        ref = raw.reference(pose, size)
        _, t = raw.seconds(pose, "level1", size, 2)
        n = raw.equal_time(pose, size, t, stored)
        picked[pose] = n
        fast, pt = raw.fast(pose, "level1", size, 2), raw.path(pose, size, n)
        tp = raw.traced[pose][size]["path_tracer"][str(n)]["seconds"]
        for c, (img, title) in enumerate(((ref, "Path-traced reference"), (fast, f"Fast path, {1000 * t:.0f} ms"), (pt, f"Path tracer, {n} spp, {1000 * tp:.0f} ms"))):
            ax[r, c].imshow(tone(img))
            ax[r, c].set_title(title, fontsize=9)
        for c, img in ((3, fast), (4, pt)):
            m = error_map(ax[r, c], img, ref, scale)
            e, b = rel(img, ref)
            ax[r, c].set_title(f"error of the {'fast path' if c == 3 else 'path tracer'}: RMSE {100 * e:.1f} %", fontsize=9)
        ax[r, 0].set_ylabel(POSE[pose], fontsize=8.5)
        for a in ax[r]:
            a.set_xticks([]), a.set_yticks([])
    bar = fig.colorbar(m, ax=ax[:, 3:], shrink=.6, pad=.01, ticks=[0, .25, .5, .75, 1])
    bar.ax.set_yticklabels([f"{scale * v * v:.3f}" for v in (0, .25, .5, .75, 1)])
    bar.set_label("absolute luminance error (scale of figure 1)")
    name = f"03_four_edits_{size}_reference_vs_fast_path_vs_path_tracer_at_equal_time.png"
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name, picked


def time_figure(raw, out, pose, sizes, spp):
    """Seconds from the edit to the image: the fast path by stage, the path tracer by sample count."""
    fig, ax = plt.subplots(1, len(sizes), figsize=(13.2, 3.9), constrained_layout=True)
    shades = {"update": .95, "state": .6, "pixels": .3}
    for a, size in zip(ax, sizes):
        labels, y = [], 0
        for setting in ("coarse", "level1", "level2"):
            parts, total = raw.seconds(pose, setting, size, 2)
            left = 0.
            for k in ("update", "state", "pixels"):
                a.barh(y, 1000 * parts[k], left=left, color=SETTING[setting][1], alpha=shades[k], edgecolor="white", linewidth=1.2, height=.62)
                left += 1000 * parts[k]
            a.text(left, y, f"  {left:.0f} ms", va="center", fontsize=8.5)
            labels.append(f"fast path\n{SETTING[setting][0]}")
            y += 1
        y += .35
        for n in spp:
            t = 1000 * raw.traced[pose][size]["path_tracer"][str(n)]["seconds"]
            a.barh(y, t, color=GREY, alpha=.75, edgecolor="white", linewidth=1.2, height=.62)
            a.text(t, y, f"  {t:.0f} ms", va="center", fontsize=8.5)
            labels.append(f"path tracer\n{n} spp")
            y += 1
        a.set_yticks([0, 1, 2] + [3.35 + i for i in range(len(spp))])
        a.set_yticklabels(labels, fontsize=8)
        a.invert_yaxis()
        a.set_xlabel("milliseconds")
        a.set_title(size.replace("x", " x ") + " pixels", fontsize=10)
        a.set_xlim(0, max(a.get_xlim()[1] * 1.12, 1))
        a.grid(axis="x", color="#dddddd", linewidth=.6)
        a.set_axisbelow(True)
    fig.suptitle("Time from the edit to the image (bars of the fast path: relation update, state, pixels, left to right; "
                 "2 x 2 samples a pixel)", fontsize=9.5)
    name = "04_time_from_edit_to_image_fast_path_by_stage_vs_path_tracer_by_samples.png"
    fig.savefig(out / name, dpi=140)
    plt.close(fig)
    return name


def trade_figure(raw, out, poses, sizes, spp):
    """Relative RMSE against time: the path tracer's ladder of sample counts and the fast path's settings."""
    fig, ax = plt.subplots(1, len(sizes), figsize=(6.4 * len(sizes), 4.3), constrained_layout=True, squeeze=False)
    for a, size in zip(ax[0], sizes):
        ends = []
        for i, pose in enumerate(poses):
            pt = raw.traced[pose][size]["path_tracer"]
            t = [1000 * pt[str(n)]["seconds"] for n in spp]
            e = [100 * pt[str(n)]["rmse"] for n in spp]
            a.plot(t, e, color=GREY, linewidth=1.4, marker="o", markersize=4, alpha=.8, label="path tracer (1 to 256 samples a pixel)" if i == 0 else None)
            if i == 0:
                for n, x, y in zip(spp, t, e):
                    a.annotate(f"{n}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=GREY)
            ends.append((e[-1], t[-1], POSE[pose]))
            for setting in ("coarse", "level1", "level2"):
                _, total = raw.seconds(pose, setting, size, 2)
                err = raw.row(pose, setting)["sizes"][size]["aa2"]["error"]["rmse"]
                a.plot([1000 * total], [100 * err], linestyle="none", marker="s", markersize=7, color=SETTING[setting][1], markeredgecolor="white",
                       label=f"fast path, {SETTING[setting][0]}" if i == 0 else None)
        y = None
        for e_, t_, text in sorted(ends):                               # edit names at the line ends, kept apart
            y = e_ if y is None else max(e_, y * 1.13)
            a.annotate(text, (t_, e_), xytext=(t_ * 2.3, y), fontsize=7.5, color=GREY, va="center",
                       arrowprops=dict(arrowstyle="-", color=GREY, linewidth=.5, shrinkA=0, shrinkB=2))
        a.set_xscale("log"), a.set_yscale("log")
        plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        a.xaxis.set_major_formatter(plain), a.yaxis.set_major_formatter(plain), a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_yticks([1, 2, 5, 10, 20, 50])
        a.set_xlim(right=a.get_xlim()[1] * 5.5)
        a.set_xlabel("milliseconds from the edit to the image")
        a.set_ylabel("relative RMSE of the image (%)")
        a.set_title(f"{size.replace('x', ' x ')} pixels, the four edits", fontsize=10)
        a.grid(color="#dddddd", linewidth=.6, which="both")
        a.set_axisbelow(True)
        a.legend(frameon=False, fontsize=8.5)
    name = "05_image_error_against_time_fast_path_vs_path_tracer.png"
    fig.savefig(out / name, dpi=140)
    plt.close(fig)
    return name


def full_images(raw, out, pose, size, n):
    """Full-size images, one file each."""
    from PIL import Image
    names = {}
    for key, img in (("reference", raw.reference(pose, size)), ("fast_path_medium_relation", raw.fast(pose, "level1", size, 2)),
                     ("fast_path_fine_relation", raw.fast(pose, "level2", size, 2)), (f"path_tracer_{n}_samples", raw.path(pose, size, n))):
        name = f"full_{size}_{pose}_{key}.png"
        Image.fromarray((tone(img) * 255 + .5).astype(np.uint8)).save(out / name)
        names[key] = name
    return names


def build_html(s, f, out):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL145 edit-to-image path, development stage</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-after:page;break-inside:avoid;margin:0}"
         "figure img{display:block;max-width:100%;max-height:5.7in;object-fit:contain;margin:0 auto 6px}}</style></head><body>",
         "<h1>WL145: from a rigid edit to an image without tracing rays between surfaces (development stage)</h1>",
         "<p><b>Status.</b> Development measurements on the WL141 room (two objects, 288 patches and the light). No protocol was frozen, "
         "nothing is adopted. Nothing here is trained: the factors are the fixed Lambert control. The quality of the images is for the "
         "reviewer to judge; the numbers below are reported, not gated.</p>",
         "<p><b>The path that is timed.</b> After an object has moved: (1) the link relation is updated (links touched by the edit are "
         "rebuilt, the others kept; the light is one more sender of the relation); (2) the outgoing light of every patch is propagated "
         f"over the links for {s['bounces']} bounces (four corner values per patch) and the indirect irradiance is written to a table per "
         "face; (3) for every pixel the visible surface is found in closed form, the direct light is computed there (exact projected solid "
         "angle of the light's rectangle times the share of 64 segments to it that pass the objects) and the indirect light is read from "
         "the table. No ray is traced between surfaces and nothing is sampled at random, so the images carry no noise.</p>",
         "<p><b>The path tracer it is compared with.</b> Mitsuba 3.5.1 path integrator on the same GPU (RTX 5080), same scene, camera and "
         f"path length, in calls of {s['samples_per_call']} samples a pixel (a call with more does not lower its noise in proportion in this "
         "version). Its time is the render calls only (kernels compiled before; the scene update after the edit is not counted). Neither "
         "side uses a denoiser.</p>",
         "<h2>How to read the figures</h2><ul>"
         "<li><i>Fine / medium / coarse relation</i>: receiver elements of a quarter / a half / a half of a patch edge, with partly blocked "
         "links split to the same level; the coarse one also allows sender elements twice as large.</li>"
         "<li><i>Relative RMSE</i>: root mean square of the luminance error over all pixels, divided by the mean luminance of the reference. "
         "<i>Mean</i>: the mean error over the same.</li>"
         f"<li>The reference is path traced with {s['reference_spp']} samples a pixel; its own noise is {s['reference_noise_256']} at 256 x 256 "
         f"and {s['reference_noise_1080']} at 1920 x 1080 on the same measure.</li>"
         f"<li>All error maps share one absolute scale (largest value {s['error_scale']:.3f} radiance units, square-root display). "
         f"Images are shown with exposure {EXPOSURE} and x / (1 + x), gamma 2.2.</li></ul>"]

    def fig(name, text):
        h.append(f"<figure><img src='{name}'><figcaption><b>{name}</b><br>{text}</figcaption></figure>")

    h.append("<h2>1. Time from the edit to the image</h2>")
    h.append(table(["Size", "Relation", "Relation update", "State", "Pixels", "Total", "Image RMSE / mean", "Path tracer with the nearest time", "its RMSE"],
                   s["time_rows"]))
    h.append(f"<p>Edit: {POSE[s['pose']]}. The update and the state do not depend on the image size. A change of the camera alone needs "
             "the pixel pass only; a change of the light's power needs the state and the pixel pass.</p>")
    fig(f["time"], "Left to right in each bar of the fast path: relation update (dark), state (medium), pixel pass (light).")
    fig(f["trade"], "Grey line: the path tracer from 1 to 256 samples a pixel (numbers at the points), one line per edit. Squares: the fast path "
                    "(2 x 2 samples a pixel), one per edit and relation setting. Both axes logarithmic.")
    h.append("<h2>2. Images</h2>")
    h.append("<p>Full-size files of figure 1: " + ", ".join(f"<a href='{v}'>{k.replace('_', ' ')}</a>" for k, v in f["full"].items()) + ".</p>")
    fig(f["main"], f"Edit: {POSE[s['pose']]}, 1920 x 1080. The path tracer's sample count is the stored one whose time is nearest to the fast path "
                   "with the medium relation.")
    fig(f["crops"], "Parts of the same images at pixel size.")
    fig(f["poses"], "256 x 256. The path tracer's sample count per row is the stored one whose time is nearest to the fast path's.")
    h.append("<h2>3. All measurements</h2>")
    h.append(table(["Edit", "Relation", "Entries", "Build from nothing", "Update", "Entries kept", "State", "Pixels 256 / 720p / 1080p",
                    "RMSE 256 (1 sample / 2 x 2)", "RMSE 1080p (1 sample / 2 x 2)"], s["all_rows"]))
    h.append(table(["Edit", "Size"] + [f"{n} spp" for n in s["spp"]], s["pt_rows"]))
    h.append("<p>Path tracer: milliseconds (and relative RMSE where a reference of that size exists).</p>")
    h.append("<h2>4. Where the remaining error of the fast path is</h2><ul>"
             f"<li>The direct light at the pixels differs from the reference band by {s['direct_note']}.</li>"
             "<li>The indirect light is about 2 % low in total. A brute-force integral over the first bounce shows where it comes from: "
             "with the continuous outgoing light it matches the reference (0.9999), with one value per patch it gives 0.978. With four corner "
             "values per patch, as measured here, the image mean is about 1 % low.</li>"
             "<li>Under and on the lower side of the sphere the indirect light is too smooth: the table has a quarter (fine) or a half "
             "(medium) of a patch edge between its nodes.</li></ul>")
    h.append("<h2>5. What is not shown here</h2><ul>"
             "<li>No frozen protocol and no confirmatory run.</li>"
             "<li>One small scene of analytic objects with diffuse surfaces. The number of links grows about with the square of the patch "
             "count; a coarser tier for far patches and triangle-mesh objects are not written.</li>"
             "<li>The factors are the fixed Lambert control. Learned factors and view-dependent responses were not run on this path.</li>"
             "<li>The kernels are traced again by Dr.Jit 0.4.6 at every call, and the stages in between are tensor operations; "
             f"the time of the GPU kernels alone inside one relation update is {s['kernel_note']}.</li></ul>")
    h.append("</body></html>")
    (out / "index.html").write_text("\n".join(h), encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pose", default="cube_turn")
    ap.add_argument("--direct-note", default="about 1 % RMSE (edges of the objects and the penumbra)")
    ap.add_argument("--kernel-note", default="not measured for this version")
    args = ap.parse_args()
    raw, out = Raw(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    poses = list(raw.traced)
    sizes = list(raw.rows[0]["sizes"])
    big, small = "1920x1080", "256x256"
    stored = sorted(int(k[3:]) for k in np.load(raw.folder / f"{args.pose}_{big}_path_traced.npz").files)
    spp = sorted(int(k) for k in raw.traced[args.pose][big]["path_tracer"])
    _, t = raw.seconds(args.pose, "level1", big, 2)
    n = raw.equal_time(args.pose, big, t, stored)
    scale = error_scale(raw, args.pose, big, [raw.fast(args.pose, "level1", big, 2), raw.fast(args.pose, "level2", big, 2), raw.path(args.pose, big, n)])
    figures = {}
    figures["main"], n = main_figure(raw, out, args.pose, big, stored, scale)
    boxes = [("lower side of the sphere", (120, 720, 600, 1080)), ("cube, floor and back wall", (1050, 400, 1530, 760)),
             ("the sphere's shadow on the floor", (560, 700, 1040, 1060))]
    figures["crops"] = crops_figure(raw, out, args.pose, big, n, boxes)
    figures["poses"], picked = poses_figure(raw, out, poses, small, stored, scale)
    figures["time"] = time_figure(raw, out, args.pose, sizes, [1, 4, 16, 64])
    figures["trade"] = trade_figure(raw, out, poses, [small, big], spp)
    figures["full"] = full_images(raw, out, args.pose, big, n)
    ms = lambda v: f"{1000 * v:.1f} ms"
    pc = lambda v: f"{100 * v:.2f} %"
    time_rows = []
    for size in sizes:
        for setting in ("coarse", "level1", "level2"):
            parts, total = raw.seconds(args.pose, setting, size, 2)
            e = raw.row(args.pose, setting)["sizes"][size]["aa2"].get("error")
            k = raw.equal_time(args.pose, size, total, spp)
            pt = raw.traced[args.pose][size]["path_tracer"][str(k)]
            time_rows.append([size.replace("x", " x "), SETTING[setting][0], ms(parts["update"]), ms(parts["state"]), ms(parts["pixels"]), f"<b>{ms(total)}</b>",
                              f"{pc(e['rmse'])} / {100 * e['bias']:+.2f} %" if e else "no reference", f"{k} spp, {ms(pt['seconds'])}",
                              pc(pt["rmse"]) if "rmse" in pt else "no reference"])
    all_rows, pt_rows = [], []
    for pose in poses:
        for setting in ("coarse", "level1", "level2"):
            r = raw.row(pose, setting)
            px = " / ".join(f"{1000 * r['sizes'][z]['aa2']['pixels_s']['median']:.1f}" for z in sizes) + " ms"
            err = lambda z: " / ".join(pc(r["sizes"][z][f"aa{a}"]["error"]["rmse"]) for a in (1, 2)) if "error" in r["sizes"][z]["aa1"] else "no reference"
            c = r["update_counts"]
            all_rows.append([POSE[pose], SETTING[setting][0], f"{r['entries']:,}", ms(r["build_s"]), ms(r["seconds"]["update"]["median"]),
                             f"{100 * c['entries_kept'] / c['entries']:.0f} %", ms(r["seconds"]["state"]["median"]), px, err(small), err(big)])
        for size in sizes:
            pt = raw.traced[pose][size]["path_tracer"]
            pt_rows.append([POSE[pose], size.replace("x", " x ")] + [f"{1000 * pt[str(k)]['seconds']:.1f}" + (f" ({100 * pt[str(k)]['rmse']:.1f} %)" if "rmse" in pt[str(k)] else "")
                                                                         for k in spp])
    summary = dict(status="development, no frozen protocol", pose=args.pose, bounces=json.loads((raw.folder / "fast_edit.json").read_text())["bounces"],
                   samples_per_call=json.loads((raw.folder / "fast_edit.json").read_text())["samples_per_call"], reference_spp=4096,
                   reference_noise_256=pc(raw.traced[args.pose][small]["reference_noise"]), reference_noise_1080=pc(raw.traced[args.pose][big]["reference_noise"]),
                   error_scale=scale, exposure=EXPOSURE, equal_time_samples=dict(main=n, **picked), spp=spp, time_rows=time_rows, all_rows=all_rows,
                   pt_rows=pt_rows, direct_note=args.direct_note, kernel_note=args.kernel_note, rows=raw.rows, path_tracer=raw.traced)
    build_html(summary, figures, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl145_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    (out / "index.html").resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(180):
        time.sleep(1)
        size_ = pdf.stat().st_size if pdf.exists() else -1
        if size_ > 0 and size_ == last:
            break
        last = size_
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [raw.folder / "fast_edit.json", *sorted(raw.folder.glob("path_traced_*.json")), *sorted(raw.folder.glob("*.npz"))]
    manifest = dict(worklog="docs/worklogs/145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md", status="development, no frozen protocol",
                    raw=str(raw.folder).replace("\\", "/"), scales=dict(error_max=scale, error_display="sqrt", exposure=EXPOSURE, tone="x / (1 + x), gamma 2.2"),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources={p.name: sha(p) for p in sources})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("package written:", out)


if __name__ == "__main__":
    main()
