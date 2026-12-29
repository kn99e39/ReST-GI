"""report155a.py: WL155A: figures and reviewer package of the Dining Room with the Reconstructor by default.

    python report155a.py --results results/coflo155a/final --partition PICTURE.npz --reference REF.npz --out evaluation/155A --commit abc

Reads what default.py wrote (quality_WAY.npz/.json, time_WAY.json for the ways "default" and "options"), the trained network (full.pt, with its log) and tests.txt (all untracked). --partition: picture of worklog 154
(picture_small.npz: the patches as the camera sees them). Writes the figures, numbers.json, index.html, index.pdf, summary.json and manifest.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("coflo152", "coflo154", "coflo150", "coflo145")] + [str(HERE)]
from report152 import partition_figure                                  # noqa: E402  (experiments/coflo152)
from report154 import FONT, SCALE, STYLE, bare, plt, print_pdf, table   # noqa: E402  (experiments/coflo154)

WORKLOG = "docs/worklogs/155A_WORKLOG_THE_RECONSTRUCTOR_BY_DEFAULT.md"
FRAMES, SPPS = (0, 16, 32), (1, 2, 4)
WAYS = dict(default="as the renderer is by default", options='with small=0.04, clusters=True, sky="points"')
ARMS = dict(as_it_is="without the Reconstructor", by_default="with it (the default)")
COLOURS = dict(default="#2a78d6", options="#1baf7a")


def curve(x):
    x = np.clip(np.asarray(x, np.float64), 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def samples(s):
    return f"{s} sample{'s' if s > 1 else ''}"


def images_figure(z, M, i, out):
    k, W, gap, y = FRAMES[i], 460, 10, M[f"frame_{i}"]
    parts = (slice(150, 310), slice(150, 390)), (slice(300, 460), slice(20, 260))
    tiles = [(f"{samples(s)}, {t}", z[f"{a}, {s}, {k}"]) for s in (1, 4) for a, t in (("as_it_is", "without it"), ("by_default", "by default"))] + [("path traced, 8,192 samples", y)]
    h = round(W * 160 / 240)
    fig = Image.new("RGB", (len(tiles) * W + (len(tiles) - 1) * gap, 40 + W + len(parts) * (gap + h)), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate(tiles):
        im, at = (255 * curve(x) + .5).astype(np.uint8), j * (W + gap)
        draw.text((at, 6), t, font=FONT(21, True), fill="black")
        fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (at, 40))
        for m, (a, b) in enumerate(parts):
            fig.paste(Image.fromarray(im[a, b]).resize((W, h), Image.NEAREST), (at, 40 + W + gap + m * (h + gap)))
    fig.save(out, optimize=True)


def errors_figure(pics, M, out):
    arms = [(w, a, s) for w in WAYS for a, s in (("as_it_is", 4), ("by_default", 4), ("by_default", 1))]
    y = M["frame_0"].astype(np.float64)
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 9))
    for ax, (w, a, s) in zip(axes.flat, arms):
        im = ax.imshow((pics[w][f"{a}, {s}, 0"].astype(np.float64) - y).mean(2) / y.mean(), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest")
        ax.set_title(f"{'default settings' if w == 'default' else 'the three options'}: {samples(s)}, {'Reconstructor' if a == 'by_default' else 'without it'}", fontsize=11), ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, .92, 1))
    fig.colorbar(im, cax=fig.add_axes((.935, .3, .012, .4))).set_label("image - path traced, of the image mean (frame 0)")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def chart(n, out):
    """PSNR over the time of a whole frame, two panels, for the times lie far apart: a line an arm, a point for 1, 2 and 4 samples."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)
    for ax, (w, name) in zip(axes, WAYS.items()):
        for a, t in ARMS.items():
            xs, ys = [n["frame"][w][a][str(s)] for s in SPPS], [n["images"][w][a][str(s)]["psnr"] for s in SPPS]
            colour = COLOURS[w] if a == "by_default" else "#6b6b6b"
            ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(t, (xs[0], ys[0]), textcoords="offset points", xytext=(9, -29), fontsize=10, color="#111111")
            for s, x, y in zip(SPPS, xs, ys):
                ax.annotate(f"{s} spp: {y:.1f} dB, {x:.1f} ms", (x, y), textcoords="offset points", xytext=(9, -14), fontsize=9.5, color="#444444")
        ax.margins(x=.3, y=.14), ax.set_title(name, fontsize=11), ax.set_xlabel("ms a whole frame, all five groups move, 512 x 512", color="#444444"), bare(ax)
    axes[0].set_ylabel("PSNR, sRGB, white at 1, dB\n(mean of frames 0, 16, 32)", color="#444444")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def page(n, figures, a):
    pct = lambda x: f"{100 * x:.2f}"
    f, q = n["frame"], n["images"]
    heads = [f"{'default settings' if w == 'default' else 'the three options'}, {t}" for w in WAYS for t in ("without it", "with it")]
    cells = lambda get: [get(w, x) for w in WAYS for x in ARMS]
    t = table(["whole frame, ms (medians of 80 frames, nothing awaited inside, by turns)", *heads], [[f"{samples(s)} a pixel", *cells(lambda w, x: f"{f[w][x][str(s)]:.1f}")] for s in SPPS])
    p = table(["PSNR, sRGB, white at 1, dB", *heads], [[f"{samples(s)} a pixel", *cells(lambda w, x: f"{q[w][x][str(s)]['psnr']:.1f}")] for s in (*SPPS, 8, 16, 64)])
    rows = [("median", "median pixel's error, % of the image mean"), ("blocks", "blocks of 8 x 8 pixels, relative L2, %"), ("light", "light of the image, %")]
    e = "".join(table([f"{samples(s)} a pixel", *heads], [[u, *cells(lambda w, x: pct(q[w][x][str(s)][k]))] for k, u in rows]) for s in (1, 4))
    pics = "".join(f'<figure><img src="{x.name}" alt="{c}"><figcaption>{c}</figcaption></figure>' for x, c in figures)
    d, o = q["default"], q["options"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL155A: the Reconstructor by default</title><style>{STYLE}</style></head><body>
<h1>WL155A: the Reconstructor by default</h1>
<p>2026-12-29, local RTX 5080, moving Dining Room, 512 x 512, canonical code (<code>coflo/</code>), commit {a.commit}. By the owner's decision of 2026-12-29 an image goes through the Reconstructor unless it is asked for without it (<code>reconstructor=None</code>),
in every scene that a network was trained on; that is the Dining Room so far. Other scenes, and cameras that Mitsuba traces, stay as they were.</p>
<p><b>Result, runtime and image:</b> as the renderer is by default, 4 samples a pixel give {d['by_default']['4']['psnr']:.1f} dB in place of {d['as_it_is']['4']['psnr']:.1f} in a frame of {f['default']['by_default']['4']:.1f} ms in place of {f['default']['as_it_is']['4']:.1f};
with the three options, which stay off by default, {o['by_default']['4']['psnr']:.1f} dB in place of {o['as_it_is']['4']['psnr']:.1f} in {f['options']['by_default']['4']:.1f} ms in place of {f['options']['as_it_is']['4']:.1f}.</p>
<p><b>Reuse of the learned Global factors:</b> not touched: the Reconstructor works on the finished image.</p>
<p>One network for both settings, trained on {n['network']['views']} views of our own renderer ({n['network']['parameters']:,} parameters, {n['network']['steps']:,} steps, {n['network']['seconds'] / 60:.0f} minutes). One image a frame, mean of frames 0, 16 and 32, against 8,192 path-traced samples; none of the three was among the views.</p>
{t}{p}{e}{pics}
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "partition", "reference", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", default="")
    ap.add_argument("--views", type=int, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    M, R = np.load(a.reference), a.results
    load = lambda name: json.loads((R / name).read_text())
    pics, n, figures = {w: np.load(R / f"quality_{w}.npz") for w in WAYS}, dict(images={}, frame={}), []
    for w in WAYS:
        rows, t = load(f"quality_{w}.json"), load(f"time_{w}.json")
        n["images"][w] = {x: {str(s): {m: float(np.mean([r[m] for r in rows if r["arm"] == x and r["spp"] == s])) for m in ("psnr", "median", "l2", "blocks", "light")} for s in (*SPPS, 8, 16, 64)} for x in ARMS}
        n["frame"][w] = {x: {str(r["spp"]): r["frame"] for r in t if r["arm"] == x} for x in ARMS}
    kept = torch.load(R / "full.pt", map_location="cpu", weights_only=True)
    n["network"] = dict(parameters=sum(v.numel() for v in kept["state"].values()), steps=kept["steps"], seconds=kept["seconds"], views=a.views, log=kept["log"][::8])

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    add("01_default_settings_with_and_without_the_reconstructor_frame_0.png", "As the renderer is by default, frame 0: 1 and 4 samples a pixel without the Reconstructor and with it, and path traced; below, two parts of each (sRGB, white at 1).", images_figure, pics["default"], M, 0)
    add("02_three_options_with_and_without_the_reconstructor_frame_0.png", 'The same with small=0.04, clusters=True and sky="points".', images_figure, pics["options"], M, 0)
    add("03_error_maps.png", "Images against path tracing (8,192 samples), frame 0; one scale.", errors_figure, pics, M)
    add("04_psnr_over_frame_time.png", "PSNR over the time of a whole frame with 1, 2 and 4 samples a pixel.", chart, n)
    add("05_patch_partition.png", "The patches of all settings here (4,055): small=0.04 changes what the smallest of them hold, not where they lie; the Reconstructor changes nothing about them.", partition_figure, np.load(a.partition))
    (a.out / "numbers.json").write_text(json.dumps(n, indent=1))
    (a.out / "index.html").write_text(page(n, figures, a), encoding="utf8")
    print_pdf(a.out / "index.html", a.out / "index.pdf")
    summary = dict(worklog=WORKLOG, commit=a.commit, date="2026-12-29", scene="Dining Room (Su et al. 2024)", machine="local RTX 5080", decision="owner, 2026-12-29: the Reconstructor is on by default", frame_ms=n["frame"],
                   psnr={w: {x: {s: v["psnr"] for s, v in n["images"][w][x].items()} for x in ARMS} for w in WAYS}, tests=(R / "tests.txt").read_text().strip() if (R / "tests.txt").is_file() else "")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    files, sha = sorted(p for p in a.out.iterdir() if p.name != "manifest.json"), lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [R / f for f in ("full.pt", *(f"{k}_{w}.{e}" for w in WAYS for k, e in (("quality", "npz"), ("quality", "json"), ("time", "json"))))] + [a.partition, a.reference]
    (a.out / "manifest.json").write_text(json.dumps(dict(worklog=WORKLOG, files={p.name: sha(p) for p in files}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
