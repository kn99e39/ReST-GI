"""report152.py: WL152: figures and reviewer package of the frame of the moving Dining Room before and after the batch.

    python report152.py --results results/coflo152/final --partition REF.npz --reference REF.npz --out evaluation/152 --commit abc

Reads what frame.py wrote on the two commits (untracked): quality_{before,after}_{small,exact}.npz/.json, time_{before,after}_{small,exact}.json, tests.txt. --partition: near views and picture of worklog 154 (picture_small.npz: the patches
as the camera sees them). Writes the figures, numbers.json, index.html, index.pdf, summary.json and manifest.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo154"), str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145"), str(HERE)]
from report154 import FONT, SCALE, STAGES, STYLE, bare, edges, plt, print_pdf, shown, table        # noqa: E402  (experiments/coflo154)
from report import COLOURS                                              # noqa: E402  (experiments/coflo150)

WORKLOG = "docs/worklogs/152_WORKLOG_A_FRAME_OF_THE_MOVING_DINING_ROOM_UNDER_TWENTY_MILLISECONDS.md"
ARMS = {"small": "smallest patches flat", "exact": "as it is"}
SIDES = {"before": "before", "after": "after"}
FRAMES = (0, 16, 32)


def srgb_psnr(x, y):
    """As the comparisons with NRC have it (results/state_numbers): white at 1, clipped, the sRGB curve, all pixels and colours."""
    curve = lambda z: np.where(z <= .0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - .055)
    return float(-10 * np.log10(np.mean((curve(np.clip(x, 0, 1)) - curve(np.clip(y, 0, 1))) ** 2)))


def samples_figure(q, M, i, out):
    """One frame: before and after with 1 and 4 samples, and the reference; below, a part of each."""
    k, W, gap, y = FRAMES[i], 470, 10, M[f"frame_{i}"].astype(np.float64)
    a, b = slice(150, 310), slice(150, 390)
    tiles = [(f"{s}, {n} sample{'s' if n > 1 else ''}", q[s][f"{k}, {n} samples"]) for n in (1, 4) for s in SIDES] + [("path traced, 8,192 samples", y)]
    h = round(W * 160 / 240)
    fig = Image.new("RGB", (len(tiles) * W + (len(tiles) - 1) * gap, 40 + W + gap + h), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate(tiles):
        im, at = shown(x, np.percentile(y, 97)), j * (W + gap)
        draw.text((at, 6), t, font=FONT(22, True), fill="black")
        fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (at, 40))
        fig.paste(Image.fromarray(im[a, b]).resize((W, h), Image.NEAREST), (at, 40 + W + gap))
    fig.save(out, optimize=True)


def errors_figure(q, M, out):
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.7))
    for i, k in enumerate(FRAMES):
        y = M[f"frame_{i}"].astype(np.float64)
        a, b = (q[s][f"{k}, tent"].astype(np.float64) for s in SIDES)
        axes[i, 0].imshow(shown(b, np.percentile(y, 97)), interpolation="nearest")
        axes[i, 0].set_title(f"frame {k}: after, without noise", fontsize=11)
        for ax, d, t in zip(axes[i, 1:], (a - y, b - y, b - a), ("before - path traced", "after - path traced", "after - before")):
            im = ax.imshow(d.mean(2) / y.mean(), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest")
            ax.set_title(t, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, .93, 1))
    fig.colorbar(im, cax=fig.add_axes((.94, .3, .012, .4))).set_label("difference, of the image mean")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def stages_figure(n, out):
    fig, ax = plt.subplots(figsize=(15, 6.4))
    rows = [(f"{ARMS[a]}, {s} sample{'s' if s == '4' else ''}\n{w}", n["time"][w][a][s]["median"]) for a in ARMS for s in ("1", "4") for w in SIDES]
    top, names = max(m["total"] for _, m in rows), [s for s in STAGES if s not in ("edit", "trace", "read")]
    for j, (name, m) in enumerate(rows):
        x, y = 0., j + .25 * (j // 2)
        for s, t, v, c in [("edit", "moving the meshes", m["edit"], "#c9c9c9")] + [(s, STAGES[s], m.get(s, 0.), COLOURS[s]) for s in names if m.get(s)] + [("image", "camera pass and state read", m["image"], COLOURS["read"])]:
            ax.barh(y, v, .74, left=x, color=c, edgecolor="white", linewidth=1, label=t if j == 0 else None)
            if v > .02 * top:
                ax.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=9, color="white" if s in ("update", "chains", "generator", "read", "image") else "#191919")
            x += v
        ax.text(max(x, m["total"]) + .008 * top, y, f"{m['total']:.1f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks([j + .25 * (j // 2) for j in range(len(rows))], [name for name, _ in rows], fontsize=10)
    ax.set_ylim(len(rows) + .35, -.6), ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("ms a frame, all five groups move, 512 x 512 (medians of 40 frames, each stage awaited; without awaiting anything a frame is shorter, see the table)", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def partition_figure(z, out):
    """The patches that all settings here have, as the camera sees them."""
    im = shown(z["image"].astype(np.float64), np.percentile(z["image"], 97))
    im[edges(z["patches"])] = (255, 60, 60)
    Image.fromarray(im).resize((1024, 1024), Image.NEAREST).save(out, optimize=True)


def page(n, figures, commits):
    heads = [f"{ARMS[a]}: {w}" for a in ARMS for w in SIDES]
    each = lambda f: [f(w, a) for a in ARMS for w in SIDES]
    whole = table(["ms a frame, all five groups move, nothing awaited inside (medians of 80 frames)", *heads],
                  [[f"{s} sample{'s' if s == '4' else ''} a pixel", *each(lambda w, a: f"{n['time'][w][a][s]['not_awaited']:.1f}")] for s in ("4", "1")]
                  + [["4 samples: fastest and slowest tenth", *each(lambda w, a: " to ".join(f"{v:.1f}" for v in n["time"][w][a]["4"]["tenths"]))], ["device memory of torch at most, GB", *each(lambda w, a: f"{n['time'][w][a]['4']['memory_gb']:.1f}")]])
    m = lambda w, a: n["time"][w][a]["4"]["median"]
    stages = table(["ms a frame, 4 samples (medians of 40 frames, each stage awaited)", *heads],
                   [[t, *each(lambda w, a: f"{m(w, a).get(s, 0.):.1f}")] for s, t in (("total", "whole frame"), ("edit", "moving the meshes"), ("update", "relation brought to the new poses"), ("source", "light from the sources"), ("chains", "chains"),
                                                                                     ("coupling", "coupling"), ("response", "responses"), ("generator", "generator"), ("geometry", "form factors and inputs of the generator"),
                                                                                     ("assemble", "joins of the read state"), ("image", "camera pass and state read"))])
    pct = lambda x: f"{100 * x:.2f}"
    err = "".join(table([f"{t} (%)", *heads], [[u, *each(lambda w, a: pct(n["errors"][w][a][f][k]))] for k, u in (("median", "median pixel's error, of the image mean"), ("blocks", "relative L2 of 8 x 8 blocks"), ("l2", "relative L2 of the pixels"), ("light", "light of the image"))])
                  for f, t in (("tent", "Without noise, mean of frames 0, 16, 32 against 8,192 path-traced samples, both with the scene's pixel filter"),))
    noisy = table(["images of a frame, mean of frames 0, 16, 32, eight images each, against 8,192 path-traced samples", *heads],
                  [[f"{s} sample{'s' if s == '4' else ''}: {u}", *each(lambda w, a: f(n["errors"][w][a]["samples"][s][k]))] for s in ("4", "1") for k, u, f in (("median", "median pixel's error, % of the image mean", pct), ("psnr_srgb", "PSNR, sRGB, white at 1, dB (one image a frame)", lambda x: f"{x:.1f}"), ("psnr97", "PSNR, gamma 2.2, white at the 97th percentile, dB", lambda x: f"{x:.1f}"))])
    pics = "".join(f'<figure><img src="{p.name}" alt="{t}"><figcaption>{t}</figcaption></figure>' for p, t in figures)
    t = lambda w, s: n["time"][w]["small"][s]["not_awaited"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL152: a frame under 20 ms</title><style>{STYLE}</style></head><body>
<h1>WL152: a frame of the moving Dining Room under 20 ms at four samples</h1>
<p>2026-12-28, local RTX 5080, Dining Room, 512 x 512, canonical code (<code>coflo/</code>), before: commit {commits[0]}, after: {commits[1]}. Options in use, all off by default: <code>clusters=True</code>, <code>sky="points"</code>, and in the first two columns <code>small=0.04</code>.</p>
<p><b>Result, runtime:</b> with the smallest patches flat a whole frame, the edit, the state build and the image, takes {t('after', '4'):.1f} ms at 4 samples a pixel in place of {t('before', '4'):.1f}, and {t('after', '1'):.1f} at 1 sample in place of {t('before', '1'):.1f}.
Without that economy it takes {n['time']['after']['exact']['4']['not_awaited']:.1f} ms at 4 samples (before: {n['time']['before']['exact']['4']['not_awaited']:.1f}): the target of 20 ms is met with <code>small=0.04</code> alone.</p>
<p><b>Reuse of the learned Global factors:</b> as before; the rule by which they are kept has not changed.</p>
{whole}{stages}{err}{noisy}
<p>The camera's pixel filter is a box, that of the references a tent; the images of a frame are compared as they are, so part of their error lies at the edges of things (worklog 154, section 5).</p>
{pics}
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "partition", "reference", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commits", nargs=2, default=("", ""))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    M, load = np.load(a.reference), lambda name: json.loads((a.results / name).read_text())
    q = {arm: {s: np.load(a.results / f"quality_{s}_{arm}.npz") for s in SIDES} for arm in ARMS}
    n = dict(time={s: {arm: load(f"time_{s}_{arm}.json") for arm in ARMS} for s in SIDES}, errors={s: {} for s in SIDES}, change={})
    for arm in ARMS:
        for s in SIDES:
            rows, mean = load(f"quality_{s}_{arm}.json"), lambda f: float(np.mean([f(e) for e in rows]))
            n["errors"][s][arm] = dict({f: {k: mean(lambda e: e[f][k]) for k in ("median", "blocks", "l2", "light")} for f in ("box", "tent")}, psnr={f: mean(lambda e: e["psnr"][f]) for f in ("box", "tent")},
                                       samples={spp: {k: mean(lambda e: e["samples"][spp][k]) for k in rows[0]["samples"][spp]} for spp in ("1", "4")})
            for spp in ("1", "4"):
                n["errors"][s][arm]["samples"][spp]["psnr_srgb"] = float(np.mean([srgb_psnr(q[arm][s][f"{k}, {spp} samples"].astype(np.float64), M[f"frame_{i}"].astype(np.float64)) for i, k in enumerate(FRAMES)]))
        x, y = ([q[arm][s][f"{k}, tent"].astype(np.float64) for k in FRAMES] for s in SIDES)
        n["change"][arm] = dict(median=float(np.mean([np.median(np.abs(v - w).mean(2)) / w.mean() for v, w in zip(y, x)])), l2=float(np.mean([np.sqrt(((v - w) ** 2).mean()) / w.mean() for v, w in zip(y, x)])))
    figures = []

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    for i, k in enumerate(FRAMES[1:], 1):
        add(f"0{i}_one_and_four_samples_before_vs_after_vs_reference_frame_{k}.png", f"Frame {k}, smallest patches flat: with 1 and with 4 samples a pixel, before and after the batch, and path traced; below, the middle of the room.", samples_figure, q["small"], M, i)
    add("03_error_maps_without_noise.png", "Images without noise against path tracing (8,192 samples), with the pixel filter of the scene, smallest patches flat: before, after, and the difference of the two; one scale.", errors_figure, q["small"], M)
    add("04_frame_time_by_stage_before_vs_after.png", "The time of a frame by stages, all five groups moving.", stages_figure, n)
    add("05_patch_partition_with_the_smallest_patches_flat.png", "The patches of all settings here (4,055): the economy small=0.04 changes what the smallest patches hold, not where they lie. Nothing of this batch changes the partition.", partition_figure, np.load(a.partition))
    (a.out / "numbers.json").write_text(json.dumps(n, indent=1))
    (a.out / "index.html").write_text(page(n, figures, a.commits), encoding="utf8")
    print_pdf(a.out / "index.html", a.out / "index.pdf")
    tests = (a.results / "tests.txt").read_text().strip() if (a.results / "tests.txt").is_file() else ""
    summary = dict(worklog=WORKLOG, commits=dict(zip(SIDES, a.commits)), date="2026-12-28", scene="Dining Room (Su et al. 2024)", machine="local RTX 5080", options='clusters=True, sky="points", small=0.04: all off by default',
                   frame_ms={s: {arm: {f"{spp} spp": n["time"][s][arm][spp]["not_awaited"] for spp in ("1", "4")} for arm in ARMS} for s in SIDES}, errors={s: {arm: n["errors"][s][arm]["tent"] for arm in ARMS} for s in SIDES}, change=n["change"],
                   tests=tests, status="development measurement, nothing adopted or closed")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    files = sorted(p for p in a.out.iterdir() if p.name != "manifest.json")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [p for s in SIDES for arm in ARMS for p in (a.results / f"quality_{s}_{arm}.npz", a.results / f"quality_{s}_{arm}.json", a.results / f"time_{s}_{arm}.json")] + [a.partition, a.reference]
    (a.out / "manifest.json").write_text(json.dumps(dict(worklog=WORKLOG, files={p.name: sha(p) for p in files}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
