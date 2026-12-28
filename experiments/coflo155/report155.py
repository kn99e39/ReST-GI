"""report155.py: WL155: figures and reviewer package of the Dining Room with and without the Reconstructor.

    python report155.py --results results/coflo155/final --partition PICTURE.npz --reference REF.npz --movie results/coflo150/movie.npz --out evaluation/155 --commit abc --views 800

Reads what apply.py wrote (quality.npz/.json, time.json, film.npz) and turned.py (turned.npz/.json), the images of the OptiX denoiser (denoised.npz, denoise.json: the same rays), the trained networks (NAME.pt, their logs) and
tests.txt (all untracked). --partition: picture of worklog 154 (picture_small.npz: the patches as the camera sees them); --movie: the motion path traced (worklog 150). Writes the figures, the film, numbers.json, index.html,
index.pdf, summary.json and manifest.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo152"), str(HERE.parent / "coflo154"), str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145"), str(HERE)]
from report152 import partition_figure, srgb_psnr                       # noqa: E402  (experiments/coflo152)
from report154 import FONT, SCALE, STYLE, bare, plt, print_pdf, shown, table        # noqa: E402  (experiments/coflo154)

WORKLOG = "docs/worklogs/155_WORKLOG_THE_RECONSTRUCTOR_ON_THE_MOVING_DINING_ROOM.md"
FRAMES, SPPS = (0, 16, 32), (1, 2, 4)
NAMES = dict(none="as it is", light="Reconstructor, light", folded="Reconstructor, folded", full="Reconstructor, full", optix="OptiX AI denoiser")
COLOURS = dict(none="#6b6b6b", light="#8a63d2", folded="#2a78d6", full="#1baf7a", optix="#eda100")


def psnr97(x, y):
    show = lambda z: np.clip(z / np.percentile(y, 97), 0, 1) ** (1 / 2.2)
    return float(-10 * np.log10(np.mean((show(x) - show(y)) ** 2)))


def images_figure(pics, M, i, best, out):
    k, W, gap, y = FRAMES[i], 430, 10, M[f"frame_{i}"].astype(np.float64)
    parts = (slice(150, 310), slice(150, 390)), (slice(300, 460), slice(20, 260))
    tiles = [(f"{s} sample{'s' if s > 1 else ''}, {t}", pics[n, s, k]) for s in (1, 4) for n, t in (("none", "as it is"), (best, "Reconstructor"))] + [("4 samples, OptiX denoiser", pics["optix", 4, k]), ("path traced, 8,192 samples", y)]
    h = round(W * 160 / 240)
    fig = Image.new("RGB", (len(tiles) * W + (len(tiles) - 1) * gap, 40 + W + len(parts) * (gap + h)), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate(tiles):
        im, at = shown(x, np.percentile(y, 97)), j * (W + gap)
        draw.text((at, 6), t, font=FONT(21, True), fill="black")
        fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (at, 40))
        for m, (a, b) in enumerate(parts):
            fig.paste(Image.fromarray(im[a, b]).resize((W, h), Image.NEAREST), (at, 40 + W + gap + m * (h + gap)))
    fig.save(out, optimize=True)


def errors_figure(pics, M, best, out):
    arms = [("none", 4, "4 samples, as it is"), (best, 4, "4 samples, Reconstructor"), ("optix", 4, "4 samples, OptiX denoiser"), (best, 1, "1 sample, Reconstructor")]
    fig, axes = plt.subplots(3, len(arms), figsize=(15, 11.7))
    for i, k in enumerate(FRAMES):
        y = M[f"frame_{i}"].astype(np.float64)
        for ax, (n, s, t) in zip(axes[i], arms):
            im = ax.imshow((pics[n, s, k].astype(np.float64) - y).mean(2) / y.mean(), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest")
            ax.set_title(f"frame {k}: {t}", fontsize=11), ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, .93, 1))
    fig.colorbar(im, cax=fig.add_axes((.94, .3, .012, .4))).set_label("image - path traced, of the image mean")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def turned_figure(z, best, out):
    """With the light and the objects turned: 4 samples as they are and by the Reconstructor, and the same state without noise; below, the differences from that."""
    cases = [k[:-len(", clean")] for k in z.files if k.endswith(", clean")]
    W, gap = 330, 8
    fig = Image.new("RGB", (3 * W + 2 * gap + 2 * (W + gap), len(cases) * (W + gap + 26)), "white")
    draw = ImageDraw.Draw(fig)
    curve = lambda x: np.where((x := np.clip(x.astype(np.float64), 0, 1)) <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
    for i, c in enumerate(cases):
        y, raw, got = (curve(z[f"{c}, {k}"]) for k in ("clean", "none, 4", f"{best}, 4"))
        light = lambda x: (255 * x + .5).astype(np.uint8)
        apart = lambda x: (255 * np.clip(.5 + 4 * (x - y), 0, 1) + .5).astype(np.uint8)
        for j, (t, im) in enumerate((("4 samples, as it is", light(raw)), ("4 samples, Reconstructor", light(got)), ("without noise", light(y)), ("as it is, difference x 4", apart(raw)), ("Reconstructor, difference x 4", apart(got)))):
            at = j * (W + gap), i * (W + gap + 26)
            draw.text((at[0], at[1] + 3), f"{c}: {t}" if not j else t, font=FONT(15, True), fill="black")
            fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (at[0], at[1] + 26))
    fig.save(out, optimize=True)


def film(z, movie, best, out):
    """The motion with 1 sample a pixel, as it is and by the Reconstructor, and path traced."""
    curve = lambda x: np.where((x := np.clip(x.astype(np.float64), 0, 1)) <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)
    pages = []
    for k in range(len(movie["traced"])):
        im = Image.new("RGB", (3 * 512 + 16, 512 + 28), "white")
        draw = ImageDraw.Draw(im)
        for j, (t, x) in enumerate((("1 sample a pixel, as it is", z["none, 1"][k]), ("1 sample a pixel, Reconstructor", z[f"{best}, 1"][k]), ("path traced, 1,024 samples", (255 * curve(movie["traced"][k]) + .5).astype(np.uint8)))):
            draw.text((j * 520, 3), t, font=FONT(17, True), fill="black")
            im.paste(Image.fromarray(x), (j * 520, 28))
        pages.append(im)
    pages[0].save(out, save_all=True, append_images=pages[1:], duration=83, loop=0, quality=88, method=4)


def chart(n, arms, out):
    """PSNR over the time of a whole frame: a line a way, a point for 1, 2 and 4 samples. (The three networks lie within 0.4 dB and 0.2 ms of each other: one of them is drawn, the others are in the tables.)"""
    fig, ax = plt.subplots(figsize=(11, 6))
    for a in arms:
        xs, ys = [n["frame"][a][str(s)] for s in SPPS], [n["images"][a][str(s)]["psnr"] for s in SPPS]
        ax.plot(xs, ys, color=COLOURS[a], linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=NAMES[a])
        for s, x, y in zip(SPPS, xs, ys):
            ax.annotate(f"{s} spp: {y:.1f} dB, {x:.1f} ms", (x, y), textcoords="offset points", xytext=(-8, 8) if a not in ("none", "optix") else (6, -17), ha="right" if a not in ("none", "optix") else "left", fontsize=9.5, color="#444444")
    ax.axvline(20, color="#b0b0b0", linewidth=1)
    ax.margins(x=.09, y=.14)
    ax.text(19.985, ax.get_ylim()[0] + .15, "20 ms", color="#6b6b6b", fontsize=9.5, va="bottom", ha="right")
    ax.set_xlabel("ms a whole frame, all five groups move, 512 x 512 (medians of 80 frames, nothing awaited inside)", color="#444444")
    ax.set_ylabel("PSNR, sRGB, white at 1, dB\n(mean of frames 0, 16, 32)", color="#444444")
    bare(ax), ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def page(n, figures, a, arms, best):
    pct = lambda x: f"{100 * x:.2f}"
    heads = [f"{NAMES[x]}" for x in arms]
    t = table(["whole frame, ms (medians of 80 frames, nothing awaited inside, the ways by turns)", *heads], [[f"{s} sample{'s' if s > 1 else ''} a pixel", *(f"{n['frame'][x][str(s)]:.1f}" for x in arms)] for s in SPPS])
    alone = table(["the step after the image by itself, ms", *heads[1:]], [[f"{s} sample{'s' if s > 1 else ''} a pixel", *(f"{n['alone'][x][str(s)]:.2f}" for x in arms[1:])] for s in SPPS])
    left = table(["left from image to image of what stands still, steps of 255 (rms, eight images)", *heads[:-1]], [[f"{s} sample{'s' if s > 1 else ''} a pixel", *(f"{n['eight'][x][str(s)]['flicker']:.2f}" for x in arms[:-1])] for s in SPPS])
    away = table(["4 samples against the same state without noise, PSNR, dB", *heads[:-1]], [[c, *(f"{v[f'{x}, 4']:.1f}" for x in arms[:-1])] for c, v in n["turned"].items()])
    rows = [("psnr", "PSNR, sRGB, white at 1, dB", lambda x: f"{x:.1f}"), ("psnr97", "PSNR, gamma 2.2, white at the 97th percentile, dB", lambda x: f"{x:.1f}"), ("median", "median pixel's error, % of the image mean", pct), ("l2", "relative L2 of the pixels, %", pct), ("light", "light of the image, %", pct)]
    err = "".join(table([f"{s} sample{'s' if s > 1 else ''} a pixel, mean of frames 0, 16, 32, one image each, against 8,192 path-traced samples", *heads], [[u, *(f(n["images"][x][str(s)][q]) for x in arms)] for q, u, f in rows]) for s in SPPS)
    pics = "".join(f'<figure><img src="{p.name}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
    f, q = n["frame"], n["images"]
    nets = "; ".join(f"{NAMES[k]}: {v['parameters']:,} parameters, {v['steps']:,} steps in {v['seconds'] / 60:.0f} minutes" for k, v in n["networks"].items())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL155: the Reconstructor on the Dining Room</title><style>{STYLE}</style></head><body>
<h1>WL155: the Reconstructor on the moving Dining Room</h1>
<p>2026-12-29, local RTX 5080, Dining Room, 512 x 512, canonical code (<code>coflo/</code>), commit {a.commit}. All settings: <code>small=0.04</code>, <code>clusters=True</code>, <code>sky="points"</code> (options, off by default, as in worklog 152). The Reconstructor is an option as well, off by default.</p>
<p><b>Result, runtime and image:</b> with 4 samples a pixel a frame takes {f[best]['4']:.1f} ms with the Reconstructor in place of {f['none']['4']:.1f}, and its image has {q[best]['4']['psnr']:.1f} dB in place of {q['none']['4']['psnr']:.1f};
with 1 sample {f[best]['1']:.1f} ms in place of {f['none']['1']:.1f}, and {q[best]['1']['psnr']:.1f} dB in place of {q['none']['1']['psnr']:.1f}.</p>
<p><b>Reuse of the learned Global factors:</b> not touched: the Reconstructor works on the finished image.</p>
<p>The weights of the Reconstructor were trained on this scene ({n['views']} views of our own renderer, the objects at random places, the camera moved about; {nets}), and hold for this scene alone. The three frames below were not among them. The OptiX denoiser is trained by its maker on other scenes;
its guides here are albedo and normals of 256 samples a pixel from Mitsuba, whose making is not in the times; its frame is ours plus the denoiser by itself.</p>
{t}{alone}{err}{left}
<p>The light and the objects turned (the angles were left out of the training):</p>
{away}{pics}
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "partition", "reference", "movie", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", default="")
    ap.add_argument("--best", default="folded")
    ap.add_argument("--networks", nargs="+", default=["folded", "full"])
    ap.add_argument("--views", type=int, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    M, load, R = np.load(a.reference), lambda name: json.loads((a.results / name).read_text()), a.results
    q, d, times, rows = np.load(R / "quality.npz"), np.load(R / "denoised.npz"), load("time.json"), load("quality.json")
    pics = {(n, s, k): q[f"{n}, {s}, {k}"] for n in ("none", *a.networks) for s in SPPS for k in FRAMES} | {("optix", s, k): d[f"{s} spp|{k}"] for s in SPPS for k in FRAMES}
    arms, n = ("none", *a.networks, "optix"), dict(views=a.views, images={}, eight={}, frame={}, alone={}, networks={}, turned=load("turned.json"))
    from equal import errors                                            # (experiments/coflo150b)
    for x in arms:
        n["images"][x] = {}
        for s in SPPS:
            e = []
            for i, k in enumerate(FRAMES):
                y, v = M[f"frame_{i}"].astype(np.float64), pics[x, s, k].astype(np.float64)
                e.append(dict(errors(v, y), psnr=srgb_psnr(v, y), psnr97=psnr97(v, y)))
            n["images"][x][str(s)] = {m: float(np.mean([r[m] for r in e])) for m in e[0]} | dict(each=[r["psnr"] for r in e])
        if x != "optix":
            n["eight"][x] = {str(s): {m: float(np.mean([r[m] for r in rows if r["net"] == x and r["spp"] == s])) for m in ("psnr", "psnr97", "median", "flicker")} for s in SPPS}
            n["frame"][x] = {str(r["spp"]): r["frame"] for r in times if r["net"] == x}
            n["alone"][x] = {str(r["spp"]): r.get("alone", 0.) for r in times if r["net"] == x}
    ms = load("denoise.json")["ms"]
    n["alone"]["optix"], n["frame"]["optix"] = {str(s): ms for s in SPPS}, {str(s): n["frame"]["none"][str(s)] + ms for s in SPPS}
    for x in a.networks:
        kept = torch.load(R / f"{x}.pt", map_location="cpu", weights_only=True)
        n["networks"][x] = dict(parameters=sum(v.numel() for v in kept["state"].values()), steps=kept["steps"], seconds=kept["seconds"], log=kept["log"][::8])
    figures = []

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    add("01_psnr_over_frame_time.png", "PSNR over the time of a whole frame, with 1, 2 and 4 samples a pixel (one image a frame, mean of frames 0, 16 and 32).", chart, n, ("none", a.best, "optix"))
    for i, k in enumerate(FRAMES):
        add(f"0{i + 2}_images_with_and_without_the_reconstructor_frame_{k}.png", f"Frame {k}: 1 and 4 samples as they are and with the Reconstructor ({NAMES[a.best].split(', ')[1]}), 4 samples with the OptiX denoiser, and path traced; below, two parts of each.", images_figure, pics, M, i, a.best)
    add("05_error_maps.png", "Images against path tracing (8,192 samples); one scale.", errors_figure, pics, M, a.best)
    add("06_light_and_objects_turned.png", "With the light and the objects turned, 4 samples a pixel, against the same state without noise (sRGB, white at 1).", turned_figure, np.load(R / "turned.npz"), a.best)
    add("07_motion_with_1_sample_with_and_without_the_reconstructor.webp", "The motion, 48 frames, with 1 sample a pixel as it is and with the Reconstructor, and path traced (a film where the page is open in a browser).", film, np.load(R / "film.npz"), np.load(a.movie), a.best)
    add("08_patch_partition_with_the_smallest_patches_flat.png", "The patches of all settings here (4,055), as in worklog 152: small=0.04 changes what the smallest patches hold, not where they lie; the Reconstructor changes nothing about them.", partition_figure, np.load(a.partition))
    (a.out / "numbers.json").write_text(json.dumps(n, indent=1))
    (a.out / "index.html").write_text(page(n, figures, a, arms, a.best), encoding="utf8")
    print_pdf(a.out / "index.html", a.out / "index.pdf")
    tests = (R / "tests.txt").read_text().strip() if (R / "tests.txt").is_file() else ""
    summary = dict(worklog=WORKLOG, commit=a.commit, date="2026-12-29", scene="Dining Room (Su et al. 2024)", machine="local RTX 5080", options='clusters=True, sky="points", small=0.04, reconstructor: all off by default',
                   frame_ms=n["frame"], psnr={x: {s: v["psnr"] for s, v in n["images"][x].items()} for x in arms}, tests=tests, status="development measurement, nothing adopted or closed")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    files, sha = sorted(p for p in a.out.iterdir() if p.name != "manifest.json"), lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [R / f for f in ("quality.npz", "quality.json", "time.json", "film.npz", "turned.npz", "turned.json", "denoised.npz", "denoise.json", *(f"{x}.pt" for x in a.networks))] + [a.partition, a.reference, a.movie]
    (a.out / "manifest.json").write_text(json.dumps(dict(worklog=WORKLOG, files={p.name: sha(p) for p in files}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
