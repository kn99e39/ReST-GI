"""WL151: figures, video and reviewer package of the Dining Room at one sample a pixel, the sky's direct light by the camera's light sample and from the points of the source state.

    python report151.py --results results/coflo151 --movie results/coflo150/movie.npz --out evaluation/151 [--commit HASH]

Reads what frames.py and one_sample.py wrote (untracked; results/one_ray_a_build: the same with maps of one ray a point, made anew at every build), writes the figures, the video as a GIF, numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the page comes
from numbers.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145")]
from report import COLOURS, STAGES                                      # noqa: E402  (experiments/coflo150)
from report146h_chain_records import STYLE, plt, print_pdf, table       # noqa: E402
from report148a_host_work import bare                                   # noqa: E402

WORKLOG = "docs/worklogs/151_WORKLOG_THE_SKY_FROM_THE_POINTS_OF_THE_SOURCE_STATE.md"
ARMS = {"small": "smallest patches flat", "exact": "as it is"}
WAYS = {"camera": "before: camera's light sample", "points": "now: sun by rays, sky from the points"}
SHOWN = {"path": "path tracer, 1 sample", "camera": "first hit before, 1 sample", "points": "first hit now, 1 sample"}
SCALE = .25                                                             # of the image mean: the error maps
DARK = ("update", "chains", "generator", "read")
FONT = lambda size, bold=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


def shown(x, reference):
    return (np.clip(x.astype(np.float64) / np.percentile(reference.astype(np.float64), 97), 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)


def images_figure(z, movie, k, out):
    """One frame: the images of one sample and the reference, whole and two parts of them enlarged."""
    y, W, gap, crops = movie[k], 620, 12, ((slice(96, 326), slice(20, 440)), (slice(255, 355), slice(120, 390)))
    columns = [(t, z[name][k]) for name, t in SHOWN.items()] + [("path traced, 1,024 samples", y)]
    heights = [W, *(round(W * (a.stop - a.start) / (b.stop - b.start)) for a, b in crops)]
    fig = Image.new("RGB", (4 * W + 3 * gap, 44 + sum(heights) + 2 * gap), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate(columns):
        at, top = j * (W + gap), 44
        draw.text((at, 6), t, font=FONT(26, True), fill="black")
        for (a, b), h, how in zip(((slice(None), slice(None)), *crops), heights, (Image.LANCZOS, Image.NEAREST, Image.NEAREST)):
            fig.paste(Image.fromarray(shown(x, y)[a, b]).resize((W, h), how), (at, top))
            top += h + gap
    fig.save(out, optimize=True)


def errors_figure(z, movie, out):
    """What is left without noise: the images of 1,024 samples of both ways less the reference, on one scale, and one less the other."""
    more = z["more"]
    fig, axes = plt.subplots(len(more), 4, figsize=(15, 3.9 * len(more)))
    for i, k in enumerate(more):
        y = movie[k].astype(np.float64)
        a, b = (z[f"{w}, without noise"][i].astype(np.float64) for w in WAYS)
        axes[i, 0].imshow(shown(b, y), interpolation="nearest")
        axes[i, 0].set_title(f"frame {k}: now, 1,024 samples", fontsize=11)
        for ax, d, t in zip(axes[i, 1:], (a - y, b - y, b - a), ("before - path traced", "now - path traced", "now - before")):
            im = ax.imshow(d.mean(2) / y.mean(), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest")
            ax.set_title(t, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, .93, 1))
    bar = fig.colorbar(im, cax=fig.add_axes((.94, .3, .012, .4)))
    bar.set_label("difference, of the image mean")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def walls_figure(z, first, movie, k, out):
    """Walls without sun, brightened: the maps of one ray a build, the light past the standing shapes kept, path tracing."""
    y, W, i = movie[k].astype(np.float64), 620, list(z["more"]).index(k)
    crops = {"left wall": (slice(0, 170), slice(0, 150)), "back wall, right of the painting": (slice(100, 270), slice(300, 450))}
    columns = (("first hit before, 1,024 samples", z["camera, without noise"][i]), ("maps of one ray a build", first["points, without noise"][i]), ("now: light past what stands kept", z["points, without noise"][i]), ("path traced, 1,024 samples", y))
    H = round(W * 170 / 150)
    fig = Image.new("RGB", (4 * W + 36, 2 * (H + 12) + 44), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate(columns):
        draw.text((j * (W + 12), 6), t, font=FONT(26, True), fill="black")
        for r, (a, b) in enumerate(crops.values()):
            im = (np.clip(x.astype(np.float64) / (np.percentile(y, 97) / 3), 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)[a, b]
            fig.paste(Image.fromarray(im).resize((W, H), Image.NEAREST), (j * (W + 12), 44 + r * (H + 12)))
    fig.save(out, optimize=True)


def visible_chart(n, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    colours = {"path": "#444444", "camera": "#9a9a9a", "points": "#257de0"}
    for ax, q, name in zip(axes, ("visible", "median"), ("pixels visibly off (%)", "median pixel's error (% of the image mean)")):
        for w, t in SHOWN.items():
            v = [100 * r[w][q] for r in n["one_sample"]["small"]["rows"]]
            ax.plot(range(48), v, color=colours[w], linewidth=2, label=t)
            ax.annotate(f"{np.median(v):.1f}", (47, v[-1]), xytext=(6, -3), textcoords="offset points", fontsize=10.5, color="#191919")
        ax.set_ylim(0, None), ax.set_xlim(0, 51), ax.set_xlabel("frame of the motion (at the right: median of the 48 frames)", color="#444444"), ax.set_title(name, fontsize=11.5, loc="left")
        ax.grid(axis="y", color="#e6e6e6")
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def stages_chart(n, out):
    fig, ax = plt.subplots(figsize=(15, 5.2))
    rows = [(f"{ARMS[a]}\n{t.split(':')[0]}", n["frames"][a]["ways"][w]["median"]) for a in ARMS for w, t in WAYS.items()]
    top, names = max(m["total"] for _, m in rows), [s for s in STAGES if s not in ("edit", "trace", "read")]
    for j, (name, m) in enumerate(rows):
        x, y = 0., j + (.25 if j > 1 else 0)
        parts = [("edit", "moving the meshes", m["edit"], "#c9c9c9")] + [(s, STAGES[s], m.get(s, 0.), COLOURS[s]) for s in names if m.get(s)] + [("image", "camera pass and state read", m["image"], "#7a5195")]
        for s, t, v, c in parts:
            ax.barh(y, v, .7, left=x, color=c, edgecolor="white", linewidth=1, label=t if j == 0 else None)
            if v > .02 * top:
                ax.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color="white" if s in (*DARK, "image") else "#191919")
            x += v
        ax.text(max(x, m["total"]) + .008 * top, y, f"{m['total']:.1f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks([j + (.25 if j > 1 else 0) for j in range(4)], [name for name, _ in rows], fontsize=11)
    ax.set_ylim(3.75, -.6), ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("ms a frame, all five groups move, 512 x 512, 1 sample (medians)", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .87))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def video(z, movie, out, step=2):
    a, b, W = slice(84, 404), slice(70, 454), 384
    frames = []
    for k in range(0, 48, step):
        im = Image.new("RGB", (3 * W + 16, 320 + 30), "white")
        draw = ImageDraw.Draw(im)
        for j, (name, t) in enumerate(SHOWN.items()):
            draw.text((j * (W + 8), 4), t, font=FONT(17, True), fill="black")
            im.paste(Image.fromarray(shown(z[name][k], movie[k])[a, b]), (j * (W + 8), 30))
        frames.append(im.quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=120, loop=0)


def page(n, figures, commit):
    M, F = {a: n["one_sample"][a]["medians"] for a in ARMS}, n["frames"]
    pct = lambda x, form="{:.1f}": form.format(100 * x)
    ms = table(["ms a frame, median", *(f"{ARMS[a]}: {t}" for a in ARMS for t in ("before", "now"))], [
        [f"<b>{t}</b>" if q == "total" else t, *(f"{F[a]['ways'][w]['median'].get(q, 0.):.1f}" for a in ARMS for w in WAYS)] for q, t in (
            ("total", "whole frame"), ("source", "source light (with the maps of the sky)"), ("image", "image: camera pass and state read"), ("coupling", "coupling"), ("update", "link update"))])
    rows = (("visible", "pixels visibly off (%)", "{:.1f}"), ("median", "median pixel's error (% of the image mean)", "{:.2f}"), ("rms", "root mean square error (%)", "{:.0f}"), ("blocks", "relative L2 of 8 x 8 blocks (%)", "{:.1f}"), ("light", "light (%)", "{:+.2f}"))
    one = table(["One sample a pixel, 48 frames against 1,024 path-traced samples (medians)", "path tracer", *(f"{ARMS[a]}: {t}" for a in ARMS for t in ("before", "now")), f"path tracer, {n['one_sample']['small']['equal']} samples (4 frames)"], [
        [t, pct(M["small"]["path"][q], form), *(pct(M[a][w][q], form) for a in ARMS for w in WAYS), pct(M["small"]["path, equal time"][q], form)] for q, t, form in rows])
    clean = table(["The same without noise (1,024 samples, 4 frames)", *(f"{ARMS[a]}: {t}" for a in ARMS for t in ("before", "now"))], [[t, *(pct(M[a][f"{w}, without noise"][q], form) for a in ARMS for w in WAYS)] for q, t, form in rows])
    (s, e), g = (F[a]["ways"] for a in ARMS), F["small"]["gathering"]
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL151: the sky from the points of the source state</title>", STYLE, "</head><body>",
         "<h1>WL151: one sample a pixel, the sky from the points of the source state (development)</h1>",
         f"<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>{'' if commit is None else f', commit {commit}'}); ten files of the training and of the Dr.Jit camera are the uncommitted development code of worklog 140A. "
         f"An option of the renderer (<code>sky=\"points\"</code>), off by default. No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>.</p>",
         f"<p><b>Result.</b> At one sample a pixel {pct(M['small']['camera']['visible'])} % of the pixels were visibly off (more than 16 of 255 as displayed), <b>now {pct(M['small']['points']['visible'])} %</b>; Mitsuba's path tracer: {pct(M['small']['path']['visible'])} % with one sample and "
         f"{pct(M['small']['path, equal time']['visible'])} % with {n['one_sample']['small']['equal']}, which take it about the time of our frame. The frame takes {s['points']['median']['total']:.1f} ms in place of {s['camera']['median']['total']:.1f} with the smallest patches flat and "
         f"{e['points']['median']['total']:.1f} in place of {e['camera']['median']['total']:.1f} as it is.</p>",
         "<h2>What changed</h2>",
         "<ul><li><b>Where the noise was.</b> Of the squared noise of an image of one sample 98 % came from the direct light at the first hit: one light sample asked an environment that sends two thirds of its light from a hundred-thousandth of the sphere (the sun) and the rest from a sky of which a point "
         "in the room sees a few hundredths. The indirect light, read from the state, had a thousandth of the noise.</li>"
         "<li><b>Now</b> the camera's light samples ask the sun alone (four rays a read point), and the diffuse light of the sky is read from a map of every patch: what the 36 x 36 points find at which the source state asks the light anyway. Their rays go where the patch sees the sky. What a glossy surface mirrors of "
         "the sky is found by the direction that is drawn from its material, as before.</li>"
         "<li><b>No blotches.</b> A map of one ray a point has noise of some percent, which shows as blotches and as steps between patches on walls without sun (figure 04, second column). Light adds up: what arrives now is what arrives past the shapes that stand, less what the "
         "moving shapes take of it, ray by ray. The first part is gathered over 64 builds, for the source state as for the maps; the second, small where the moving shapes are as seen from the patch, is asked at every build.</li>"
         "<li><b>What it costs.</b> The maps are smoothed: an error that more samples do not take away (second table and error maps). Points behind a wall or under an object are left out of the maps.</li></ul>",
         "<h2>One sample a pixel</h2>", one, clean, "<h2>Frame time while the objects move, one sample a pixel</h2>", ms,
         f"<p>The table has the frames after the light past the standing shapes has been gathered. When a shape moves that never moved before, the gathering starts anew: the source stage of that build takes {g[0]['source']:.0f} ms, and that of the "
         f"{len(g) - 1} builds after it {np.median([b['source'] for b in g[1:]]):.0f} ms in place of {s['points']['median']['source']:.0f} (smallest patches flat).</p>", f"<p>{n['tests']}</p>"]
    text = {"01": "One sample a pixel at frame 12: whole images and two parts enlarged.", "02": "The same at frame 36.", "03": "The images without noise against path tracing (1,024 samples), on one scale, and the two ways against each other.",
            "04": "Walls without direct sun at frame 12, brightened three times, without noise of the camera.", "05": "Frame by frame: the pixels that are visibly off, and the median pixel's error.", "06": "Where the time of a frame goes.",
            "07": "The motion at one sample a pixel (a part of the image, 24 of the 48 frames)."}
    return "\n".join(h + [f"<figure><img src='{f}'><figcaption><b>{f}</b>. {text[f[:2]]}</figcaption></figure>" for f in figures] + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "movie", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--date", default="2026-12-28")
    a = ap.parse_args()
    run, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    movie, z, first = np.load(a.movie)["traced"], np.load(run / "one_sample_small.npz"), np.load(run / "one_ray_a_build" / "one_sample_small.npz")
    n = dict(frames={arm: json.loads((run / f"frames_{arm}.json").read_text(encoding="utf8")) for arm in ARMS}, one_sample={arm: json.loads((run / f"one_sample_{arm}.json").read_text(encoding="utf8")) for arm in ARMS},
             tests=(run / "tests.txt").read_text(encoding="utf8").strip())
    figures = ["01_one_sample_path_tracer_vs_before_vs_now_vs_reference_frame_12.png", "02_one_sample_path_tracer_vs_before_vs_now_vs_reference_frame_36.png", "03_without_noise_before_and_now_error_maps_against_path_tracing.png",
               "04_walls_brightened_before_vs_one_ray_a_build_vs_now_vs_reference.png", "05_pixels_visibly_off_and_median_error_frame_by_frame.png", "06_frame_time_by_stage_before_vs_now.png",
               "07_motion_at_one_sample_path_tracer_beside_before_beside_now.gif"]
    images_figure(z, movie, 12, out / figures[0])
    images_figure(z, movie, 36, out / figures[1])
    errors_figure(z, movie, out / figures[2])
    walls_figure(z, first, movie, 12, out / figures[3])
    visible_chart(n, out / figures[4])
    stages_chart(n, out / figures[5])
    video(z, movie, out / figures[6])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date=a.date, machine="local RTX 5080", figures=figures,
                   one_sample={arm: v["medians"] for arm, v in n["one_sample"].items()}, frame_ms={arm: {w: x["median"] for w, x in v["ways"].items()} for arm, v in n["frames"].items()}, tests=n["tests"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date=a.date, machine="local RTX 5080", code=f"canonical coflo/: commit {a.commit}, with ten uncommitted files of worklog 140A (results/coflo150/overlay_sha256.txt)",
                    sources="results/coflo151/ and results/coflo150/movie.npz (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * SCALE:.0f} % of each frame's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print(json.dumps(summary["one_sample"]["small"], indent=1))


if __name__ == "__main__":
    main()
