"""report153.py: WL153: figures and reviewer package of the Dining Room's curved surfaces before and now: near views with the patches, one sample a pixel, error maps, the jumps at the borders of patches, frame times.

    python report153.py --results results/coflo153/final --movie results/coflo150/movie.npz --reference REF.npz --out evaluation/153 [--commit HASH]

Reads what curved.py wrote (untracked): quality_{small,exact}.npz/.json, near_{small,exact}.npz, time_{small,exact}.json, tests.txt. Writes the figures, numbers.json, index.html, index.pdf, summary.json and manifest.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145"), str(HERE)]
from report import COLOURS, STAGES                                      # noqa: E402  (experiments/coflo150)
from report146h_chain_records import STYLE, plt, print_pdf, table       # noqa: E402
from report148a_host_work import bare                                   # noqa: E402

WORKLOG = "docs/worklogs/153_WORKLOG_CURVED_SURFACES_WITHOUT_THEIR_PATCHES.md"
ARMS = {"small": "smallest patches flat", "exact": "as it is"}
WAYS = ("before", "now")
SCALE = .25                                                             # of the image mean: the error maps
FONT = lambda size, bold=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


def shown(x, white, gain=1.):
    return (np.clip(x.astype(np.float64) * gain / white, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)


def outlined(im, patch):
    edge = np.zeros(patch.shape, bool)
    edge[1:] |= patch[1:] != patch[:-1]
    edge[:, 1:] |= patch[:, 1:] != patch[:, :-1]
    im = im.copy()
    im[edge] = (255, 60, 60)
    return im


def near_figure(z, white, views, out):
    """Every view: the image with the outlines of the patches, before, now, path traced; below it the light of the state alone (H), doubled, and what is wanted of it."""
    N, gap = 320, 8
    fig = Image.new("RGB", (4 * N + 3 * gap, len(views) * (2 * N + 2 * gap + 26)), "white")
    draw, top = ImageDraw.Draw(fig), 0
    for v in views:
        whole = lambda way: sum(z[f"{v}: {way}, {q}"].astype(np.float64) for q in ("EMIT", "L1", "H"))
        direct, y = whole("before") - z[f"{v}: before, H"], z[f"{v}: path traced"].astype(np.float64)
        rows = [[outlined(shown(whole("before"), white), z[f"{v}: patches"]), shown(whole("before"), white), shown(whole("now"), white), shown(y, white)],
                [outlined(shown(z[f"{v}: before, H"], white, 2), z[f"{v}: patches"]), shown(z[f"{v}: before, H"], white, 2), shown(z[f"{v}: now, H"], white, 2), shown(y - direct, white, 2)]]
        for j, t in enumerate((f"{v}: the patches", "before", "now", "path traced, 768 samples")):
            draw.text((j * (N + gap) + 2, top + 1), t, font=FONT(17, True), fill="black")
        for i, row in enumerate(rows):
            for j, im in enumerate(row):
                fig.paste(Image.fromarray(im), (j * (N + gap), top + 26 + i * (N + gap)))
        top += 2 * N + 2 * gap + 26
    fig.save(out, optimize=True)


def one_sample_figure(q, movie, k, out):
    y, W, gap = movie[k], 620, 12
    crops = ((slice(150, 310), slice(150, 390)),)
    fig = Image.new("RGB", (3 * W + 2 * gap, 44 + W + gap + round(W * 160 / 240)), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate((("before, 1 sample", q[f"before {k}, one sample"]), ("now, 1 sample", q[f"now {k}, one sample"]), ("path traced, 1,024 samples", y))):
        im, at = shown(x, np.percentile(y, 97)), j * (W + gap)
        draw.text((at, 6), t, font=FONT(26, True), fill="black")
        fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (at, 44))
        a, b = crops[0]
        fig.paste(Image.fromarray(im[a, b]).resize((W, round(W * 160 / 240)), Image.NEAREST), (at, 44 + W + gap))
    fig.save(out, optimize=True)


def side_chairs_figure(q, M, out):
    """The two chairs at the sides of the table in frame 0, without noise, brightened: before, now, path traced."""
    y, W = M["frame_0"].astype(np.float64), 420
    fig = Image.new("RGB", (3 * W + 16, 2 * (W + 34)), "white")
    draw = ImageDraw.Draw(fig)
    for i, (n, (a, b)) in enumerate({"left chair": (slice(275, 345), slice(90, 160)), "right chair": (slice(275, 345), slice(355, 425))}.items()):
        for j, (t, x) in enumerate((("before", q["before 0"]), ("now", q["now 0"]), ("path traced, 8,192 samples", y))):
            draw.text((j * (W + 8) + 2, i * (W + 34) + 3), f"{n}: {t}", font=FONT(18, True), fill="black")
            fig.paste(Image.fromarray(shown(x, np.percentile(y, 97), 1.6)[a, b]).resize((W, W), Image.NEAREST), (j * (W + 8), i * (W + 34) + 30))
    fig.save(out, optimize=True)


def errors_figure(q, M, out):
    frames = (0, 16, 32)
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.7))
    for i, k in enumerate(frames):
        y = M[f"frame_{i}"].astype(np.float64)
        a, b = (q[f"{w} {k}"].astype(np.float64) for w in WAYS)
        axes[i, 0].imshow(shown(b, np.percentile(y, 97)), interpolation="nearest")
        axes[i, 0].set_title(f"frame {k}: now, without noise", fontsize=11)
        for ax, d, t in zip(axes[i, 1:], (a - y, b - y, b - a), ("before - path traced", "now - path traced", "now - before")):
            im = ax.imshow(d.mean(2) / y.mean(), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest")
            ax.set_title(t, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, .93, 1))
    fig.colorbar(im, cax=fig.add_axes((.94, .3, .012, .4))).set_label("difference, of the image mean")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def jumps_figure(n, out):
    kinds = list(n["jumps"]["small"]["before"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
    for ax, arm in zip(axes, ARMS):
        for j, (w, c) in enumerate(zip(WAYS, ("#9a9a9a", "#257de0"))):
            v = [100 * n["jumps"][arm][w][k] for k in kinds]
            bars = ax.bar(np.arange(len(kinds)) + (j - .5) * .38, v, .36, color=c, label=w)
            for b, x in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, x, f"{x:.1f}", ha="center", va="bottom", fontsize=10, color="#191919")
        ax.set_xticks(range(len(kinds)), kinds, fontsize=11), ax.set_title(ARMS[arm], fontsize=11.5, loc="left")
        bare(ax)
        ax.spines["bottom"].set_visible(True)
    axes[0].set_ylabel("jump of the state's light, % of the image mean", color="#444444")
    axes[0].legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def stages_figure(n, out):
    fig, ax = plt.subplots(figsize=(15, 5.2))
    rows = [(f"{ARMS[a]}\n{w}", n["time"][a][w]["median"]) for a in ARMS for w in WAYS]
    top, names = max(m["total"] for _, m in rows), [s for s in STAGES if s not in ("edit", "trace", "read")]
    for j, (name, m) in enumerate(rows):
        x, y = 0., j + (.25 if j > 1 else 0)
        for s, t, v, c in [("edit", "moving the meshes", m["edit"], "#c9c9c9")] + [(s, STAGES[s], m.get(s, 0.), COLOURS[s]) for s in names if m.get(s)] + [("image", "camera pass and state read", m["image"], "#7a5195")]:
            ax.barh(y, v, .7, left=x, color=c, edgecolor="white", linewidth=1, label=t if j == 0 else None)
            if v > .02 * top:
                ax.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color="white" if s in ("update", "chains", "generator", "read", "image") else "#191919")
            x += v
        ax.text(max(x, m["total"]) + .008 * top, y, f"{m['total']:.1f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks([j + (.25 if j > 1 else 0) for j in range(4)], [name for name, _ in rows], fontsize=11)
    ax.set_ylim(3.75, -.6), ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("ms a frame, all five groups move, 512 x 512, 1 sample (medians, each stage awaited)", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .87))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def page(n, figures, commit):
    pct = lambda x, d=2: f"{100 * x:.{d}f}"
    err = table(["Without noise, mean of frames 0, 16, 32 against 8,192 path-traced samples (%)", *(f"{ARMS[a]}: {w}" for a in ARMS for w in WAYS)],
                [[t, *(pct(n["errors"][a][w][q]) for a in ARMS for w in WAYS)] for q, t in (("median", "median pixel's error, of the image mean"), ("blocks", "relative L2 of 8 x 8 blocks"), ("l2", "relative L2 of the pixels"), ("light", "light of the image"))])
    jump = table(["Jump of the state's light from pixel to pixel across a border of two patches, root mean square (% of the image mean)", *(f"{ARMS[a]}: {w}" for a in ARMS for w in WAYS)],
                 [[k, *(pct(n["jumps"][a][w][k], 1) for a in ARMS for w in WAYS)] for k in n["jumps"]["small"]["before"]])
    ms = table(["ms a frame, medians", *(f"{ARMS[a]}: {w}" for a in ARMS for w in WAYS)],
               [[f"<b>{t}</b>" if q == "total" else t, *(f"{n['time'][a][w]['median'].get(q, 0.):.1f}" for a in ARMS for w in WAYS)] for q, t in (("total", "whole frame"), ("update", "link update"), ("coupling", "coupling"), ("assemble", "joins of the read state"))])
    text = {"01": "The two lamps from the camera's eye, four times enlarged: the image with the outlines of the patches, before, now and path traced; below, the light of the state alone, doubled, and what path tracing leaves for it (its image less the camera's own direct light).",
            "02": "The same of the jug with the teapot, and of two chairs.", "03": "The chairs at the two sides of the table at frame 0, without noise, brightened by 1.6 and enlarged six times.", "04": "One sample a pixel at frame 12, whole and a part of it enlarged.",
            "05": "The images without noise against path tracing, on one scale.", "06": "How much the light of the state jumps where one patch ends and the next one begins, beyond how it changes inside of them.", "07": "Where the time of a frame goes."}
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL153: curved surfaces without their patches</title>", STYLE, "</head><body>", "<h1>WL153: curved surfaces without their patches (development)</h1>",
         f"<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>{'' if commit is None else f', commit {commit}'}); ten files of the training and of the Dr.Jit camera are the uncommitted development code of worklog 140A, unchanged. "
         f"No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>.</p>", n["said"], err, jump, ms, f"<p>{n['tests']}</p>"]
    return "\n".join(h + [f"<figure><img src='{f}'><figcaption><b>{f}</b>. {text[f[:2]]}</figcaption></figure>" for f in figures] + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "movie", "reference", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--date", default="2026-12-28")
    a = ap.parse_args()
    run, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    movie, M, q, z = np.load(a.movie)["traced"], np.load(a.reference), np.load(run / "quality_small.npz"), np.load(run / "near_small.npz")
    rows = {arm: json.loads((run / f"quality_{arm}.json").read_text(encoding="utf8")) for arm in ARMS}
    mean = lambda x: float(np.mean(x))
    n = dict(errors={arm: {w: {k: mean([e[k] for e in rows[arm][w]]) for k in ("median", "blocks", "l2", "light")} for w in WAYS} for arm in ARMS},
             jumps={arm: {w: {k: float(np.sqrt(np.mean([e["jumps"][k]["rms"] ** 2 for e in rows[arm][w]]))) for k in rows[arm]["before"][0]["jumps"]} for w in WAYS} for arm in ARMS},
             pairs={k: v["pairs"] for k, v in rows["small"]["before"][0]["jumps"].items()}, time={arm: json.loads((run / f"time_{arm}.json").read_text(encoding="utf8")) for arm in ARMS},
             tests=(run / "tests.txt").read_text(encoding="utf8").strip(), said=(run / "said.html").read_text(encoding="utf8"))
    figures = ["01_lamps_patches_before_now_path_traced.png", "02_jug_and_chairs_patches_before_now_path_traced.png", "03_chairs_at_the_sides_before_now_path_traced.png", "04_one_sample_before_vs_now_vs_reference_frame_12.png",
               "05_error_maps_without_noise_before_and_now.png", "06_jump_of_the_light_at_patch_borders_before_vs_now.png", "07_frame_time_by_stage_before_vs_now.png"]
    white = np.percentile(movie[0], 97)
    near_figure(z, white, ("left lamp", "right lamp"), out / figures[0])
    near_figure(z, white, ("jug and teapot", "chairs"), out / figures[1])
    side_chairs_figure(q, M, out / figures[2])
    one_sample_figure(q, movie, 12, out / figures[3])
    errors_figure(q, M, out / figures[4])
    jumps_figure(n, out / figures[5])
    stages_figure(n, out / figures[6])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(worklog=WORKLOG, date=a.date, commit=a.commit, status="development; no protocol was frozen and no verdict is given", machine="local PC, RTX 5080", **{k: n[k] for k in ("errors", "jumps")}, frame_ms={arm: {w: n["time"][arm][w]["median"]["total"] for w in WAYS} for arm in ARMS})
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.json")
    (out / "manifest.json").write_text(json.dumps(dict(worklog=WORKLOG, date=a.date, source=str(run).replace("\\", "/"), files={p.name: dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size) for p in files}), indent=1), encoding="utf8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
