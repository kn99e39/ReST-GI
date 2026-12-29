"""report151a.py: WL151A: the light of the sky from the points of the source state as the renderer's default: figures and reviewer package.

    python report151a.py --results results/sky_scenes --former results/coflo156/by_default --reference REF.npz --out evaluation/151A --commit abc

Reads small_rooms.npz (small_rooms.py), dining_none.npz and dining_points.npz (dining_light.py), by_default/ (experiments/coflo155a/default.py and experiments/coflo154a/lr3.py on the measured commit), the former default (--former:
quality_default, time_default, lr3_default) and by_default/tests.txt (all untracked)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import FONT, curve, package, sheet, table                 # noqa: E402

LOG = "docs/worklogs/151A_WORKLOG_THE_SKY_FROM_THE_POINTS_BY_DEFAULT.md"
ROOMS = {"test room, a map with a sun": "test room, a map with a sun", "test room, one colour": "test room, a sky of one colour", "devroom": "development room, one colour and a lamp"}
LIGHT = ("as it is", "light at 60", "light at 140", "light at 295")
S = lambda s: f"{s} sample{'s' if s > 1 else ''}"


def scores(one, y):
    """(PSNR as displayed, sRGB with white at 1; the share of the pixels whose mean displayed colour is more than 16 of 255 off, %), the mean over the images ``one``."""
    c = curve(y)
    return [float(np.mean(v)) for v in zip(*((-10 * np.log10(((curve(x) - c) ** 2).mean()), 100 * (np.abs(curve(x) - c).mean(-1) * 255 > 16).mean()) for x in one))]


def rows_of(rows, out, width=400):
    """rows of (title, picture), pictures of any shape, one width."""
    tiles = []
    for row in rows:
        pics = [(t, Image.fromarray((255 * np.clip(x, 0, 1) + .5).astype(np.uint8)).resize((width, round(width * x.shape[0] / x.shape[1])), Image.NEAREST if x.shape[1] <= width else Image.LANCZOS)) for t, x in row]
        fig = Image.new("RGB", (len(row) * (width + 8) - 8, pics[0][1].height + 32), "white")
        for k, (t, p) in enumerate(pics):
            ImageDraw.Draw(fig).text((k * (width + 8), 3), t, font=FONT(14, True), fill="black")
            fig.paste(p, (k * (width + 8), 24))
        tiles.append(fig)
    whole, y = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), "white"), 0
    for t in tiles:
        whole.paste(t, (0, y))
        y += t.height
    whole.save(out, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "former", "reference", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R, N, F, M, load = a.results, a.results / "by_default", a.former, np.load(a.reference), lambda p: json.loads(Path(p).read_text())
    rooms, light = np.load(R / "small_rooms.npz"), {w: np.load(R / f"dining_{w}.npz") for w in ("none", "points")}
    of = {n: {w: {s: rooms[f"{k}, {w}, {s}"].astype(np.float64) for s in ("1", "4", "many")} for w in light} for k, n in ROOMS.items()}
    of.update({f"Dining Room, {c}": {w: {s: d[f"{c}, {s}"].astype(np.float64) for s in ("1", "4", "many")} for w, d in light.items()} for c in LIGHT})
    other = {n: {**{f"{w}, {s}": scores(x[w][s], x["none"]["many"]) for w in light for s in ("1", "4")}, "1,024 samples, one against the other": scores([x["points"]["many"]], x["none"]["many"]), "light, %": float(100 * x["points"]["many"].mean() / x["none"]["many"].mean())}
             for n, x in of.items()}
    q = {w: {f"{arm}, {s}": float(np.mean([r["psnr"] for r in load(f / "quality_default.json") if r["arm"] == arm and r["spp"] == s])) for arm in ("as_it_is", "by_default") for s in (1, 2, 4)} for w, f in dict(before=F, now=N).items()}
    ms = {w: {f"{r['arm']}, {r['spp']}": r["frame"] for r in load(f / "time_default.json")} for w, f in dict(before=F, now=N).items()}
    gb = {w: max(r["memory_gb"] for r in load(f / "time_default.json")) for w, f in dict(before=F, now=N).items()}
    lr3 = dict(before=load(F / "lr3_default.json"), now=load(N / "lr3.json"))
    Q, figures = {w: np.load(f / "quality_default.npz") for w, f in dict(before=F, now=N).items()}, []

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    add("01_the_renderer_as_it_is_by_default_before_and_now.png", "Frame 0 of the Dining Room as the renderer draws it when nothing is asked of it, with the Reconstructor: before (one light sample for every emitter) and now (the sky from the points of the source state); right, path traced.", sheet,
        [[(f"{S(s)}, {t}", curve(Q[k][f"by_default, {s}, 0"])) for k, t in (("before", "before"), ("now", "now"))] + [("path traced, 8,192 samples", curve(M["frame_0"]))] for s in (1, 4)], 440)
    add("02_other_scenes_and_other_light_at_one_sample.png", "One sample a pixel, without the Reconstructor, in other scenes and with the environment of the Dining Room turned: before, now, and 1,024 samples of the way before.", rows_of,
        [[(f"{n}: before", curve(x["none"]["1"][0])), ("now", curve(x["points"]["1"][0])), ("1,024 samples", curve(x["none"]["many"]))] for n, x in of.items() if not n.endswith("as it is")])
    t = table(["Dining Room, nothing asked of the renderer, with the Reconstructor", "before", "now"],
              [[f"ms a frame, {S(s)}", *(f"{ms[w][f'by_default, {s}']:.1f}" for w in ms)] for s in (1, 2, 4)] + [[f"PSNR, sRGB, white at 1, {S(s)}, dB", *(f"{q[w][f'by_default, {s}']:.2f}" for w in q)] for s in (1, 2, 4)]
              + [[f"PSNR without the Reconstructor, {S(s)}, dB", *(f"{q[w][f'as_it_is, {s}']:.2f}" for w in q)] for s in (1, 2, 4)] + [["device memory, GB", *(f"{gb[w]:.1f}" for w in gb)]])
    t += table(["without the Reconstructor, against 1,024 samples of the way before: dB (pixels visibly off, %)", "1 sample, before", "1 sample, now", "4 samples, before", "4 samples, now", "1,024 samples, now", "light, %"],
               [[n, *(f"{x[k][0]:.1f} ({x[k][1]:.1f})" for k in ("none, 1", "points, 1", "none, 4", "points, 4")), "{:.1f} ({:.2f})".format(*x["1,024 samples, one against the other"]), f"{x['light, %']:.2f}"] for n, x in other.items()])
    intro = f"""<p>2026-12-29, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}. By the owner's decision of 2026-12-29 the light of the sky comes from the points of the source state by default (worklog 151), wherever the scene has an environment and the kernels trace it; elsewhere the camera asks every emitter as before.</p>
<p><b>Result, image and runtime:</b> a frame of the moving Dining Room of which nothing is asked has {q['now']['by_default, 4']:.2f} dB at 4 samples in place of {q['before']['by_default, 4']:.2f}, in {ms['now']['by_default, 4']:.1f} ms in place of {ms['before']['by_default, 4']:.1f}.</p>
<p><b>Reuse of the learned Global factors:</b> not touched.</p>"""
    tests = (N / "tests.txt").read_text().strip()
    package(a.out, LOG, "WL151A: the sky from the points by default", intro, t, figures, dict(decision="owner, 2026-12-29", frame_ms=ms, psnr=q, memory_gb=gb, other_scenes=other, lr3=lr3, tests=tests),
            [R / "small_rooms.npz"] + [R / f"dining_{w}.npz" for w in light] + [f / n for f in (F, N) for n in ("quality_default.npz", "time_default.json")] + [F / "lr3_default.npz", N / "lr3.npz", a.reference], a.commit)


if __name__ == "__main__":
    main()
