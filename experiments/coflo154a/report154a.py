"""report154a.py: WL154A: figures and reviewer package: the light beside things that stand on a wall or hang there, before and after.

    python report154a.py --results results/lr3_bands/final --reference REF.npz --partition PICTURE.npz --lr3-partition 140B.png --out evaluation/154A --commits abc def

Reads lr3_{before,after}.npz/.json (lr3.py), dining_{before,after}.npz/.json and time_{before,after}.json (experiments/coflo152/frame.py), reconstructed_* and rtime_* (experiments/coflo155/apply.py) and tests.txt (all untracked). Writes the figures,
numbers.json, index.html, index.pdf, summary.json and manifest.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo152"), str(HERE.parent / "coflo154"), str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145"), str(HERE)]
from report152 import partition_figure, srgb_psnr                       # noqa: E402  (experiments/coflo152)
from report154 import FONT, STYLE, plt, print_pdf, shown, table         # noqa: E402  (experiments/coflo154)

WORKLOG = "docs/worklogs/154A_WORKLOG_LIGHT_BESIDE_THINGS_ON_A_WALL.md"
SIDES, FRAMES = {"before": "before", "after": "after"}, (0, 16, 32)


def apart(d, scale):
    e = np.clip(d / scale, -1, 1)
    return (255 * np.stack([1 - np.maximum(-e, 0), 1 - np.abs(e), 1 - np.maximum(e, 0)], 2)).astype(np.uint8)


def smooth(x):
    return sum(np.roll(np.roll(x, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9


def pair_figure(images, y, scale, title, out, crop=None, smoothed=False):
    """Before, after and path traced; below, the differences from path tracing on one scale. crop: rows and columns, enlarged."""
    white, at, W, gap = np.percentile(y, 98), crop or (slice(None), slice(None)), 640, 10
    cut = lambda im: Image.fromarray(im[at]).resize((W, round(W * im[at].shape[0] / im[at].shape[1])), Image.NEAREST if crop else Image.LANCZOS)
    top = [(f"{title}: {s}", cut(shown(x, white))) for s, x in images.items()] + [("path traced", cut(shown(y, white)))]
    f = smooth if smoothed else lambda v: v
    low = [(f"{s} - path traced (+-{100 * scale:.0f} % of the image mean)", cut(apart(f((x - y).mean(2)) / y.mean(), scale))) for s, x in images.items()]
    h = top[0][1].size[1]
    fig = Image.new("RGB", (3 * W + 2 * gap, 2 * (h + 30) + gap), "white")
    draw = ImageDraw.Draw(fig)
    for r, row in enumerate((top, low)):
        for c, (t, im) in enumerate(row):
            draw.text((c * (W + gap), r * (h + 30 + gap) + 3), t, font=FONT(19, True), fill="black")
            fig.paste(im, (c * (W + gap), r * (h + 30 + gap) + 30))
    fig.save(out, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "reference", "partition", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--lr3-partition", required=True, type=Path)
    ap.add_argument("--commits", nargs=2, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R, load, M = a.results, lambda name: json.loads((a.results / name).read_text()), np.load(a.reference)
    lr3, room, seen = ({s: np.load(R / f"{n}_{s}.npz") for s in SIDES} for n in ("lr3", "dining", "reconstructed"))
    y, refs = lr3["after"]["reference"].astype(np.float64), [M[f"frame_{i}"].astype(np.float64) for i in range(3)]
    n = {}
    for s in SIDES:
        rows, q, t = load(f"dining_{s}.json"), load(f"reconstructed_{s}.json"), load(f"rtime_{s}.json")
        mean = lambda f: float(np.mean([f(e) for e in rows]))
        n[s] = dict(lr3=load(f"lr3_{s}.json"), clean={k: mean(lambda e: e["tent"][k]) for k in ("median", "blocks", "l2", "light")} | dict(psnr=float(np.mean([srgb_psnr(room[s][f"{k}, tent"].astype(np.float64), r) for k, r in zip(FRAMES, refs)]))),
                    frame={k: v["not_awaited"] for k, v in load(f"time_{s}.json").items()}, most={k: v["most"] for k, v in load(f"time_{s}.json").items()},
                    with_reconstructor={str(p): dict(psnr=float(np.mean([e["psnr"] for e in q if e["net"] == "full" and e["spp"] == p])), ms=next(e["frame"] for e in t if e["net"] == "full" and e["spp"] == p)) for p in (1, 4)},
                    raw={str(p): dict(psnr=float(np.mean([e["psnr"] for e in q if e["net"] == "none" and e["spp"] == p])), ms=next(e["frame"] for e in t if e["net"] == "none" and e["spp"] == p)) for p in (1, 4)})
    figures = []

    def add(name, text, draw, *args, **how):
        draw(*args, a.out / name, **how)
        figures.append((a.out / name, text))
    of = {s: lr3[s]["image"].astype(np.float64) for s in SIDES}
    add("01_lr3_light_scattered_twice_before_vs_after_vs_reference.png", "LR3, the light that has been scattered twice (order n = 2, no generator, without noise): before, after and path traced; below, the differences from path tracing (means of 3 x 3 pixels).", pair_figure, of, y, .5, "LR3", smoothed=True)
    add("02_lr3_wall_over_the_skirting_board_and_around_the_picture.png", "The same, a part: the wall over the skirting board and around the picture.", pair_figure, of, y, .5, "LR3, right wall", crop=(slice(40, 260), slice(430, 640)), smoothed=True)
    for i, k in enumerate(FRAMES[:2]):
        add(f"0{i + 3}_dining_room_without_noise_before_vs_after_vs_reference_frame_{k}.png", f"Dining Room, frame {k}, with the learned state, without noise, the scene's pixel filter: before, after and path traced; below, the differences.", pair_figure,
            {s: room[s][f"{k}, tent"].astype(np.float64) for s in SIDES}, refs[i], .15, f"Dining Room, frame {k}")
    add("05_dining_room_patch_partition.png", "The patches of the Dining Room in all settings here (4,055). The batch changes nothing about them.", partition_figure, np.load(a.partition))
    Image.open(a.lr3_partition).convert("RGB").crop((198, 1290, 1240, 1875)).save(a.out / "06_lr3_patch_partition.png", optimize=True)
    figures.append((a.out / "06_lr3_patch_partition.png", "The patches of LR3 (7,052; a part of a figure of worklog 140B). The batch changes nothing about them."))
    (a.out / "numbers.json").write_text(json.dumps(n, indent=1))
    pct, both = lambda x: f"{100 * x:.2f}", lambda f: [f(n[s]) for s in SIDES]
    t1 = table(["LR3, 640 x 360, order n = 2, against 2,048 path-traced samples", *SIDES.values()], [["relative L2 of blocks of 8 x 8 pixels, %", *both(lambda v: pct(v["lr3"]["blocks"]))], ["the same on the walls alone, %", *both(lambda v: pct(v["lr3"]["blocks_walls"]))],
               ["light of the image, %", *both(lambda v: pct(v["lr3"]["light"]))], ["an update after the sofa has moved, ms (no generator, small=0.04)", *both(lambda v: f"{v['lr3']['update_ms']:.0f}")]])
    t2 = table(["Dining Room without noise, mean of frames 0, 16, 32, against 8,192 path-traced samples", *SIDES.values()], [["PSNR, sRGB, white at 1, dB", *both(lambda v: f"{v['clean']['psnr']:.2f}")], ["median pixel, % of the image mean", *both(lambda v: pct(v["clean"]["median"]))],
               ["relative L2 of blocks, %", *both(lambda v: pct(v["clean"]["blocks"]))], ["relative L2 of the pixels, %", *both(lambda v: pct(v["clean"]["l2"]))], ["light, %", *both(lambda v: pct(v["clean"]["light"]))]])
    t3 = table(["a frame of the moving Dining Room, ms (medians of 80, nothing awaited inside)", *SIDES.values()], [[f"{s} sample{'s' if s == '4' else ''}, {t}", *both(lambda v: f"{v[w][s]['ms']:.2f} ms, {v[w][s]['psnr']:.2f} dB")] for w, t in (("raw", "as it is"), ("with_reconstructor", "with the Reconstructor")) for s in ("4", "1")])
    pics = "".join(f'<figure><img src="{p.name}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
    (a.out / "index.html").write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL154A: light beside things on a wall</title><style>{STYLE}</style></head><body>
<h1>WL154A: the light beside things that stand on a wall or hang there</h1>
<p>2026-12-29, local RTX 5080, canonical code (<code>coflo/</code>), before: commit {a.commits[0]}, after: {a.commits[1]}. Options: <code>clusters=True</code>, <code>small=0.04</code>, in the Dining Room also <code>sky="points"</code>: all off by default. The Reconstructor is that of worklog 155, not trained again.</p>
<p><b>What was wrong:</b> LR3 drawn through links between clusters had dark bands on the wall over the skirting board, around the shelves and the picture. The light from far away was laid evenly on all of a patch, on its covered part and in the shade of the thing too; and a closed mesh thicker than 3 % of a patch's size was not seen to cover the wall that it stands on.</p>
<p><b>Global factors:</b> which of them are kept is judged as before. The form factors that the generator reads change on patches of which a closed mesh covers a part.</p>
{t1}{t2}{t3}{pics}</body></html>""", encoding="utf8")
    print_pdf(a.out / "index.html", a.out / "index.pdf")
    tests = (R / "tests.txt").read_text().strip() if (R / "tests.txt").is_file() else ""
    summary = dict(worklog=WORKLOG, commits=dict(zip(SIDES, a.commits)), date="2026-12-29", machine="local RTX 5080", numbers=n, tests=tests, status="development measurement, nothing adopted or closed")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    files, sha = sorted(p for p in a.out.iterdir() if p.name != "manifest.json"), lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = sorted(p for p in R.iterdir() if p.suffix in (".npz", ".json")) + [a.reference, a.partition, a.lr3_partition]
    (a.out / "manifest.json").write_text(json.dumps(dict(worklog=WORKLOG, files={p.name: sha(p) for p in files}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
    print(t1, t2, t3)


if __name__ == "__main__":
    main()
