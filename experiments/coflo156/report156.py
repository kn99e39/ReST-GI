"""report156.py: figures and reviewer packages of worklogs 156 (the directions of the states by a rule) and 157 (the fixed cost of a frame).

    python report156.py --results results/coflo156/final --partition PICTURE.npz --reference REF.npz --out evaluation/156 --frame-out evaluation/157 --commit abc

Reads what frames.py (quality_RULE.npz/.json, time_RULE.json, time8_RULE.json), rules.py (rules/RULE.npz) and turned_rule.py (turned/RULE.npz) wrote, former.json (the frame before worklog 157) and tests.txt (all untracked).
--partition: picture of worklog 154 (picture_small.npz: which patch the camera sees at every pixel of frame 0)."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("coflo152", "coflo154", "coflo150", "coflo145", "coflo155a")] + [str(HERE)]
from report154 import FONT, STYLE, plt, print_pdf, table                # noqa: E402  (experiments/coflo154)
from report155a import curve                                            # noqa: E402  (experiments/coflo155a)

LOGS = "docs/worklogs/156_WORKLOG_DIRECTIONS_THAT_ARE_WORTH_IT.md", "docs/worklogs/157_WORKLOG_THE_FIXED_COST_OF_A_FRAME.md"
RULES = dict(exact="all directions", small="small=0.04", **{"p2e-5": "price=2e-5", "p4e-5": "price=4e-5", "p7e-5": "price=7e-5"})
CASES = ("as it is", "light at 60", "light at 140", "light at 295", "objects turned")
APART = .1                                                              # the scale of the difference images: of the image mean


def blocks(x):
    return x.reshape(64, 8, 64, 8, 3).mean((1, 3))


def apart(H, exact, mean):
    """(blocks of 8 x 8 pixels, rms; the median pixel; the hundredth largest block), % of the image mean."""
    d = H.astype(np.float64) - exact
    b = blocks(d)
    return [100 * float(v) / mean for v in (np.sqrt((b ** 2).mean()), np.median(np.abs(d).mean(2)), np.percentile(np.abs(b).mean(2), 99))]


def sheet(rows, *how):
    """rows of (title, picture [512, 512, 3] in 0 .. 1), [the width of one,] the file."""
    W, out = how if len(how) == 2 else (360, *how)
    gap, top = 8, 26
    fig = Image.new("RGB", (max(map(len, rows)) * (W + gap) - gap, len(rows) * (W + gap + top)), "white")
    draw = ImageDraw.Draw(fig)
    for i, row in enumerate(rows):
        for j, (t, x) in enumerate(row):
            at = j * (W + gap), i * (W + gap + top)
            draw.text((at[0], at[1] + 3), t, font=FONT(15, True), fill="black")
            fig.paste(Image.fromarray((255 * np.clip(x, 0, 1) + .5).astype(np.uint8)).resize((W, W), Image.LANCZOS), (at[0], at[1] + top))
    fig.save(out, optimize=True)


def difference(x, exact, mean):
    d = (x.astype(np.float64) - exact).mean(2) / mean / APART
    return plt.get_cmap("RdBu_r")(np.clip(.5 + .5 * d, 0, 1))[..., :3]


def held_figure(patch, held, out):
    """Which patches hold how many directions, as the camera sees them, with the borders of the patches: a rule a picture."""
    steps, colours = (1, 2, 65, 200, 1000, 1 << 20), ("#d9d9d9", "#9ecae9", "#4c93d0", "#1f5fa8", "#0b2f5f")
    names = "the flux alone", "up to 64 (bin by bin)", "65 to 199", "200 to 999", "all direction nodes"
    edge = np.zeros(patch.shape, bool)
    edge[1:] |= patch[1:] != patch[:-1]
    edge[:, 1:] |= patch[:, 1:] != patch[:, :-1]
    fig, axes = plt.subplots(1, len(held), figsize=(5.1 * len(held), 5.9))
    for ax, (name, n) in zip(axes, held.items()):
        kind = np.digitize(n[np.clip(patch, 0, len(n) - 1)], steps) - 1
        rgb = np.array([[int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)] for c in colours])[kind]
        rgb[patch < 0], rgb[edge] = 1, rgb[edge] * .72
        ax.imshow(rgb, interpolation="nearest"), ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{name}: {int((n > 1).sum()):,} of {len(n):,} patches hold directions", fontsize=11)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colours], names, loc="lower center", ncol=5, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(out, dpi=105)
    plt.close(fig)


def package(out, log, title, intro, tables, figures, summary, sources, commit):
    pics = "".join(f'<figure><img src="{p.name}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
    (out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style></head><body><h1>{title}</h1>{intro}{tables}{pics}</body></html>', encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    (out / "summary.json").write_text(json.dumps(dict(worklog=log, commit=commit, date="2026-12-29", scene="Dining Room (Su et al. 2024)", machine="local RTX 5080", **summary), indent=1))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(dict(worklog=log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "partition", "reference", "out", "frame-out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    R, M, load = a.results, np.load(a.reference), lambda p: json.loads((a.results / p).read_text())
    a.out.mkdir(parents=True, exist_ok=True), a.frame_out.mkdir(parents=True, exist_ok=True)
    tests = (R / "tests.txt").read_text().strip()
    Z, T = {k: np.load(R / f"rules/{k}.npz") for k in RULES}, {k: np.load(R / f"turned/{k}.npz") for k in ("exact", "small", "price")}
    info = {k: json.loads(str(z["info"])) for k, z in Z.items()}
    off = {k: np.mean([apart(Z[k][f"H {f}"], Z["exact"][f"H {f}"], Z["exact"][f"all {f}"].mean()) for f in (0, 16, 32)], 0).tolist() for k in RULES}
    turned = {c: {k: apart(T[k][f"H {c}"], T["exact"][f"H {c}"], T["exact"][f"all {c}"].mean()) for k in ("small", "price")} for c in CASES}
    q = {k: {(r["arm"], r["spp"]): [] for r in load(f"quality_{k}.json")} for k in ("full", "small", "price")}
    for k in q:
        for r in load(f"quality_{k}.json"):
            q[k][r["arm"], r["spp"]].append(r["psnr"])
    psnr = {k: {arm: {s: float(np.mean(v)) for (b, s), v in x.items() if b == arm} for arm in ("as_it_is", "by_default")} for k, x in q.items()}
    ms = {k: {(r["arm"], r["spp"]): r["frame"] for f in (f"time_{k}.json", f"time8_{k}.json") for r in load(f)} for k in ("small", "price")}

    # worklog 156
    figures, mean = [], Z["exact"]["all 0"].mean()

    def add(folder, name, text, draw, *args):
        draw(*args, folder / name)
        figures.append((folder / name, text))
    add(a.out, "01_images_of_the_rules_and_what_they_change.png", f"Frame 0 without noise: with all directions, with small=0.04 and with price=4e-5 (sRGB, white at 1); below, the difference from all directions, red more and blue less light, full colour at {100 * APART:.0f} % of the image mean; right, path traced.",
        sheet, [[(RULES[k], curve(Z[k]["all 0"])) for k in ("exact", "small", "p4e-5")] + [("path traced, 8,192 samples", curve(M["frame_0"]))], [("the directions that they hold: figure 02", np.ones((512, 512, 3)))] + [(f"{RULES[k]}, difference", difference(Z[k]["H 0"], Z["exact"]["H 0"], mean)) for k in ("small", "p4e-5")]])
    add(a.out, "02_patches_and_the_directions_they_hold.png", "The patches as the camera sees them at frame 0 and how many directions their states hold under each rule. The partition is the same in all three.", held_figure,
        np.load(a.partition)["patches"].reshape(512, 512).astype(int), {RULES[k]: Z[k]["held"] for k in ("exact", "small", "p4e-5")})
    add(a.out, "03_light_and_objects_turned.png", f"With the light and the objects turned: all directions, and the differences of the two rules from it (full colour at {100 * APART:.0f} % of the image mean).", sheet,
        [[(f"{c}: all directions", curve(T["exact"][f"all {c}"]))] + [(f"{n}, difference", difference(T[k][f"H {c}"], T["exact"][f"H {c}"], T["exact"][f"all {c}"].mean())) for k, n in (("small", "small=0.04"), ("price", "price=4e-5"))] for c in CASES], 300)
    t = table(["", "numbers a build holds, millions", "patches that hold directions", "ms a frame, 1 sample, without the Reconstructor", "blocks of 8 x 8 pixels off all directions, % of the image mean (rms)", "median pixel, %", "the hundredth largest block, %"],
              [[RULES[k], f"{info[k]['numbers']:.1f}", f"{info[k]['lobed']:,} of {info[k]['lobed'] + info[k]['flat']:,}", f"{info[k]['frame']:.1f}", *(f"{v:.2f}" if i != 1 else f"{v:.3f}" for i, v in enumerate(off[k]))] for k in RULES])
    t += table(["PSNR against 8,192 path-traced samples, sRGB, white at 1, dB (mean of three frames)", *(f"{n}, {w}" for w in ("without the Reconstructor", "with it") for n in ("all directions", "small=0.04", "price=4e-5"))],
               [[f"{s} sample{'s' if s > 1 else ''} a pixel", *(f"{psnr[k][arm][s]:.2f}" for arm in ("as_it_is", "by_default") for k in ("full", "small", "price"))] for s in (1, 2, 4, 8, 16, 64)])
    t += table(["with the light and the objects turned: blocks off all directions, %", "small=0.04", "price=4e-5"], [[c, *(f"{turned[c][k][0]:.2f}" for k in ("small", "price"))] for c in CASES])
    intro = f"""<p>2026-12-29, local RTX 5080, moving Dining Room, 512 x 512, canonical code (<code>coflo/</code>), commit {a.commit}. Links between clusters and the sky from the points in all settings. The rule is an option, off by default.</p>
<p><b>Result, runtime and image:</b> with <code>price=4e-5</code> a patch holds the directions that are worth it to its own area and material. A frame takes {info['p4e-5']['frame']:.1f} ms in place of {info['small']['frame']:.1f} with <code>small=0.04</code>, and its image is as far from that of the full states ({off['p4e-5'][0]:.2f} and {off['small'][0]:.2f} %).</p>
<p><b>Reuse of the learned Global factors:</b> not touched.</p>"""
    package(a.out, LOGS[0], "WL156: the directions that are worth it", intro, t, figures, dict(options='clusters=True, sky="points"; price: off by default', rules={RULES[k]: dict(info[k], off=off[k]) for k in RULES}, turned=turned, psnr=psnr, tests=tests),
            [R / f"rules/{k}.npz" for k in RULES] + [R / f"turned/{k}.npz" for k in T] + [R / f"quality_{k}.npz" for k in q] + [a.partition, a.reference], a.commit)

    # worklog 157
    figures, former = [], load("former.json")
    P = np.load(R / "quality_price.npz")
    add(a.frame_out, "01_images_at_1_2_and_4_samples.png", "Frame 0 with price=4e-5, clusters and the sky from the points at 1, 2 and 4 samples a pixel: above as traced, below by the Reconstructor (the default); right, path traced.", sheet,
        [[(f"{s} sample{'s' if s > 1 else ''}, {n}", curve(P[f"{arm}, {s}, 0"])) for s in (1, 2, 4)] + ([("path traced, 8,192 samples", curve(M["frame_0"]))] if arm == "as_it_is" else []) for arm, n in (("as_it_is", "as traced"), ("by_default", "Reconstructor"))])
    add(a.frame_out, "02_patches_and_the_directions_they_hold.png", "The patches as the camera sees them at frame 0 and how many directions their states hold: with small=0.04 (the frame before) and with price=4e-5 (after).", held_figure,
        np.load(a.partition)["patches"].reshape(512, 512).astype(int), {RULES[k]: Z[k]["held"] for k in ("small", "p4e-5")})
    t = table(["ms a frame with the Reconstructor (medians of 80, five groups move, nothing awaited inside)", "before (21d9bb5e, small=0.04)", "after, small=0.04", "after, price=4e-5"],
              [[f"{s} sample{'s' if s > 1 else ''} a pixel", f"{former[str(s)]:.1f}", f"{ms['small']['by_default', s]:.1f}", f"{ms['price']['by_default', s]:.1f}"] for s in (1, 2, 4, 8, 16)])
    intro = f"""<p>2026-12-29, local RTX 5080, moving Dining Room, 512 x 512, canonical code (<code>coflo/</code>), commit {a.commit}. Links between clusters and the sky from the points in all settings; the Reconstructor on (the default).</p>
<p><b>Result, runtime:</b> with 4 samples a pixel a frame takes {ms['price']['by_default', 4]:.1f} ms in place of {former['4']:.1f}, with 8 samples {ms['price']['by_default', 8]:.1f} in place of {former['8']:.1f}.</p>
<p><b>Reuse of the learned Global factors:</b> not touched. That only the patches whose light changes take part in the couplings would save 1.0 ms of a frame at most; it was measured, not built.</p>"""
    package(a.frame_out, LOGS[1], "WL157: the fixed cost of a frame", intro, t, figures, dict(options='clusters=True, sky="points", price=4e-5: off by default; the Reconstructor: on by default', frame_ms=dict(before=former, after={k: {f"{arm}, {s}": v for (arm, s), v in x.items()} for k, x in ms.items()}), tests=tests),
            [R / f"{f}_{k}.json" for f in ("time", "time8") for k in ms] + [R / "quality_price.npz", R / "former.json", a.partition, a.reference], a.commit)


if __name__ == "__main__":
    main()
