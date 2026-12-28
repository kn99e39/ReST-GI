"""report154.py: WL154: figures and reviewer package of the Dining Room with a link for every two patches, and with links between clusters of patches and rays for what is near.

    python report154.py --results results/coflo154/final --near153 results/coflo153/final/near_exact.npz --settings results/coflo154 --movie results/coflo150/movie.npz --reference REF.npz --out evaluation/154 [--commit HASH]

Reads what clusters.py wrote (untracked): quality_{small,exact}.npz/.json, near_{small,exact}.npz, time_{small,exact}.json, picture_small.npz, settings_*.json (results/coflo154/settings.py), tests.txt. Writes the figures, numbers.json, index.html,
index.pdf, summary.json and manifest.json."""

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

WORKLOG = "docs/worklogs/154_WORKLOG_LINKS_BETWEEN_CLUSTERS_OF_PATCHES.md"
ARMS = {"small": "smallest patches flat", "exact": "as it is"}
WAYS = {"links": "a link for every two patches", "clusters": "links between clusters, rays for what is near"}
SHORT = {"links": "links", "clusters": "clusters"}
SCALE = .25                                                             # of the image mean: the error maps
FONT = lambda size, bold=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), size)


def shown(x, white, gain=1.):
    return (np.clip(x.astype(np.float64) * gain / white, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)


def edges(ids):
    edge = np.zeros(ids.shape, bool)
    edge[1:] |= ids[1:] != ids[:-1]
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return edge


def one_sample_figure(q, movie, k, out):
    y, W, gap = movie[k], 620, 12
    a, b = slice(150, 310), slice(150, 390)
    fig = Image.new("RGB", (3 * W + 2 * gap, 44 + W + gap + round(W * 160 / 240)), "white")
    draw = ImageDraw.Draw(fig)
    for j, (t, x) in enumerate((("links, 1 sample", q[f"links {k}, one sample"]), ("clusters, 1 sample", q[f"clusters {k}, one sample"]), ("path traced, 1,024 samples", y))):
        im, at = shown(x, np.percentile(y, 97)), j * (W + gap)
        draw.text((at, 6), t, font=FONT(26, True), fill="black")
        fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (at, 44))
        fig.paste(Image.fromarray(im[a, b]).resize((W, round(W * 160 / 240)), Image.NEAREST), (at, 44 + W + gap))
    fig.save(out, optimize=True)


def near_figure(z, traced, views, out):
    """Every view: with the outlines of the patches, links, clusters, path traced; below it the light of the state alone, doubled."""
    N, gap = 320, 8
    fig = Image.new("RGB", (4 * N + 3 * gap, len(views) * (2 * N + 2 * gap + 26)), "white")
    draw, top = ImageDraw.Draw(fig), 0
    for v in views:
        whole = lambda way: sum(z[f"{v}: {way}, {q}"].astype(np.float64) for q in ("EMIT", "L1", "H"))
        y, H = traced[f"{v}: path traced"].astype(np.float64), lambda way: z[f"{v}: {way}, H"].astype(np.float64)
        white, direct = np.percentile(y, 97), whole("links") - H("links")

        def outlined(im):
            im = im.copy()
            im[edges(z[f"{v}: patches"])] = (255, 60, 60)
            return im
        rows = [[outlined(shown(whole("links"), white)), shown(whole("links"), white), shown(whole("clusters"), white), shown(y, white)],
                [outlined(shown(H("links"), white, 2)), shown(H("links"), white, 2), shown(H("clusters"), white, 2), shown(y - direct, white, 2)]]
        for j, t in enumerate((f"{v}: the patches", "links", "clusters", "path traced, 768 samples")):
            draw.text((j * (N + gap) + 2, top + 1), t, font=FONT(17, True), fill="black")
        for i, row in enumerate(rows):
            for j, im in enumerate(row):
                fig.paste(Image.fromarray(im), (j * (N + gap), top + 26 + i * (N + gap)))
        top += 2 * N + 2 * gap + 26
    fig.save(out, optimize=True)


def things_figure(z, out):
    """The room with its patches, and as three patches see it: every node of the trees that sends to them as one thing in a colour of its own, what their rays find near by in white."""
    import colorsys
    W, gap, white = 620, 12, np.percentile(z["image"], 97)
    fig = Image.new("RGB", (2 * W + gap, 2 * (W + 44) + gap), "white")
    draw, grey = ImageDraw.Draw(fig), shown(z["image"].mean(2), white, 1.6).astype(np.float64) / 255
    rng = np.random.default_rng(3)
    hue = rng.permutation(1 << 16) / float(1 << 16)

    def coloured(ids, near=None, none=None):
        base = np.array([colorsys.hsv_to_rgb(hue[k & 0xffff], .55, 1.) for k in range(int(ids.max()) + 1)])[np.maximum(ids, 0)]
        if near is not None:
            base[near], base[none] = (1., 1., 1.), (.25, .25, .25)
        im = (base * (.35 + .65 * grey[..., None]) * 255).astype(np.uint8)
        im[edges(ids)] = (30, 30, 30)
        return im
    names = [n[:-6] for n in z.files if n.endswith(": node")]
    patches = coloured(z["patches"].astype(np.int64))
    tiles = [("the patches", patches)]
    for n in names:
        node, p = z[f"{n}: node"], int(z[f"{n}: patch"])
        im = coloured(np.where(node < 0, node.min() - 1 + 0 * node, node), node == -1, node <= -2)
        im[edges(np.where(z["patches"] == p, 1, 0)) | (z["patches"] == p)] = (255, 40, 40)
        tiles.append((f"what {n} (red) takes its light from", im))
    for q, (t, im) in enumerate(tiles):
        x, y = q % 2 * (W + gap), q // 2 * (W + 44 + gap)
        draw.text((x, y + 8), t, font=FONT(22, True), fill="black")
        fig.paste(Image.fromarray(im).resize((W, W), Image.LANCZOS), (x, y + 44))
    fig.save(out, optimize=True)


def errors_figure(q, M, out):
    frames = (0, 16, 32)
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.7))
    for i, k in enumerate(frames):
        y = M[f"frame_{i}"].astype(np.float64)
        a, b = (q[f"{w} {k}, tent"].astype(np.float64) for w in WAYS)
        axes[i, 0].imshow(shown(b, np.percentile(y, 97)), interpolation="nearest")
        axes[i, 0].set_title(f"frame {k}: clusters, without noise", fontsize=11)
        for ax, d, t in zip(axes[i, 1:], (a - y, b - y, b - a), ("links - path traced", "clusters - path traced", "clusters - links")):
            im = ax.imshow(d.mean(2) / y.mean(), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest")
            ax.set_title(t, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, .93, 1))
    fig.colorbar(im, cax=fig.add_axes((.94, .3, .012, .4))).set_label("difference, of the image mean")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def stages_figure(n, out):
    fig, ax = plt.subplots(figsize=(15, 5.2))
    rows = [(f"{ARMS[a]}\n{SHORT[w]}", n["time"][a][w]["median"]) for a in ARMS for w in WAYS]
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
    heads = [f"{ARMS[a]}: {SHORT[w]}" for a in ARMS for w in WAYS]
    err = "".join(table([f"{title} (%)", *heads], [[t, *(pct(n["errors"][a][w][f][q]) for a in ARMS for w in WAYS)] for q, t in (("median", "median pixel's error, of the image mean"), ("blocks", "relative L2 of 8 x 8 blocks"),
                                                                                                                                        ("l2", "relative L2 of the pixels"), ("light", "light of the image"))])
                  for f, title in (("tent", "Without noise, mean of frames 0, 16, 32 against 8,192 path-traced samples, both with the scene's pixel filter"), ("box", "The same with the camera's own pixel filter, as worklogs 150 to 153 measured")))
    m = lambda a, w: n["time"][a][w]["median"]
    time = table(["ms a frame, all five groups move, 1 sample (medians of 40 frames, each stage awaited)", *heads],
                 [[t, *(f"{m(a, w)[s]:.1f}" for a in ARMS for w in WAYS)] for s, t in (("total", "whole frame"), ("update", "relation brought to the new poses"), ("coupling", "coupling"), ("geometry", "form factors and inputs of the generator"),
                                                                                       ("source", "light from the sources"), ("chains", "chains"), ("response", "responses"), ("generator", "generator"), ("image", "camera pass and state read"))]
                 + [["whole frame, nothing awaited inside", *(f"{n['time'][a][w]['not_awaited']:.1f}" for a in ARMS for w in WAYS)], ["device memory of torch at most, GB", *(f"{n['time'][a][w]['memory_gb']:.1f}" for a in ARMS for w in WAYS)]])
    r = n["time"]["small"]["clusters"]["relation"]
    what = table(["of the relation, a frame (smallest patches flat)", "links", "clusters"],
                 [["links", f"{n['time']['small']['links']['relation']['leaves']:,.0f}", f"{r['links']:,.0f}, {r['links_kept']:,.0f} of them kept"], ["entries that the coupling reads one by one", f"{n['time']['small']['links']['relation']['entries']:,.0f}", f"{r['entries']:,.0f}"],
                  ["asked anew for one frame of motion", "2.3 M links made and 0.1 M more", f"{r['links_asked']:,.0f} links (16 rays each at most), {r['rays_asked']:,.0f} rays of patches"]])
    limits = table(["links between clusters, limit of what is far (direction bins)", "links", "median %", "8 x 8 blocks %", "light %", "update ms", "coupling ms"],
                   [[f"{e['eps']:g}{' (used)' if e['eps'] == 1 else ''}", f"{e['links'] / 1e6:.2f} M", f"{e['median']:.2f}", f"{e['blocks']:.2f}", f"{e['light']:.2f}", f"{e['update']:.1f}", f"{e['coupling']:.1f}"] for e in n["settings"]])
    pics = "".join(f'<figure><img src="{p.name}" alt="{t}"><figcaption>{t}</figcaption></figure>' for p, t in figures)
    a, b = m("small", "links"), m("small", "clusters")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL154: links between clusters of patches</title><style>{STYLE}</style></head><body>
<h1>WL154: links between clusters of patches, rays for what is near</h1>
<p>2026-12-28, local RTX 5080, Dining Room, 512 x 512, canonical code (<code>coflo/</code>), commit {commit}. An option of the first-hit renderer, off by default (<code>FirstHitRenderer(clusters=True)</code>). Development measurements; nothing is adopted or closed by this page. Record: <code>{WORKLOG}</code>.</p>
<p><b>What it does.</b> The link relation held a link for every two patches that can face each other, however small and far apart they are. Now patches of one surface that are far enough away stand as one thing, by the rule by which the relation
stopped to split a patch before; and what is near is found by rays from the patches, a thousand each, in place of splits of splits. What stands between things that do not move is found once and kept; a frame asks only what the moving shapes change.</p>
<p><b>Result, runtime:</b> a frame takes {b['total']:.1f} ms in place of {a['total']:.1f} (smallest patches flat): bringing the relation to new poses {a['update']:.1f} to {b['update']:.1f}, coupling {a['coupling']:.1f} to {b['coupling']:.1f}. The images are as good: error of 8 x 8 blocks {pct(n['errors']['small']['links']['tent']['blocks'])} to
{pct(n['errors']['small']['clusters']['tent']['blocks'])} %, median pixel {pct(n['errors']['small']['links']['tent']['median'])} to {pct(n['errors']['small']['clusters']['tent']['median'])} %. <b>Reuse of the learned Global factors:</b> unchanged by this.</p>
{time}{err}{what}{limits}
<p>The path-traced references were made with the pixel filter of the scene (a tent), the first-hit camera has a box. The difference at the edges of things was part of the errors that worklogs 150 to 153 state; the first of the two tables has it taken out for both columns alike.</p>
{pics}
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "near153", "settings", "movie", "reference", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", default="")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    load = lambda name: json.loads((a.results / name).read_text())
    q, M, movie = {arm: np.load(a.results / f"quality_{arm}.npz") for arm in ARMS}, np.load(a.reference), np.load(a.movie)["traced"]
    n = dict(time={arm: load(f"time_{arm}.json") for arm in ARMS}, errors={}, jumps={}, settings=[])
    for arm in ARMS:
        rows = load(f"quality_{arm}.json")
        n["errors"][arm] = {w: {f: {k: float(np.mean([e[f][k] for e in rows[w]])) for k in ("median", "blocks", "l2", "light")} for f in ("box", "tent")} for w in WAYS}
        n["jumps"][arm] = {w: {k: float(np.sqrt(np.mean([e["jumps"][k]["rms"] ** 2 for e in rows[w] if k in e["jumps"]]))) for k in rows[w][0]["jumps"]} for w in WAYS}
    for f in sorted(a.settings.glob("settings_*.json")):
        n["settings"] += [e for e in json.loads(f.read_text()) if e["eps_r"] == 4.]
    n["settings"] = sorted({e["eps"]: e for e in n["settings"]}.values(), key=lambda e: e["eps"])
    near, traced = np.load(a.results / "near_small.npz"), np.load(a.near153)
    figures = []

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    add("01_one_sample_links_vs_clusters_vs_reference_frame_12.png", "One sample a pixel, frame 12: a link for every two patches, links between clusters, path traced with 1,024 samples; below, the middle of the image enlarged.", one_sample_figure, q["small"], movie, 12)
    add("02_what_stands_as_one_thing_for_three_patches.png", "Upper left: the patches. Then what three of them (red) take their light from: every colour is one thing, a patch or a cluster of patches, that is reached by one link; white is near and found by rays; dark sends nothing there.", things_figure, np.load(a.results / "picture_small.npz"))
    add("03_lamps_and_jug_from_close_by.png", "Near views from the camera's eye, 64 samples: with the outlines of the patches, links, clusters, path traced. Second rows: the light that is read from the state, doubled.", near_figure, near, traced, ("left lamp", "jug and teapot"))
    add("04_chairs_from_close_by.png", "The same for two chairs.", near_figure, near, traced, ("chairs",))
    add("05_error_maps_without_noise.png", "Images without noise against path tracing (8,192 samples), with the pixel filter of the scene: links, clusters, and the difference of the two; one scale.", errors_figure, q["small"], M)
    add("06_frame_time_by_stage_links_vs_clusters.png", "The time of a frame by stages, all five groups moving, one sample a pixel.", stages_figure, n)
    (a.out / "numbers.json").write_text(json.dumps(n, indent=1))
    (a.out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(a.out / "index.html", a.out / "index.pdf")
    tests = (a.results / "tests.txt").read_text().strip() if (a.results / "tests.txt").is_file() else ""
    summary = dict(worklog=WORKLOG, commit=a.commit, date="2026-12-28", scene="Dining Room (Su et al. 2024)", machine="local RTX 5080", option="FirstHitRenderer(clusters=True), off by default", errors=n["errors"],
                   frame_ms={arm: {w: n["time"][arm][w]["median"]["total"] for w in WAYS} for arm in ARMS}, tests=tests, status="development measurement, nothing adopted or closed")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    files = sorted(p for p in a.out.iterdir() if p.name != "manifest.json")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [a.results / x for x in ("quality_small.npz", "quality_exact.npz", "near_small.npz", "picture_small.npz", "time_small.json", "time_exact.json")] + [a.near153, a.movie, a.reference]
    (a.out / "manifest.json").write_text(json.dumps(dict(worklog=WORKLOG, files={p.name: sha(p) for p in files}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
