"""report141b.py --commit abc [--data FOLDER]: the reviewer package evaluation/141B. Reads what orders.py, views.py and ship_plain.py wrote (LabServer69, fetched into FOLDER, untracked): lego_same.npz, lego_both.npz, lego_orders_fit.npz
(every order of the light, frames 0, 16, 32) and <scene>_fit.npz (the patch under every pixel for the partitions as they were, as they are now, and with the fitted averaging length that was tried and taken out)."""
import argparse, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
import hashlib, json                                                    # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--commit", required=True); ap.add_argument("--data", default="C:/Projects/ReST-GI_wt144/results/position_free/data/b141"); a = ap.parse_args(); D = Path(a.data)
REF = "C:/Projects/NRC_Scenes/Scenes/runs/reference_lego_{0}.npz"; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); out = ROOT / "evaluation/141B"; out.mkdir(parents=True, exist_ok=True); used, figures = [], []


def bare(axes):
    for ax in np.ravel(axes): ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]


def keep(fig, name, caption): fig.savefig(out / name, dpi=80, bbox_inches="tight"); plt.close(fig); figures.append((name, caption))


# ---------------------------------------------------------------------------- Lego: pictures
z = {k: np.load(D / f) for k, f in (("before", "lego_same.npz"), ("now", "lego_both.npz"), ("tried", "lego_orders_fit.npz"))}; used += [D / f for f in ("lego_same.npz", "lego_both.npz", "lego_orders_fit.npz")]
ref = {f: np.load(REF.format(f))[f"frame_{f}"].astype(float) for f in (0, 16, 32)}; used += [Path(REF.format(f)) for f in ref]
psnr = lambda x, y: float(-10 * np.log10(((shown(x) - shown(y))[y.sum(-1) > 1e-6] ** 2).mean())); lego = {k: {m: [psnr(d[f"{m}_{f}"].astype(float), ref[f]) for f in ref] for m in (2, 16)} for k, d in z.items()}; light = {k: float(100 * np.mean([d[f"16_{f}"].mean() / ref[f].mean() for f in ref])) for k, d in z.items()}
y = ref[0]; C = [(slice(30, 420), slice(40, 480)), (slice(50, 160), slice(310, 420)), (slice(100, 230), slice(90, 220))]; fig, axes = plt.subplots(4, 3, figsize=(17, 21), gridspec_kw=dict(wspace=.02, hspace=.07, height_ratios=[.89, 1, 1, .89]))
for j, (t, x) in enumerate((("path traced", y), (f"before, {np.mean(lego['before'][16]):.2f} dB", z["before"]["16_0"]), (f"now, {np.mean(lego['now'][16]):.2f} dB", z["now"]["16_0"]))):
    for i, c in enumerate(C): axes[i, j].imshow(shown(x.astype(float))[c], interpolation="nearest")
    axes[0, j].set_title(t, fontsize=14, loc="left")
    if j: h = axes[3, j].imshow(np.abs(shown(x.astype(float)) - shown(y)).mean(2)[C[0]], cmap="magma", vmin=0, vmax=.25, interpolation="nearest"); axes[3, j].set_title("absolute error of the shown image", fontsize=12, loc="left")
bare(axes); axes[3, 0].set_visible(False); fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.012, pad=.012, aspect=80, extend="max"); keep(fig, "01_lego_every_order_before_and_now.png", "Lego, frame 0, every order of the light by repeated coupling, no generator, no Reconstructor: the stars around the studs of the bucket are gone.")


# ---------------------------------------------------------------------------- the partitions
def edges(i): e = np.zeros(i.shape, bool); e[:, 1:] |= i[:, 1:] != i[:, :-1]; e[1:] |= i[1:] != i[:-1]; return e


def drawn(m, g, cosine, seed):
    i = m.astype(np.int64) * 1000000 + g; u, v = np.unique(i, return_inverse=True); c = np.random.default_rng(seed).uniform(.35, .95, (len(u), 3)); c[u < 0] = .97; x = c[v.reshape(i.shape)] * (.5 + .5 * cosine[..., None]); x[edges(i)] *= .3; return x.clip(0, 1)


def differ(m, a, b):
    """The pixels whose patch is not the counterpart of the one they had."""
    c = np.zeros(m.shape, bool)
    for k in np.unique(m[m >= 0]):
        on = m == k; ua, ia = np.unique(a[on], return_inverse=True); ub, ib = np.unique(b[on], return_inverse=True); n = np.zeros((len(ua), len(ub)), int); np.add.at(n, (ia, ib), 1); c[on] = (n.max(1)[ia] != n[ia, ib]) | (n.max(0)[ib] != n[ia, ib])
    return c


for k, (s, name, spots) in enumerate((("lego", "Lego", 3), ("dining", "the Dining Room", 3), ("bmw27", "BMW27", 3), ("ship", "the Spaceship", 3), ("lr3", "LR3", 3))):
    p = D / f"{s}_fit.npz"
    if not p.is_file(): print("no", p); continue
    v = np.load(p); used.append(p); m, G = v["mesh"], [v["p0"], v["p1"]]; ok = m >= 0; H, W = m.shape; c = differ(m, *G); b = 150; I = np.pad(c.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0))); score = I[b:, b:] - I[:-b, b:] - I[b:, :-b] + I[:-b, :-b]; box = []
    for _ in range(spots): y0, x0 = np.unravel_index(score.argmax(), score.shape); box.append((slice(y0, y0 + b), slice(x0, x0 + b))); score[max(0, y0 - b):y0 + b, max(0, x0 - b):x0 + b] = -1
    im = [drawn(m, g, v["cosine"], 4 + j) for j, g in enumerate(G)]; rows, cols = np.nonzero(ok); whole = (slice(max(0, rows.min() - 8), rows.max() + 8), slice(max(0, cols.min() - 8), cols.max() + 8))
    ratio = (min(H, whole[0].stop) - whole[0].start) / (min(W, whole[1].stop) - whole[1].start); high, low = 9.9 * ratio, 20 / 6                     # inches of the whole views and of the details
    fig = plt.figure(figsize=(20, high + low + 1.)); at = lambda y: 1 - y / (high + low + 1.); top = fig.add_gridspec(1, 2, left=0, right=1, top=at(.4), bottom=at(.4 + high), wspace=.02); low = fig.add_gridspec(1, 6, left=0, right=1, top=at(.9 + high), bottom=0, wspace=.03)
    for j, t in enumerate(("before", "now")):
        ax = fig.add_subplot(top[0, j]); ax.imshow(im[j][whole], interpolation="nearest", aspect="auto"); ax.set_title(f"{name}, {t}", fontsize=15, loc="left"); bare([ax])
        for r, q in enumerate(box): ax = fig.add_subplot(low[0, 2 * r + j]); ax.imshow(im[j][q], interpolation="nearest"); ax.set_title(f"detail {r + 1}, {t}", fontsize=12, loc="left"); bare([ax])
    keep(fig, f"{k + 2:02d}_{s if s != 'ship' else 'spaceship'}_patch_partition_before_and_now.png", f"The patches of {name} as its camera sees them, before and now; the details are where the two differ most ({100 * c[ok].mean():.1f} % of the pixels have another patch)."); print(name, f"{100 * c[ok].mean():.2f} % of the pixels in another patch")
N = json.loads((HERE / "numbers141b.json").read_text()); f1 = lambda v: "-" if v is None else v
t = table(["length of border beside a turn of more than 30 degrees (rest frame)", "before", "now", "tried: fitted length"], [[s, *map(f1, r)] for s, r in N["jagged"].items()]) + table(["patches", "before", "now", "tried: fitted length"], [[s, *map(f1, r)] for s, r in N["patches"].items()])
t += table(["Lego on the model, dB (mean of frames 0, 16, 32)", "before", "now", "tried: fitted length"], [["two orders", *(f"{np.mean(lego[k][2]):.2f}" for k in ("before", "now", "tried"))], ["every order (16)", *(f"{np.mean(lego[k][16]):.2f}" for k in ("before", "now", "tried"))], ["light, %", *(f"{light[k]:.1f}" for k in ("before", "now", "tried"))]])
t += table(["other scenes, every order: squared error over that of before, 95 % interval", "now", "tried: fitted length"], [[s, *map(f1, r)] for s, r in N["pictures"].items()]) + table(["the canonical renderer by default, Dining Room, 4 samples a pixel, weights made for each partition", "before", "now", "tried: fitted length"], [[s, *map(f1, r)] for s, r in N.get("default", {}).items()])
title = "WL141B: patch borders that do not follow mesh edges"; log = "docs/worklogs/141B_WORKLOG_PATCH_BORDERS_THAT_DO_NOT_FOLLOW_MESH_EDGES.md"
intro = f"<p>2026-12-30, canonical code, commit {a.commit}. Pictures and light on LabServer69 (RTX 3090), the default renderer on the local RTX 5080. The rule that cuts a surface into patches had two exceptions, for small pieces of surface and for large triangles; there the borders ran along the edges of the mesh. Both are gone. A third way, an averaging length fitted to the thickness of a part, was tried and taken out again: it cut the teapot of the Dining Room into patches that fill half of their cells.</p>"
pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures); (out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style></head><body><h1>{title}</h1>{intro}{t}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(N, lego=lego, light=light, worklog=log, commit=a.commit, date="2026-12-30"), indent=1)); (out / "manifest.json").write_text(json.dumps(dict(worklog=log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in used}), indent=1)); print(out, [p.name for p in sorted(out.iterdir())]); print({k: {m: np.round(v, 2).tolist() for m, v in d.items()} for k, d in lego.items()}, light)
