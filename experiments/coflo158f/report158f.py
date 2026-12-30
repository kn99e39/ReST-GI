"""report158f.py --out evaluation/158F --commit abc: WL158F: figures and reviewer package: the foot of a thing in a slab. Reads the main checkout's results/spaceship/three (orders_fine.py before, orders_158f.py now; foot/one.py; untracked)"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
LOG = "docs/worklogs/158F_WORKLOG_THE_FOOT_OF_A_THING_IN_A_SLAB.md"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; O = Path("C:/Projects/ReST-GI/results/spaceship/three"); figures, rows, sources = [], [], []
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); b = lambda v, k: v.reshape(360 // k, k, 640 // k, k, 3).mean((1, 3)); INK = "#1f2933"
for n, title in (("floor", "pillars, floor of reflectance 0.5"), ("pillars", "pillars, floor as it was")):
    z = {k: np.load(O / n / f) for k, f in (("before", "orders.npz"), ("now", "orders_158f.npz"))}; sources += [O / n / f for f in ("orders.npz", "orders_158f.npz")]; y = z["now"]["reference"].astype(float); fig, axes = plt.subplots(2, 2, figsize=(15, 9), gridspec_kw=dict(wspace=.03, hspace=.12))
    for j, k in enumerate(("before", "now")):
        x = z[k]["every_order"].astype(float); db = -10 * np.log10(((show(x) - show(y)) ** 2).mean()); bl = 100 * np.linalg.norm(b(x, 8) - b(y, 8)) / np.linalg.norm(b(y, 8)); foot = x[192:208, 62:126].sum() / y[192:208, 62:126].sum(); above = x[150:182, 62:126].sum() / y[150:182, 62:126].sum()
        rows.append([title, k, f"{db:.2f}", f"{bl:.2f}", f"{foot:.3f}", f"{above:.3f}"]); axes[0, j].imshow(show(x), interpolation="nearest"); axes[0, j].set_title(f"{k}: ours, every order, 256 samples, no Reconstructor", loc="left", fontsize=11)
        h = axes[1, j].imshow((show(b(x, 2)) - show(b(y, 2))).mean(2), cmap="RdBu_r", vmin=-.06, vmax=.06, interpolation="nearest"); axes[1, j].set_title(f"ours - path traced (32,768 samples); {db:.2f} dB, {bl:.2f} % in blocks of 8 x 8", loc="left", fontsize=11)
    for ax in axes.ravel(): ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.03, pad=.03, aspect=70, extend="both").set_label("difference of the shown image, 0 to 1 (sRGB), mean of the colours"); f = f"0{len(figures) + 1}_{n}_before_and_now.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig); figures.append((f, f"Spaceship among {title}, frame 0: the dark band at the feet of the pillars, before and now."))
F = 80 / np.tan(np.radians(10)); c, t = np.array([0, .9, 6.]), np.array([0, .75, 0]); d = (t - c) / np.linalg.norm(t - c); u = np.cross(np.cross(d, [0, 1, 0]), d)
def height(k): w = d * F + u * (119.5 - k); return c[1] + (.225 - c[2]) / w[2] * w[1]
fig, ax = plt.subplots(figsize=(9, 4.6)); K = np.arange(120, 180, 2); H = [height(k + .5) for k in K]
for f, label, colour in (("slab_clusters_5_0.25_-0.0363", "3.6 cm in the slab, before", "#eb6834"), ("slab_fixed_clusters_5_0.25_-0.0363", "3.6 cm in the slab, now", "#1baf7a"), ("slab_fixed_clusters_5_0.25_0", "standing on the slab", "#9aa7b8")):
    z = np.load(O / f"foot/{f}.npz"); sources.append(O / f"foot/{f}.npz"); p, q = z["x"][:, 66:94].mean(1), z["y"][:, 66:94].mean(1); ax.plot(H, [p[k:k + 2].sum() / q[k:k + 2].sum() for k in K], color=colour, lw=2, label=label)
ax.axhline(1, color="#5b6773", lw=.8); ax.axvspan(0, .2137, color="#e4e4e4", alpha=.5, lw=0); ax.set_xlim(0, .9); ax.set_ylim(.9, 1.06); ax.set_xlabel("height above the slab, m (grey: the lowest row of patches)"); ax.set_ylabel("ours / path traced"); ax.legend(frameon=False); ax.set_title("One pillar on a slab under an even sky, every order", loc="left", fontsize=12, color=INK)
fig.savefig(out / "03_one_pillar_by_height.png", dpi=110, bbox_inches="tight"); plt.close(fig); figures.append(("03_one_pillar_by_height.png", "One pillar of 0.9 x 4.4 x 0.45 m, patches of 0.25 m, on a slab of 20 m: light on its front by the height."))
tb = table(["frame 0, every order, 256 samples, no Reconstructor", "", "PSNR, dB", "error in blocks of 8 x 8, %", "foot of the left pillar, ours / traced", "above it"], rows)
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figures)
intro = f"""<p>2026-12-30, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}, not merged. A defect repaired: no runtime optimisation, nothing about the reuse of learned factors, no new constant.</p>
<p><b>Cause:</b> the floor of these scenes is a slab 4.6 cm thick, and the pillars reach 3.6 cm into it. The part in the slab was not seen as covered, and light from the floor close by did not reach the bare part of partly covered cells.</p>
<p><b>Limits:</b> the inputs of the Global generators change on partly covered patches, so the generators of these scenes are to be trained after the repair. The size of the floor's patches (5 m) is a matter of its own.</p>"""
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL158F: the foot of a thing in a slab</title><style>{STYLE}</style></head><body><h1>WL158F: the foot of a thing in a slab</h1>{intro}{tb}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2026-12-30", machine="local RTX 5080", rows=rows), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
for r in rows: print(r)
