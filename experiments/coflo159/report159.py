"""report159.py --commit abc: the reviewer packages evaluation/158B (what covers a thing: LR3) and evaluation/159 (media in the first-hit renderer: Lego). Reads what cover_orders.py, first.py, orders.py, first_order.py, nodes.py, partition.py and
results/lego/bucket_view.py wrote (untracked)."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--commit", required=True); a = ap.parse_args(); ROOT, R = HERE.parents[1], Path("C:/Projects/ReST-GI/results"); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def package(out, title, log, intro, tables, figures, summary, sources):
    pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
    (out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style></head><body><h1>{title}</h1>{intro}{tables}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
    (out / "summary.json").write_text(json.dumps(dict(summary, worklog=log, commit=a.commit, date="2026-12-30", machine="local RTX 5080"), indent=1))
    (out / "manifest.json").write_text(json.dumps(dict(worklog=log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1)); print(out, [p.name for p in sorted(out.iterdir())])


def bare(axes):
    for ax in np.ravel(axes): ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]


# ---------------------------------------------------------------------------- 158B
from scipy.ndimage import gaussian_filter
out = ROOT / "evaluation/158B"; out.mkdir(parents=True, exist_ok=True); z = np.load(R / "spaceship/cover_orders.npz"); y = z["reference"]; sm = lambda x: gaussian_filter(x.mean(-1), 1.2); k = .85 / np.quantile(y, .97); q = sm(y)
fig, axes = plt.subplots(2, 3, figsize=(20, 8.4), gridspec_kw=dict(wspace=.02, hspace=.1)); numbers = {}
for j, (t, x) in enumerate((("path traced", y), ("before: the room counts as a cover of the sofa's back", z["before"]), ("now", z["now"]))):
    axes[0, j].imshow(shown(k * x), interpolation="nearest"), axes[0, j].set_title(t, fontsize=12, loc="left"); v = sm(x); d = 100 * (v - q) / (q + .02 * y.mean())
    if j: h = axes[1, j].imshow(d, cmap="RdBu_r", vmin=-25, vmax=25, interpolation="nearest"); axes[1, j].set_title("off path tracing", fontsize=11, loc="left"); numbers["before" if j == 1 else "now"] = {n: float(100 * (v[s].sum() / q[s].sum() - 1)) for n, s in dict(wall_beside_the_arm=(slice(185, 200), slice(62, 84)), wall_over_the_right_back=(slice(150, 160), slice(262, 380)), wall_over_the_left_back=(slice(146, 158), slice(100, 245))).items()}
bare(axes); axes[1, 0].set_visible(False); fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.03, pad=.03, aspect=70, extend="both").set_label("% of the light (smoothed over 1.2 pixels)"); fig.savefig(out / "01_lr3_every_order_before_and_now.png", dpi=80, bbox_inches="tight"); plt.close(fig)
covered = {"before": {"Sofa_0001": 48.0, "Picture": 42.7, "Vase_0002": 15.4, "Walls": 1.6, "blocks": 8.16, "light": 96.06}, "now": {"Sofa_0001": 13.9, "Picture": None, "Vase_0002": 5.2, "Walls": 1.1, "blocks": 7.70, "light": 96.71}}          # (cover_orders.log; Picture now: below .3)
t = table(["LR3 at rest, every order by repeated coupling, no generator", "before", "now"], [[n, *(("below 0.3" if covered[w][c] is None else f"{covered[w][c]:.1f}") for w in ("before", "now"))] for n, c in (("covered part of the sofa (Sofa_0001), %", "Sofa_0001"), ("of the picture on the wall, %", "Picture"), ("of a vase (Vase_0002), %", "Vase_0002"), ("of the walls, %", "Walls"))]
          + [["picture, blocks of 8 x 8 pixels off path tracing, %", "8.16", "7.70"], ["light, %", "96.1", "96.7"]] + [[n.replace("_", " ") + ", light off, %", f"{numbers['before'][n]:+.1f}", f"{numbers['now'][n]:+.1f}"] for n in numbers["now"]])
package(out, "WL158B: what stands in a room is not covered by its walls", "docs/worklogs/158B_WORKLOG_WHAT_COVERS_A_THING.md", f"<p>2026-12-30, local RTX 5080, canonical code, commit {a.commit}. A defect of worklog 154A, found by the session that trains the generators: a sofa 23 cm before a wall counted as covered by the room. Repaired: a closed mesh covers only what lies in its box, and nothing of a surface that stands in its box altogether. Inputs of a generator (bare shares, form factors) change on the patches concerned.</p>", t,
        [("01_lr3_every_order_before_and_now.png", "LR3 with every order of the light, beside path tracing, and what is off.")], dict(covered=covered, walls=numbers), [R / "spaceship/cover_orders.npz", R / "spaceship/cover_orders.log"])
# ---------------------------------------------------------------------------- 159
out = ROOT / "evaluation/159"; out.mkdir(parents=True, exist_ok=True); L = R / "lego"; o, n = np.load(L / "orders.npz"), np.load(L / "nodes.npz"); ref = {f: np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_lego_{f}.npz")[f"frame_{f}"].astype(np.float64) for f in (0, 16, 32)}; C = (slice(20, 370), slice(60, 470))
fig, axes = plt.subplots(2, 4, figsize=(22, 10.4), gridspec_kw=dict(wspace=.02, hspace=.1)); y = ref[16]; psnr = {}
for j, (t, x) in enumerate((("path traced (Mitsuba, volpathmis)", y), ("ours, two orders", o["2_16"]), ("ours, 4 orders", o["4_16"]), ("ours, 16 orders by repeated coupling", o["16_16"]))):
    axes[0, j].imshow(shown(x)[C], interpolation="nearest"), axes[0, j].set_title(t, fontsize=12, loc="left")
    if j: h = axes[1, j].imshow((shown(x) - shown(y)).mean(2)[C], cmap="RdBu_r", vmin=-.25, vmax=.25, interpolation="nearest"); axes[1, j].set_title("shown image less the reference", fontsize=11, loc="left")
bare(axes); axes[1, 0].set_visible(False); fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.025, pad=.03, aspect=70, extend="both"); fig.savefig(out / "01_lego_in_motion_by_orders.png", dpi=80, bbox_inches="tight"); plt.close(fig)
for m in (2, 4, 8, 16):
    v = [(100 * o[f"{m}_{f}"].mean() / ref[f].mean(), -10 * np.log10(((shown(o[f"{m}_{f}"]) - shown(ref[f]))[ref[f].sum(-1) > 1e-6] ** 2).mean())) for f in ref]; psnr[m] = [float(x) for x in np.mean(v, 0)]
fig, axes = plt.subplots(1, 3, figsize=(20, 6.2), gridspec_kw=dict(wspace=.02)); D = (slice(15, 135), slice(60, 215))
for ax, (t, w) in zip(axes, (("one scattering inside, by a physical walk (24 samples)", "physical"), ("its exits laid on the state's nodes", "by_physical"), ("by the state as it is", "by_kernel"))): ax.imshow(np.clip(n[w], 0, 1)[D] ** (1 / 2.2), interpolation="nearest"), ax.set_title(t, fontsize=12, loc="left")
bare(axes); fig.savefig(out / "02_light_after_one_scattering_inside.png", dpi=80, bbox_inches="tight"); plt.close(fig)
for s, f in (("01_lego_patch_partition_whole", "03_patch_partition_whole"), ("02_lego_patch_partition_details", "04_patch_partition_details"), ("03_bucket_lines", "05_bucket_patches_with_and_without_the_exception")): shutil.copy(L / f"partition/{s}.png", out / f"{f}.png")
t = table(["Lego in motion, 512 x 512, no generator, no Reconstructor", "light, %", "PSNR on the model, dB"], [[f"{m} orders, 32 samples", f"{v[0]:.1f}", f"{v[1]:.2f}"] for m, v in psnr.items()] + [["reference point: path tracing, 8 samples, OptiX, 27.1 ms", "", "25.2"]])
t += table(["time, medians of 10 frames in motion", "ms"], [["state (two orders)", "67.6"], ["image, 1 sample a pixel", "1.2"], ["a state of worklog 144, sampled, on an RTX 3090", "about 350,000"]])
package(out, "WL159: media in the first-hit renderer, and Lego", "docs/worklogs/159_WORKLOG_MEDIA_IN_THE_FIRST_HIT_RENDERER.md", f"<p>2026-12-30, local RTX 5080, canonical code, commit {a.commit}. Until now the first-hit renderer refused a scene with a medium. It draws Lego now, in motion. Neither its time nor its picture reaches the reference point. <b>Runtime Optimization</b>: scenes with a medium or absorbing glass by the kernels. <b>Global Factor Selective Reuse</b>: nothing measured, there is no generator for it.</p>", t,
        [("01_lego_in_motion_by_orders.png", "Frame 16 of the motion: what the light of further orders brings."), ("02_light_after_one_scattering_inside.png", "The order n = 1 of the yellow parts alone, three ways."), ("03_patch_partition_whole.png", "The patches as the camera sees them."), ("04_patch_partition_details.png", "Details, with the 5 x 5 nodes of the patches: studs of the bucket own star-shaped pieces of the flat face, and the stars are seen in our picture."), ("05_bucket_patches_with_and_without_the_exception.png", "The bucket alone, cut by the rule as it is, and without the exception that lets the borders of small faces follow mesh edges.")],
        dict(orders=psnr), [L / f for f in ("orders.npz", "nodes.npz", "first_image.log", "partition/03_bucket_lines.png")])
