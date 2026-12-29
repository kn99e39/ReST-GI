"""report158a.py --results results/spaceship --out evaluation/158A --commit abc: WL158A: figures and reviewer package: the Dining Room's Reconstructor that is told the light sample by sample. Reads what default.py (dining_*_b, dining_*_final),
steady.py, film.py, other_scenes.py, sofa_price.py and dining_price.py wrote, and the reference point's saved images (results/state_numbers; all untracked)."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
LOG = "docs/worklogs/158A_WORKLOG_THE_LIGHT_SAMPLE_BY_SAMPLE.md"
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True, type=Path) for k in ("results", "out")]; ap.add_argument("--commit", required=True); a = ap.parse_args(); R, out = a.results, a.out; out.mkdir(parents=True, exist_ok=True)
S, FRAMES, figures, read = Path("results/state_numbers"), (0, 16, 32), [], lambda n: json.loads((R / n).read_text())
z, d, before, now = np.load(S / "reference.npz"), np.load(S / "walls/out/denoised5_5080.npz"), np.load(R / "dining_quality_b.npz"), np.load(R / "dining_quality_final.npz"); im = lambda x: np.asarray(x, np.float64).reshape(512, 512, 3)
truth = {k: im(z[f"frame_{i}"]) for i, k in enumerate(FRAMES)}; T = {n: {(r["arm"], r["spp"]): r["frame"] for r in read(f"dining_time_{t}.json")} for n, t in (("before", "b"), ("now", "final"))}; NRC_MS = 22.1
ways = {"NRC, 64 samples, OptiX": (NRC_MS, lambda k: im(d[f"NRC 64|{k}"]))}
for n in (1, 2, 4):
    ways[f"before (155A), {n} sample{'s' * (n > 1)}"] = (T["before"]["by_default", n], lambda k, n=n: im(before[f"by_default, {n}, {k}"])); ways[f"now, {n} sample{'s' * (n > 1)}"] = (T["now"]["by_default", n], lambda k, n=n: im(now[f"by_default, {n}, {k}"]))
score = {n: [measures(x(k), truth[k]) for k in FRAMES] for n, (_, x) in ways.items()}; mean = {n: {q: float(np.mean([v[q] for v in s])) for q in s[0]} for n, s in score.items()}


def bare(axes):
    for ax in np.ravel(axes): ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]


def images(file, k=16):
    y = truth[k]; row = [("path traced, 8,192 samples", y)] + [(n, ways[n][1](k)) for n in ("NRC, 64 samples, OptiX", "before (155A), 4 samples", "now, 4 samples")]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.6), gridspec_kw=dict(wspace=.02, hspace=.09))
    for j, (n, x) in enumerate(row):
        axes[0, j].imshow(shown(x), interpolation="nearest"), axes[0, j].set_title(n, fontsize=12, loc="left")
        e = np.abs(shown(x) - shown(y)).mean(2); h = axes[1, j].imshow(e, cmap="Reds", vmin=0, vmax=.06, interpolation="nearest"); m = measures(x, y)
        axes[1, j].set_title("absolute error" if not j else f"{m['psnr']:.2f} dB, mean error {m['error']:.5f}, SSIM {m['ssim']:.4f}", fontsize=11, loc="left")
    bare(axes); axes[1, 0].set_visible(False)
    bar = fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.025, pad=.02, aspect=80, extend="max"); bar.set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours", fontsize=11); fig.savefig(out / file, dpi=90, bbox_inches="tight"); plt.close(fig)


def details(file, k=16):
    boxes = [("window blinds", 80, 430), ("ceramics", 255, 215), ("lamp", 130, 280)]; row = [("path traced", truth[k])] + [(n, ways[n][1](k)) for n in ("NRC, 64 samples, OptiX", "before (155A), 4 samples", "now, 4 samples")]
    fig, axes = plt.subplots(3, 4, figsize=(16, 12.4), gridspec_kw=dict(wspace=.02, hspace=.1))
    for i, (t, r, c) in enumerate(boxes):
        for j, (n, x) in enumerate(row): axes[i, j].imshow(shown(x)[r:r + 80, c:c + 80], interpolation="nearest"), axes[i, j].set_title(f"{t}: {n}", fontsize=11, loc="left")
    bare(axes); fig.savefig(out / file, dpi=80, bbox_inches="tight"); plt.close(fig)


def sofa(file):
    from scipy.ndimage import gaussian_filter
    s, y = np.load(R / "sofa_price.npz"), np.load("results/lr3_bands/final/lr3_reference.npz")["n2"].astype(np.float32); cut = lambda x: x[185:275, 60:165]; top = np.quantile(cut(y), .98) / .85; sm = lambda x: gaussian_filter(x.mean(-1), 1.2)
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), gridspec_kw=dict(wspace=.03, hspace=.12))
    for j, (t, x) in enumerate((("path traced, 2,048 samples", y), ("price 4e-5 (the default)", s["default"]), ("price 2e-5", s["price_2e-5"]), ("every direction", s["all_directions"]))):
        axes[0, j].imshow(shown(cut(x) / top), interpolation="nearest"), axes[0, j].set_title(t, fontsize=12, loc="left")
        if j: h = axes[1, j].imshow(100 * cut((sm(x) - sm(y)) / (sm(y) + .02 * y.mean())), cmap="RdBu_r", vmin=-30, vmax=30, interpolation="nearest"); axes[1, j].set_title("off path tracing", fontsize=11, loc="left")
    bare(axes); axes[1, 0].set_visible(False); bar = fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.03, pad=.03, aspect=70, extend="both"); bar.set_label("% of the light (smoothed over 1.2 pixels)", fontsize=11); fig.savefig(out / file, dpi=80, bbox_inches="tight"); plt.close(fig)


images("01_the_dining_room_at_4_samples_and_its_error.png"); figures.append(("01_the_dining_room_at_4_samples_and_its_error.png", "Frame 16 of the motion: path traced, NRC with 64 samples and the OptiX denoiser, ours with four samples by the network before and by the present one; below, where they are off, one scale."))
details("02_details_blinds_ceramics_lamp.png"); figures.append(("02_details_blinds_ceramics_lamp.png", "Details of the figure before."))
shutil.copy(R / "film158a/film.gif", out / "03_film_4_samples_before_left_now_right.gif"); figures.append(("03_film_4_samples_before_left_now_right.gif", "48 frames of the motion at four samples a pixel: the network before (left) and now (right), the same rays (a film; the PDF shows its first frame)."))
sofa("04_lr3_armrest_and_the_price_of_a_direction.png"); figures.append(("04_lr3_armrest_and_the_price_of_a_direction.png", "LR3, the light scattered twice, no generator: the rounded edge of the armrest is 15 % too bright where a direction's price is 4e-5 (the default), and right with 2e-5. The wall above the sofa's back is too bright with every price."))
steady, other, price = read("steady.json"), {k: read(f"other_{k}.json") for k in ("ship", "lr3")}, dict(frames={n: {r["spp"]: r["frame"] for r in read(f"price_time_{n}.json") if r["arm"] == "by_default"} for n in (2, 4)}, scores=read("measures_price_2.json")["ours 4 + Reconstructor"])
span = lambda v, f: f"{min(v):{f}} to {max(v):{f}}"; at = lambda s, w, n: next(r["psnr"] for r in other[s]["rows"] if (r["way"], r["spp"]) == (w, n))
t = table(["the Dining Room in motion, 512 x 512, means of frames 0, 16, 32", "ms a frame", "PSNR, dB", "mean error", "SSIM"], [[n, f"{ways[n][0]:.1f}", f"{m['psnr']:.2f}", f"{m['error']:.5f}", f"{m['ssim']:.4f}"] for n, m in mean.items()])
t += table(["frame 16, 4 samples, 12 seeds of the camera", "PSNR, dB", "mean error", "SSIM", "change from seed to seed, rms, of 255"], [[n, span(steady[k]["psnr"], ".2f"), span(steady[k]["error"], ".5f"), span(steady[k]["ssim"], ".4f"), f"{255 * steady[k]['flicker_rms']:.2f}"] for n, k in (("before (155A)", "kept"), ("now", "new"))])
t += table(["other scenes, 4 samples, against the same state without noise, dB", "Spaceship", "LR3"], [[n, *(f"{at(s, w, 4):.1f}" for s in ("ship", "lr3"))] for n, w in (("as it is, the pixels' own samples", "as it is, own samples"), ("as it is, all samples under the pixel filter", "as it is, under the tent"), ("the Dining Room's present network", "Dining Room's new (32)"))])
t += table(["price of a direction", "4e-5 (the default)", "2e-5"], [["Dining Room, ms a frame, 4 samples", *(f"{price['frames'][n][4]:.1f}" for n in (4, 2))], ["Dining Room, PSNR, dB, 4 samples", f"{mean['now, 4 samples']['psnr']:.2f}", f"{price['scores']['psnr']:.2f}"]])
m, o = mean["now, 4 samples"], mean["NRC, 64 samples, OptiX"]
intro = f"""<p>2026-12-30, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}. Owner: "Spaceship에서 4 spp를 NRC 64 spp보다 뛰어나게 만들어. error와 PSNR 모두. 그리고 추가로, SSIM도 같이 평가해주라. 이건 Dining Room도 포함이야." and, to this result as the default, "2, 3 진행해줘."</p>
<p><b>Result:</b> in the Dining Room four samples a pixel are nearer to path tracing than NRC with 64 and the OptiX denoiser by all three measures: {m['psnr']:.2f} against {o['psnr']:.2f} dB, mean error {m['error']:.5f} against {o['error']:.5f}, SSIM {m['ssim']:.4f} against {o['ssim']:.4f}, in {ways['now, 4 samples'][0]:.1f} against {NRC_MS} ms. Our network was trained on this scene, OptiX was not. One scene; the Spaceship waits for its generator.</p>
<p><b>Runtime Optimization:</b> none, a frame takes {ways['now, 4 samples'][0] - ways['before (155A), 4 samples'][0]:.1f} ms more. <b>Global Factor Selective Reuse:</b> nothing changed.</p>"""
pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL158A: the light sample by sample</title><style>{STYLE}</style></head><body><h1>WL158A: the light sample by sample</h1>{intro}{t}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2026-12-30", scene="Dining Room", machine="local RTX 5080", means=mean, frames=score, ms={n: w[0] for n, w in ways.items()}, seeds=steady, other_scenes=other, price=price), indent=1))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); sources = [R / n for n in ("dining_quality_b.npz", "dining_quality_final.npz", "dining_time_b.json", "dining_time_final.json", "steady.json", "other_ship.json", "other_lr3.json", "sofa_price.npz", "price_time_2.json", "price_time_4.json", "measures_price_2.json", "film158a/frames.npz", "dining_samples.pt")]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
for n, v in mean.items(): print(f"{n:28s} {ways[n][0]:5.1f} ms {v['psnr']:.2f} {v['error']:.5f} {v['ssim']:.4f}")
