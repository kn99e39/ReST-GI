"""report158c.py --results results/spaceship --out evaluation/158C --commit abc: WL158C: figures and reviewer package: the Spaceship at four samples with its Global generator. Reads what against.py wrote (against_256b of WL158; c158/against_*),
c158/ways.json (the noise by the way of the light) and the reference point's saved images (C:/Projects/NRC_Scenes; all untracked)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
LOG = "docs/worklogs/158C_WORKLOG_THE_SPACESHIP_AT_FOUR_SAMPLES.md"
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True, type=Path) for k in ("results", "out")]; ap.add_argument("--commit", required=True); a = ap.parse_args(); R, out = a.results, a.out; out.mkdir(parents=True, exist_ok=True)
N, FRAMES, figures = Path("C:/Projects/NRC_Scenes/Scenes/runs"), (0, 16, 32), []
z, d = np.load(N / "reference_spaceship.npz"), np.load(N / "denoised_Spaceship.npz"); im = lambda x: np.asarray(x, np.float64).reshape(360, 640, 3); truth = {k: im(z[f"frame_{k}"]) for k in FRAMES}
OPTIX = {"path tracing, 64 samples, OptiX": (20.7, "ref64"), "NRC, 64 samples, OptiX": (18.5, "nrcB64")}
RUNS = {"before (WL158, no generator)": "against_256b", "now": "c158/against_paths2", "now, no generator": "c158/against_plain2", "now, four directions": "c158/against_paths4"}
data = {n: (json.loads((R / f"{f}.json").read_text()), np.load(R / f"{f}.npz")) for n, f in RUNS.items() if (R / f"{f}.json").exists()}
ways = {n: (ms, lambda k, q=q: im(d[f"{q}|{k}"])) for n, (ms, q) in OPTIX.items()}
for n, (j, x) in data.items():
    for r in j["rows"]:
        if r["spp"] in ((4,) if n != "now" else (1, 4, 6, 8, 16)): ways[f"{n}, {r['spp']} sample{'s' * (r['spp'] > 1)}"] = (r["ms"], lambda k, x=x, s=r["spp"]: im(x[f"{s}_{k}"]))
score = {n: [measures(x(k), truth[k]) for k in FRAMES] for n, (_, x) in ways.items()}; mean = {n: {q: float(np.mean([v[q] for v in s])) for q in s[0]} for n, s in score.items()}
FOUR = ["NRC, 64 samples, OptiX", "before (WL158, no generator), 4 samples", "now, 4 samples"]


def bare(axes):
    for ax in np.ravel(axes): ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]


def images(file, k):
    y = truth[k]; row = [("path traced, 32,768 samples", y)] + [(n, ways[n][1](k)) for n in FOUR]; cut = lambda x: x[30:285, 85:540]
    fig, axes = plt.subplots(4, 2, figsize=(17, 20.5), gridspec_kw=dict(wspace=.02, hspace=.07))
    for j, (n, x) in enumerate(row):
        axes[j, 0].imshow(cut(shown(x)), interpolation="nearest"), axes[j, 0].set_title(n, fontsize=13, loc="left")
        if j: h = axes[j, 1].imshow(cut(np.abs(shown(x) - shown(y)).mean(2)), cmap="Reds", vmin=0, vmax=.06, interpolation="nearest"); m = measures(x, y); axes[j, 1].set_title(f"absolute error; {m['psnr']:.2f} dB, mean error {m['error']:.5f}, SSIM {m['ssim']:.4f}", fontsize=12, loc="left")
    bare(axes); axes[0, 1].set_visible(False)
    bar = fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.015, aspect=80, extend="max"); bar.set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours", fontsize=12); fig.savefig(out / file, dpi=75, bbox_inches="tight"); plt.close(fig)


def details(file, k):
    boxes = [("canopy", 85, 250), ("engine", 60, 410), ("foot and ramp", 195, 300)]; row = [("path traced", truth[k])] + [(n, ways[n][1](k)) for n in FOUR]
    fig, axes = plt.subplots(3, 4, figsize=(18, 13.6), gridspec_kw=dict(wspace=.02, hspace=.09))
    for i, (t, r, c) in enumerate(boxes):
        for j, (n, x) in enumerate(row): axes[i, j].imshow(shown(x)[r:r + 80, c:c + 80], interpolation="nearest"), axes[i, j].set_title(f"{t}: {n.split(' (')[0] + (', 4 samples' if '(' in n else '')}", fontsize=11, loc="left")
    bare(axes); fig.savefig(out / file, dpi=80, bbox_inches="tight"); plt.close(fig)


def noise(file, w):
    names = list(w["before"]["share"]); fig, ax = plt.subplots(figsize=(11, 4.6)); y = np.arange(len(names))
    for dy, (t, c) in zip((-.19, .19), (("before", "#9aa7b8"), ("now", "#2a6fb0"))): ax.barh(y + dy, [w[t]["power"] * w[t]["share"][n] for n in names], .36, color=c, label=f"{t}: {w[t]['psnr']:.1f} dB in all")
    ax.set_yticks(y, names), ax.invert_yaxis(), ax.set_xlabel("squared noise of four samples, shown image, x 1e-4 (frame 0, before any filter)"), ax.legend(frameon=False, loc="lower right"), ax.grid(axis="x", color="#e4e4e4"), ax.set_axisbelow(True)
    [ax.spines[s].set_visible(False) for s in ("top", "right")]; fig.savefig(out / file, dpi=110, bbox_inches="tight"); plt.close(fig)


images("01_the_spaceship_at_4_samples_and_its_error.png", 0); figures.append(("01_the_spaceship_at_4_samples_and_its_error.png", "Frame 0 of the motion: path traced; NRC with 64 samples and the OptiX denoiser; ours with four samples as in worklog 158 and now; right, where they are off."))
details("02_details_canopy_engine_foot.png", 0); figures.append(("02_details_canopy_engine_foot.png", "Details of the figure before, 80 x 80 pixels each."))
images("03_frame_32.png", 32); figures.append(("03_frame_32.png", "As figure 1, frame 32."))
if (R / "c158/ways.json").exists(): noise("04_where_the_noise_came_from.png", json.loads((R / "c158/ways.json").read_text())); figures.append(("04_where_the_noise_came_from.png", "Which way of the camera's direct light made the noise of four samples, before any filter: before this record and now."))
t = table(["the Spaceship in motion, 640 x 360, means of frames 0, 16, 32", "ms a frame", "PSNR, dB", "mean error", "SSIM"], [[n, f"{ways[n][0]:.1f}", f"{m['psnr']:.2f}", f"{m['error']:.5f}", f"{m['ssim']:.4f}"] for n, m in mean.items()])
m, o = mean["now, 4 samples"], mean["NRC, 64 samples, OptiX"]; ahead = [m["psnr"] > o["psnr"], m["error"] < o["error"], m["ssim"] > o["ssim"]]
verdict = "ahead of it by all three measures" if all(ahead) else "ahead of it in " + (" and ".join(n for n, v in zip(("PSNR", "mean error", "SSIM"), ahead) if v) or "none of the three") + ", behind it in " + " and ".join(n for n, v in zip(("PSNR", "mean error", "SSIM"), ahead) if not v)
intro = f"""<p>2026-12-30, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}. Owner: "Spaceship에서 4 spp를 NRC 64 spp보다 뛰어나게 만들어. error와 PSNR 모두. 그리고 추가로, SSIM도 같이 평가해주라."; to be done once the scene's Global generator had been trained.</p>
<p><b>Result:</b> four samples a pixel against NRC with 64 and the OptiX denoiser: {verdict}: {m['psnr']:.2f} against {o['psnr']:.2f} dB, mean error {m['error']:.5f} against {o['error']:.5f}, SSIM {m['ssim']:.4f} against {o['ssim']:.4f}. <b>In time it is behind:</b> {ways['now, 4 samples'][0]:.1f} ms a frame against 18.5 (its denoiser's guides are not counted). Path tracing with 64 samples and OptiX is nearer to the reference than both. Our Reconstructor was trained on this scene, OptiX was not.</p>
<p><b>Runtime Optimization:</b> none. <b>Global Factor Selective Reuse:</b> nothing changed in it; a defect in how a learned state is put together with this scene's glass was repaired.</p>"""
pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL158C: the Spaceship at four samples</title><style>{STYLE}</style></head><body><h1>WL158C: the Spaceship at four samples</h1>{intro}{t}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2026-12-30", scene="Spaceship", machine="local RTX 5080", means=mean, frames=score, ms={n: w[0] for n, w in ways.items()}), indent=1))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); sources = [q for f in RUNS.values() for q in (R / f"{f}.json", R / f"{f}.npz") if q.exists()] + [N / "reference_spaceship.npz", N / "denoised_Spaceship.npz"] + [q for q in (R / "c158/ways.json", R / "reconstructor_paths.pt") if q.exists()]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
for n, v in mean.items(): print(f"{n:45s} {ways[n][0]:5.1f} ms {v['psnr']:.2f} {v['error']:.5f} {v['ssim']:.4f}")
