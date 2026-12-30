"""report161a.py --out evaluation/161A --commit abc: WL161A: figures and reviewer package: the steps of a frame beside each other. Reads the main checkout's results/coflo161a/final and results/spaceship (against.py: against_*.json, .npz) and the
reference point's saved images (C:/Projects/NRC_Scenes; all untracked)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo158"), str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
LOG = "docs/worklogs/161A_WORKLOG_ONLY_WHAT_CHANGED_AND_STEPS_BESIDE_EACH_OTHER.md"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out
R, N, FRAMES, figures = Path("C:/Projects/ReST-GI/results/spaceship"), Path("C:/Projects/NRC_Scenes/Scenes/runs"), (0, 16, 32), []
z, d = np.load(N / "reference_spaceship.npz"), np.load(N / "denoised_Spaceship.npz"); im = lambda x: np.asarray(x, np.float64).reshape(360, 640, 3); truth = {k: im(z[f"frame_{k}"]) for k in FRAMES}
base = json.loads((N / "baseline.json").read_text())["Spaceship"]; dn = base["denoiser_ms"]; rows = {(r["mode"], r["spp"]): r["ms"] + dn for r in base["rows"]}
F = R.parent / "coflo161a/final"; RUNS = {"ours before (158E), generator": R / "c158/against_e_gen", "ours, generator": F / "against_gen", "ours, no generator": F / "against_nogen"}; data = {n: (json.loads(Path(f"{f}.json").read_text())["rows"], np.load(f"{f}.npz")) for n, f in RUNS.items()}
curves, ways = {}, {}
for n, (js, x) in data.items():
    curves[n] = []
    for r in js:
        q = [measures(im(x[f"{r['spp']}_{k}"]), truth[k]) for k in FRAMES]; m = {c: float(np.mean([v[c] for v in q])) for c in q[0]}; curves[n].append((r["spp"], r["ms"], m)); ways[f"{n}, {r['spp']} sample{'s' * (r['spp'] > 1)}"] = r["ms"], m, (lambda k, x=x, s=r["spp"]: im(x[f"{s}_{k}"]))
for n, mode, tag in (("NRC, OptiX", "nrc", "nrcB"), ("path tracing, OptiX", "ref", "ref")):
    curves[n] = []
    for s in (4, 16, 64):
        if f"{tag}{s}|0" not in d.files: continue
        q = [measures(im(d[f"{tag}{s}|{k}"]), truth[k]) for k in FRAMES]; m = {c: float(np.mean([v[c] for v in q])) for c in q[0]}; ms = {("nrcB", 64): 18.5, ("ref", 64): 20.7}.get((tag, s), rows.get((mode, s))); curves[n].append((s, ms, m)); ways[f"{n}, {s} samples"] = ms, m, (lambda k, t=f"{tag}{s}": im(d[f"{t}|{k}"]))
INK, MUTED, GRID = "#1f2933", "#5b6773", "#e4e4e4"; COLOUR = {"ours, no generator": "#2a78d6", "ours, generator": "#1baf7a", "ours before (158E), generator": "#9aa7b8", "NRC, OptiX": "#eb6834", "path tracing, OptiX": "#4a3aa7"}
fig, ax = plt.subplots(figsize=(12, 6.4))
for n, c in curves.items():
    x, y = [v[1] for v in c], [v[2]["psnr"] for v in c]; ax.plot(x, y, "-o", color=COLOUR[n], lw=2, ms=7, mec="white", mew=1.5, label=n)
    for s, ms, m in c: ax.annotate(str(s), (ms, m["psnr"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=MUTED)
ax.set_xlabel("ms a frame, denoiser or Reconstructor included"), ax.set_ylabel("PSNR, dB (shown image)"), ax.set_xlim(0, 34), ax.grid(color=GRID), ax.set_axisbelow(True), ax.legend(frameon=False, loc="lower right"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
ax.set_title("The Spaceship in motion: image against time; the numbers at the points are samples a pixel", loc="left", fontsize=12, color=INK); fig.savefig(out / "01_image_against_time.png", dpi=110, bbox_inches="tight"); plt.close(fig)
figures.append(("01_image_against_time.png", "PSNR against the time of a frame, means of frames 0, 16 and 32 against 32,768 path-traced samples, 640 x 360. The Reconstructor was trained on this scene, OptiX was not."))
FOUR = ["NRC, OptiX, 64 samples", "ours, no generator, 4 samples", "ours, generator, 4 samples"]


def bare(axes):
    for ax in np.ravel(axes): ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]


def images(file, k):
    y = truth[k]; row = [("path traced, 32,768 samples", y)] + [(f"{n}, {ways[n][0]:.1f} ms", ways[n][2](k)) for n in FOUR]; cut = lambda x: x[30:285, 85:540]
    fig, axes = plt.subplots(4, 2, figsize=(17, 20.5), gridspec_kw=dict(wspace=.02, hspace=.07))
    for j, (n, x) in enumerate(row):
        axes[j, 0].imshow(cut(shown(x)), interpolation="nearest"), axes[j, 0].set_title(n, fontsize=13, loc="left")
        if j: h = axes[j, 1].imshow(cut(np.abs(shown(x) - shown(y)).mean(2)), cmap="Reds", vmin=0, vmax=.06, interpolation="nearest"); m = measures(x, y); axes[j, 1].set_title(f"absolute error; {m['psnr']:.2f} dB, mean error {m['error']:.5f}, SSIM {m['ssim']:.4f}", fontsize=12, loc="left")
    bare(axes); axes[0, 1].set_visible(False)
    bar = fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.015, aspect=80, extend="max"); bar.set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours", fontsize=12); fig.savefig(out / file, dpi=75, bbox_inches="tight"); plt.close(fig)


for k, file in ((0, "02_the_images_frame_0.png"), (32, "03_the_images_frame_32.png")): images(file, k); figures.append((file, f"Frame {k}: path traced; NRC with 64 samples; ours with four samples, without and with the generator; right, where they are off."))
STEPS = {"Dining Room": [("66f49087, before", 16.19), ("one line, now", 15.53), ("camera beside", 15.21), (".. and the generator", 14.59), (".. and chains and source", 14.26)],
         "Spaceship with its generator": [("66f49087, before", 21.4), ("one line, now", 20.63), ("camera beside", 19.23), (".. and the generator", 19.32), (".. and chains and source", 18.36)]}
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharex=True, gridspec_kw=dict(wspace=.42))
for ax, (scene, steps) in zip(axes, STEPS.items()):
    y = np.arange(len(steps)); ax.barh(y, [v for _, v in steps], .62, color=["#9aa7b8"] + ["#1baf7a"] * (len(steps) - 1)); ax.set_yticks(y, [n for n, _ in steps]), ax.invert_yaxis(), ax.set_xlabel("ms a frame at four samples"), ax.set_title(scene, loc="left", fontsize=12, color=INK)
    [ax.text(v + .2, i, f"{v:.2f}", va="center", fontsize=10, color=INK) for i, (_, v) in enumerate(steps)]; ax.set_xlim(0, 25); [ax.spines[k].set_visible(False) for k in ("top", "right")]
fig.savefig(out / "04_steps_beside_each_other.png", dpi=110, bbox_inches="tight"); plt.close(fig); figures.append(("04_steps_beside_each_other.png", "The steps of a frame beside each other in streams of their own, one more on top of those above; medians of 96 frames in turns with the others of its run; the first bars are of runs of their own (the tables of the worklog). The runs are up to .4 ms apart, so the Spaceship's 19.23 and 19.32 do not differ."))
order = ["path tracing, OptiX, 64 samples", "NRC, OptiX, 64 samples", *(n for n in ways if n.startswith("ours"))]; t = table(["the Spaceship in motion, 640 x 360, means of frames 0, 16, 32", "ms a frame", "PSNR, dB", "mean error", "SSIM"], [[n, f"{ways[n][0]:.1f}", f"{ways[n][1]['psnr']:.2f}", f"{ways[n][1]['error']:.5f}", f"{ways[n][1]['ssim']:.4f}"] for n in order])
D = json.loads((F / "dining.json").read_text())
intro = f"""<p>2026-12-30, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}, not merged. Owner: "아까 네가 효용만 잰 B 방식 있잖아. 그거 착수 부탁해."; "비휴리스틱한 방법으로 최대한 잘 만들어봐."</p>
<p><b>Result:</b> the Spaceship at four samples with its generator in {ways['ours, generator, 4 samples'][0]:.1f} ms a frame, 21.4 before; without it {ways['ours, no generator, 4 samples'][0]:.1f}, 16.2 before. NRC with 64 samples: 18.5 ms, 38.82 dB. {D['text']}</p>
<p><b>How:</b> the steps of a build that do not need each other, and the camera's rays, go beside each other on the device. No light is passed over and no heuristic is added. A selective recomposition (B) was built as kept differences and was slower than composing whole; so were learned factors made for lit directions alone. Both are described in the worklog and not in the code.</p>
<p><b>Runtime Optimization:</b> all that is kept. <b>Global Factor Selective Reuse:</b> its rule is unchanged.</p>"""
pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL161A: the steps of a frame beside each other</title><style>{STYLE}</style></head><body><h1>WL161A: the steps of a frame beside each other</h1>{intro}{t}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2026-12-30", scene="Spaceship", machine="local RTX 5080", ways={n: dict(ms=w[0], **w[1]) for n, w in ways.items()}, steps=STEPS, dining=D), indent=1))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); sources = [q for f in RUNS.values() for q in (Path(f"{f}.json"), Path(f"{f}.npz"))] + [N / "reference_spaceship.npz", N / "denoised_Spaceship.npz", N / "baseline.json", R / "reconstructor_paths.pt"]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1))
for n in order: print(f"{n:45s} {ways[n][0]:5.1f} ms {ways[n][1]['psnr']:.2f} {ways[n][1]['error']:.5f} {ways[n][1]['ssim']:.4f}")
