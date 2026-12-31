"""report161b.py --out evaluation/161B: WL161B: what finer light where it is needed could bring, and the Spaceship at 1920 x 1080. Reads results/coflo162 and C:/Projects/NRC_Scenes/Scenes/runs (fhd_*), all untracked"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
LOG = "docs/worklogs/161B_WORKLOG_WHAT_FINER_LIGHT_WHERE_IT_IS_NEEDED_COULD_BRING.md"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args(); out = a.out; O, N = Path("C:/Projects/ReST-GI/results/coflo162"), Path("C:/Projects/NRC_Scenes/Scenes/runs"); figs, src = [], []
b = lambda v, k=2: v.reshape(v.shape[0] // k, k, v.shape[1] // k, k, 3).mean((1, 3))
fig, axes = plt.subplots(2, 3, figsize=(19, 7.6), gridspec_kw=dict(wspace=.03, hspace=.14))
for j, (n, t) in enumerate((("floor_in5", "floor in patches of 5 m"), ("floor_in2.44", "the middle 12 m in 2.4 m"), ("floor_in1.22", "the middle 12 m in 1.2 m"))):
    z = np.load(O / f"kept/{n}/orders.npz"); src.append(O / f"kept/{n}/orders.npz"); x, y = z["clean"].astype(float), z["reference"].astype(float); axes[0, j].imshow(shown(x), interpolation="nearest"); axes[0, j].set_title(t, loc="left", fontsize=12)
    h = axes[1, j].imshow((shown(b(x)) - shown(b(y))).mean(2), cmap="RdBu_r", vmin=-.06, vmax=.06, interpolation="nearest"); axes[1, j].set_title(f"ours - path traced; {measures(x, y)['psnr']:.2f} dB", loc="left", fontsize=12)
for ax in axes.ravel(): ax.set_xticks([]), ax.set_yticks([])
fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.035, pad=.03, aspect=80, extend="both").set_label("difference of the shown image, 0 to 1 (sRGB), mean of the colours"); fig.savefig(out / "01_floor_finer_where_things_stand.png", dpi=75, bbox_inches="tight"); plt.close(fig)
figs.append(("01_floor_finer_where_things_stand.png", "Spaceship among pillars on a floor of reflectance 0.5, frame 0, every order composed, 256 samples, no Reconstructor."))
T = json.loads((N / "fhd_table.json").read_text())["rows"]; fig, ax = plt.subplots(figsize=(11, 5.6))
for k, c in (("path tracing", "#4a3aa7"), ("NRC", "#eb6834"), ("ours, no generator", "#2a78d6"), ("ours, generator", "#1baf7a")):
    p = [(v["ms"], v["psnr"], n.split(" + ")[0].split()[-1]) for n, v in T.items() if n.startswith(k + " ")]; ax.plot([q[0] for q in p], [q[1] for q in p], "-o", color=c, lw=2, ms=7, mec="white", mew=1.5, label=k + (" + OptiX" if "ours" not in k else " + Reconstructor")); [ax.annotate(q[2], q[:2], xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color="#5b6773") for q in p]
ax.set_xlabel("ms a frame, denoiser or Reconstructor included"); ax.set_ylabel("PSNR, dB (shown image)"); ax.set_xlim(0, 50); ax.grid(color="#e4e4e4"); ax.set_axisbelow(True); ax.legend(frameon=False, loc="lower right"); ax.set_title("The Spaceship in motion at 1920 x 1080; the numbers at the points are samples a pixel", loc="left", fontsize=12); fig.savefig(out / "02_full_hd_image_against_time.png", dpi=110, bbox_inches="tight"); plt.close(fig)
figs.append(("02_full_hd_image_against_time.png", "PSNR against the time of a frame, means of frames 0, 16 and 32 against 8,192 path-traced samples. The time of the OptiX denoiser's guides is not in it; the Reconstructor was trained at 640 x 360."))
z, y = np.load(O / "fhd/ours_gen.npz"), {0: np.load(N / "fhd_reference_0.npz")["frame_0"].astype(float)}; d = np.load(N / "fhd_denoised.npz"); src += [O / "fhd/ours_gen.npz", O / "fhd/ours_nogen.npz", N / "fhd_reference_0.npz", N / "fhd_denoised.npz", N / "fhd_table.json"]; cut = lambda v: v[250:830, 560:1500]
row = [("path traced, 8,192 samples", y[0], None), ("NRC, 16 samples, OptiX, 34.1 ms", d["nrcB16|0"], 1), ("path tracing, 16 samples, OptiX, 32.3 ms", d["ref16|0"], 1), ("ours, generator, 2 samples, 33.8 ms", z["2_0"], 1)]; fig, axes = plt.subplots(4, 2, figsize=(17, 21.5), gridspec_kw=dict(wspace=.02, hspace=.07))
for j, (n, x, e) in enumerate(row):
    x = x.astype(float); axes[j, 0].imshow(cut(shown(x)), interpolation="nearest"); axes[j, 0].set_title(n, loc="left", fontsize=13)
    if e: m = measures(x, y[0]); h = axes[j, 1].imshow(cut(np.abs(shown(x) - shown(y[0])).mean(2)), cmap="Reds", vmin=0, vmax=.06, interpolation="nearest"); axes[j, 1].set_title(f"absolute error; {m['psnr']:.2f} dB, mean error {m['error']:.5f}, SSIM {m['ssim']:.4f}", loc="left", fontsize=12)
for ax in axes.ravel(): ax.set_xticks([]), ax.set_yticks([])
axes[0, 1].set_visible(False); fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.015, aspect=80, extend="max").set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours"); fig.savefig(out / "03_full_hd_frame_0.png", dpi=75, bbox_inches="tight"); plt.close(fig); figs.append(("03_full_hd_frame_0.png", "Frame 0 at 1920 x 1080 (a part of the picture) at about the same time."))
tb = table(["the Spaceship in motion, 1920 x 1080", "ms a frame", "PSNR, dB", "mean error", "SSIM"], [[n, f"{v['ms']:.1f}", f"{v['psnr']:.2f}", f"{v['error']:.5f}", f"{v['ssim']:.4f}"] for n, v in T.items()]); pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL161B</title><style>{STYLE}</style></head><body><h1>WL161B: finer light where it is needed (an estimate), and the Spaceship at Full HD</h1><p>2026-12-31, local RTX 5080, canonical code 27b14141, nothing changed in it. Trials that know where finer patches help: an upper bound of what a method could bring that has to find it out. Numbers and limits: {LOG}.</p>{tb}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit="27b14141", date="2026-12-31", machine="local RTX 5080", full_hd=T), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
