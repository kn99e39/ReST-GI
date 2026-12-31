"""report162.py --out evaluation/162 --commit abc: worklog 162: figures and reviewer package: the three Spaceship scenes against NRC and path tracing. Reads what table.py reads"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
from table import FRAMES, NAMES, O, R, im, reference                    # noqa: E402
LOG = "docs/worklogs/162_WORKLOG_THREE_SPACESHIP_SCENES_AGAINST_NRC_AND_PATH_TRACING.md"; TITLE = dict(original="original (1.4 % of the light scattered twice and more)", pillars="among pillars (12.2 %)", floor="among pillars, floor of 0.5 (17.9 %)")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; T, figs, src = json.loads((O / "table.json").read_text()), [], [O / "table.json"]
CURVES = (("path tracing", "path tracing + OptiX", "#4a3aa7"), ("NRC, chosen settings", "NRC + OptiX, chosen settings", "#eb6834"), ("NRC, 4 iterations", "NRC + OptiX, 4 iterations", "#f0b429"), ("ours, no generator", "ours, no generator", "#2a78d6"), ("ours, generator", "ours, generator", "#1baf7a"))
fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), sharey=True, gridspec_kw=dict(wspace=.06))
for ax, (s, rows) in zip(axes, T.items()):
    for key, label, c in CURVES:
        p = [(m["ms"], m["psnr"], n.split(", ")[-1].split()[0]) for n, m in rows.items() if n.startswith(key + ", ") and m["ms"]]; ax.plot([q[0] for q in p], [q[1] for q in p], "-o", color=c, lw=2, ms=6, mec="white", mew=1.2, label=label)
        if key != "NRC, 4 iterations": [ax.annotate(q[2], q[:2], xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color="#5b6773") for q in p]
    ax.set_title(TITLE[s], loc="left", fontsize=11), ax.set_xlabel("ms a frame, denoiser or Reconstructor included"), ax.grid(color="#e4e4e4"), ax.set_axisbelow(True), ax.set_xlim(0, 36)
axes[0].set_ylabel("PSNR, dB (shown image)"), fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.07)); fig.savefig(out / "01_image_against_time.png", dpi=100, bbox_inches="tight"); plt.close(fig)
figs.append(("01_image_against_time.png", "The Spaceship in motion, 640 x 360: PSNR against the time of a frame, means of frames 0, 16 and 32; the numbers at the points are samples a pixel."))
for i, s in enumerate(NAMES):
    y = reference(s)[0]; d = np.load(R / f"denoised_{NAMES[s][0]}.npz"); g, q = (np.load(O / f"against_{s}_{k}.npz") for k in ("gen", "plain")); src += [O / f"against_{s}_gen.npz", O / f"against_{s}_plain.npz", R / f"denoised_{NAMES[s][0]}.npz"]; best = "nrcB" if s == "original" else "nrc"; ms = lambda n: T[s][n]["ms"]
    row = [("path traced, 32,768 samples", y), (f"NRC, 64 samples, OptiX, {ms(('NRC, 4 iterations' if s == 'original' else 'NRC, chosen settings') + ', 64 + OptiX'):.1f} ms", im(d[f"{best}64|0"])), (f"path tracing, 64 samples, OptiX, {ms('path tracing, 64 + OptiX'):.1f} ms", im(d["ref64|0"])),
           (f"ours, no generator, 4 samples, {ms('ours, no generator, 4 + Reconstructor'):.1f} ms", im(q["4_0"])), (f"ours, generator, 4 samples, {ms('ours, generator, 4 + Reconstructor'):.1f} ms", im(g["4_0"]))]
    fig, axes = plt.subplots(5, 2, figsize=(16, 24), gridspec_kw=dict(wspace=.02, hspace=.08))
    for j, (n, x) in enumerate(row):
        axes[j, 0].imshow(shown(x), interpolation="nearest"), axes[j, 0].set_title(n, loc="left", fontsize=13)
        if j: m = measures(x, y); h = axes[j, 1].imshow(np.abs(shown(x) - shown(y)).mean(2), cmap="Reds", vmin=0, vmax=.06, interpolation="nearest"); axes[j, 1].set_title(f"absolute error; {m['psnr']:.2f} dB, mean error {m['error']:.5f}, SSIM {m['ssim']:.4f}", loc="left", fontsize=12)
    for ax in axes.ravel(): ax.set_xticks([]), ax.set_yticks([])
    axes[0, 1].set_visible(False); fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.015, pad=.012, aspect=80, extend="max").set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours"); f = f"0{i + 2}_{s}_frame_0.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig); figs.append((f, f"Spaceship, {TITLE[s]}, frame 0."))
tb = "".join(f"<h2>{TITLE[s]}</h2>" + table(["", "ms a frame", "PSNR, dB", "mean error", "SSIM"], [[n, f"{m['ms']:.1f}" if m["ms"] else "", f"{m['psnr']:.2f}", f"{m['error']:.5f}", f"{m['ssim']:.4f}"] for n, m in r.items()]) for s, r in T.items()); pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL162: three Spaceship scenes</title><style>{STYLE}</style></head><body><h1>WL162: three Spaceship scenes against NRC and path tracing</h1><p>2026-12-31, local RTX 5080, canonical code {a.commit}, 640 x 360, in motion. Development measurements: the settings of NRC and of ours were chosen on this motion. What they say and their limits: {LOG}.</p>{pics}{tb}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2026-12-31", machine="local RTX 5080", scenes=T), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in [*src, *(O / f"reconstructor_{s}.pt" for s in NAMES), *(Path((O / f"{s}.generator").read_text().strip()) for s in NAMES)]}), indent=1)); print("OK")
