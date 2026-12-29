"""report158.py --results results/spaceship --out evaluation/158 --commit abc: WL158: figures and reviewer package: the Spaceship in motion beside the reference point (C:/Projects/NRC_Scenes). Reads what against.py (against_256b,
against_4096), trials.py (clean_*), partition.py and results/coflo155a's Dining Room runs (dining_*_b) wrote, and runs/baseline.json, denoised_Spaceship.npz and reference_spaceship.npz of the reference point (all untracked)."""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import FONT, STYLE, print_pdf, table                     # noqa: E402
from report156 import curve, plt                                        # noqa: E402
from PIL import Image, ImageDraw                                        # noqa: E402
LOG, NRC = "docs/worklogs/158_WORKLOG_THE_SPACESHIP_IN_MOTION.md", Path("C:/Projects/NRC_Scenes/Scenes/runs")
ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", required=True, type=Path) for k in ("results", "out")]; ap.add_argument("--commit", required=True); a = ap.parse_args(); R, out = a.results, a.out; out.mkdir(parents=True, exist_ok=True)
ours = {b: json.loads((R / f"against_{f}.json").read_text())["rows"] for b, f in ((256, "256b"), (4096, "4096"))}; base = json.loads((NRC / "baseline.json").read_text())["Spaceship"]
images, other, truth = {b: np.load(R / f"against_{f}.npz") for b, f in ((256, "256b"), (4096, "4096"))}, np.load(NRC / "denoised_Spaceship.npz"), np.load(NRC / "reference_spaceship.npz"); figures = []


def sheet(rows, W, H, file, text):
    gap, top = 8, 26
    fig = Image.new("RGB", (max(map(len, rows)) * (W + gap) - gap, len(rows) * (H + gap + top)), "white"); draw = ImageDraw.Draw(fig)
    for i, row in enumerate(rows):
        for j, (t, x) in enumerate(row):
            draw.text((j * (W + gap), i * (H + gap + top) + 3), t, font=FONT(15, True), fill="black")
            fig.paste(Image.fromarray((255 * np.clip(x, 0, 1) + .5).astype(np.uint8)).resize((W, H), Image.LANCZOS if x.shape[1] >= W else Image.BICUBIC), (j * (W + gap), i * (H + gap + top) + top))
    fig.save(out / file, optimize=True); figures.append((file, text))


ms = lambda mode, n: next(r for r in base["rows"] if (r["mode"], r["spp"]) == (mode, n)); row = lambda b, n: next(r for r in ours[b] if r["spp"] == n); show = lambda x: curve(3 * np.asarray(x, np.float64))
pick = lambda k: [(f"path traced, 32,768 samples", truth[f"frame_{k}"]), (f"path tracing 64 + OptiX, {ms('ref', 64)['ms'] + base['denoiser_ms']:.1f} ms", other[f"ref64|{k}"]), (f"NRC 64 + OptiX, {ms('nrcB', 64)['ms'] + base['denoiser_ms']:.1f} ms", other[f"nrcB64|{k}"]),
                  *((f"ours, {n} samples, {row(256, n)['ms']:.1f} ms", images[256][f"{n}_{k}"]) for n in (4, 8, 16))]
sheet([[(t, show(x)) for t, x in pick(k)[i:i + 3]] for k in (0, 32) for i in (0, 3)], 640, 360, "01_the_spaceship_in_motion_beside_the_reference_point.png", "Frames 0 and 32 of the motion, three times as bright as they are. Ours with the Reconstructor that was trained on this scene, 256 patches a backdrop sheet; the times are those of a whole frame, for OptiX without the making of its guides.")
crop = lambda x, y0, x0: np.asarray(x)[y0:y0 + 110, x0:x0 + 160]
sheet([[(t, show(crop(x, y, z))) for t, x in pick(16)] for y, z in ((65, 200), (45, 330), (225, 200))], 400, 275, "02_details_cabin_engine_floor.png", "Frame 16, details: the cabin behind the glass, the engines, the floor under the ship.")


def error(x, y):
    e = (np.asarray(x, np.float64) - y) / np.maximum(y, .02); return plt.get_cmap("RdBu_r")(np.clip(.5 + .5 * e.mean(2) / .15, 0, 1))[..., :3]


shutil.copy(R / "floor_error.png", out / "03_error_without_noise_before.png"); figures.append(("03_error_without_noise_before.png", "Before the camera asked what moving shapes take of the sky: the scene, and the relative error of images without noise with 4,096 and with 256 patches a backdrop sheet (red: too bright, full colour at 15 %), frames 0, 16 and 32. The borders of the patches are seen under the ship in both."))
sheet([[(f"frame {k}", show(truth[f"frame_{k}"])), *((f"error, {b:,} patches a sheet at most", error(np.load(R / f"clean_{b}_{k}.npy"), truth[f"frame_{k}"].astype(np.float64))) for b in (4096, 256))] for k in (0, 16, 32)], 640, 360, "04_error_without_noise_now.png", "The same now. What is left lies in the cabin (blue: too dark, no generator was used, the light of many bounces is missing), at edges and close to the ship on the floor.")


def error_maps(file, top=.06):
    """The absolute error of the shown images (sRGB, white 1, mean of the three colours), one scale for all: the frames below each other, a way of making them a column."""
    srgb = lambda x: curve(np.asarray(x, np.float64)); t = lambda m, n: ms(m, n)["ms"] + base["denoiser_ms"]
    ways = [("path tracing, 4 samples, OptiX", t("ref", 4), lambda k: other[f"ref4|{k}"]), ("NRC, 4 samples, OptiX", t("nrcB", 4), lambda k: other[f"nrcB4|{k}"]), ("ours, 4 samples, Reconstructor", row(256, 4)["ms"], lambda k: images[256][f"4_{k}"]),
            ("path tracing, 64 samples, OptiX", t("ref", 64), lambda k: other[f"ref64|{k}"]), ("NRC, 64 samples, OptiX", t("nrcB", 64), lambda k: other[f"nrcB64|{k}"])]
    fig, axes = plt.subplots(3, 1 + len(ways), figsize=(4.05 * (1 + len(ways)), 8.6), gridspec_kw=dict(wspace=.03, hspace=.3)); told = {}
    for i, k in enumerate((0, 16, 32)):
        y = truth[f"frame_{k}"]; axes[i, 0].imshow(show(y)), axes[i, 0].set_title(f"frame {k}, path traced (x 3)", fontsize=11, loc="left")
        for ax, (name, time, x) in zip(axes[i, 1:], ways):
            e = np.abs(srgb(x(k)) - srgb(y)); db = -10 * np.log10(((srgb(x(k)) - srgb(y)) ** 2).mean()); told.setdefault(name, []).append(db)
            im = ax.imshow(e.mean(2), cmap="Reds", vmin=0, vmax=top, interpolation="nearest"); ax.set_title(f"{name}\n{time:.1f} ms, {db:.2f} dB, mean error {e.mean():.4f}", fontsize=10, loc="left")
    for ax in axes.flat: ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=.025, pad=.03, aspect=70, extend="max"); bar.set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours", fontsize=11)
    fig.savefig(out / file, dpi=100, bbox_inches="tight"), plt.close(fig); return told


def error_large(file, k=16, top=.06):
    """One frame of error_maps, large, on the same scale: the three ways at four samples, and below them their images."""
    srgb = lambda x: curve(np.asarray(x, np.float64)); y = truth[f"frame_{k}"]; ways = [("path tracing, 4 samples, OptiX", other[f"ref4|{k}"]), ("NRC, 4 samples, OptiX", other[f"nrcB4|{k}"]), ("ours, 4 samples, Reconstructor", images[256][f"4_{k}"])]
    fig, axes = plt.subplots(2, 3, figsize=(20, 8.6), gridspec_kw=dict(wspace=.02, hspace=.14))
    for j, (name, x) in enumerate(ways):
        e = np.abs(srgb(x) - srgb(y)); im = axes[0, j].imshow(e.mean(2), cmap="Reds", vmin=0, vmax=top, interpolation="nearest"); axes[1, j].imshow(show(x), interpolation="nearest")
        axes[0, j].set_title(f"{name}\n{-10 * np.log10(((srgb(x) - srgb(y)) ** 2).mean()):.2f} dB, mean error {e.mean():.4f}", fontsize=12, loc="left"), axes[1, j].set_title("the image, three times as bright", fontsize=11, loc="left")
    for ax in axes.flat: ax.set_xticks([]), ax.set_yticks([]), [v.set_edgecolor("#c8c8c8") for v in ax.spines.values()]
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=.03, pad=.03, aspect=70, extend="max"); bar.set_label("absolute error of the shown image, 0 to 1 (sRGB), mean of the colours", fontsize=11)
    fig.savefig(out / file, dpi=100, bbox_inches="tight"), plt.close(fig)


error_large("08_error_maps_at_4_samples_frame_16_large.png")
told = error_maps("07_error_maps_at_4_samples.png"); figures.append(("07_error_maps_at_4_samples.png", "Where the images are off, one scale for all: at four samples path tracing and NRC with the OptiX denoiser and ours with the Reconstructor; beside them the two at 64 samples, which take about as long as ours at four."))
figures.append(("08_error_maps_at_4_samples_frame_16_large.png", "Frame 16 of the figure before, large, with the images."))
for b, n in ((4096, "05"), (256, "06")): shutil.copy(R / f"partition_{b}.png", out / f"{n}_patch_partition_{b}_a_sheet.png"); figures.append((f"{n}_patch_partition_{b}_a_sheet.png", f"The patches with at most {b:,} a surface, by its area (canopy left out): in the camera's picture and from above. The ship's own patches are the same in both."))
t = table(["the Spaceship in motion, 640 x 360, frames 0, 16, 32 against 32,768 samples", "ms a frame", "PSNR, dB, sRGB, white 1", "as it is, dB"], [[f"path tracing, {n} samples, OptiX", f"{ms('ref', n)['ms'] + base['denoiser_ms']:.1f}", f"{ms('ref', n)['denoised']['psnr']:.2f}", f"{ms('ref', n)['raw']['psnr']:.2f}"] for n in (16, 64)]
          + [[f"NRC, {n} samples, OptiX", f"{ms('nrcB', n)['ms'] + base['denoiser_ms']:.1f}", f"{ms('nrcB', n)['denoised']['psnr']:.2f}", f"{ms('nrcB', n)['raw']['psnr']:.2f}"] for n in (16, 64)]
          + [[f"ours, {r['spp']} sample{'s' if r['spp'] > 1 else ''}, Reconstructor, {b:,} patches a sheet", f"{r['ms']:.1f}", f"{r['reconstructed']['psnr']:.2f}", f"{r['raw']['psnr']:.2f}"] for b in (256, 4096) for r in ours[b]])
D = {k: json.loads(Path(f).read_text()) for k, f in dict(before="results/cluster_rule/final/quality_default.json", now=R / "dining_quality_b.json").items()}; T = {k: json.loads(Path(f).read_text()) for k, f in dict(before="results/cluster_rule/final/time_default.json", now=R / "dining_time_b.json").items()}
q = lambda k, s, arm="by_default": float(np.mean([r["psnr"] for r in D[k] if r["arm"] == arm and r["spp"] == s])); f = lambda k, s: next(r["frame"] for r in T[k] if (r["arm"], r["spp"]) == ("by_default", s))
t += table(["the Dining Room on the same code, by default", "before (worklog 154B)", "now"], [[f"ms a frame, {s} samples", f"{f('before', s):.1f}", f"{f('now', s):.1f}"] for s in (1, 4)] + [[f"PSNR with the Reconstructor, {s} samples, dB", f"{q('before', s):.2f}", f"{q('now', s):.2f}"] for s in (1, 4, 64)])
intro = f"""<p>2026-12-29, local RTX 5080, canonical code (<code>coflo/</code>), branch wl158_glass_in_the_kernels, commit {a.commit}, not merged. Owner: "그럼 Spaceship이나 SSS에서도 최적화를 좀 진행해줬으면 좋겠는데.", then "좋아. 시작해." to the bar: the better of NRC and path tracing with OptiX at 20 ms.</p>
<p><b>Result: the bar is not met.</b> Path tracing with OptiX has {ms('ref', 64)['denoised']['psnr']:.1f} dB at {ms('ref', 64)['ms'] + base['denoiser_ms']:.1f} ms; ours {row(256, 4)['reconstructed']['psnr']:.1f} dB at {row(256, 4)['ms']:.1f} ms and {row(256, 16)['reconstructed']['psnr']:.1f} dB at {row(256, 16)['ms']:.1f} ms.</p>
<p><b>Runtime Optimization:</b> a frame at four samples without a Reconstructor took 108 ms at the start of the batch and takes 21.3 now.</p><p><b>Global Factor Selective Reuse:</b> not measured, there is no generator for this scene; the relation within a body that moves as a whole is kept, which such a reuse would rest on.</p>"""
pics = "".join(f'<figure><img src="{p}" alt="{c}"><figcaption>{c}</figcaption></figure>' for p, c in figures)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL158: the Spaceship in motion</title><style>{STYLE}</style></head><body><h1>WL158: the Spaceship in motion</h1>{intro}{t}{pics}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2026-12-29", scene="Spaceship (Bitterli)", machine="local RTX 5080", ours=ours, reference_point=base, dining_room=dict(psnr={k: {s: q(k, s) for s in (1, 4, 64)} for k in D}, frame_ms={k: {s: f(k, s) for s in (1, 4)} for k in T}), tests="65 of 65 test files OK (8f88aba4)"), indent=1))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); sources = [R / n for n in ("against_256b.json", "against_4096.json", "against_256b.npz", "against_4096.npz", "reconstructor_full.pt", "dining_quality_b.json", "dining_time_b.json")] + [NRC / n for n in ("baseline.json", "denoised_Spaceship.npz", "reference_spaceship.npz")]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in sources}), indent=1)); print("written", out)
