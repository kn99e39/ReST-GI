"""pictures.py <out folder> <root ..>: images of every scene at equal time and their errors, one absolute scale for all.

For every scene and method the run of budget.md that fits into 16.7 ms (tables.py), without (raw) and with OptiX (its time counts); motion m1, seed 1, frame 24 of 48, fixed here before any image was looked at. The scenes in which ours with its generator, or DNR, takes longer are shown at that time too, with OptiX (LONGER). Error: mean over the colours of the absolute difference of the shown image (sRGB, white at 1), black 0, brightest .15."""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from score import read
from tables import NAME, SCENE, shown
OUT, ROOTS, K, TOP = Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]], 24, .15; LONGER = dict(ship=33.3, pillars=33.3, floor=33.3, dining=80., lr3=80.)
rows = [dict(r, samples=int(r["samples"]), denoiser=r["denoiser"] == "True", **{q: float(r[q] or "nan") for q in ("ms", "E", "psnr")}) for r in csv.DictReader(open(OUT / "results.csv"))]
short = lambda m: NAME[m].replace(" + D3D12 direct light, put together", ", put together").replace(" (linear, no thresholds)", "")
for denoised, longer in ((False, False), (True, False), (True, True)):
    for s in SCENE:
        BUDGET = LONGER[s] if longer else 16.7
        root = next((r for r in ROOTS if (r / "references" / f"{s}_c1_m1").exists()), None); cells = []
        if root is None: continue
        C = json.loads((root / "conditions.json").read_text()); w, h = C["scenes"][s]["size"]; ref = shown(np.load(root / "references" / f"{s}_c1_m1" / f"frame_{K:02d}.npz")["halves"].mean(0))
        for m in NAME:
            if m in ("transgi", "dnr", "ours_plain_raw") or (m == "ddgiA" and denoised): continue          # (replaced by transgiD, protocol, amendment 3; DDGI: the better setting)
            fit = [r for r in rows if r["scene"] == s and r["method"] == m and r["denoiser"] == denoised and r["ms"] <= BUDGET]
            if not fit: continue
            r = min(fit, key=lambda r: r["E"]); d = root / "runs/quality" / f"{s}_c1_m1" / f"{m}_{r['samples']}_s1"; ks = [int(f.stem[6:]) - C["warm"] for f in sorted(d.glob("frame_*.f32"))]
            x = shown(np.load(d / "denoised.npy")[ks.index(K)] if denoised and m not in ("ours", "ours_plain") else read(d / f"frame_{C['warm'] + K:05d}.f32", w, h)); cells.append((x, f"{short(m)}\n{r['samples']} samples, {r['ms']:.1f} ms, {r['psnr']:.1f} dB"))
        if not cells: continue
        n = len(cells) + 1; W = 3.3; H = W * h / w; fig, ax = plt.subplots(2, n, figsize=(W * n, 2 * H + .95), squeeze=False, gridspec_kw=dict(left=.004, right=.996, bottom=.01, top=1 - .85 / (2 * H + .95), wspace=.03, hspace=.03))
        ax[0, 0].imshow(ref); ax[0, 0].set_title("Reference\npath tracing, 32,768 samples", fontsize=8.5, loc="left"); ax[1, 0].axis("off"); ax[1, 0].text(0, .95, f"Absolute error of the shown image,\nblack 0, brightest {TOP}.\nPSNR: mean of both motions and all seeds.", va="top", fontsize=8.5, color="#666666", transform=ax[1, 0].transAxes)
        for j, (x, t) in enumerate(cells, 1): ax[0, j].imshow(x); ax[0, j].set_title(t, fontsize=8.5, loc="left"); ax[1, j].imshow(np.abs(x - ref).mean(2), cmap="gray", vmin=0, vmax=TOP)
        for a in ax.ravel(): a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
        fig.suptitle(f"{SCENE[s]}, at most {BUDGET:g} ms a frame on an RTX 5080, {'with' if denoised else 'without'} the OptiX denoiser", x=.005, y=1 - .08 / (2 * H + .95), ha="left", va="top", fontsize=10.5); fig.savefig(OUT / f"equal_time_{s}_{'optix' if denoised else 'raw'}{'_longer' if longer else ''}.png", dpi=95); plt.close(fig); print(s, denoised, [t.replace("\n", ": ") for _, t in cells], flush=True)
