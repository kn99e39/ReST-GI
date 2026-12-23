"""WL139D reviewer renders: full-frame canonical images of the production and the candidate fixes against R0.

  python experiments/coflo139d/render139d.py RUN_DIR OUT_DIR [view=sss:0]

Each image is base (L1 + L2) + q (x1 + x2m) + single + explicit + learned (x1 + x2), the camera bands of Phase D.
Rows: production C0 under the production lumped readout (L); fix A = C1 (v2 atom medium) and fix B = C3 (M0 totals
with continuous exit reconstruction) under the consistent-mass readout (K) and under L. The b6 order (absent from
every CoFLO chain) is shown separately: "+ b6" adds the physical b6 band.
One exposure for every render; one residual scale for every residual map.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "results/coflo139/phase_d"
lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722])
srgb = lambda y: np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.clip(y, 0, None), 1 / 2.4) - 0.055)


def load(run, tag, h):
    z = dict(np.load(run / f"reads_{tag}_h{h}.npz"))
    for fz in sorted(run.glob(f"reads_{tag}_h{h}_*.npz")):
        zs = np.load(fz)
        z.update({k: zs[k] for k in zs.files if k not in z})
    return z


def image(z, arm, r, b6=False):
    g = lambda n, w: z[f"{n}|{r}|{w}"].astype(np.float64)
    im = z["base|L1"].astype(np.float64) + z["base|L2"].astype(np.float64)
    im = im + g(f"{arm}|q", "x1") + g(f"{arm}|q", "x2m")
    for n in ("single", "explicit", "learned"):
        im = im + g(f"{arm}|{n}", "x1") + g(f"{arm}|{n}", "x2")
    if b6:
        im = im + g("P|b6", "x1")
    return im


def main(run, out, view="sss:0"):
    tag = view.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    Z = [load(run, tag, h) for h in range(2)]
    R0 = np.load(G / f"reference/{tag}_R0.npz")["R0"].astype(np.float64)
    ref = (R0[0].sum(0) + R0[1].sum(0)) / 2
    med = Z[0]["roi|medium"] & Z[1]["roi|medium"]
    rows = [("C0", "L", "production (WL139 medium, lumped readout)"),
            ("C1", "A2", "fix A medium + assembled readout incl. normal pole (A2)"),
            ("C1", "A", "fix A medium + assembled readout (fix D)"),
            ("C0", "A", "production medium + assembled readout"),
            ("C1", "K", "fix A: v2 atom medium + consistent readout"),
            ("C4", "K", "fix C: fix A + consistent entry density"),
            ("C3", "K", "fix B: M0 totals + continuous exit + consistent readout"),
            ("C1", "L", "fix A medium only (lumped readout)"),
            ("C4", "L", "fix C medium (lumped readout)"),
            ("C3", "L", "fix B medium only (lumped readout)"),
            ("C2", "L", "physical medium walks (diagnostic), lumped readout"),
            ("C2", "K", "physical medium walks (diagnostic), consistent readout")]
    rows = [r for r in rows if all(f"{r[0]}|learned|{r[1]}|x1" in Z[h] for h in range(2))]
    expo = 1.0 / np.percentile(lum(ref), 99.5)
    ys, xs = np.nonzero(med)
    y0, y1, x0, x1 = max(ys.min() - 10, 0), ys.max() + 11, max(xs.min() - 10, 0), xs.max() + 11
    rmean = float(lum(ref)[med].mean())
    S = 0.25
    written = []
    for b6 in ((False, True) if "P|b6|L|x1" in Z[0] else (False,)):
        fig, ax = plt.subplots(len(rows) + 1, 4, figsize=(17, 4.2 * (len(rows) + 1)))
        ax[0, 0].imshow(srgb(np.clip(ref * expo, 0, 1))); ax[0, 0].set_title("R0 (path traced, D = 6, all orders)", fontsize=9)
        ax[0, 1].imshow(srgb(np.clip(ref[y0:y1, x0:x1] * expo, 0, 1))); ax[0, 1].set_title("R0, sphere crop", fontsize=9)
        ax[0, 2].axis("off"); ax[0, 3].axis("off")
        stats = []
        for i, (arm, r, label) in enumerate(rows, start=1):
            im = (image(Z[0], arm, r, b6) + image(Z[1], arm, r, b6)) / 2
            res = (lum(im) - lum(ref)) / rmean
            ax[i, 0].imshow(srgb(np.clip(im * expo, 0, 1)))
            ax[i, 0].set_title(f"{arm} {r}: {label}" + (" + physical b6" if b6 else ""), fontsize=9)
            ax[i, 1].imshow(srgb(np.clip(im[y0:y1, x0:x1] * expo, 0, 1)))
            ax[i, 1].set_title("sphere crop, same exposure", fontsize=9)
            imr = ax[i, 2].imshow(res, cmap="RdBu_r", vmin=-S, vmax=S, interpolation="nearest")
            ax[i, 2].set_title("residual vs R0 / R0 mean at the sphere (full frame)", fontsize=9)
            ax[i, 3].imshow(res[y0:y1, x0:x1], cmap="RdBu_r", vmin=-S, vmax=S, interpolation="nearest")
            e = float(np.sqrt(np.mean(res[med] ** 2)))
            ax[i, 3].set_title(f"residual, sphere crop; rms {e:.3f} (two-half mean, incl. noise)", fontsize=9)
            stats.append(dict(arm=arm, readout=r, b6=b6, rms_medium=e, energy_medium=float(lum(im)[med].sum() / lum(ref)[med].sum())))
        for a in ax.flat:
            a.set_xticks([]); a.set_yticks([])
        fig.subplots_adjust(right=0.92)
        cb = fig.colorbar(imr, cax=fig.add_axes([0.935, 0.3, 0.01, 0.4]))
        cb.set_label(f"luminance residual / R0 mean at the sphere (one scale ±{S})", fontsize=8)
        name = f"{tag}_10_renders{'_with_b6' if b6 else ''}.png"
        fig.suptitle(f"{view}: canonical renders against R0 (one exposure, one residual scale)"
                     + ("  +  physical b6 band" if b6 else "  -  CoFLO orders only (b6 absent)"), fontsize=11)
        fig.savefig(out / name, dpi=100, bbox_inches="tight"); plt.close(fig)
        written.append(dict(file=name, stats=stats))
        # full-resolution single renders for the reviewer (PNG, same exposure)
        for arm, r, _ in rows:
            im = (image(Z[0], arm, r, b6) + image(Z[1], arm, r, b6)) / 2
            plt.imsave(out / f"{tag}_render_{arm}_{r}{'_b6' if b6 else ''}.png", srgb(np.clip(im * expo, 0, 1)))
    plt.imsave(out / f"{tag}_render_R0.png", srgb(np.clip(ref * expo, 0, 1)))
    # high-pass view of the sphere: render minus its 3-pixel Gaussian blur, / R0 mean at the sphere
    from scipy.ndimage import gaussian_filter
    hp = lambda x: np.where(med, (x - gaussian_filter(x, 3)) / rmean, np.nan)[y0:y1, x0:x1]
    cols = [("R0", lum(ref))] + [(f"{arm} {r}", lum((image(Z[0], arm, r) + image(Z[1], arm, r)) / 2)) for arm, r, _ in rows]
    fig, ax = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 5))
    for j, (n, x) in enumerate(cols):
        im = ax[j].imshow(hp(x), cmap="RdBu_r", vmin=-.06, vmax=.06, interpolation="nearest")
        ax[j].set_title(n, fontsize=10); ax[j].set_xticks([]); ax[j].set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.015).set_label("(render − blur3) / R0 mean at the sphere", fontsize=8)
    fig.suptitle(f"{view}: high-pass view of the sphere, one scale ±6 % (CoFLO orders only; R0 shows its own noise)", fontsize=11)
    fig.savefig(out / f"{tag}_11_highpass.png", dpi=100, bbox_inches="tight"); plt.close(fig)
    (out / "renders.json").write_text(json.dumps(written, indent=1))
    print(json.dumps(written, indent=1))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), **kw)
