"""measures.py: what an image is off by, the same for every way and scene: PSNR and mean absolute error of the shown image (sRGB, white 1), and SSIM.

SSIM: Wang et al. 2004: Gaussian window of 11 x 11 pixels with sigma 1.5, K1 = 0.01, K2 = 0.03, range 1, on the shown image (sRGB, white 1), colour by colour, the mean over the windows that lie in the image and over the colours. (The same as
skimage.metrics.structural_similarity(gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1, channel_axis=2): python measures.py checks that.)

    python measures.py spaceship ours.npz [out.json]      ours.npz: images "<spp>_<frame>" (against.py); beside the reference point's (C:/Projects/NRC_Scenes)
    python measures.py dining ours.npz [out.json]         ours.npz: images "by_default, <spp>, <frame number>" (experiments/coflo155a/default.py); beside NRC 64 with this PC's OptiX"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import correlate1d


def shown(x):
    x = np.clip(np.asarray(x, np.float64), 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-12) ** (1 / 2.4) - .055)


def ssim_map(a, b):
    """[H - 10, W - 10, 3] of two shown images."""
    k = np.exp(-.5 * (np.arange(-5, 6) / 1.5) ** 2); k /= k.sum()
    blur = lambda z: correlate1d(correlate1d(z, k, 0), k, 1)[5:-5, 5:-5]
    ma, mb, c1, c2 = blur(a), blur(b), .01 ** 2, .03 ** 2
    va, vb, ab = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    return (2 * ma * mb + c1) * (2 * ab + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))


def measures(x, y):
    a, b = shown(x), shown(y)
    return dict(psnr=float(-10 * np.log10(((a - b) ** 2).mean())), error=float(np.abs(a - b).mean()), ssim=float(ssim_map(a, b).mean()))


def table(ways, truth):
    """{name: means over the frames}. ways: {name: frame -> image}; truth: {frame: image}."""
    out = {}
    for name, image in ways.items():
        each = [measures(image(k), y) for k, y in truth.items()]
        out[name] = r = {q: float(np.mean([e[q] for e in each])) for q in each[0]}; r["frames"] = each
        print(f"{name:42s} PSNR {r['psnr']:.2f} dB   mean error {r['error']:.5f}   SSIM {r['ssim']:.4f}", flush=True)
    return out


def spaceship(file):
    runs = Path("C:/Projects/NRC_Scenes/Scenes/runs"); z, d, o = np.load(runs / "reference_spaceship.npz"), np.load(runs / "denoised_Spaceship.npz"), np.load(file)
    ways = {f"{n} {s} + OptiX": lambda k, m=m, s=s: d[f"{m}{s}|{k}"] for m, n in (("ref", "path tracing"), ("nrcB", "NRC")) for s in (4, 16, 64)}
    ways.update({f"ours {s} + Reconstructor": lambda k, s=s: o[f"{s}_{k}"] for s in sorted({int(f.split("_")[0]) for f in o.files})})
    return table(ways, {k: z[f"frame_{k}"] for k in (0, 16, 32)})


def dining(file):
    root = Path("C:/Projects/ReST-GI/results/state_numbers"); z, d, o = np.load(root / "reference.npz"), np.load(root / "walls/out/denoised5_5080.npz"), np.load(file)
    ways = {"NRC 64 + OptiX": lambda k: d[f"NRC 64|{k}"].reshape(512, 512, 3)}
    ways.update({f"ours {s} + Reconstructor": lambda k, s=s: o[f"by_default, {s}, {k}"].reshape(512, 512, 3) for s in sorted({int(f.split(",")[1]) for f in o.files if f.startswith("by_default")})})
    return table(ways, {k: z[f"frame_{i}"].reshape(512, 512, 3) for i, k in enumerate((0, 16, 32))})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        from skimage.metrics import structural_similarity
        g = np.random.default_rng(0); a = correlate1d(correlate1d(g.random((90, 120, 3)), np.ones(5) / 5, 0), np.ones(5) / 5, 1); b = np.clip(a + .05 * g.normal(size=a.shape), 0, 1)
        print("ours", ssim_map(a, b).mean(), "skimage", structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1, channel_axis=2)); sys.exit()
    out = dict(spaceship=spaceship, dining=dining)[sys.argv[1]](sys.argv[2])
    if len(sys.argv) > 3: Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
