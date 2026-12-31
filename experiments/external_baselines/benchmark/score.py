"""score.py: what an image of the benchmark is off by. The measures of docs/EXPERIMENTAL_DESIGN.md, section 1.3, and those that other papers give. No GPU.

E         sum (X - R1)(X - R2) / sum R1 R2 over pixels and colours, linear light, both cut at the 99.9th percentile of the reference: the squared error against the true image, the noise of the reference taken out (R1, R2: independent halves)
E_64      the same of the means of blocks of 64 x 64 pixels (what does not fill a block is left out)
psnr, mae sRGB curve, white at 1, against the mean of the halves; ssim: Wang et al. 2004 (experiments/coflo158/measures.py); median: median absolute error of a pixel over the mean of the reference; light: over the reference's"""
import sys
import numpy as np
sys.path.insert(0, "C:/Projects/ReST-GI/experiments/coflo158")
from measures import measures


def blocks(z, n): h, w = z.shape[0] // n * n, z.shape[1] // n * n; return z[:h, :w].reshape(h // n, n, w // n, n, 3).mean((1, 3))


def score(x, halves):
    a, b = (np.asarray(z, np.float64) for z in halves); x = np.nan_to_num(np.asarray(x, np.float64), posinf=0., neginf=0.); y = (a + b) / 2; c = np.percentile(y, 99.9); X, A, B = (np.minimum(z, c) for z in (x, a, b))
    e = lambda p, q, r: float(((p - q) * (p - r)).sum() / (q * r).sum()); m = measures(x, y)
    return dict(E=e(X, A, B), E_open=e(x, a, b), E_8=e(blocks(X, 8), blocks(A, 8), blocks(B, 8)), E_64=e(blocks(X, 64), blocks(A, 64), blocks(B, 64)), psnr=m["psnr"], mae=m["error"], ssim=m["ssim"], median=float(np.median(np.abs(x - y).mean(2)) / y.mean()), light=float(X.sum() / ((A + B) / 2).sum()))


def read(path, w, h): return np.fromfile(path, np.float32).reshape(h, w, 4)[..., :3].astype(np.float64)
