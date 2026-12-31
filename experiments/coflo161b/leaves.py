"""leaves.py NAME: how the floor's middle would be cut if a cell were halved as long as what it can hold (5 x 5 nodes, bilinear) is off by more than half a step of 8 bits in the shown image: the light that a fine trial found (field.npz) stands for the
truth, so this is the least that any bound could ask for. Cells from 6.1 m down; none finer than 4 pixels of the camera would show is asked for apart"""
import sys, numpy as np
name = sys.argv[1]; z = np.load(f"C:/Projects/ReST-GI/results/coflo162/kept/{name}/field.npz"); albedo = {"floor": .5, "pillars": .1, "original": .1}[name.split("_in")[0]]
L = z["state"].astype(float).mean(2) + z["sky"].astype(float).mean(2) * albedo / np.pi; ok = z["ok"]; G = L.shape[0]; W = 12.2
# (what stands in the way of the rays from above: the light of the nearest free place)
from scipy.ndimage import distance_transform_edt, gaussian_filter
i = distance_transform_edt(~ok, return_distances=False, return_indices=True); L = L[tuple(i)]; L = gaussian_filter(L, 1.)      # (5 cm: the noise of six builds)
slope = lambda v: np.where(v <= .0031308, 12.92, 1.055 / 2.4 * np.maximum(v, .0031308) ** (1 / 2.4 - 1))
def fit(c):                                                         # the best bilinear function on 5 x 5 nodes, and its error in the shown image, in steps of 8 bits
    n = c.shape[0]; t = (np.arange(n) + .5) / n * 4; h = np.maximum(1 - np.abs(t[:, None] - np.arange(5)), 0); P = h @ np.linalg.pinv(h); return (P @ c @ P.T - c) * slope(c) * 255
for bound in (.5, 1., 2.):
    leaves, area = {}, {}
    def cut(a, b, n, size):
        e = fit(L[a:a + n, b:b + n])
        if np.quantile(np.abs(e), .99) <= bound or n <= 8: leaves[size] = leaves.get(size, 0) + 1; return
        m = n // 2
        for p in (a, a + m):
            for q in (b, b + m): cut(p, q, m, size / 2)
    N = 256; k = G // N * N                                           # (the middle 2^k grid points)
    from scipy.ndimage import zoom
    if L.shape[0] != 512: L = zoom(L, 512 / L.shape[0], order=1)
    for a in (0, 256):
        for b in (0, 256): cut(a, b, 256, W / 2)
    print(name, "bound %.1f steps:" % bound, {f"{s:.2f} m": n for s, n in sorted(leaves.items(), reverse=True)}, "cells", sum(leaves.values()), "| as many of one size: %.2f m" % (W / np.sqrt(sum(leaves.values()))))
for s in (6.1, 3.05, 1.525, .7625, .38):
    n = int(512 * s / W); e = np.concatenate([fit(L[a:a + n, b:b + n]).ravel() for a in range(0, 512 - n + 1, n) for b in range(0, 512 - n + 1, n)]); print("  cells of %.2f m: error %.2f steps rms, %.1f at the worst 1 %%" % (s, np.sqrt((e ** 2).mean()), np.quantile(np.abs(e), .99)))
