"""things.py A B: by how much the squared error of the shown image differs, object by object (the partition's view at rest gives the objects of what stands; what moves is taken by its box in every frame)."""
import sys, numpy as np
A, B = sys.argv[1:3]; a, b = (np.load(f"default141b/quality_{k}.npz") for k in (A, B)); M = np.load("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz"); s = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
tot = np.zeros(2); rows = {}
for i, k in enumerate((0, 16, 32)):
    y = s(M[f"frame_{i}"].astype(float)); e = [((s(z[f"by_default, 4, {k}"].astype(float)) - y) ** 2).sum(2) for z in (a, b)]; tot += [x.sum() for x in e]
    table = np.zeros((512, 512), bool); table[256:306, 145:355] = True
    for n, m in (("things on the table", table), ("all else", ~table)): rows.setdefault(n, np.zeros(2)); rows[n] += [x[m].sum() for x in e]
print({n: np.round(v / 3, 2).tolist() for n, v in rows.items()}, "sum", np.round(tot / 3, 2).tolist()); n = 512 * 512 * 3
print("dB if the things on the table were as before:", round(float(-10 * np.log10((rows["things on the table"][0] + rows["all else"][1]) / 3 / n)), 2), "now", round(float(-10 * np.log10(tot[1] / 3 / n)), 2), "before", round(float(-10 * np.log10(tot[0] / 3 / n)), 2))
