"""ceramics.py: on the ceramics at frame 0 (their borders jump more with links between clusters, worklog 154): which way is nearer to path tracing?"""
import numpy as np
P, held = np.load("coflo154/final/picture_small.npz")["patches"].astype(int), np.load("coflo156/final/rules/exact.npz")["held"]
on = (P >= 0) & (held[np.clip(P, 0, None)] >= 1000)
whole = on & np.roll(on, 1, 0) & np.roll(on, -1, 0) & np.roll(on, 1, 1) & np.roll(on, -1, 1)       # (without the outline)
edge = np.zeros_like(on)
edge[1:] |= P[1:] != P[:-1]; edge[:-1] |= P[1:] != P[:-1]; edge[:, 1:] |= P[:, 1:] != P[:, :-1]; edge[:, :-1] |= P[:, 1:] != P[:, :-1]
y = np.load("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz")["frame_0"].astype(float)
pics = {}
for f in ("dining_0", "dining_1", "dining_7", "dining_10_before", "dining_10"):
    try: z = np.load(f"cluster_rule/{f}.npz")
    except OSError: continue
    pics.update({k[:-3]: z[k].astype(float) for k in z.files if k.endswith(", 0") and "H 0" not in k})
print(int(whole.sum()), "pixels of ceramics,", int((whole & edge).sum()), "at borders of patches")
for n, x in pics.items():
    d = x - y
    print(f"{n:32s}" + "; ".join(f"{t}: rel. L2 {100 * np.sqrt((d[m] ** 2).sum() / (y[m] ** 2).sum()):.2f} %, light {100 * x[m].sum() / y[m].sum():.2f} %" for t, m in (("ceramics", whole), ("their borders", whole & edge))))
