"""armrest.py [BOX]: worklog 171, on the host alone: which patches LR3's armrest is made of on the partition in force, from forms_lr3.npz (the patch in every pixel, at rest) and nothing else: no image of an arm is read.
The stain of worklog 158A (section 4) lay on the rounded edge of the left armrest of the sofa, in the crop rows 185 to 275, columns 60 to 165 of the 640 x 360 image (experiments/coflo158/report158a.py, sofa).

The armrest here: the patches of the sofa's own shapes (Sofa_*, not the cushions, not the legs) that the camera sees in BOX (rows 196 to 284, columns 62 to 124 by default: the left armrest with its rounded top and front
edge; the seat and the cushions lie to the right of column 124) -> results/coflo171/lr3_armrest.npy (patch indices) and look/lr3_armrest_patches.png (the crop: the patches, which of them are the armrest, what each
holds under the present rule)."""
import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "C:/Projects/ReST-GI/results/coflo171/"; F, N = json.load(open(O + "forms_lr3.json")), np.load(O + "forms_lr3.npz")
r0, r1, c0, c1 = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "196,284,62,124").split(","))
P, area, surface, held, nominal = N["patch"], N["area"], N["surface"], N["held_mean"], F["nominal"]; names = [s["name"] for s in F["surfaces"]]
sofa = np.array([n.startswith("Sofa_") for n in names])[surface]
seen = np.unique(P[r0:r1, c0:c1]); seen = seen[seen >= 0]; arm = seen[sofa[seen]]
np.save(O + "lr3_armrest.npy", arm.astype(np.int64))
pixels = np.bincount(P[P >= 0], minlength=len(area))
print(f"box rows {r0}:{r1}, columns {c0}:{c1}: {len(seen)} patches seen, {len(arm)} of the sofa's own shapes = the armrest; surfaces {sorted(set(names[s] for s in surface[arm]))}")
print(f"  area in nominal areas ({nominal:.5f}): least {area[arm].min() / nominal:.3f}, median {np.median(area[arm]) / nominal:.3f}, largest {area[arm].max() / nominal:.3f}; pixels they show: {int(pixels[arm].sum())}")
for key in [k for k in N.files if k.startswith("held_")]:
    h = N[key][arm]; print(f"  {key[5:]:18s} numbers held: " + ", ".join(f"{n}: {int((h == n).sum())}" for n in np.unique(h)) + f" | with directions {int((h > 1).sum())} of {len(arm)}")
Q = P[r0 - 16:r1 + 16, c0 - 16:c1 + 40]; edge = np.zeros(Q.shape, bool); edge[:-1] |= Q[:-1] != Q[1:]; edge[:, :-1] |= Q[:, :-1] != Q[:, 1:]
on = np.zeros(len(area), bool); on[arm] = True
fig, ax = plt.subplots(1, 3, figsize=(17, 6.5)); ext = (c0 - 16, c1 + 40, r1 + 16, r0 - 16)
ids = np.where(Q >= 0, (Q * 2654435761 % 997) / 997., np.nan); ax[0].imshow(ids, cmap="tab20", extent=ext, interpolation="nearest"); ax[0].set_title("the patches (a colour each)", loc="left")
a = np.where(Q >= 0, on[np.maximum(Q, 0)] * 1., np.nan); a[edge] = .5; ax[1].imshow(a, cmap="viridis", extent=ext, interpolation="nearest"); ax[1].set_title(f"yellow: the {len(arm)} patches taken as the armrest; their borders", loc="left")
h = np.where(Q >= 0, np.log10(held[np.maximum(Q, 0)]), np.nan); im = ax[2].imshow(h, cmap="magma", vmin=0, vmax=np.log10(held.max()), extent=ext, interpolation="nearest"); ax[2].set_title("numbers held under the present rule (log10)", loc="left"); fig.colorbar(im, ax=ax[2], fraction=.04)
import os; os.makedirs(O + "look", exist_ok=True); fig.savefig(O + "look/lr3_armrest_patches.png", dpi=75, bbox_inches="tight")
