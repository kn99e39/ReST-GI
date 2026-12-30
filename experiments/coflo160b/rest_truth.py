"""rest_truth.py SCENE: the light of the scene as it was loaded, two halves of the 64 records of `rest`, into COFLO140B_TRACED/<scene>.npz as "rest_traced" [2, NP, 3] (what base.setup reads)."""
import os, sys, numpy as np, torch
from pathlib import Path
s = sys.argv[1]; D = Path(os.environ["COFLO140B_TRACED"]); L = D.parent / "light" / s / "rest"
b = torch.stack([torch.load(L / f"{i:05d}.pt", map_location="cpu", weights_only=False)["bins"].double().sum(1) for i in range(64)]); h = torch.stack((b[::2].mean(0), b[1::2].mean(0)))
np.savez_compressed(D / f"{s}.npz", rest_traced=h.numpy()); print(s, tuple(h.shape), "noise of a half %.2f %%" % float(100 * (h[0] - h[1]).norm() / h.sum(0).norm()))
