"""film.py out_folder: the Dining Room in motion, 48 frames at 4 samples, by the network that is kept for the scene (worklog 158A) and by the one before (file in COFLO158_BEFORE), the same rays for both: frames as PNG, side by side, and film.gif"""
import os, sys
from pathlib import Path
sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo155a")
from default import made, to                                            # noqa: E402  (first: dining)
import numpy as np, torch
from PIL import Image
from coflo.rendering.reconstructor import Reconstructor
from frame import N
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); before = Reconstructor(os.environ["COFLO158_BEFORE"]); room, r = made("default")
shown = lambda x: (255 * torch.where((y := x.clamp(0, 1)) <= .0031308, 12.92 * y, 1.055 * y.clamp_min(.0031308) ** (1 / 2.4) - .055) + .5).byte().view(N, N, 3).cpu().numpy(); pics, held = [], []
for k in range(48):
    to(room, k, 48), r.update(); a, b = (shown(r.image(4, 7000 + k, **how)[0]) for how in (dict(reconstructor=before), {})); held.append((a, b)); pics.append(Image.fromarray(np.concatenate((a, b), 1))); pics[-1].save(out / f"{k:02d}.png")
pics[0].save(out / "film.gif", save_all=True, append_images=pics[1:], duration=66, loop=0)
np.savez_compressed(out / "frames.npz", before=np.stack([a for a, _ in held]), now=np.stack([b for _, b in held])); print("frames", len(pics), flush=True); os._exit(0)
