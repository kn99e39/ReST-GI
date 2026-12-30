"""films.py: the same 48 frames of the Dining Room by today's code: 4 samples with other rays at every frame (as the film of worklog 158A), 4 samples with the same rays at every frame, and 64 samples without the Reconstructor (nearly no noise of the camera: what is left of the roughness over time is motion or the state)"""
import sys; sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo155a")
from default import made, to
import numpy as np, torch, os
from PIL import Image
from pathlib import Path
from frame import N
D = Path("C:/Projects/ReST-GI/results/coflo161/flicker"); room, r = made("default"); shown = lambda x: (255 * torch.where((y := x.clamp(0, 1)) <= .0031308, 12.92 * y, 1.055 * y.clamp_min(.0031308) ** (1 / 2.4) - .055) + .5).byte().view(N, N, 3).cpu().numpy()
out = dict(now=[], same_rays=[], clean=[])
for k in range(48):
    to(room, k, 48), r.update(); out["now"].append(shown(r.image(4, 7000 + k)[0])); out["same_rays"].append(shown(r.image(4, 7000)[0])); out["clean"].append(shown(r.image(64, 7000 + k, reconstructor=None)[0]))
to(room, 16, 48), r.update(); still = np.stack([shown(r.image(4, 9000 + j)[0]) for j in range(24)])
for n, v in out.items():
    (D / f"dining_{n}").mkdir(exist_ok=True); [Image.fromarray(x).save(D / f"dining_{n}/{k:02d}.png") for k, x in enumerate(v)]
np.savez_compressed(D / "films.npz", still=still, **{n: np.stack(v) for n, v in out.items()}); print("done", flush=True); os._exit(0)
