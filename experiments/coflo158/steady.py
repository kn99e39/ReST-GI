"""steady.py new.pt out.json: the Dining Room at frame 16, 4 samples, 12 seeds of the camera (the state stands): the network that is kept for the scene beside another one: PSNR, error and SSIM seed by seed, and how much a pixel changes
from seed to seed as it is shown (what flickers where nothing moves): the root mean square over the pixels, and the share of the pixels that change by more than 1/255 and 4/255 (standard deviation)."""
import json, os, sys
sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo155a"); sys.path.append("C:/Projects/ReST-GI_wt150b/experiments/coflo158")
from default import made, to                                            # noqa: E402  (first: dining)
import numpy as np, torch
import measures as M
from coflo.rendering.reconstructor import Reconstructor
from frame import N
new, out = Reconstructor(sys.argv[1]), sys.argv[2]
room, r = made("default"); old = r.reconstructor
y = np.load("C:/Projects/ReST-GI/results/state_numbers/reference.npz")["frame_1"].astype(np.float64).reshape(N, N, 3); rows = {}
to(room, 15, 48), r.update(), to(room, 16, 48), r.update()
for name, net in (("kept", old), ("new", new)):
    x = np.stack([r.image(4, 2000 + k, reconstructor=net)[0].cpu().numpy().reshape(N, N, 3) for k in range(12)]).astype(np.float64)
    s = [M.measures(v, y) for v in x]; d = M.shown(x).std(0, ddof=1).max(-1)
    rows[name] = dict(psnr=[v["psnr"] for v in s], error=[v["error"] for v in s], ssim=[v["ssim"] for v in s], flicker_rms=float(np.sqrt((d ** 2).mean())), over_1=float((d > 1 / 255).mean()), over_4=float((d > 4 / 255).mean()))
    q = rows[name]; print(name, " | ".join(f"{k} {np.mean(q[k]):.5f} ({min(q[k]):.5f} to {max(q[k]):.5f})" for k in ("psnr", "error", "ssim")), f"| flicker rms {255 * q['flicker_rms']:.2f} / 255, pixels above 1/255: {100 * q['over_1']:.1f} %, above 4/255: {100 * q['over_4']:.2f} %", flush=True)
json.dump(rows, open(out, "w"), indent=1); os._exit(0)
