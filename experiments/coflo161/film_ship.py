"""ship_ours.py: the Spaceship in motion, 48 frames at 4 samples with its generator and Reconstructor: other random numbers at every frame, and the same ones"""
import sys; sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo158")
from ship import *                                                      # noqa: F401,F403
from measures import shown
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor="C:/Projects/ReST-GI/results/spaceship/reconstructor_paths.pt"); r.update(); out = dict(now=[], same_rays=[])
eight = lambda x: (255 * shown(x.cpu().numpy().reshape(360, 640, 3)) + .5).astype(np.uint8)
for k in range(-20, 0): s.place(path_of(k % 48)); r.update()
for k in range(48): s.place(path_of(k)); r.update(); out["now"].append(eight(r.image(4, 7000 + k)[0])); out["same_rays"].append(eight(r.image(4, 7000)[0]))
np.savez_compressed("C:/Projects/ReST-GI/results/coflo161/flicker/ship/ours.npz", **{n: np.stack(v) for n, v in out.items()}); print("done", flush=True); os._exit(0)
