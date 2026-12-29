"""first.py: what the Spaceship without its canopy costs the first-hit renderer as it is: device memory, the time of a frame by stages, how many patches hold what."""
import sys, time
from ship import *                                                      # noqa: F401,F403
model = GT.load(PARTS / "spaceship_chosen/spaceship_family_generator.pt")[0] if "generator" in sys.argv else None
s = Ship().compile(); s.place(path_of(0), mitsuba=True)
r = s.renderer(model); say("renderer; kernels", r.tracer is not None, r.untraced, "| links", r.unclustered or "from clusters", "| sky", r.unmapped or "maps", "| filter", r.unreconstructed)
sp = r.states.split; say("flat", len(sp.flat_patches), "lobed", [(len(p), int(p.op.numbers)) for p in sp.parts], "full", len(sp.full_patches), "| chains", None if r.chains is None else len(r.chains.patches))
r.update(); say("first update"); x = r.image(4, 1)[0]; say("image", x.mean().item())
for k in range(1, 12):
    torch.cuda.synchronize(); t = time.perf_counter(); s.place(path_of(k)); sec = r.update(); torch.cuda.synchronize(); a = time.perf_counter(); r.image(4, 5 + k); torch.cuda.synchronize(); b = time.perf_counter()
    if k > 8 or k < 3: print(f"frame {k}: update {1e3 * (a - t):.1f} ms, image {1e3 * (b - a):.1f}", {q: round(1e3 * v, 1) for q, v in sec.items()}, flush=True)
say("end"); y = r.image(64, 9)[0].cpu().numpy().reshape(360, 640, 3); np.save("C:/Projects/ReST-GI/results/spaceship/first.npy", y.astype(np.float32)); os._exit(0)
