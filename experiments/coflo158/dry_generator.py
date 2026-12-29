"""dry_generator.py [generator.pt]: does the Spaceship render with a Global generator? Without a file: weights as they are before any training, of the kind that the Dining Room's generator has (what the picture shows then means nothing;
that a frame comes out, its time and its memory do). With a file: that generator, beside the reference images at the three frames."""
import sys, time
from ship import *                                                      # noqa: F401,F403
from coflo.transport.generator import GlobalGenerator
CONFIG = dict(spatial_nodes=7, angular_nodes=7, token=128, rounds=3, K=16, RHO=24, R_out=16, bin_embed=13, octaves=10, by_place=True, sight=0)
file = sys.argv[1] if len(sys.argv) > 1 else None
if file: model, meta = GT.load(file)
else: made = lambda n: (torch.manual_seed(0), GlobalGenerator(**dict(CONFIG, octaves=n)).to("cuda").eval())[1]
s = Ship(True).compile(); d = s.canopy()
for name, m in (("with trained weights", model),) if file else (("with untrained weights", made(10)), ("the same without the octaves of the position", made(0))):
    s.place(path_of(0), mitsuba=True); r = s.renderer(m, medium=d, chains=dict(count=1 << 20)); r.update(); say(name, "first update; clusters:", r.unclustered or "yes", "| sky:", r.unmapped or "yes", "| factors:", type(r.factors).__name__)
    for k in range(70): s.place(path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
    t_, n_ = [], []
    for k in range(24):
        torch.cuda.synchronize(); t = time.perf_counter(); s.place(path_of(k)); sec = r.update(view=dict(spp=4, seed=k)); x = r.image(4, k)[0]; torch.cuda.synchronize(); t_.append(1e3 * (time.perf_counter() - t)); n_.append(r.factors.renewed)
    print(f"{name}: frame {np.median(t_):.1f} ms at 4 samples; patches whose c and a were made again: {np.mean(n_):.0f} of {s.carrier.NP} ({min(n_)} to {max(n_)}); image finite {bool(torch.isfinite(x).all())}, mean {float(x.mean()):.4f};", {q: round(1e3 * v, 1) for q, v in sec.items()}, flush=True)
    if file:
        truth = references()
        for k in truth: s.place(path_of(k)); r.update(); print(name, k, errors(filtered(r, 100), truth[k]), flush=True)
    del r; torch.cuda.empty_cache()
say("end"); os._exit(0)
