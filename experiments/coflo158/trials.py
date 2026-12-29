"""trials.py name=value ..: the Spaceship with its canopy (no generator, no Reconstructor) with fewer start points of the chains (chains=20,18: powers of two) or points of the source state (points=22,21): the time of a frame at 4 samples, and
the image without noise (1,024 samples) at pose 11 beside path tracing (results/spaceship/traced_glass_33.npy)."""
import sys, time
from ship import *                                                      # noqa: F401,F403
from coflo.transport.delta_chains import DeltaChains
from coflo.transport.direct_source import DirectSource
truth = np.load("C:/Projects/ReST-GI/results/spaceship/traced_glass_33.npy").astype(np.float64)
sys.path.insert(0, "C:/Projects/NRC_Scenes/Scenes")
from scores import errors                                                 # noqa: E402  (the numbers of the reference point)
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d); r.update(); say(s.carrier.NP, "patches, first update")


def look(name):
    for k in range(76): s.place(path_of(k % 48)), r.update()
    times = []
    for k in range(8):
        torch.cuda.synchronize(); t = time.perf_counter(); s.place(path_of(k + 4)); sec = r.update(); r.image(4, k); torch.cuda.synchronize(); times.append(1e3 * (time.perf_counter() - t))
    s.place(path_of(11)); r.update(); x = sum(r.image(32, 100 + j)[0].cpu().numpy() / 32 for j in range(32)).reshape(360, 640, 3)
    print(f"{name:14s} frame {np.median(times):6.1f} ms, without noise {errors(x, truth)['psnr']:.2f} dB, light {100 * x.mean() / truth.mean():.2f} %", {q: round(1e3 * v, 1) for q, v in sec.items()}, flush=True)
    return x


first = look("as it is"); np.save("C:/Projects/ReST-GI/results/spaceship/trial_first.npy", first.astype(np.float32))
for what, values in (a.split("=") for a in sys.argv[1:]):
    for v in values.split(","):
        was = r.chains, r.points.step
        if what == "chains":
            r.chains = DeltaChains(s.adapter, s.carrier, scene=r.tracer, seed=0, stand=True, count=1 << int(v), batch=1 << int(v))
        else:
            r.points.step = r.points._steps(s.carrier.patch_area.double().cpu().numpy(), 1 << int(v)); r.points._kept._of = None
        look(f"{what} 2^{v}"); r.chains, r.points.step = was; r.points._kept._of = None
say("end"); os._exit(0)
