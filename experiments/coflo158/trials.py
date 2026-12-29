"""trials.py name=value ..: the Spaceship with its canopy (no generator, no Reconstructor) with other numbers of start points of the chains (chains=20,18: powers of two) or of points of the source state (points=22,21), or other
settings of the camera: the time of a frame at 4 samples, and the image without noise (256 samples, the scene's pixel filter) beside path tracing at the three frames of the reference point."""
import sys, time
from ship import *                                                      # noqa: F401,F403
from coflo.transport.delta_chains import DeltaChains
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); r.update(); truth = references(); say(s.carrier.NP, "patches, first update")


def look(name, keep=False):
    for k in range(70): s.place(path_of(k % 48)), r.update()
    times, e = [], []
    for k in range(10):
        torch.cuda.synchronize(); t = time.perf_counter(); s.place(path_of(k + 4)); sec = r.update(view=dict(spp=4, seed=k)); r.image(4, k); torch.cuda.synchronize(); times.append(1e3 * (time.perf_counter() - t))
    for k in truth:
        s.place(path_of(k)); r.update(); x = filtered(r, 100); e.append(errors(x, truth[k]))
        if keep: np.save(f"C:/Projects/ReST-GI/results/spaceship/clean_{BUDGET}_{k}.npy", x.astype(np.float32))
    mean = {q: float(np.mean([v[q] for v in e])) for q in e[0]}
    print(f"{name:14s} frame {np.median(times):6.1f} ms | without noise {mean['psnr']:.2f} dB ({', '.join(f'{v[chr(112) + chr(115) + chr(110) + chr(114)]:.2f}' for v in e)}), median {mean['median_on']:.2f} %, light {mean['light']:.2f} % |", {q: round(1e3 * v, 1) for q, v in sec.items()}, flush=True)


look("as it is", True)
for what, values in (a.split("=") for a in sys.argv[1:]):
    for v in values.split(","):
        was, sky = (r.chains, r.points.step), r.points.sky
        if what in ("again", "fine", "suns"):                               # rays into a field of the sky after a move; rays to the sky a point of a patch with directions; directions to the emitters at a read point
            old = getattr(sky, what); setattr(sky, what, int(v)); r.points._kept._of = None; look(f"{what} {v}"); setattr(sky, what, old); r.points._kept._of = None
            continue
        if what == "chains":
            r.chains = DeltaChains(s.adapter, s.carrier, scene=r.tracer, seed=0, stand=True, count=1 << int(v), batch=1 << int(v))
        else:
            r.points.step = r.points._steps(s.carrier.patch_area.double().cpu().numpy(), 1 << int(v)); r.points._kept._of = None
        look(f"{what} 2^{v}"); r.chains, r.points.step = was; r.points._kept._of = None
say("end"); os._exit(0)
