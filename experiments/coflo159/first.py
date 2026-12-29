"""first.py [spp ..]: the Lego scene by the first-hit renderer, no generator, no Reconstructor: what traces it, the memory, the longest launches, the time of a frame in motion, and the image at the frames of the reference point"""
import faulthandler, sys; faulthandler.dump_traceback_later(35, repeat=True)
from lego import *                                                      # noqa: F401,F403
from coflo.rendering.first_hit import kernels_trace
s = Lego().compile(); print("kernels:", kernels_trace(s.adapter, s.carrier), flush=True); parts = [s.medium(), *s.glass()]; s.place(path_of(0), mitsuba=True); say("placed")
r = s.renderer(None, parts, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); say("renderer; clusters:", r.unclustered or "yes", "| tracer:", r.untraced or "kernels", "| chains", r.chains is not None)
torch.cuda.synchronize(); t = time.perf_counter(); sec = r.update(); torch.cuda.synchronize(); say(f"first update {time.perf_counter() - t:.1f} s", {k: round(1e3 * v, 1) for k, v in sec.items()})
x, p = r.image(1, 1); say("image of one sample", {k: float(p[k].mean()) for k in ("EMIT", "L1", "H")}, "finite", bool(torch.isfinite(x).all()))
for spp in [int(v) for v in sys.argv[1:]] or [1]:
    for k in range(6): s.place(path_of(k)); r.update(); r.image(spp, k)
    ms = []
    for k in range(10):
        torch.cuda.synchronize(); t = time.perf_counter(); s.place(path_of(k + 6)); sec = r.update(); torch.cuda.synchronize(); u = time.perf_counter(); r.image(spp, k); torch.cuda.synchronize(); ms.append((1e3 * (u - t), 1e3 * (time.perf_counter() - u)))
    print(f"{spp} spp: state {np.median([a for a, _ in ms]):.1f} ms, image {np.median([b for _, b in ms]):.1f} ms", {k: round(1e3 * v, 1) for k, v in sec.items()}, flush=True)
y, out = references(), {}
shown = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
for k in y:
    s.place(path_of(k)); r.update(); x = sum(r.image(4, 50 + j)[0] for j in range(8)) / 8; x = x.cpu().numpy().reshape(512, 512, 3); on = y[k].sum(-1) > 1e-6; e = shown(x) - shown(y[k]); out[f"frame_{k}"] = x.astype(np.float32)
    print(f"frame {k}: 32 samples, light {100 * x.mean() / y[k].mean():.2f} %, by colour {(100 * x.mean((0, 1)) / y[k].mean((0, 1))).round(1)}, on the model {-10 * np.log10((e[on] ** 2).mean()):.2f} dB", flush=True)
np.savez("C:/Projects/ReST-GI/results/lego/first.npz", **out); say("end"); os._exit(0)
