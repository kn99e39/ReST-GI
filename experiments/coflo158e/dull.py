"""dull.py NET OUT.json FACTOR..: the Spaceship when the patches that no camera reads (those of the chain surfaces) have to pay FACTOR times the price for a direction: numbers held, time of a frame at 4 samples, and the image without noise
(16 x 4 samples, the same numbers of the camera in every variant) at frames 0, 16, 32: against path tracing, and against the first variant. FACTOR c:g holds the canopy by c and g direction nodes besides"""
import os, sys, time, json, gc
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from ship import references, errors
from measures import measures
from coflo.transport import split_states as SS
from coflo.physical import cuda_kernel as CK, ray_kernel as RK, stages as ST
now, wait = time.perf_counter, torch.cuda.synchronize; T0 = now()
s = S.Ship(True).compile(); s.place(S.path_of(0), mitsuba=True); d = s.canopy(); model = s.learned(); truth = references(); rows, base, dull = [], None, None; worth = SS.worth
def priced(factor):
    def f(carrier, patches, albedo, strayed, numbers, price):
        pick = worth(carrier, patches, albedo, strayed, numbers, price)
        return pick if dull is None or factor == 1 else torch.where(dull[patches], worth(carrier, patches, albedo, strayed, numbers, price * factor), pick)
    return f
from coflo.transport.domain_factor import CompiledDomain
KEEP = CompiledDomain.by_flux
for a in sys.argv[3:]:
    factor, *form = a.split(","); factor = float(factor); medium = d
    CompiledDomain.by_flux = KEEP if form == ["flux"] else None
    if form != ["flux"]: del CompiledDomain.by_flux
    SS.worth = priced(factor); s.place(S.path_of(0), mitsuba=True); r = s.renderer(model, medium=medium, chains=dict(count=1 << 20), reconstructor=sys.argv[1]); r.update()
    if dull is None:
        u = r.chains.patches; dull = u if u.dtype == torch.bool else torch.zeros(r.carrier.NP, dtype=torch.bool, device="cuda").index_fill_(0, u.long(), True)
    sp = r.states.split; held = sum(len(p) * p.op.numbers for p in sp.parts)
    def frame(k, seed, spp=4, **kw): s.place(S.path_of(k % 48)); r.update(view=dict(spp=spp, seed=seed)); return r.image(spp, seed, **kw)[0]
    for k in range(66): frame(k, k)
    t_ = []
    for k in range(48): wait(); t = now(); frame(k, 100 + k); wait(); t_.append(1e3 * (now() - t))
    x = {k: sum(frame(k, 500 + j, 4, reconstructor=None).double() for j in range(16)) / 16 for k in truth}; y = {k: frame(k, 0).double() for k in truth}
    im = lambda v: v.cpu().numpy().reshape(360, 640, 3); base = x if base is None else base
    e = [errors(im(x[k]), truth[k])["psnr"] for k in truth]; m = np.mean([measures(im(y[k]), truth[k]) for k in truth], 0) if not isinstance(measures(im(y[0]), truth[0]), dict) else {q: round(float(np.mean([measures(im(y[k]), truth[k])[q] for k in truth])), 5) for q in measures(im(y[0]), truth[0])}
    off = [errors(im(x[k]), im(base[k]))["psnr"] if a != sys.argv[3] else 0 for k in truth]; light = [float(x[k].sum() / base[k].sum()) for k in truth]
    rows.append(dict(variant=a, ms=float(np.median(t_)), slowest=float(np.max(t_)), held=int(held), lobed=len(sp.lobed_patches), full=len(sp.full_patches), clean=e, off=off, light=light, four=m if isinstance(m, dict) else list(map(float, m))))
    print(f"{a:12s} frame {np.median(t_):.2f} ms (most {np.max(t_):.1f}); lobed patches {len(sp.lobed_patches)}, full {len(sp.full_patches)}, numbers held {held}; without noise {np.round(e, 2).tolist()} dB, from the first {np.round(off, 1).tolist()} dB, light x {np.round(light, 4).tolist()}; 4 samples {m}; {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, {now() - T0:.0f} s", flush=True)
    del r; gc.collect(); torch.cuda.empty_cache()
json.dump(rows, open(sys.argv[2], "w"), indent=1); os._exit(0)
