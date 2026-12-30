"""vary.py NET OUT.json NAME=VALUE,.. ..: as dull.py, the variants by attributes that are set before the renderer is made: coarse (cluster_relation.COARSE: receivers that nobody reads), eps .. ; '-' alone: as the code is"""
import os, sys, time, json, gc
sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
import numpy as np, torch, ship as S
from ship import references, errors
from measures import measures
now, wait = time.perf_counter, torch.cuda.synchronize; T0 = now()
s = S.Ship(True).compile(); s.place(S.path_of(0), mitsuba=True); d = s.canopy(); model = s.learned(); truth = references(); rows, base = [], None
im = lambda v: v.cpu().numpy().reshape(360, 640, 3)
for a in sys.argv[3:]:
    how = {} if a == "-" else {k: float(v) for k, v in (x.split("=") for x in a.split(","))}; own = {k: v for k, v in how.items() if k in ("coarse", "eps", "eps_r")}; more = {k: v for k, v in how.items() if k not in own}
    os.environ["COFLO_LOOSE"] = str(more.pop("loose", 1)); s.place(S.path_of(0), mitsuba=True); r = s.renderer(model, medium=d, chains=dict(count=int(more.pop("count", 1 << 20))), reconstructor=sys.argv[1], **(dict(clusters=own) if own else {}), **more); r.update()
    if "again" in how: r.points.sky.again = int(how["again"])
    def frame(k, seed, spp=4, **kw): s.place(S.path_of(k % 48)); r.update(view=dict(spp=spp, seed=seed)); return r.image(spp, seed, **kw)[0]
    for k in range(66): frame(k, k)
    t_, renewed = [], []
    for k in range(48): wait(); t = now(); frame(k, 100 + k); wait(); t_.append(1e3 * (now() - t)); renewed.append(r.factors.renewed if r.factors is not None else 0)
    x = {k: sum(frame(k, 500 + j, 4, reconstructor=None).double() for j in range(16)) / 16 for k in truth}; y = {k: frame(k, 0).double() for k in truth}; base = x if base is None else base; m = [measures(im(y[k]), truth[k]) for k in truth]
    e, off, light = [errors(im(x[k]), truth[k])["psnr"] for k in truth], [errors(im(x[k]), im(base[k]))["psnr"] if x is not base else 0 for k in truth], [float(x[k].sum() / base[k].sum()) for k in truth]; m = {q: round(float(np.mean([v[q] for v in m])), 5) for q in m[0]}
    rel = r.coupling.rel; rows.append(dict(variant=a, ms=float(np.median(t_)), slowest=float(np.max(t_)), links=int(rel.held), entries=int(rel.count), clean=e, off=off, light=light, four=m))
    print(f"{a:14s} frame {np.median(t_):.2f} ms (most {np.max(t_):.1f}); links {rel.held} (stood {rel.stood}), entries {rel.count}, renewed {np.median(renewed):.0f} / {np.mean(renewed):.0f}; without noise {np.round(e, 2).tolist()} dB, from the first {np.round(off, 1).tolist()} dB, light x {np.round(light, 4).tolist()}; 4 samples {m}; {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB, {now() - T0:.0f} s", flush=True)
    del r; gc.collect(); torch.cuda.empty_cache()
json.dump(rows, open(sys.argv[2], "w"), indent=1); os._exit(0)
