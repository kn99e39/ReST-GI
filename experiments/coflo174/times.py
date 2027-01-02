"""times.py SCENE OUT.json ARM..: worklog 174: what the finer sets of the relation cost: the time of a frame in motion (from the edit to the idle device: state build and image) at 4 samples and at 1 sample with the
scene's generator, medians over 40 frames after 70; the renderer's own steps; the first build; peak memory. ARM as in arms.py (SEGMENTS,RAYS[,p]). LR3: the sofa moves as in experiments/coflo168/where.py; pillars:
the measured motion as in experiments/coflo165/times.py. The generators were trained on the relation with sixteen of each: images of the other arms are not compared here."""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import first                                                            # noqa: F401  (first)
import gc, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
scene, out, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
if scene == "lr3":
    sys.path[:0] = [os.path.join(HERE, "..", "coflo140c")]
    import scene as L, generators as G
    s = L.Scene("lr3").compile(); model = G.load("C:/Projects/ReST-GI/results/coflo140d/shelf/generator.pt")[0].requires_grad_(False)
    make = lambda **k: L.FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, model, (s.features, s.frame), reconstructor=None, **k)
    rest = lambda: s.place({})
    def frame(r, k, seed, spp): s.place({"sofa": ([0, 0, -.01 * (1 + k % 12)], 0.)}, mitsuba=False); lap = r.update(); r.image(spp, seed); return lap
else:
    sys.path[:0] = [os.path.join(HERE, "..", "coflo162")]
    import three as T
    s = T.Three(scene).compile(); d = s.canopy(); model = s.learned()
    make = lambda **k: s.renderer(model, medium=d, chains=dict(count=1 << 20), reconstructor=None, **k)
    rest = lambda: s.place(T.S.path_of(0), mitsuba=True)
    def frame(r, k, seed, spp): s.place(T.S.path_of(k % 48)); lap = r.update(view=dict(spp=spp, seed=seed)); r.image(spp, seed); return lap
wait, now, rows = torch.cuda.synchronize, time.perf_counter, []
for arm in arms:
    segments, rays, *more = arm.split(","); gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); rest(); wait(); t0 = now()
    try:
        r = make(clusters=dict(segments=int(segments), rays=int(rays), partial="p" in more)); r.update(); wait(); built = now() - t0
        for k in range(70): frame(r, k, k, 4)
        row = dict(arm=arm, fits=True, built=built)
        for spp in (4, 1):
            t, laps = [], []
            for k in range(40): wait(); a = now(); laps.append(dict(frame(r, k, 100 + k, spp) or {})); wait(); t.append(1e3 * (now() - a))
            row[f"ms_{spp}"], row[f"slowest_{spp}"] = float(np.median(t)), float(np.max(t))
            row[f"steps_{spp}"] = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 2) for q in laps[-1]}
        rel = r.coupling.rel
        row.update(stats={k: int(v) for k, v in rel.stats.items()}, relation_gb=rel.nbytes() / 2 ** 30, masks_gb=0. if rel.masks is None else rel.masks.numel() * 4 / 2 ** 30, spots_gb=0. if rel._stood_spots is None else rel._stood_spots.numel() * 4 / 2 ** 30,
                   hits_gb=(2 * rel.hits.numel() + rel.away.numel()) * 4 / 2 ** 30, gb=torch.cuda.max_memory_allocated() / 2 ** 30, reserved=torch.cuda.max_memory_reserved() / 2 ** 30)
    except torch.OutOfMemoryError as e:
        row = dict(arm=arm, fits=False, why=str(e)[:200])
    rows.append(row); json.dump(rows, open(out, "w"), indent=1)
    print(f"{scene} {arm:10s}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    r = rel = None; gc.collect(); torch.cuda.empty_cache()
sys.stdout.flush(); os._exit(0)
