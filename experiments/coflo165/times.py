"""times.py SCENE OUT.json ARM..: worklog 165: what the treatments of the chain surfaces cost: the time of a frame in motion at 4 samples with the scene's generator (COFLO158_GENERATOR, run.sh of experiments/coflo162), from the edit to
the idle device, medians over 48 frames after 70; numbers held and peak memory. ARM as in arms.py (STATE,COARSE). The composition is the default one (no Reconstructor); the generator was trained on links with COARSE = 4, so
images of the other arms are not compared here."""
import gc, json, os, sys, time
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo162"]
import three as T, torch, numpy as np
S = T.S
scene, out, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
s = T.Three(scene).compile(); d = s.canopy(); model = s.learned(); rows = []
for arm in arms:
    state, coarse = arm.split(","); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); s.place(S.path_of(0), mitsuba=True)
    from coflo.rendering import first_hit as F
    made = F.SplitResponse
    if state in ("metal", "canopy"):                                    # (arms.py: the metal alone holds its flux alone, or the canopy alone)
        F.SplitResponse = lambda *a, unseen=None, **k: made(*a, unseen=None if unseen is None else unseen & (~s.clear if state == "metal" else s.clear), **k)
    r = s.renderer(model, medium=d, chains=dict(count=1 << 20), reconstructor=None, unread="flux" if state in ("metal", "canopy") else state, clusters=dict(coarse=float(coarse))); F.SplitResponse = made; r.update()
    sp = r.states.split; held = sum(len(p) * p.op.numbers for p in sp.parts)
    def frame(k, seed): s.place(S.path_of(k % 48)); r.update(view=dict(spp=4, seed=seed)); return r.image(4, seed)[0]
    for k in range(70): frame(k, k)
    t = []
    for k in range(48): torch.cuda.synchronize(); a = time.perf_counter(); frame(k, 100 + k); torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
    laps = []
    for k in range(24): s.place(S.path_of(k % 48)); laps.append(dict(r.update()))
    steps = {q: round(1e3 * float(np.median([v.get(q, 0.) for v in laps[4:]])), 2) for q in laps[-1]}
    rows.append(dict(arm=arm, ms=float(np.median(t)), slowest=float(np.max(t)), held=int(held), lobed=len(sp.lobed_patches), gb=torch.cuda.max_memory_allocated() / 2 ** 30, steps=steps, generator=model is not None))
    print(f"{scene} {arm:8s} frame {rows[-1]['ms']:.2f} ms (slowest {rows[-1]['slowest']:.1f}); numbers held {held}, lobed patches {len(sp.lobed_patches)}; torch {rows[-1]['gb']:.1f} GB; steps one after the other {steps}", flush=True)
    json.dump(rows, open(out, "w"), indent=1); del r, sp; gc.collect()
sys.stdout.flush(); os._exit(0)
