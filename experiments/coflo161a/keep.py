"""keep.py ship|dining OUT.json [NET]: the light that is kept (FirstHitRenderer.white) against every build anew, by turns with one renderer: time of a frame at 4 samples, and the image (no Reconstructor, the same random numbers) and the
read state beside it at some frames; the largest difference of a pixel in steps of the shown picture. ROOT: the worktree"""
import json, os, sys, time
what, ROOT = sys.argv[1], os.environ.get("ROOT", "C:/Projects/ReST-GI_wt161a")
if what == "ship":
    sys.path[:0] = [ROOT + "/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[3]); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = [ROOT + "/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
now, wait = time.perf_counter, torch.cuda.synchronize; shown = lambda x: torch.where((x := x.clamp(0, 1)) <= .0031308, 12.92 * x, 1.055 * x.clamp_min(1e-9) ** (1 / 2.4) - .055)
def frame(k, seed=0, **kw): put(k); r.update(view=dict(spp=4, seed=seed, **kw)); return r.image(4, seed, **kw)[0]
for k in range(80): frame(k)
out = dict(time={}, difference=[])
for turn in range(2):
    for white in (1., None):
        r.white = white; [frame(k) for k in range(40, 48)]; t = []
        for k in range(48): put(k + 47); wait(); a = now(); put(k); r.update(view=dict(spp=4, seed=0)); r.image(4, 0); wait(); t.append(1e3 * (now() - a))
        out["time"].setdefault(str(white), []).append(round(float(np.median(t)), 2)); print("white", white, "%.2f ms (tenths %.2f %.2f)" % (np.median(t), *np.percentile(t, [10, 90])), flush=True)
r.white = 1.; [frame(k) for k in range(48)]
for k in (3, 11, 19, 27, 35, 43):
    [frame(j) for j in range(k - 3, k)]; x = frame(k, reconstructor=None).double(); r.white = None; y = frame(k - 1, reconstructor=None); y = frame(k, reconstructor=None).double(); r.white = 1.
    e = (shown(x) - shown(y)).abs() * 255; out["difference"].append((k, float(e.max()), float(e.mean()), float((x - y).abs().max()), float(x.sum() / y.sum()))); print("frame %d: largest difference %.4f steps of 255, mean %.5f; radiance %.2e; light x %.6f" % out["difference"][-1], flush=True)
print("memory %.2f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30)); json.dump(out, open(sys.argv[2], "w"), indent=1); sys.stdout.flush(); os._exit(0)
