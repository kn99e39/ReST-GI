"""aside.py ship|dining NET: frames with the tokens of the generator in the line of the build and beside it, in turns; and the bins whose factors c were made"""
import os, sys, time
what, net = sys.argv[1:3]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=net); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt161a/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
wait, now = torch.cuda.synchronize, time.perf_counter
def frame(k, seed=0): put(k); r.update(view=dict(spp=4, seed=seed)); return r.image(4, seed)[0]
for k in range(60): frame(k)
t, made = {m: [] for m in (False, True)}, []
for turn in range(4):
    for m in t:
        r.factors.beside = m
        for k in range(4): frame(k)
        for k in range(4, 28): wait(); a = now(); frame(k); wait(); t[m].append(1e3 * (now() - a)); made.append(r.factors.renewed)
print("tokens in line / beside: " + ", ".join("%.2f ms (%s)" % (np.median(v), " ".join("%.2f" % np.median(v[i * 24:i * 24 + 24]) for i in range(4))) for v in t.values()), "| patches made again a frame %.0f" % np.mean(made), flush=True)
out = {}
for m in ("line", "line again", "beside"):
    r.factors.beside = m == "beside"; out[m] = []
    for k in range(48):
        x = frame(k)
        if k in (15, 31, 47): out[m].append(x.clone())
rms = lambda a, b: " ".join("%.2e" % float((x - y).square().mean().sqrt()) for x, y in zip(out[a], out[b]))
print("rms between images at three poses: line and line %s | line and beside %s" % (rms("line", "line again"), rms("line again", "beside")), "| torch %.1f GB at most" % (torch.cuda.max_memory_reserved() / 2 ** 30)); sys.stdout.flush(); os._exit(0)
