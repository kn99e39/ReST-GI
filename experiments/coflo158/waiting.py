"""waiting.py ship|dining out.json: does the device wait for the host within a frame (4 samples, no Reconstructor)? Three looks at the same moving scene, after a warm start:
 1. the frame, nothing awaited or marked inside;
 2. stage by stage the time at which the host has sent everything off and at which the device has done it (as results/coflo156/race.py): "ahead" near 0 means that the device has nothing left to do;
 3. what the device works: our kernels and rays by events around each launch, all of torch's and our own kernels by the profiler (which does not see the rays)."""
import collections, json, sys, time
which, out = sys.argv[1], sys.argv[2]
if which == "ship":
    from ship import *                                                  # noqa: F401,F403
    s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); r.update()
    def frame(k): s.place(path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
else:
    sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo155a")
    from default import made, to                                        # noqa: F401
    room, r = made("default")
    def frame(k): to(room, k % 48, 48); r.update(view=dict(spp=4, seed=k)); r.image(4, k, reconstructor=None)
import numpy as np, torch
from coflo.physical import cuda_kernel as CK, ray_kernel as RK, stages as ST
from torch.profiler import ProfilerActivity, profile
now, wait = time.perf_counter, torch.cuda.synchronize
event = lambda: (e := torch.cuda.Event(enable_timing=True), e.record())[0]
for k in range(70): frame(k)
plain = []
for k in range(40): wait(); t = now(); frame(k); a = now(); wait(); plain.append((1e3 * (now() - t), 1e3 * (a - t)))
say_ = dict(frame=float(np.median([x[0] for x in plain])), host_done=float(np.median([x[1] for x in plain])))
print(which, "frame %(frame).2f ms, the host has sent all after %(host_done).2f" % say_, flush=True)
lap, marks, H, D = ST.Stages.lap, [], collections.OrderedDict(), collections.defaultdict(list)
def lap_(self, name, *a, **b): x = lap(self, name, *a, **b); marks.append((name, now(), event())); return x
ST.Stages.lap = lap_
for k in range(40):
    wait(); marks.clear(); e0 = event(); t = now(); frame(k); marks.append(("end", now(), event())); wait(); c = collections.Counter()
    for n, x, e in marks: c[n] += 1; H.setdefault(f"{n} {c[n]}", []).append(1e3 * (x - t)); D[f"{n} {c[n]}"].append(e0.elapsed_time(e))
ST.Stages.lap = lap; stages = []
print(f"{'after':14s} {'host':>7s} {'device':>7s} {'ahead':>7s}")
for n in H: h, d_ = float(np.median(H[n])), float(np.median(D[n])); stages.append((n, h, d_)); print(f"{n:14s} {h:7.2f} {d_:7.2f} {d_ - h:7.2f}")
q, kinds = [], [CK.Kernel, RK.RayKernel]; calls = [x.__call__ for x in kinds]
def around(call, ray):
    def run(self, lanes, *a): x = event(); o = call(self, lanes, *a); q.append((ray, x, event())); return o
    return run
for x, c, m in zip(kinds, calls, (0, 1)): x.__call__ = around(c, m)
wait()
for k in range(6): frame(k)
wait(); own = [sum(a.elapsed_time(b) for m, a, b in q if m == j) / 6 for j in (0, 1)]; pieces = [sum(m == j for m, _, _ in q) / 6 for j in (0, 1)]
for x, c in zip(kinds, calls): x.__call__ = c
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for k in range(4): frame(k)
    wait()
p.export_chrome_trace(out + ".trace"); ev = [e for e in json.load(open(out + ".trace", encoding="utf8"))["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
seen = collections.Counter(); many = collections.Counter()
for e in ev: seen[e["cat"]] += e["dur"] / 4e3; many[e["cat"]] += 1 / 4
os_ = dict(say_, stages=stages, own_kernels=own[0], rays=own[1], own_launches=pieces, seen_by_profiler=dict(seen), pieces=dict(many)); json.dump(os_, open(out, "w"), indent=1)
import os; os.remove(out + ".trace")
print("own kernels %.2f ms in %.0f launches, rays %.2f in %.0f" % (own[0], pieces[0], own[1], pieces[1]), "| by the profiler:", {k: (round(v, 2), round(many[k])) for k, v in seen.items()})
print("works %.2f ms of the frame (profiler + rays)" % (sum(seen.values()) + own[1]), flush=True); os._exit(0)
