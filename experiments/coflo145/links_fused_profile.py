"""WL145 development: time inside the Dr.Jit kernels of links_fused.py (tracing, run, export) for a build and
for updates on the fixture room.

    python links_fused_profile.py <out.json>

It wraps kernels that the relation no longer has (since WL148 they are others, since WL148A in CUDA C++) and runs with the code of e74cdddf.
"""
import sys, time
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import links_fused as Fz
from links_fused import K, L, torch, dr
T, N = {}, {}
def run(self, kernel, *args):
    """Stands in for FusedLinks._run.  The leaf table is handed over before the call (``_table``), so "import" here is
    only the wait for inputs that are still being computed."""
    torch.cuda.synchronize(); dr.sync_thread(); t1 = time.perf_counter()
    out = kernel(*args); t2 = time.perf_counter()
    dr.eval(*out) if isinstance(out, list) else dr.eval(out); dr.sync_thread(); t3 = time.perf_counter()
    res = [o.torch() for o in out] if isinstance(out, list) else out.torch(); torch.cuda.synchronize(); t4 = time.perf_counter()
    name = kernel.__name__
    for k, v in (("import", 0.), ("trace", t2 - t1), ("run", t3 - t2), ("export", t4 - t3)):
        T[(name, k)] = T.get((name, k), 0) + v
    N[name] = N.get(name, 0) + dr.width(out[0] if isinstance(out, list) else out)
    T[(name, "calls")] = T.get((name, "calls"), 0) + 1
    return res
def wrap(name):
    f = getattr(Fz.FusedLinks, name)
    def g(self, *a, **k):
        torch.cuda.synchronize(); t = time.perf_counter(); r = f(self, *a, **k); torch.cuda.synchronize()
        T[(name, "total")] = T.get((name, "total"), 0) + time.perf_counter() - t
        return r
    setattr(Fz.FusedLinks, name, g)
def report(tag, seconds, times):
    print(tag, round(seconds, 3), {k: round(v, 4) for k, v in times.items()})
    tot = 0
    for name in N:
        row = {k: round(T[(name, k)], 4) for k in ("import", "trace", "run", "export")}
        tot += sum(row.values())
        print(f"  {name:10s} calls {T[(name, 'calls')]} lanes {N[name]:8d}", row)
    print("  in kernels", round(tot, 3), {k[0]: round(v, 4) for k, v in T.items() if k[1] == "total"})
    parts = {p: sum(v for k, v in T.items() if k[1] == p) for p in ("import", "trace", "run", "export")}
    T.clear(); N.clear()
    return dict(wall=seconds, **parts)
B = Fz.B; B.add_placements("test", 8, 145300)
fx = L.fixture("P", "rest"); car = fx.carrier
tab = K.Elements(car, 6)
cfg = dict(eps=1., max_level=6, vis_level=2, r0=1, eps_r=4., max_r=2, keys=True, chunk=1 << 22)
Fz.FusedLinks._run = run
for n in ("_classify", "_terms", "_refine"):
    wrap(n)
Fz.FusedLinks(car, tables=tab, **cfg); T.clear(); N.clear()
r = Fz.FusedLinks(car, tables=tab, **cfg)
RES = dict(full=report("full", r.seconds, r.times), updates=[])
for k in range(2):
    for src, dst in (("rest", "cube_turn"), ("cube_turn", "rest")):
        K.move(car, "cube", L.POSES[src]["cube"], L.POSES[dst]["cube"])
        r.update()
        if k == 1: RES["updates"].append(report("update " + dst, r.seconds, r.times))
        else: T.clear(); N.clear()
Path(sys.argv[1]).write_text(json.dumps(dict(full=RES["full"]["run"], update=sum(u["run"] for u in RES["updates"]) / len(RES["updates"]), detail=RES), indent=1))
