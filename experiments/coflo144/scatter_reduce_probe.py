"""Wrong single-precision scatter_reduce(Add) in kernels that trace rays, on the RTX 5080 (worklog 144, section 4.9).

A  the add itself with Dr.Jit's local reduction (JitFlag.AtomicReduceLocal, on by default) on and off, by type and lanes a cell
B  Mitsuba's film (mi.render) with the switch on and off, box and gaussian filter
C  the functions of this repository with the default switches: coflo/rendering/film.py, experiments/coflo145/first_hit_limits.py

    python experiments/coflo144/scatter_reduce_probe.py        (about 10 s on the RTX 5080, 20 s on the RTX 3090)
"""

import pathlib
import sys
import time

sys.dont_write_bytecode = True
import drjit as dr
import mitsuba as mi
import numpy as np

mi.set_variant("cuda_ad_rgb"); root = pathlib.Path(__file__).resolve().parents[2]; t0 = time.time(); LOCAL = dr.JitFlag.AtomicReduceLocal
print(mi.__version__, dr.__version__, "AtomicReduceLocal by default:", dr.flag(LOCAL), flush=True)
scene = mi.load_dict(mi.cornell_box()); N = 1 << 20
def lanes(seed=7):
    g = mi.PCG32(size=N, initstate=seed); d = dr.normalize(mi.Vector3f(g.next_float32() * .5 - .25, g.next_float32() * .5 - .25, -1))
    si = scene.ray_intersect(mi.Ray3f(mi.Point3f(0, 0, 3.9), d)); return 1 + dr.abs(dr.select(si.is_valid(), si.p.x, .5))
print("-- A. sum / exact sum, 2^20 lanes, ray tracing in the kernel, 3 runs each")
for on in (True, False):
    dr.set_flag(LOCAL, on)
    for per in (4, 16, 256, 65536):
        cells = N // per; row = []
        for name, T in (("float32", mi.Float), ("float64", mi.Float64), ("uint32", mi.UInt32)):
            r = []
            for k in range(3):
                cell = dr.arange(mi.UInt32, N) // per; v = lanes(7 + k); a, b = dr.zeros(T, cells), dr.zeros(mi.Float, N); dr.eval(a, b)
                w = mi.UInt32(v * 1000) if T is mi.UInt32 else T(v)
                dr.scatter_reduce(dr.ReduceOp.Add, a, w, cell); dr.scatter(b, mi.Float(w), dr.arange(mi.UInt32, N)); dr.eval(a, b)
                e = np.bincount(np.arange(N) // per, np.array(b, float), cells); r.append(np.array(a, float).sum() / e.sum())
            row.append(f"{name} " + " ".join(f"{x:.6f}" for x in r))
        print(f"  local reduction {'on ' if on else 'off'} {per:6d} lanes a cell | " + " | ".join(row), flush=True)
print(f"-- B. mi.render 256 x 256, path depth 6  [{time.time() - t0:.0f} s]")
for flt in ("box", "gaussian"):
    d = mi.cornell_box(); d["sensor"]["film"].update(width=256, height=256, rfilter=dict(type=flt)); d["integrator"] = dict(type="path", max_depth=6, rr_depth=64)
    sc = mi.load_dict(d); dr.set_flag(LOCAL, False); ref = 0.; calls = 200
    for k in range(calls): ref = ref + np.array(mi.render(sc, spp=16, seed=10_000 + k), float)[..., :3] / calls
    for on in (True, False):
        dr.set_flag(LOCAL, on); row = []
        for spp in (1, 4, 16, 32, 64, 256, 1024):
            e = np.mean([((np.array(mi.render(sc, spp=spp, seed=s), float)[..., :3] - ref) ** 2).mean() for s in (1, 2, 3)]); row.append(f"{spp}: {np.sqrt(e) / ref.mean():.4f}")
        print(f"  {flt:8s} local reduction {'on ' if on else 'off'} relative RMSE by samples in one call | " + "  ".join(row) + f"  [{time.time() - t0:.0f} s]", flush=True)
dr.set_flag(LOCAL, True); print("-- C. functions of the repository, default switches")
sys.path[:0] = [str(root), str(root / "experiments/coflo145")]
import coflo.rendering.film as film
kept = []
def traced(scene_, bind, source, ray, rng, depth, *rest):
    si = scene_.ray_intersect(ray); v = 1 + dr.abs(dr.select(si.is_valid(), si.p.x, .5)); out = [mi.Color3f(v, 2 * v, rng.next_float32() + .1 * k) for k in range(len(film.CHANNELS))]
    kept.append((out, ray)); return out
def rays(seed, count):
    n = 256 * 256 * count; px = dr.arange(mi.UInt32, n) // count; g = mi.PCG32(size=n, initstate=seed); s = mi.Point2f((mi.Float(px % 256) + g.next_float32()) / 256, (mi.Float(px // 256) + g.next_float32()) / 256)
    ray, _ = scene.sensors()[0].sample_ray(0., .5, s, mi.Point2f(.5, .5)); addresses.append(px); return ray, px
addresses = []; film.trace_paths = traced
img = film.render_frame(scene, None, None, rays, resolution=256, spp=8, seed=3, depth=2, batch_size=4)
exact = np.zeros((256 * 256, len(film.CHANNELS), 3))
for (out, _), px in zip(kept, addresses):
    for c, v in enumerate(out):
        for q in range(3): exact[:, c, q] += np.bincount(np.array(px), np.array(v[q], float), 256 * 256)
print(f"  film.py render_frame: sum / exact {img.astype(float).sum() / (exact / 8).sum():.7f}, largest relative difference of a pixel {np.abs(img.reshape(exact.shape) / (exact / 8) - 1).max():.1e}", flush=True)
try:
    import first_hit_limits as fh
    room = fh.room(fh.DIFFUSE, fh.CASES["glass_sphere"][1]); means = {}
    for on in (True, False):
        dr.set_flag(LOCAL, on); means[on] = [fh.image(room, 128, 32, 5, None, first_hit=f) for f in (False, True)]
    print("  first_hit_limits.py image, mean with the default switch / with it off:", " ".join(f"{a.mean() / b.mean():.6f}" for a, b in zip(means[True], means[False])),
          "| largest difference of a pixel after dividing by that:", " ".join(f"{np.abs(a / a.mean() - b / b.mean()).max():.1e}" for a, b in zip(means[True], means[False])), f" [{time.time() - t0:.0f} s]", flush=True)
except Exception as e: print("  first_hit_limits.py:", type(e).__name__, str(e)[:200])
