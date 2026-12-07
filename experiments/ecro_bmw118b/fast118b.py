"""WL118B execution-only speed-up of pt114a.Ctx.trace_deep (the WL114A deep-probe estimator used by gen114a): the per-event
Python loop is replaced by one Dr.Jit symbolic loop (dr.while_loop), so the event sequence is traced once per launch instead
of once per event. pt114a.py itself is not modified; install() rebinds Ctx.trace_deep in this process.

Same estimator, same samples: every lane draws the same PCG32 numbers in the same order (event 1 unrolled exactly as the
original; events 2..kmax in the loop: NEE, then BSDF sampling unless k == kmax), the same per-event bucket assignment
(bucket_probe / bucket_cam) and float32 accumulation per lane in event order, and the same float64 scatter to the slots at
the end. Differences: no stream compaction (inactive lanes are masked instead; compaction only removed lanes) and the order of
the float64 atomic adds (non-deterministic in the original too). Verified against the original on BMW data before use
(verify(): per-bucket relative L1 and max abs difference).
"""
import numpy as np

import pt114a as P

mi, dr = P.mi, P.dr
F, U, I32, F64 = P.F, P.U, P.I32, P.F64


def _bucket_ranges(mode, kmax):
    """[(name, k_lo, k_hi)] over the events that add (probe: 2..kmax; cam: 1..kmax), consecutive k merged."""
    ks = range(2, kmax + 1) if mode == 'probe' else range(1, kmax + 1)
    out = []
    for k in ks:
        n = P.bucket_probe(k) if mode == 'probe' else P.bucket_cam(k)
        if out and out[-1][0] == n and out[-1][2] == k - 1:
            out[-1][2] = k
        else:
            out.append([n, k, k])
    return [tuple(x) for x in out]


def trace_deep_sym(self, ray, rng, lights, mode, kmax, idx, nslots, probe_y=None, probe_ok=None, compact=True):
    thr = mi.Color3f(1.0)
    active = mi.Bool(True) if probe_ok is None else mi.Bool(probe_ok)
    ranges = _bucket_ranges(mode, kmax)
    names = [r[0] for r in ranges]
    assert len(set(names)) == len(names), 'a bucket name over non-consecutive events'
    acc = [mi.Color3f(0.0) for _ in ranges]
    okp = None
    k0 = 1
    if mode == 'probe':
        # event 1 exactly as the original loop's k = 1 branch
        si, sid, pid, ok = self.surface(ray, active)
        active &= ok
        active &= dr.norm(si.p - probe_y) < 1e-3
        okp = mi.Bool(active)
        dr.eval(okp)
        active &= si.wi.z > 1e-6
        bs, w = si.bsdf().sample(self.bctx, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), active)
        valid = active & (bs.pdf > 0) & (dr.max(w) > 0)
        thr = thr * dr.select(valid, w, 0.0)
        active &= valid
        ray = si.spawn_ray(si.to_world(bs.wo))
        k0 = 2
        if kmax == 1:
            active = mi.Bool(False)
    k = dr.full(U, k0, dr.width(active))
    ray = mi.Ray3f(ray)

    def cond(ray, thr, active, rng, k, *acc):
        return active & (k <= kmax)

    def body(ray, thr, active, rng, k, *acc):
        si, sid, pid, ok = self.surface(ray, active)
        active &= ok
        active &= si.wi.z > 1e-6
        c = thr * self.nee(si, None, lights, rng, active)
        acc = list(acc)
        for i, (n, lo, hi) in enumerate(ranges):
            acc[i] = acc[i] + dr.select(active & (k >= lo) & (k <= hi), c, 0.0)
        more = active & (k < kmax)
        bs, w = si.bsdf().sample(self.bctx, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), more)
        valid = more & (bs.pdf > 0) & (dr.max(w) > 0)
        thr = thr * dr.select(valid, w, 0.0)
        ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
        return (ray, thr, valid, rng, k + 1, *acc)

    st = dr.while_loop(state=(ray, thr, active, rng, k, *acc), cond=cond, body=body, mode='symbolic')
    acc = st[5:]
    bufs = {}
    vals = []
    for (n, _, _), col in zip(ranges, acc):
        for ci, ch in enumerate((col.x, col.y, col.z)):
            b = dr.zeros(F64, nslots)
            dr.scatter_reduce(dr.ReduceOp.Add, b, F64(ch), idx)
            bufs[f'{n}{ci}'] = b
            vals.append(b)
    dr.eval(vals); dr.sync_thread()
    return {k_: np.asarray(v, np.float64) for k_, v in bufs.items()}, okp


_ORIG = P.Ctx.trace_deep


def install():
    P.Ctx.trace_deep = trace_deep_sym


def uninstall():
    P.Ctx.trace_deep = _ORIG


def verify(xml, lights_pos, spp=16, seed=7, kstar=96):
    """Run field_deep with both implementations for one point light; per-bucket rel L1 / max abs difference and timings."""
    import time
    ctx = P.Ctx(P.load_scene(xml))
    L = P.Lights([{'pos': list(lights_pos), 'rgb': [30.0] * 3}])
    out = {}
    for name, f in (('orig', _ORIG), ('sym', trace_deep_sym)):
        P.Ctx.trace_deep = f
        t0 = time.perf_counter()
        fd, cnt = ctx.field_deep(L, spp, seed, kstar - 1, b=16)
        out[name] = (fd, cnt, time.perf_counter() - t0)
    P.Ctx.trace_deep = _ORIG
    a, b = out['orig'], out['sym']
    rep = {'t_orig': a[2], 't_sym': b[2], 'count_equal': bool(np.array_equal(a[1], b[1])), 'buckets': {}}
    for n in sorted(set(a[0]) | set(b[0])):
        x, y = a[0].get(n), b[0].get(n)
        if x is None or y is None:
            rep['buckets'][n] = 'missing in ' + ('orig' if x is None else 'sym')
            continue
        rep['buckets'][n] = {'rel_l1': float(np.abs(x - y).sum() / max(np.abs(x).sum(), 1e-30)), 'max_abs': float(np.abs(x - y).max()),
                             'sum_orig': float(x.sum())}
    return rep
