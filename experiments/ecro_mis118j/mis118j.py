"""WL118J: BMW27 HIGH target estimation, NEE-only vs NEE + BSDF-hit MIS on a few probe slots (independent PoC).

Read-only use of the WL118E environment (pt114a Ctx, LR3 loader, scene, archived table_1). Nothing in the repo is modified.

Estimator contract (same integral, same event ownership as pt114a / fast118b probe mode):
  probe event 1 = the table patch (owns nothing); event k >= 2 owns the direct light at vertex k, restricted to the domain
  NEE can reach: non-delta lobes, wo.z > 1e-6 in the (flipped) shading frame, visible front of the area light.
  nee : the production estimator (light sampling only), RNG stream identical to fast118b.trace_deep_sym.
  bal / pow : the same NEE sample times the MIS weight, plus the BSDF sample already drawn at vertex k (also drawn at k = kmax)
        counted when it hits the light, with the complementary weight, owned by event k. The BSDF-hit term is restricted to the
        same domain (non-delta, wo.z > 1e-6), so delta / transmission light paths stay excluded as in production.
  bsdf: BSDF-hit term only (weight 1); an independent unbiased strategy used only to check the expectation.
No clamping, no sample removal. Per-lane outputs: f2 (event 2) and fhF (events 3..kmax) as RGB.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
REPO = HOME / 'rest_high118e/repo'
XML = HOME / 'rest_stab118c/bmw/scene_v2/scene_bmw118b.xml'
ARCH = HOME / 'rest_high118e/stageC/bmw/table_1.npz'
PEAK = dict(slot=1067650, replica=1, seed=1668000001, lane=332, value=153092.171875, mean=361.98321533203125)
KMAX = 95
ARMS = ('nee', 'bal', 'pow', 'bsdf')
SEED_ROOT = 1189000000
REP = 512


def setup():
    os.chdir(REPO)
    os.environ.pop('WL118B_ORIG_LOOP', None)
    os.environ.pop('WL114A_DEV', None)
    sys.path.insert(0, str(REPO / 'experiments/ecro_high118e'))
    import trace118e as T
    T.configure('bmw')
    sys.path.insert(0, str(HOME))
    import bmw_peak_path_audit_v3 as A
    return T, A


def mis_w(dr, a, b, arm):
    if arm == 'pow':
        a, b = a * a, b * b
    return dr.select(a > 0, a / (a + b), 0.0)


def trace(T, lr, ray, rng, probe_y, probe_ok, arm, kmax=KMAX):
    mi, dr, ctx, scene = T.mi, T.dr, lr.ctx, lr.scene
    use_nee, use_hit = arm != 'bsdf', arm != 'nee'
    ranges = T.fast._bucket_ranges('probe', kmax)
    # event 1 exactly as fast118b (probe mode)
    active = mi.Bool(probe_ok)
    si, sid, pid, ok = ctx.surface(ray, active)
    active &= ok
    active &= dr.norm(si.p - probe_y) < 1e-3
    okp = mi.Bool(active)
    dr.eval(okp)
    active &= si.wi.z > 1e-6
    bs, w = si.bsdf().sample(ctx.bctx, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), active)
    valid = active & (bs.pdf > 0) & (dr.max(w) > 0)
    thr = mi.Color3f(1.0) * dr.select(valid, w, 0.0)
    ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
    own = dr.full(mi.Bool, False, dr.width(valid))   # event 1 owns no light
    pp, ppdf = mi.Point3f(si.p), mi.Float(bs.pdf)
    n = dr.width(valid)
    k = dr.full(T.U, 2, n)
    acc = [mi.Color3f(0.0) for _ in ranges]
    last = kmax + 1 if use_hit else kmax

    def add(acc, c, kk):
        return [a + dr.select((kk >= lo) & (kk <= hi), c, 0.0) for a, (_, lo, hi) in zip(acc, ranges)]

    def cond(ray, thr, active, own, pp, ppdf, rng, k, *acc):
        return active & (k <= last)

    def body(ray, thr, active, own, pp, ppdf, rng, k, *acc):
        acc = list(acc)
        si = scene.ray_intersect(ray, active)
        if use_hit:      # BSDF sample of vertex k-1 hits the light: owned by event k-1
            hit = own & si.is_valid()
            ref = dr.zeros(mi.Interaction3f)
            ref.p = pp
            em = si.emitter(scene, hit)
            ds = mi.DirectionSample3f(scene, si, ref)
            pl = scene.pdf_emitter_direction(ref, ds, hit)
            le = em.eval(si, hit)
            wb = 1.0 if arm == 'bsdf' else mis_w(dr, ppdf, pl, arm)
            acc = add(acc, dr.select(hit, thr * le * wb, 0.0), k - 1)
        # remainder of pt114a Ctx.surface (normal flip) on the same intersection
        sid = ctx.shape_id(si)
        pid, front = ctx.patch_of(si, sid, -ray.d)
        ok = si.is_valid() & (pid >= 0)
        flip = ~front
        si.n = dr.select(flip, -si.n, si.n)
        si.sh_frame = mi.Frame3f(dr.select(flip, -si.sh_frame.n, si.sh_frame.n))
        si.wi = si.to_local(-ray.d)
        active = active & ok & (si.wi.z > 1e-6) & (k <= kmax)
        bsdf = si.bsdf()
        ds, ew = scene.sample_emitter_direction(si, mi.Point2f(rng.next_float32(), rng.next_float32()), True,
                                                active if use_nee else mi.Bool(False))
        wo = si.to_local(ds.d)
        on = active & (ds.pdf > 0) & (wo.z > 1e-6)
        wq = dr.select(on, wo, mi.Vector3f(0, 0, 1))
        if arm == 'nee':
            c = dr.select(on, bsdf.eval(ctx.bctx, si, wq, on) * ew, 0.0)
        elif use_nee:
            f, pb = bsdf.eval_pdf(ctx.bctx, si, wq, on)
            c = dr.select(on, f * ew * mis_w(dr, ds.pdf, pb, arm), 0.0)
        else:
            c = mi.Color3f(0.0)
        acc = add(acc, dr.select(active, thr * c, 0.0), k)
        more = active & (k < kmax) if arm == 'nee' else active
        bs, w = bsdf.sample(ctx.bctx, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), more)
        valid = more & (bs.pdf > 0) & (dr.max(w) > 0)
        thr = thr * dr.select(valid, w, 0.0)
        ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
        own = valid & ~mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta) & (bs.wo.z > 1e-6)
        return (ray, thr, valid, own, mi.Point3f(si.p), mi.Float(bs.pdf), rng, k + 1, *acc)

    st = dr.while_loop(state=(ray, thr, active, own, pp, ppdf, rng, k, *acc), cond=cond, body=body, mode='symbolic')
    acc = st[8:]
    out = {}
    for (name, _, _), col in zip(ranges, acc):
        out[name] = col
    t0 = time.perf_counter()
    dr.eval(list(out.values()))
    dr.sync_thread()
    trace.kernel_seconds = time.perf_counter() - t0      # compile (first launch only) + GPU execution of the traced loop
    rgb = lambda c: np.column_stack([np.asarray(v, np.float64) for v in (c.x, c.y, c.z)])
    f2 = rgb(out['f2'])
    fh = sum(rgb(v) for kname, v in out.items() if kname != 'f2')
    return f2, fh, np.asarray(okp, bool)


def initial_multi(T, ctx, slots_lane, rng):
    mi, dr = T.mi, T.dr
    pid = T.U(np.ascontiguousarray(slots_lane // T.P.NB, np.uint32))
    bn = T.U(np.ascontiguousarray(slots_lane % T.P.NB, np.uint32))
    p, normal, (t, v, nn) = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
    local = ctx.dir_in_bin(bn, rng.next_float32(), rng.next_float32())
    w = t * local.x + v * local.y + nn * local.z
    ok = dr.dot(w, normal) > 1e-3
    return mi.Ray3f(p + w * 2e-3, -w), p, ok


def launch(T, lr, slots, B, seed, li, arm):
    """One launch, history lane layout (lane = b * ns + s). Returns f2, fh (n, 3), accepted (n,), seconds."""
    mi, dr = T.mi, T.dr
    ns = len(slots)
    n = ns * B
    t0 = time.perf_counter()
    rng = mi.PCG32(size=n, initstate=dr.opaque(mi.UInt64, seed * 1000003 + li), initseq=mi.UInt64(0))
    lanes = np.tile(np.asarray(slots, np.int64), B)
    ray, p, ok = initial_multi(T, lr.ctx, lanes, rng)
    f2, fh, acc = trace(T, lr, ray, rng, p, ok, arm)
    return f2, fh, acc, (time.perf_counter() - t0, trace.kernel_seconds)


def rel(x, y):
    return float(np.abs(x - y).sum() / max(np.abs(y).sum(), 1e-30))


def validate(T, A, lr, out):
    """V1: historical replica 1 of the peak slot, all arms on the identical lanes; nee must reproduce the archive / audit.
    V2: multi-slot nee arm vs fast118b.trace_deep_sym on the same seeds (per lane)."""
    rep = {}
    ns = lr.N * T.P.NB
    state, inc = A.historical_rng(T, ns, PEAK['slot'], 512, 4, PEAK['seed'])
    for arm in ARMS:
        rng = A.rng_from(T, state, inc)
        ray, p, ok = A.initial(T, lr.ctx, PEAK['slot'], rng, len(state))
        f2, fh, acc = trace(T, lr, ray, rng, p, ok, arm)
        tot = f2 + fh
        cnt = int(acc.sum())
        s = tot.sum(1)
        rep[arm] = dict(accepted=cnt, mean=(tot.sum(0) / cnt).tolist(), f2_mean=(f2.sum(0) / cnt).tolist(),
                        lane332=tot[PEAK['lane']].tolist(), lane332_f2=f2[PEAK['lane']].tolist(),
                        max_share=float(s.max() / max(s.sum(), 1e-30)), argmax=int(s.argmax()))
        print('V1', arm, json.dumps(rep[arm]), flush=True)
    a = rep['nee']
    rep['V1_nee_mean_rel_archive'] = rel(np.array(a['mean']), A_expected())
    rep['V1_nee_lane332_rel'] = rel(np.array(a['lane332']), np.full(3, PEAK['value']))
    rep['V1_pass'] = bool(a['accepted'] == 423 and rep['V1_nee_mean_rel_archive'] <= 2e-4 and rep['V1_nee_lane332_rel'] <= 2e-4)
    # V2: per-lane agreement with the production symbolic loop on new seeds and the PoC slot set
    slots = choose_slots()
    B = 512
    n = len(slots) * B
    seed = SEED_ROOT - 1
    mi, dr = T.mi, T.dr
    lanes = np.tile(np.asarray(slots, np.int64), B)
    rng = mi.PCG32(size=n, initstate=dr.opaque(mi.UInt64, seed * 1000003), initseq=mi.UInt64(0))
    ray, p, ok = initial_multi(T, lr.ctx, lanes, rng)
    bk, acc0 = T.fast.trace_deep_sym(lr.ctx, ray, rng, lr.L, 'probe', KMAX, dr.arange(T.U, n), n, probe_y=p, probe_ok=ok)
    ref = np.zeros((n, 3))
    for name, _, _ in T.fast._bucket_ranges('probe', KMAX):
        ref += np.column_stack([bk[f'{name}{c}'] for c in range(3)])
    f2, fh, acc1, _ = launch(T, lr, slots, B, seed, 0, 'nee')
    rep['V2_accept_equal'] = bool(np.array_equal(np.asarray(acc0, bool), acc1))
    rep['V2_rel_l1'] = rel(f2 + fh, ref)
    rep['V2_max_abs'] = float(np.abs(f2 + fh - ref).max())
    rep['V2_pass'] = bool(rep['V2_accept_equal'] and rep['V2_rel_l1'] <= 2e-4)
    rep['slots'] = slots
    print('V', json.dumps({k: v for k, v in rep.items() if k.startswith('V')}), flush=True)
    out.write_text(json.dumps(rep, indent=2) + '\n')
    return rep['V1_pass'] and rep['V2_pass']


def A_expected():
    with np.load(ARCH, allow_pickle=False) as z:
        pa, bn = divmod(PEAK['slot'], 64)
        return np.asarray(z['native'][pa, bn], np.float64)


def choose_slots():
    """Peak slot, two other bins of the same patch, three accepted slots elsewhere (fixed draw, counts >= 400)."""
    with np.load(ARCH, allow_pickle=False) as z:
        c = np.asarray(z['counts'])
    pa = PEAK['slot'] // 64
    same = [pa * 64 + b for b in (0, 40) if c[pa, b] >= 400]
    cand = np.flatnonzero(c.reshape(-1) >= 400)
    cand = cand[cand // 64 != pa]
    other = sorted(int(x) for x in np.random.default_rng(118_0010).choice(cand, 3, replace=False))
    return [PEAK['slot']] + same + other


def measure(T, lr, arm, slots, B, launches, out, ext=0):
    """Independent launches; per-slot per-replica (512 proposals) sums, accepted counts and max sample, global moments."""
    ai = ARMS.index(arm)
    seed = SEED_ROOT + 1_000_000 * (ai + 1) + 100_000 * ext      # ext: independent extension stream
    ns = len(slots)
    nr = B // REP
    R = dict(sum=[], f2=[], cnt=[], mx=[], mxf2=[])
    secs = []
    top = [[] for _ in slots]
    for li in range(launches):
        f2, fh, acc, dt = launch(T, lr, slots, B, seed, li, arm)
        secs.append(dt)
        tot = (f2 + fh).reshape(B, ns, 3).transpose(1, 0, 2)          # (ns, B, 3)
        f2s = f2.reshape(B, ns, 3).transpose(1, 0, 2)
        a = acc.reshape(B, ns).T
        if not np.isfinite(tot).all() or (tot < 0).any():
            raise RuntimeError('invalid sample')
        sc = tot.sum(2)
        R['sum'].append(tot.reshape(ns, nr, REP, 3).sum(2))
        R['f2'].append(f2s.reshape(ns, nr, REP, 3).sum(2))
        R['cnt'].append(a.reshape(ns, nr, REP).sum(2))
        R['mx'].append(sc.reshape(ns, nr, REP).max(2))
        R['mxf2'].append(f2s.sum(2).reshape(ns, nr, REP).max(2))
        for s in range(ns):
            top[s] = sorted(top[s] + np.partition(sc[s], -10)[-10:].tolist())[-10:]
        print(f'{arm} launch {li + 1}/{launches} wall {dt[0]:.2f}s kernel {dt[1]:.3f}s', flush=True)
    arrs = {k: np.concatenate(v, 1) for k, v in R.items()}
    tmp = out.with_suffix('.tmp.npz')
    np.savez(tmp, slots=np.asarray(slots), seconds=np.asarray(secs)[:, 0], kernel_seconds=np.asarray(secs)[:, 1], B=B, top=np.asarray(top), **arrs)
    os.replace(tmp, out)
    print('SAVED', out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('validate', 'measure'))
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--B', type=int, default=65536)
    ap.add_argument('--launches', type=int, default=4)
    ap.add_argument('--ext', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    T, A = setup()
    t0 = time.perf_counter()
    lr = T.L3.LR3(str(XML))
    print('scene', time.perf_counter() - t0, flush=True)
    out = Path(a.out)
    if a.mode == 'validate':
        ok = validate(T, A, lr, out)
        sys.stdout.flush()
        os._exit(0 if ok else 2)
    measure(T, lr, a.arm, choose_slots(), a.B, a.launches, out, a.ext)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
