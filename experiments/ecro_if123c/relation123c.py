"""Native ECRO flight addresses and a matched physical one-event reference."""
import math

import numpy as np


def flight(rep, ref_draws=0, seed=1323000000):
    """Use the native relation ray construction, retaining valid hits before discrete reduction.

    Pinned one-event references reevaluate the original physical tracer from the
    exact captured hit. The physical renderer supplies only evaluation labels.
    """
    ctx, T = rep.ctx, rep.module
    PT = getattr(T, "PT", T)
    S, dr, mi, F, U = PT.S, PT.dr, PT.mi, PT.F, PT.U
    k, ka = S.K, S.KAPPA
    ri = dr.arange(U, ctx.N * k)
    pid = ri // k
    lane = ri % k
    ug = lambda j: dr.gather(F, ctx.US[j], ri)
    p, nn, (t, b, n) = ctx.patch_point(pid, ug(0), ug(1))
    wl = ctx.dir_in_bin(lane // ka, ug(2), ug(3))
    w = t * wl.x + b * wl.y + n * wl.z
    ok = dr.dot(w, nn) > 1e-3
    origin = p + nn * 1e-4
    ray = mi.Ray3f(origin, w)
    si = ctx.scene.ray_intersect(ray, ok)
    valid = ok & si.is_valid() & (si.to_local(-w).z > 1e-6)
    sid = ctx.shape_id(si)
    hit, bn = ctx.patch_bin(si, sid, -w)
    h = dr.select(valid, mi.Int32(hit), mi.Int32(-1))
    tt, bb, nrm = ctx.patch_frame(hit)
    local = mi.Vector3f(dr.dot(-w, tt), dr.dot(-w, bb), dr.dot(-w, nrm))
    dr.eval(h, bn, local, valid, sid)
    dr.sync_thread()
    hi, bi = np.asarray(h, np.int32), np.asarray(bn, np.int32)
    loc = np.flatnonzero(hi >= 0).astype(np.int32)
    local_xyz = np.ascontiguousarray(np.asarray(local, np.float32)[loc])
    pos = np.ascontiguousarray(np.asarray(si.p, np.float32)[loc])
    sid_compact = np.ascontiguousarray(np.asarray(sid, np.int32)[loc])
    out = dict(hit=hi, bn=bi, loc=loc, local=local_xyz, position=pos, sid=sid_compact)
    if rep.kind == "car":
        x, y = ctx.subcoord(si, hit)
        # Match tracer115's rounded fine 16x16 PC-cell addressing before parent/child decomposition.
        fx = U(dr.clamp(dr.floor(x * 16), 0, 15))
        fy = U(dr.clamp(dr.floor(y * 16), 0, 15))
        sub = fx // 4 + 4 * (fy // 4)
        child = fx % 4 + 4 * (fy % 4)
        out.update(sub=np.asarray(sub, np.uint8)[loc], child=np.asarray(child, np.uint8)[loc])
    if not ref_draws:
        return out
    ref = np.zeros((2, len(loc), 3), np.float32)
    invalid = [0.0, 0.0]
    rays = len(hi)
    if rep.kind == "car":
        # Evaluate every non-SSS lane once, then batch independent replicas of
        # only the stochastic sphere lanes at the same pinned interactions.
        sphere = sid_compact == S.SID_SPHERE
        sd = mi.UInt64(seed)
        rng = mi.PCG32(size=rays, initstate=sd, initseq=mi.UInt64(0))
        base, _ = ctx.trace112(ray, rays, rng, sd, 1, rep.light, "cam", first=si,
                               first_ok=valid & (sid != S.SID_SPHERE))
        invalid = [float(dr.sum(base[k])[0]) for k in ("bad_origin","bad_floor")]
        ref[:] = np.column_stack([np.asarray(base[f"e1{c}"], np.float32)[loc] for c in range(3)])
        sphere_lanes = loc[sphere].astype(np.uint32)
        m = len(sphere_lanes)
        for q in range(2):
            for first_draw in range(0, ref_draws, 16):
                count = min(16, ref_draws-first_draw)
                if not m:
                    continue
                idx = U(np.tile(sphere_lanes, count))
                sub_si = dr.gather(mi.SurfaceInteraction3f, si, idx)
                sub_ray = dr.gather(mi.Ray3f, ray, idx)
                sd = mi.UInt64(seed + q*1000003 + first_draw*131)
                rng = mi.PCG32(size=m*count, initstate=sd, initseq=dr.arange(mi.UInt64, m*count))
                values, _ = ctx.trace112(sub_ray, m*count, rng, sd, 1, rep.light, "cam", first=sub_si,
                                          first_ok=dr.full(mi.Bool, True, m*count))
                invalid[0] += float(dr.sum(values["bad_origin"])[0])
                invalid[1] += float(dr.sum(values["bad_floor"])[0])
                rgb = np.stack([np.asarray(values[f"e1{c}"],np.float32).reshape(count,m).sum(0)
                                for c in range(3)], -1)
                ref[q,sphere] += rgb
        ref[:,sphere] /= ref_draws
    else:
        for q in range(2):
            sd = mi.UInt64(seed + q * 100003)
            rng = mi.PCG32(size=rays, initstate=sd, initseq=mi.UInt64(0))
            vals = ctx.trace(ray, rays, rng, sd, "ER", 1, rep.light, "cam", plain=True)
            out_dict = vals[0] if isinstance(vals, tuple) else vals
            ref[q] = np.column_stack([np.asarray(out_dict[f"tot{i}"], np.float32)[loc] for i in range(3)])
    out.update(ref=ref, bad_origins=invalid)
    return out


def verify_discrete(rep, result):
    hit, bn, _ = rep.ctx.state_rays()
    same_hit = np.array_equal(result["hit"], hit)
    live = hit >= 0
    same_bins = np.array_equal(result["bn"][live], bn[live])
    assert same_hit and same_bins, "native relation addresses changed"
    return {"valid_rays": int(live.sum()), "same_hits": same_hit, "same_bins": same_bins}
