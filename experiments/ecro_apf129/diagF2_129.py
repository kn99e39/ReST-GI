"""WL129 post hoc attribution of the Module F B1 authentication miss, part 2 (descriptive; changes no result).

On BMW27 smooth (the WL118K-S scene, loaded as Module F loads it): the historical WL118K-S context (pt114a.Ctx on mesh102.MeshGeom,
lr.ctx as T.L3.LR3 builds it) against the WL129 B1 context (Ctx129 'B1'):
  1. 2^20 rays from patch points: ctx.surface / patch_of outputs (patch id, front flag) compared lane by lane;
  2. one WL118J Balance-MIS launch (WL118K-S table seed 1973000000, launch 0, 4 samples per slot): f2 / fh compared.

  python diagF2_129.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import ctx129 as X

HOME = Path.home()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ecro_mis118ks'))
sys.path.insert(0, str(HOME / 'rest_mis118j'))
import evidence118ks as KS  # noqa: E402,F401
from evidence118k import T  # noqa: E402
from qualify118k import load  # noqa: E402
import mis118j as J  # noqa: E402

mi, dr = X.mi, X.dr
P = X.P


def rays(ctx, n, seed):
    rng = mi.PCG32(size=n, initstate=mi.UInt64(seed), initseq=mi.UInt64(0))
    pid = P.U(np.random.default_rng(seed).integers(0, ctx.N, n).astype(np.uint32))
    p, nn, _ = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
    d = mi.Frame3f(nn).to_world(mi.warp.square_to_cosine_hemisphere(mi.Point2f(rng.next_float32(), rng.next_float32())))
    return mi.Ray3f(p + nn * 1e-4, d)


def lookup(ctx, ray):
    si = ctx.scene.ray_intersect(ray)
    sid = ctx.shape_id(si)
    pid, front = ctx.patch_of(si, sid, -ray.d)
    vals = [si.is_valid(), pid, front, sid]
    dr.eval(vals); dr.sync_thread()
    return [np.asarray(v) for v in vals]


if __name__ == '__main__':
    KS_ROOT = HOME / 'rest_mis118ks/results'
    scene = load(KS_ROOT / 'smooth_scene_validation.json')
    lr = T.L3.LR3(str(Path(scene['smooth_path'])))
    hist = lr.ctx
    objs = C.objects_from_scene(lr.scene, mi)
    c129 = X.Ctx129(lr.scene, objs, C.B1(objs), 'B1')
    rep = {'N_hist': int(hist.N), 'N_b1': int(c129.N), 'hist_ctx_class': type(hist).__module__ + '.' + type(hist).__name__}
    # 1. lookup on identical rays (rays generated from the historical context's patch sampler)
    r = rays(hist, 1 << 20, 129041)
    a, b = lookup(hist, r), lookup(c129, r)
    v = a[0].astype(bool)
    rep['lookup'] = {'hits': int(v.sum()), 'pid_disagree': int((a[1][v] != b[1][v]).sum()),
                     'front_disagree': int((a[2][v] != b[2][v]).sum()), 'sid_disagree': int((a[3][v] != b[3][v]).sum())}
    # patch sampler equality
    rng_seed = 129042
    out = []
    for ctx in (hist, c129):
        rng = mi.PCG32(size=1 << 18, initstate=mi.UInt64(rng_seed), initseq=mi.UInt64(0))
        pid = P.U(np.arange(1 << 18, dtype=np.uint32) % np.uint32(ctx.N))
        p, nn, (t, bv, n_) = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
        vals = [p.x, p.y, p.z, nn.x, t.x, bv.y, n_.z]
        dr.eval(vals); dr.sync_thread()
        out.append(np.stack([np.asarray(x) for x in vals]))
    rep['patch_point_equal'] = bool(np.array_equal(out[0], out[1]))
    rep['patch_point_max_abs_diff'] = float(np.abs(out[0] - out[1]).max())
    # 2. one MIS launch on both contexts
    slots = np.arange(hist.N * T.P.NB, dtype=np.int64)
    res = {}
    for name, ctx in (('hist', hist), ('b1', c129)):
        lr.ctx = ctx; lr.N = ctx.N
        f, g, ok, _ = J.launch(T, lr, slots, 4, 1973000000, 0, 'bal')
        res[name] = (np.asarray(f, np.float64), np.asarray(g, np.float64), np.asarray(ok))
    lr.ctx = hist; lr.N = hist.N
    for k, i in (('f2', 0), ('fh', 1)):
        x, y = res['hist'][i], res['b1'][i]
        d = np.abs(x - y)
        rep[f'launch_{k}'] = {'equal': bool(np.array_equal(x, y)), 'lanes_differ_frac': float(np.mean(d.max(-1) > 0)),
                              'max_abs': float(d.max()), 'max_ref': float(np.abs(x).max()),
                              'sum_rel': float(abs(y.sum() - x.sum()) / max(abs(x.sum()), 1e-30))}
    rep['launch_accept_equal'] = bool(np.array_equal(res['hist'][2], res['b1'][2]))
    Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
