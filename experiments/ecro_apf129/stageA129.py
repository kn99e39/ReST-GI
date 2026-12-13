"""WL129 Stage A: authenticate and quantify the historical B0 carrier on BMW27 smooth NoGlass and LR3 (geometry and relation
only; no radiance), check the B1 control against B0 at T0, and measure the B0 re-partition under a rigid translation.

  python stageA129.py OUT_DIR SCENE
"""
import sys
import time
from pathlib import Path

import numpy as np

import analysis129 as AN
import carrier129 as C
import common129 as CM
import ctx129 as X

P, mi, dr = X.P, X.mi, X.dr
HIST_N = {'bmw': 19882, 'lr3': 8051}


def gpu_lookup_check(ctx, cpu_carrier, n=1 << 20, seed=129010):
    """Rays from random patch points in cosine directions: GPU patch_of vs the CPU reference lookup of the carrier."""
    rng = mi.PCG32(size=n, initstate=mi.UInt64(seed), initseq=mi.UInt64(0))
    pid = P.U(np.random.default_rng(seed).integers(0, ctx.N, n).astype(np.uint32))
    p, nn, _ = ctx.patch_point(pid, rng.next_float32(), rng.next_float32())
    d = mi.Frame3f(nn).to_world(mi.warp.square_to_cosine_hemisphere(mi.Point2f(rng.next_float32(), rng.next_float32())))
    si = ctx.scene.ray_intersect(mi.Ray3f(p + nn * 1e-4, d))
    sid = ctx.shape_id(si)
    gp, front = ctx.patch_of(si, sid, -d)
    x = ctx.to_object(sid, si.p)
    vals = [si.is_valid(), sid, si.prim_index, x.x, x.y, x.z, front, gp]
    dr.eval(vals); dr.sync_thread()
    v = [np.asarray(a) for a in vals]
    ok = v[0].astype(bool)
    oid = v[1][ok].astype(np.int64); tri = v[2][ok].astype(np.int64)
    xo = np.stack([v[3][ok], v[4][ok], v[5][ok]], 1).astype(np.float64)
    cpu = cpu_carrier.lookup_np(ctx.objs, oid, tri, xo, v[6][ok].astype(bool))
    gpu = v[7][ok].astype(np.int64)
    return {'rays': int(n), 'hits': int(ok.sum()), 'agree': float(np.mean(cpu == gpu)), 'disagree': int((cpu != gpu).sum()),
            'gpu_minus1': float(np.mean(gpu < 0))}


def main(out, scene):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    T = CM.Timer()
    rep = {'scene': scene, 'scene_sha256': CM.SCENE_SHA[scene], 'started': time.strftime('%Y-%m-%dT%H:%M:%S')}
    with T('load'):
        Pm, sc = CM.load(scene)
    rep['mitsuba'] = mi.__version__; rep['drjit'] = dr.__version__
    objs = C.objects_from_scene(sc, mi)
    rep['objects'] = len(objs); rep['triangles'] = int(sum(len(o.F) for o in objs))
    rep['two_sided_open'] = int(sum(len(o.sides) == 2 for o in objs))
    rep['vertex_normals'] = int(sum(o.VN is not None for o in objs))
    with T('B0_build'):
        g = P.MG.MeshGeom(P.MG.mesh_arrays(sc, mi))
    rep['B0_N'] = int(g.N); rep['B0_N_historical'] = HIST_N[scene]
    tab0 = C.tables_from_meshgeom(g)
    tab0.T_TRI = C._b0_piece_triangles(objs, g, g.cell)
    with T('B0_stats'):
        st, per = AN.alloc_stats(objs, tab0)
    rep['B0_alloc'] = st
    CM.save_npz(out / f'stageA_{scene}_B0_patch.npz', area=tab0.PAREA, pcos=tab0.PCOS, obj=tab0.POBJ, side=tab0.PSIDE, pc=tab0.PC,
                pn=tab0.PN, **per)
    # B1 control
    with T('B1_build'):
        b1 = C.B1(objs)
    rep['B1_equals_B0_tables'] = bool(all(np.array_equal(getattr(tab0, k), getattr(b1.tab, k)) for k in
                                          ('PC', 'PN', 'PT', 'PB', 'PAREA', 'POBJ', 'PSIDE', 'T_V0', 'T_E1', 'T_E2', 'T_CDF')))
    b0c = C.B0.__new__(C.B0); b0c.geom = g
    ctx0 = X.Ctx129(sc, objs, b0c, 'B0')
    with T('B0_relation'):
        hit0, bh0, seg0 = ctx0.state_rays()
    rep['B0_relation'] = AN.relation_stats(tab0, hit0, seg0)
    ctx1 = X.Ctx129(sc, objs, b1, 'B1')
    with T('B1_relation'):
        hit1, bh1, seg1 = ctx1.state_rays()
    rep['B1_relation_equals_B0'] = {'hit': bool(np.array_equal(hit0, hit1)), 'bin': bool(np.array_equal(bh0, bh1)),
                                    'seg_max_abs': float(np.max(np.abs(seg0 - seg1)))}
    rep['B1_gpu_lookup_vs_cpu'] = gpu_lookup_check(ctx1, b1)
    CM.save_npz(out / f'stageA_{scene}_B0_relation.npz', hit=hit0, bin=bh0, seg=seg0)
    # B0 re-partition under a rigid translation (object with a scene-level key and the largest patch count among movable ones)
    mov = [k for k in range(len(objs)) if ctx0.poser.movable(k) and not objs[k].emit]
    cnt = np.bincount(tab0.POBJ, minlength=len(objs))
    rep['movable_objects'] = [dict(k=k, id=objs[k].sid, patches=int(cnt[k])) for k in mov]
    if mov:
        k = max(mov, key=lambda j: cnt[j])
        res = []
        for dx in (0.01, 0.05, 0.125, 0.25):
            poses = C.identity_poses(len(objs)); poses[k] = (np.eye(3), np.array([dx, 0.0, 0.0]))
            ctx0.set_poses(poses)
            g1 = ctx0.carrier.geom
            m0, m1 = tab0.POBJ == k, g1.POBJ == k
            # does any moved-object patch keep its support? compare translated T0 pieces sorted areas per patch
            a0 = np.sort(tab0.PAREA[m0]); a1 = np.sort(g1.PAREA[m1])
            same_n = len(a0) == len(a1)
            res.append(dict(dx=dx, patches_T0=int(m0.sum()), patches_T1=int(m1.sum()), N_T1=int(g1.N),
                            moved_area_quantiles_T0=AN.q(a0, (0, .5, 1)), moved_area_quantiles_T1=AN.q(a1, (0, .5, 1)),
                            same_sorted_areas=bool(same_n and np.allclose(a0, a1, rtol=1e-6)),
                            stationary_tables_unchanged=bool(np.array_equal(tab0.PAREA[~m0], g1.PAREA[~m1]))))
        ctx0.set_poses(C.identity_poses(len(objs)))
        rep['B0_translation'] = dict(object=objs[k].sid, results=res)
    rep['timing_s'] = T.t
    rep['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    CM.save_json(out / f'stageA_{scene}.json', rep)
    CM.log('done', scene, rep['B0_N'], rep['B1_equals_B0_tables'], rep['B1_relation_equals_B0'], rep['B1_gpu_lookup_vs_cpu'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
