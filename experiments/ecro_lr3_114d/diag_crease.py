"""WL114D step 2 (GPU, Mitsuba 3.6.4 cuda_ad_rgb). LR3 sofa-crease diagnostic (read-only): per camera path at crease / ring pixels, compare the D6 table value
B_D6[pid2, bin2] that the ECRO readout uses at the second vertex with a pointwise estimate of the same quantity (camera events 3..6
leaving v2 toward v1), bucketed by the v1-v2 segment length and by whether v2 lies on the same patch / object as v1.

    python diag_crease.py REPO GROUPS_NPY OUT_NPZ [spp]      (scene XML: env WL114D_XML, default eval114a.XML)
Fresh seeds (1146001...), independent of the readout seeds the pixel groups were selected on.
Uses pt114a unchanged (Ctx.surface / bin_of / patch_frame / trace in 'cam' mode, kmax 5 from v2 = camera events 2..6).
"""
import os, sys, time
from pathlib import Path
import numpy as np

repo, groups, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SPP = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
sys.path.insert(0, str(repo / 'experiments' / 'ecro_lr3_114a'))
import pt114a as P  # noqa: E402
import eval114a as E  # noqa: E402  (XML path only)
mi, dr = P.mi, P.dr
F, U = mi.Float, mi.UInt32

g = np.load(groups)
H, W = g.shape
rs = np.random.default_rng(114)
pix_c = np.flatnonzero((g == 1) | (g == 3))
pix_r = np.flatnonzero(g == 2); pix_r = np.sort(rs.choice(pix_r, size=min(1500, pix_r.size), replace=False))
pix = np.concatenate([pix_c, pix_r]).astype(np.uint32)
grp = g.ravel()[pix].astype(np.uint8)

tabs = np.load(repo / 'results' / 'ecro_lr3_114a' / 'primary' / 'eval' / 'oracle_tables.npz')
BD6 = P.fl(np.ascontiguousarray(tabs['B_D6'], np.float32)); NB = P.NB

ctx = P.Ctx(P.load_scene(os.environ.get('WL114D_XML', E.XML))); L = P.SceneLights(64)
sensor = ctx.scene.sensors()[0]
Wf, Hf = sensor.film().crop_size(); assert (Wf, Hf) == (W, H)

rec = {k: [] for k in ('grp', 'pix', 'seg', 'thr', 'T', 'Lpt', 'e2cam', 'samepatch', 'sameobj', 'pid2', 'ok')}
PB = 64                                   # samples per pixel per launch
t0 = time.perf_counter()
for launch in range(SPP // PB):
    n = pix.size * PB
    sd = dr.opaque(mi.UInt64, 1146001 * 1000003 + launch)
    rng = mi.PCG32(size=n, initstate=sd, initseq=mi.UInt64(0))
    lane_pix = U(np.repeat(pix, PB)); lane_grp = np.repeat(grp, PB)
    pos = mi.Point2f((F(lane_pix % W) + rng.next_float32()) / W, (F(lane_pix // W) + rng.next_float32()) / H)
    ray, _ = sensor.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5)); ray = mi.Ray3f(ray)
    si1, sid1, pid1, ok1 = ctx.surface(ray, mi.Bool(True))
    act = ok1 & (si1.wi.z > 1e-6)
    bs, w = si1.bsdf().sample(ctx.bctx, si1, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), act)
    valid = act & (bs.pdf > 0) & (dr.max(w) > 0)
    ray2 = si1.spawn_ray(si1.to_world(bs.wo))
    si2, sid2, pid2, ok2 = ctx.surface(ray2, valid)
    act2 = valid & ok2 & (si2.wi.z > 1e-6)
    p2 = U(dr.maximum(pid2, 0))
    bn = ctx.bin_of(*[dr.dot(-ray2.d, v) for v in ctx.patch_frame(p2)])
    i3 = (p2 * NB + bn) * 3
    T = mi.Color3f(dr.gather(F, BD6, i3, act2), dr.gather(F, BD6, i3 + 1, act2), dr.gather(F, BD6, i3 + 2, act2))
    o, _ = ctx.trace(ray2, n, rng, sd, 'MI', 5, L, 'cam', probe_ok=valid)
    z = lambda k: mi.Color3f(o.get(k + '0', F(0)), o.get(k + '1', F(0)), o.get(k + '2', F(0)))
    Lpt = z('e2') + z('h')                  # camera events 3..6 leaving v2 toward v1 (per unit throughput)
    e2c = z('e1')                           # camera event 2 (NEE at v2)
    seg = dr.norm(si2.p - si1.p)
    vals = dict(seg=seg, thr=w, T=T, Lpt=Lpt, e2cam=e2c, samepatch=(pid1 == pid2), sameobj=(sid1 == sid2), pid2=pid2, ok=act2)
    dr.eval(*vals.values()); dr.sync_thread()
    for k, v in vals.items():
        a = np.asarray(v)
        if a.ndim == 2 and a.shape[0] == 3 and a.shape[1] == n:
            a = a.T                         # Dr.Jit 1.x converts Color3f to (3, n); store (n, 3)
        rec[k].append(a.astype(np.float32) if a.dtype.kind == 'f' else a)
    rec['grp'].append(lane_grp); rec['pix'].append(np.repeat(pix, PB))
    print(f'launch {launch + 1}/{SPP // PB} {time.perf_counter() - t0:.1f}s', flush=True)
np.savez_compressed(out, **{k: np.concatenate(v) for k, v in rec.items()}, W=W, H=H, spp=SPP)
print('DONE', out, f'{time.perf_counter() - t0:.1f}s', flush=True)
