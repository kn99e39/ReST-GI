"""WL114D step 4 (GPU, Mitsuba 3.6.4 cuda_ad_rgb). Split the table deficit at the second camera vertex v2 into spatial (25 cm patch)
and angular (64-bin) averaging, with the table's own probe estimator (pt114a field_components semantics: origin p + 2 mm w,
direction -w, hit within 1 mm of p, w above the patch plane, probe events 2..5 = camera events 3..6, kmax D - 1 = 5).
For each camera path (same construction as diag_crease.py, fresh seeds 1146002...) four one-probe estimates of the radiance
leaving v2's patch toward v1:
  E  exact point v2, exact direction w = -ray2.d
  A  exact point v2, direction resampled uniformly in w's bin       (angular averaging only)
  S  point resampled uniformly on v2's patch, exact direction w    (spatial averaging only)
  B  both resampled (expectation = the oracle table value up to table noise; consistency check)
plus the D6 oracle table value T = B_D6[pid2, bin(w)].
    python diag_split114d.py REPO GROUPS_NPY OUT_NPZ [spp]      (scene XML: env WL114D_XML, default eval114a.XML)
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

g = np.load(groups); H, W = g.shape
rs = np.random.default_rng(114)
pix_c = np.flatnonzero((g == 1) | (g == 3))
pix_r = np.flatnonzero(g == 2); pix_r = np.sort(rs.choice(pix_r, size=min(1500, pix_r.size), replace=False))
pix = np.concatenate([pix_c, pix_r]).astype(np.uint32); grp = g.ravel()[pix].astype(np.uint8)
tabs = np.load(repo / 'results' / 'ecro_lr3_114a' / 'primary' / 'eval' / 'oracle_tables.npz')
BD6 = P.fl(np.ascontiguousarray(tabs['B_D6'], np.float32)); NB = P.NB
ctx = P.Ctx(P.load_scene(os.environ.get('WL114D_XML', E.XML))); L = P.SceneLights(64)
sensor = ctx.scene.sensors()[0]; assert tuple(sensor.film().crop_size()) == (W, H)
KMAX = P.D - 1
rec = {k: [] for k in ('grp', 'seg', 'thr', 'T', 'E', 'A', 'S', 'B', 'accE', 'accA', 'accS', 'accB', 'ok')}
PB = 64; t0 = time.perf_counter()


def probe(p, w, nn, active, rng, sd, n):
    ok = active & (dr.dot(w, nn) > 1e-3)
    o, okp = ctx.trace(mi.Ray3f(p + w * 2e-3, -w), n, rng, sd, 'MI', KMAX, L, 'probe', probe_y=p, probe_ok=ok)
    z = lambda k: mi.Color3f(o.get(k + '0', F(0)), o.get(k + '1', F(0)), o.get(k + '2', F(0)))
    c = z('f2') + z('fh'); dr.eval(c, okp, rng.state); return c, okp


for launch in range(SPP // PB):
    n = pix.size * PB
    sd = dr.opaque(mi.UInt64, 1146002 * 1000003 + launch)
    rng = mi.PCG32(size=n, initstate=sd, initseq=mi.UInt64(0))
    lane_pix = U(np.repeat(pix, PB))
    pos = mi.Point2f((F(lane_pix % W) + rng.next_float32()) / W, (F(lane_pix // W) + rng.next_float32()) / H)
    ray, _ = sensor.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5)); ray = mi.Ray3f(ray)
    si1, sid1, pid1, ok1 = ctx.surface(ray, mi.Bool(True))
    act = ok1 & (si1.wi.z > 1e-6)
    bs, w1 = si1.bsdf().sample(ctx.bctx, si1, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), act)
    valid = act & (bs.pdf > 0) & (dr.max(w1) > 0)
    ray2 = si1.spawn_ray(si1.to_world(bs.wo))
    si2, sid2, pid2, ok2 = ctx.surface(ray2, valid)
    act2 = valid & ok2 & (si2.wi.z > 1e-6)
    p2 = U(dr.maximum(pid2, 0)); t, bv, nn = ctx.patch_frame(p2)
    w = -ray2.d
    bn = ctx.bin_of(dr.dot(w, t), dr.dot(w, bv), dr.dot(w, nn))
    i3 = (p2 * NB + bn) * 3
    T = mi.Color3f(dr.gather(F, BD6, i3, act2), dr.gather(F, BD6, i3 + 1, act2), dr.gather(F, BD6, i3 + 2, act2))
    loc = ctx.dir_in_bin(bn, rng.next_float32(), rng.next_float32()); wa = t * loc.x + bv * loc.y + nn * loc.z
    ps, _, _ = ctx.patch_point(p2, rng.next_float32(), rng.next_float32())
    loc2 = ctx.dir_in_bin(bn, rng.next_float32(), rng.next_float32()); wb = t * loc2.x + bv * loc2.y + nn * loc2.z
    pb, _, _ = ctx.patch_point(p2, rng.next_float32(), rng.next_float32())
    seg = dr.norm(si2.p - si1.p); dr.eval(T, wa, ps, wb, pb, seg, w1, act2, w, si2.p, rng.state)
    cE, aE = probe(si2.p, w, nn, act2, rng, sd, n)
    cA, aA = probe(si2.p, wa, nn, act2, rng, sd, n)
    cS, aS = probe(ps, w, nn, act2, rng, sd, n)
    cB, aB = probe(pb, wb, nn, act2, rng, sd, n)
    vals = dict(seg=seg, thr=w1, T=T, E=cE, A=cA, S=cS, B=cB, accE=aE, accA=aA, accS=aS, accB=aB, ok=act2)
    dr.eval(*vals.values()); dr.sync_thread()
    for k, v in vals.items():
        a = np.asarray(v)
        if a.ndim == 2 and a.shape[0] == 3 and a.shape[1] == n:
            a = a.T
        rec[k].append(a.astype(np.float32) if a.dtype.kind == 'f' else a)
    rec['grp'].append(np.repeat(grp, PB))
    print(f'launch {launch + 1}/{SPP // PB} {time.perf_counter() - t0:.1f}s', flush=True)
np.savez_compressed(out, **{k: np.concatenate(v) for k, v in rec.items()}, W=W, H=H, spp=SPP)
print('DONE', out, f'{time.perf_counter() - t0:.1f}s', flush=True)
