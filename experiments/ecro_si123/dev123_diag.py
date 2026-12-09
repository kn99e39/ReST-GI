"""WL123 development diagnostic (training light only; not evidence): per exit of class-2 probe lanes, the encoding's G value at the
exit slot vs the exact continuation after the exit, split by what the exit ray hits."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import tracer123 as T  # noqa
sys.path.insert(1, str(H.parent / 'ecro_d01b'))
import stageD_b as SD  # noqa
mi, dr, F, U, B_ = T.mi, T.dr, T.F, T.U, T.B_
W = H.parents[1] / 'results' / 'si123' / 'wl119a'
li = int(sys.argv[1]) if len(sys.argv) > 1 else 0
view = sys.argv[2] if len(sys.argv) > 2 else 'ZC'
g = json.loads((W / 'cfg_C2_S.json').read_text())
cfg = {'object': g[li // 8]['object'], 'lights': [g[li // 8]['lights'][li % 8]]}
ctx = T.Ctx(cfg, SD.view_cam(cfg, view), 256)
G = ctx.incident_tables(65536, 777)
Gd = T.gtab_to_dr(G)
o = ctx.camera_b(32, 12345, record='c12')
rd = o['reads']; sel = np.nonzero(rd['cls'] == 2)[0]; n = len(sel)
P = mi.Point3f(*[F(rd['p'][sel, k]) for k in range(3)]); Wd = mi.Vector3f(*[F(rd['w'][sel, k]) for k in range(3)])
thr0 = rd['thr'][sel]
LP = mi.Point3f(*[float(v) for v in cfg['lights'][0]['pos']])
sampler = T.Rng(4242, n)
st = ctx.init_state(n)
ray = mi.Ray3f(P + Wd * 2e-3, -Wd)
scene = ctx.scene; bctx = mi.BSDFContext(); thr = mi.Spectrum(1.0); active = B_(True)
prev_on = B_(False); exited = B_(False)
gval = {e: mi.Color3f(0.0) for e in Gd}
post = mi.Color3f(0.0); pre = mi.Color3f(0.0)
hit_kind = U(9); hit_d = F(-1.0)
for depth in range(T.MAXD):
    si = scene.ray_intersect(ray, active)
    on_now = ctx.on_object(si)
    ex = active & prev_on & ~on_now & ~exited
    ps = st['prev_si']
    for e, Gt in Gd.items():
        sl = ctx.slot(ps.p, U(0), ray.d, Gt['level'], Gt['m'])
        gv = mi.Color3f(*[dr.gather(F, Gt['R'], sl * 3 + c, ex) for c in range(3)])
        gval[e] = dr.select(ex, thr * gv, gval[e])
    em = si.emitter(scene, active); hit_em = active & dr.neq(em, None)
    ri = ctx.rect_index(si)
    hit_kind = dr.select(ex, dr.select(hit_em, U(7), dr.select(ri >= 0, U(ri), U(8))), hit_kind)
    hit_d = dr.select(ex, dr.norm(si.p - LP), hit_d)
    exited |= ex
    ds = mi.DirectionSample3f(scene, si, st['prev_si'])
    pdf_l = scene.pdf_emitter_direction(st['prev_si'], ds, ~st['prev_delta'] & ~st['first'])
    w_b = dr.select(st['prev_delta'] | st['first'], 1.0, st['prev_pdf'] / dr.maximum(st['prev_pdf'] + pdf_l, 1e-30))
    v = thr * em.eval(si, hit_em) * w_b
    m = hit_em & ~st['first'] & (st['ev1'] >= 2)
    post = post + dr.select(m & exited, v, 0.0); pre = pre + dr.select(m & ~exited, v, 0.0)
    active &= si.is_valid() & ~hit_em
    bsdf = si.bsdf(ray)
    is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
    on_obj = dr.eq(si.shape, ctx.obj) & ctx.obj_diel
    merge1 = is_delta & on_obj & st['prev_obj_delta']
    st['ev1'] = dr.select(active & ~merge1, st['ev1'] + 1, st['ev1'])
    act_nee = active & ~is_delta
    dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
    fv, pdf_b = bsdf.eval_pdf(bctx, si, si.to_local(dsn.d), act_nee)
    w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
    v = thr * fv * emw * w_l
    m = act_nee & (dsn.pdf > 0) & (st['ev1'] >= 2)
    post = post + dr.select(m & exited, v, 0.0); pre = pre + dr.select(m & ~exited, v, 0.0)
    bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
    sd = mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
    thr = thr * bw; active &= dr.any(dr.neq(bw, 0.0))
    st['prev_si'] = si; st['prev_pdf'] = bs.pdf; st['prev_delta'] = sd; st['first'] = B_(False); st['prev_obj_delta'] = sd & on_obj
    prev_on = on_now
    ray = si.spawn_ray(si.to_world(bs.wo))
    sampler.schedule_state()
    dr.schedule(ray, thr, active, prev_on, exited, post, pre, hit_kind, hit_d, st['ev1'], st['prev_si'], st['prev_pdf'], st['prev_delta'],
                st['first'], st['prev_obj_delta'], *gval.values())
    dr.eval()
    if not dr.any(active):
        break
tw = thr0.sum(1)
lum = lambda c: (np.asarray(c.x) + np.asarray(c.y) + np.asarray(c.z)) * tw
hk = np.asarray(hit_kind); hd = np.asarray(hit_d)
X = lum(post); Pr = lum(pre)
print(f'class-2 reads {n}; pre-exit contributions {Pr.sum():.4g}; post-exit exact {X.sum():.4g}')
names = {0: 'floor', 1: 'back', 2: 'left', 3: 'right', 4: 'ceiling', 5: 'r5', 6: 'r6', 7: 'LIGHT', 8: 'other', 9: 'no_exit'}
for e in Gd:
    Gv = lum(gval[e]); print(f'{e}: G total {Gv.sum():.4g}  ratio {Gv.sum() / X.sum():.4f}')
Gv = lum(gval['c1']); Gs = lum(gval['s16'])
for k in np.unique(hk):
    s = hk == k
    print(f'  hit {names.get(int(k), k):8s} lanes {s.mean():.3f}  exact {X[s].sum():9.4g}  c1 {Gv[s].sum():9.4g}  s16 {Gs[s].sum():9.4g}')
for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 9)):
    s = (hd >= lo) & (hd < hi) & (hk != 7)
    print(f'  dist-to-light [{lo},{hi}) lanes {s.mean():.3f} exact {X[s].sum():9.4g} c1 {Gv[s].sum():9.4g} s16 {Gs[s].sum():9.4g}')
