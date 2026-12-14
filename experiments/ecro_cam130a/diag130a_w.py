"""WL130A post hoc diagnostic: torch / Dr.Jit exit-class disagreement weighted by the exit throughput (physical arm B2), and whether the
disagreeing exits are total-internal-reflection lanes (zero transmitted weight). usage: python diag130a_w.py <scene> [view]"""
import json, sys
import numpy as np, torch, mitsuba as mi, drjit as dr
import camopt130a as CA, scene130a as SC, stage130a as STA
from stage130a import TD
name = sys.argv[1]; cam = sys.argv[2] if len(sys.argv) > 2 else 'V0'
pr = STA.protocol(); sc = STA.scenes(pr)[name]; SC.activate(sc); pl = sc.pl
ctx = TD.Ctx(sc.cfg(), cam, 128)
nets, _ = STA.frozen_nets(pr, pl.dom.alpha > 0); arms = {'B2': STA.arms_for(sc, nets)['B2']}
g = torch.Generator(device=CA.DEV); g.manual_seed(1)
F = mi.Float
tot = {'n': 0, 'n_dis': 0, 'n_dis_zero_weight': 0, 'w': 0.0, 'w_dis': 0.0}
for o, d, pix in CA.cam_chunks(cam, 128, 4, g, 16):
    cls, *_ = SC.first_hit_ml(pl, None, o, d); dm = cls == 0
    if not bool(dm.any()):
        continue
    ex, _, _ = CA.smooth_chain(pl, arms, pl.rigid.to_local_p(o[dm]), pl.rigid.to_local_d(d[dm])) if pl.dom.alpha == 0 else \
        CA.rough_excursion(pl, arms['B2'], 'B2', pl.rigid.to_local_p(o[dm]), pl.rigid.to_local_d(d[dm]), g)
    P, w, tag, sid, plen, thr = ex.cat()
    ow = pl.rigid.to_world_p(P); ww = pl.rigid.to_world_d(w)
    ct, *_ = SC.first_hit_ml(pl, None, ow + 1e-7 * ww, ww)
    oo = (ow + 1e-4 * ww).float().cpu().numpy(); dd = ww.float().cpu().numpy()
    si = ctx.scene.ray_intersect(mi.Ray3f(mi.Point3f(*[F(np.ascontiguousarray(oo[:, i])) for i in range(3)]),
                                          mi.Vector3f(*[F(np.ascontiguousarray(dd[:, i])) for i in range(3)])))
    em = np.array(dr.neq(si.emitter(ctx.scene), None)); valid = np.array(si.is_valid()); isobj = np.array(dr.eq(si.shape, ctx.obj))
    cd = np.where(~valid, -1, np.where(em, 2, np.where(isobj, 0, 1)))
    wt = thr['B2'].sum(1).cpu().numpy(); ct = ct.cpu().numpy()
    dis = ct != cd
    tot['n'] += len(ct); tot['n_dis'] += int(dis.sum()); tot['n_dis_zero_weight'] += int((dis & (wt == 0)).sum())
    tot['w'] += float(wt.sum()); tot['w_dis'] += float(wt[dis].sum())
tot['weighted_disagreement'] = tot['w_dis'] / max(tot['w'], 1e-300)
tot['scene'] = name; tot['view'] = cam
od = STA.OUT / 'diag'; od.mkdir(parents=True, exist_ok=True)
(od / f'exitclass_weighted_{name}_{cam}.json').write_text(json.dumps(tot, indent=1), encoding='utf-8')
print(json.dumps(tot))
