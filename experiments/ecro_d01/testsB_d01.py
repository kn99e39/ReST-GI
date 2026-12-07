"""WL119A (D01) Stage B focused analytic tests of the ROUGH dielectric (new scope; XDT validated the smooth dielectric only):
Mitsuba 3.5.1 roughdielectric GGX alpha 0.1, int_ior 1.5 / ext_ior 1.0.
  1 energy / passivity: hemispherical albedo from BSDF sampling (importance mode = energy) <= 1 + 3 sigma for incidence from outside
    and inside; radiance-mode transmitted weights differ from it by the eta^2 factor only
  2 sampling vs evaluation: E[sample weight] = integral of eval over the sphere (uniform-sphere estimate), within 1 % + 3 sigma
  3 generalized reciprocity: f(a -> b) / f(b -> a) = eta^(+-2) for transmission pairs, = 1 for reflection pairs (radiance-mode
    measure): relative deviation from the median ratio with 99th percentile <= 1e-3 and f-weighted mean <= 1e-4 over 65,536 random
    pairs; the maximum is reported (float32 cancellation of 1 - F near the critical angle, where f is ~1e-4 of its median, makes the
    maximum ill-conditioned: development run, 2026-12-04)
  4 smooth limit: alpha 1e-3 reflected energy fraction vs the closed-form Fresnel reflectance, within 1 % absolute
  python testsB_d01.py OUT"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import mitsuba as mi
mi.set_variant('cuda_ad_rgb')
import drjit as dr

F = mi.Float
ETA = 1.5


def bsdf_of(alpha):
    return mi.load_dict({'type': 'roughdielectric', 'distribution': 'ggx', 'alpha': alpha, 'int_ior': ETA, 'ext_ior': 1.0})


def si_with(wi):
    n = len(wi)
    si = dr.zeros(mi.SurfaceInteraction3f, n)
    si.wi = mi.Vector3f(F(wi[:, 0]), F(wi[:, 1]), F(wi[:, 2])); si.n = mi.Normal3f(0, 0, 1); si.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
    return si


def fresnel(ci, eta):
    st2 = (1 - ci ** 2) / eta ** 2
    ct = np.sqrt(np.maximum(1 - st2, 0)); rs = (ci - eta * ct) / (ci + eta * ct); rp = (eta * ci - ct) / (eta * ci + ct)
    return np.where(st2 >= 1, 1.0, .5 * (rs ** 2 + rp ** 2))


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = {}
    rng = np.random.default_rng(1190701)
    b = bsdf_of(0.1)
    th = np.array([0.1, 0.4, 0.7, 1.0, 1.3, 1.5])
    M = 1 << 20
    # 1 energy (importance mode = energy fractions) and radiance-mode weights
    alb = {}
    for side, sgn in (('outside', 1.0), ('inside', -1.0)):
        rows = []
        for t in th:
            wi = np.tile([math.sin(t), 0.0, sgn * math.cos(t)], (M, 1)).astype(np.float32)
            si = si_with(wi)
            u1 = F(rng.random(M).astype(np.float32)); u2 = mi.Point2f(F(rng.random(M).astype(np.float32)), F(rng.random(M).astype(np.float32)))
            r = {}
            for mode, mname in ((mi.TransportMode.Importance, 'importance'), (mi.TransportMode.Radiance, 'radiance')):
                bs, w = b.sample(mi.BSDFContext(mode), si, u1, u2)
                wv = np.array(w[0], np.float64); refl = np.array(bs.wo.z) * sgn > 0
                r[mname] = {'albedo': float(wv.mean()), 'se': float(wv.std() / math.sqrt(M)), 'R_part': float((wv * refl).mean()), 'T_part': float((wv * ~refl).mean())}
            rows.append({'theta': float(t), **r})
        alb[side] = rows
    R['energy'] = alb
    R['energy_passive'] = bool(all(r['importance']['albedo'] <= 1 + 3 * r['importance']['se'] for s in alb.values() for r in s))
    # radiance-mode transmission differs from importance-mode by eta^2 (outside -> inside: 1/eta^2; inside -> outside: eta^2)
    ratios = []
    for side, rows in alb.items():
        for r in rows:
            if r['importance']['T_part'] > 1e-3:
                ratios.append((side, r['radiance']['T_part'] / r['importance']['T_part']))
    R['T_radiance_over_importance'] = ratios
    R['eta2_factor_ok'] = bool(all(abs(v - (1 / ETA ** 2 if s == 'outside' else ETA ** 2)) / (1 / ETA ** 2 if s == 'outside' else ETA ** 2) < 0.01 for s, v in ratios))
    # 2 sampling vs evaluation (radiance mode)
    ctx = mi.BSDFContext(mi.TransportMode.Radiance)
    cons = []
    for side, sgn in (('outside', 1.0), ('inside', -1.0)):
        for t in (0.3, 0.9, 1.3):
            wi = np.tile([math.sin(t), 0.0, sgn * math.cos(t)], (M, 1)).astype(np.float32)
            si = si_with(wi)
            bs, w = b.sample(ctx, si, F(rng.random(M).astype(np.float32)), mi.Point2f(F(rng.random(M).astype(np.float32)), F(rng.random(M).astype(np.float32))))
            ws = np.array(w[0], np.float64)
            z = rng.uniform(-1, 1, M); ph = rng.uniform(0, 2 * math.pi, M); rr = np.sqrt(1 - z * z)
            wo = np.stack([rr * np.cos(ph), rr * np.sin(ph), z], 1).astype(np.float32)
            ev = np.array(b.eval(ctx, si, mi.Vector3f(F(wo[:, 0]), F(wo[:, 1]), F(wo[:, 2])))[0], np.float64) * 4 * math.pi
            d = ws.mean() - ev.mean(); se = math.sqrt(ws.var() / M + ev.var() / M)
            cons.append({'side': side, 'theta': t, 'sample_mean': float(ws.mean()), 'eval_integral': float(ev.mean()), 'diff': float(d), 'se': float(se),
                         'ok': bool(abs(d) <= 0.01 * ev.mean() + 3 * se)})
    R['sample_vs_eval'] = cons
    # 3 reciprocity (radiance mode; eval returns f * |cos wo|)
    K = 65536
    a = rng.normal(size=(K, 3)); a[:, 2] = np.abs(a[:, 2]) + 0.05; a /= np.linalg.norm(a, axis=1, keepdims=True)
    bt = rng.normal(size=(K, 3)); bt[:, 2] = -(np.abs(bt[:, 2]) + 0.05); bt /= np.linalg.norm(bt, axis=1, keepdims=True)
    br = rng.normal(size=(K, 3)); br[:, 2] = np.abs(br[:, 2]) + 0.05; br /= np.linalg.norm(br, axis=1, keepdims=True)
    V = lambda x: mi.Vector3f(F(x[:, 0].astype(np.float32)), F(x[:, 1].astype(np.float32)), F(x[:, 2].astype(np.float32)))

    def fval(wi, wo):
        return np.array(b.eval(ctx, si_with(wi.astype(np.float32)), V(wo))[0], np.float64) / np.abs(wo[:, 2])
    fab = fval(a, bt); fba = fval(bt, a)
    m = (fab > 1e-6) & (fba > 1e-6)
    rt = fab[m] / fba[m]

    def devstats(dev, f):
        j = int(dev.argmax())
        return {'rel_dev_q99': float(np.percentile(dev, 99)), 'rel_dev_f_weighted_mean': float((dev * f).sum() / f.sum()),
                'rel_dev_max': float(dev[j]), 'f_at_max_over_median_f': float(f[j] / np.median(f))}
    tr = devstats(np.abs(rt / np.median(rt) - 1), fab[m])
    R['reciprocity_transmission'] = dict(n=int(m.sum()), ratio_median=float(np.median(rt)), log_eta_exponent=float(math.log(np.median(rt)) / math.log(ETA)), **tr)
    frr = fval(a, br); frr2 = fval(br, a); mm = (frr > 1e-6) & (frr2 > 1e-6)
    rf = devstats(np.abs(frr[mm] / frr2[mm] - 1), frr[mm])
    R['reciprocity_reflection'] = dict(n=int(mm.sum()), **rf)
    R['reciprocity_reflection_max_rel'] = rf['rel_dev_max']
    R['reciprocity_ok'] = bool(tr['rel_dev_q99'] <= 1e-3 and tr['rel_dev_f_weighted_mean'] <= 1e-4 and abs(abs(R['reciprocity_transmission']['log_eta_exponent']) - 2) < 1e-3
                               and rf['rel_dev_q99'] <= 1e-3 and rf['rel_dev_f_weighted_mean'] <= 1e-4)
    # 4 smooth limit
    b0 = bsdf_of(1e-3)
    lim = []
    for t in (0.2, 0.7, 1.2):
        wi = np.tile([math.sin(t), 0.0, math.cos(t)], (M, 1)).astype(np.float32)
        bs, w = b0.sample(mi.BSDFContext(mi.TransportMode.Importance), si_with(wi), F(rng.random(M).astype(np.float32)),
                          mi.Point2f(F(rng.random(M).astype(np.float32)), F(rng.random(M).astype(np.float32))))
        wv = np.array(w[0], np.float64); refl = np.array(bs.wo.z) > 0
        lim.append({'theta': t, 'R_rough_1e-3': float((wv * refl).mean()), 'R_fresnel': float(fresnel(math.cos(t), ETA))})
    R['smooth_limit'] = lim
    R['smooth_limit_ok'] = bool(all(abs(x['R_rough_1e-3'] - x['R_fresnel']) <= 0.01 for x in lim))
    R['ok'] = bool(R['energy_passive'] and R['eta2_factor_ok'] and all(c['ok'] for c in cons) and R['reciprocity_ok'] and R['smooth_limit_ok'])
    (out / 'tests_rough_bsdf.json').write_text(json.dumps(R, indent=1))
    print(json.dumps({k: R[k] for k in ('energy_passive', 'eta2_factor_ok', 'reciprocity_ok', 'smooth_limit_ok', 'ok')}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    os._exit(0)
