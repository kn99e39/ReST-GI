"""XDT experiment-local physical tracer (Mitsuba 3.5.1 cuda_ad_rgb; native BSDFs; nothing shared is modified).

decompose: an unbiased camera path tracer equivalent to Mitsuba 'path' (NEE + BSDF sampling with the same MIS weights; NEE only at
  non-delta vertices; emitter hits after a delta vertex with weight 1), max depth 64, no roulette. Every contribution is attached to
  the vertex that precedes the light (the NEE vertex or the vertex whose sampled ray hits the emitter) and tagged by
    family  REACH  : that vertex is non-delta (reachable by next-event estimation from it)
            UNREACH: that vertex is delta (smooth dielectric / mirror): the light-side-delta family (caustics, light seen through
                     glass) that the NEE-only ECRO estimator cannot produce (WL93E)
    event   index of that vertex under two counting rules: R0 every interaction is one event (current ECRO counting, a delta
            refraction uses an event index); R1 a run of consecutive delta interactions on the dielectric object is ONE event
            (entry-to-exit excursion = one optical-domain interaction, the WL100 SSS precedent); buckets 1, 2, 3+ (LOW = 1 + 2)
  Camera rays that see the emitter directly (or through delta vertices only) are tagged DIRECT_LIGHT (not GI).
masks: primary-ray first-hit classes at pixel centres (object / floor / background / light / miss) and the floor hit position.
tests: analytic checks of Mitsuba's dielectric BSDF (Snell direction, R + T = 1, Fresnel vs closed form, TIR, eta^2 radiance mode,
  ior 1 pass-through).
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import mitsuba as mi
import drjit as dr

mi.set_variant('cuda_ad_rgb')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixtures_xdt as F  # noqa: E402

UInt32, Float, Bool = mi.UInt32, mi.Float, mi.Bool
NBUCK = 13          # rule(2) x family(2) x event(3) + DIRECT_LIGHT
MAXD = 64


def bucket(rule, fam, ev):
    return rule * 6 + fam * 3 + ev       # ev in 0..2 (1, 2, 3+)


def obj_ptr(scene):
    for s in scene.shapes():
        if s.id() == 'object':
            return s
    raise RuntimeError('no object')


def decompose(fix, variant, light, spp, seed, res=256, chunk=128):
    scene = mi.load_dict(F.scene_dict(fix, variant, 'path', chunk, seed, res, light))
    obj = mi.ShapePtr(obj_ptr(scene))
    sensor = scene.sensors()[0]
    acc = np.zeros((res * res * NBUCK, 3), np.float64)
    for k in range(spp // chunk):
        n = res * res * chunk
        sampler = mi.load_dict({'type': 'independent'}); sampler.seed(seed * 100003 + k, n)
        idx = dr.arange(UInt32, n); pix = idx // chunk
        px = mi.Point2f(Float(pix % res) + sampler.next_1d(), Float(pix // res) + sampler.next_1d()) / res
        ray, _ = sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
        thr = mi.Spectrum(1.0); active = Bool(True)
        ev0 = UInt32(0); ev1 = UInt32(0)
        prev_delta = Bool(True)        # camera counts as 'delta' for direct emitter visibility
        prev_obj_delta = Bool(False); all_delta = Bool(True)
        prev_si = dr.zeros(mi.SurfaceInteraction3f); prev_bsdf_pdf = Float(1.0)
        buf = dr.zeros(mi.Float, res * res * NBUCK * 3)
        ctx = mi.BSDFContext()

        def add(val, ev_r0, ev_r1, fam, mask):
            for rule, ev in ((0, ev_r0), (1, ev_r1)):
                b = UInt32(rule * 6 + fam * 3) + dr.minimum(dr.maximum(ev, 1), 3) - 1
                base = (pix * NBUCK + b) * 3
                for c in range(3):
                    dr.scatter_reduce(dr.ReduceOp.Add, buf, val[c], base + c, mask)

        for depth in range(MAXD):
            si = scene.ray_intersect(ray, active)
            # emitter hit (BSDF-sampled); MIS weight vs NEE from the previous non-delta vertex
            em = si.emitter(scene, active)
            hit_em = active & dr.neq(em, None)
            ds = mi.DirectionSample3f(scene, si, prev_si)
            pdf_l = scene.pdf_emitter_direction(prev_si, ds, ~prev_delta)
            w_b = dr.select(prev_delta, 1.0, prev_bsdf_pdf / dr.maximum(prev_bsdf_pdf + pdf_l, 1e-30))
            Le = em.eval(si, hit_em)
            contrib = thr * Le * w_b
            direct = all_delta & hit_em
            fam_un = prev_delta                                                     # vertex before the light is delta
            for fam, fm in ((1, fam_un), (0, ~fam_un)):
                add(contrib, ev0, ev1, fam, hit_em & fm & ~direct)
            for c in range(3):                                                      # DIRECT_LIGHT bucket once
                dr.scatter_reduce(dr.ReduceOp.Add, buf, contrib[c], (pix * NBUCK + 12) * 3 + c, direct)
            active &= si.is_valid() & ~hit_em
            bsdf = si.bsdf(ray)
            is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
            is_obj = dr.eq(si.shape, obj)
            ev0 = dr.select(active, ev0 + 1, ev0)
            merge = is_delta & is_obj & prev_obj_delta
            ev1 = dr.select(active & ~merge, ev1 + 1, ev1)
            # NEE at non-delta vertices (MIS)
            act_nee = active & ~is_delta
            dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act_nee)
            wo = si.to_local(dsn.d)
            fv, pdf_b = bsdf.eval_pdf(ctx, si, wo, act_nee)
            w_l = dr.select(dsn.delta, 1.0, dsn.pdf / dr.maximum(dsn.pdf + pdf_b, 1e-30))
            nee = thr * fv * emw * w_l
            add(nee, ev0, ev1, 0, act_nee & (dsn.pdf > 0))
            # continue
            bs, bw = bsdf.sample(ctx, si, sampler.next_1d(), sampler.next_2d(), active)
            sampled_delta = mi.has_flag(bs.sampled_type, mi.BSDFSampledType.Delta) if hasattr(mi, 'BSDFSampledType') else \
                mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta)
            thr *= bw
            active &= dr.any(dr.neq(bw, 0.0))
            prev_si = si; prev_bsdf_pdf = bs.pdf; prev_delta = sampled_delta
            prev_obj_delta = sampled_delta & is_obj
            all_delta &= sampled_delta
            ray = si.spawn_ray(si.to_world(bs.wo))
            sampler.schedule_state(); dr.schedule(ray, thr, active, ev0, ev1, prev_delta, prev_obj_delta, all_delta, prev_si, prev_bsdf_pdf); dr.eval()
            if not dr.any(active):
                break
        acc += np.array(buf, np.float64).reshape(-1, 3)
        del buf
    img = (acc / spp).reshape(res, res, NBUCK, 3).astype(np.float32)     # per-pixel sums over all spp samples
    return img


def masks(fix, variant, res=256):
    scene = mi.load_dict(F.scene_dict(fix, variant, 'path', 1, 0, res, 'area'))
    sensor = scene.sensors()[0]
    n = res * res; idx = dr.arange(UInt32, n)
    px = mi.Point2f(Float(idx % res) + 0.5, Float(idx // res) + 0.5) / res
    ray, _ = sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
    si = scene.ray_intersect(ray)
    ids = {s.id(): i for i, s in enumerate(scene.shapes())}
    cls = np.full(n, -1, np.int32)
    valid = np.array(si.is_valid())
    for name, code in (('object', 0), ('floor', 1), ('background', 2), ('light', 3)):
        if name in ids:
            m = np.array(dr.eq(si.shape, mi.ShapePtr(scene.shapes()[ids[name]]))) & valid
            cls[m] = code
    p = np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], 1)
    return cls.reshape(res, res), p.reshape(res, res, 3)


def tests():
    R = {}
    ctx = mi.BSDFContext()
    b = mi.load_dict({'type': 'dielectric', 'int_ior': 1.5, 'ext_ior': 1.0})
    th = np.linspace(0.01, 1.55, 64)
    si = dr.zeros(mi.SurfaceInteraction3f, len(th))
    si.wi = mi.Vector3f(Float(np.sin(th)), 0.0, Float(np.cos(th))); si.n = mi.Normal3f(0, 0, 1)
    si.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
    # reflection / transmission probabilities by sampling with u1 just below / above R
    def fresnel(ci, eta):
        st2 = (1 - ci ** 2) / eta ** 2
        ct = np.sqrt(np.maximum(1 - st2, 0)); rs = (ci - eta * ct) / (ci + eta * ct); rp = (eta * ci - ct) / (eta * ci + ct)
        return np.where(st2 >= 1, 1.0, .5 * (rs ** 2 + rp ** 2)), ct
    Fr, ct = fresnel(np.cos(th), 1.5)
    bs, w = b.sample(ctx, si, Float(np.full(len(th), 0.999999)), mi.Point2f(0.5, 0.5))   # u1 > R -> transmission
    wo = np.stack([np.array(bs.wo.x), np.array(bs.wo.y), np.array(bs.wo.z)], 1)
    snell = np.abs(np.arcsin(np.clip(np.sin(th) / 1.5, -1, 1)) - np.arccos(np.clip(-wo[:, 2], -1, 1)))
    R['snell_max_rad'] = float(snell.max()); R['transmit_dir_opposite_side'] = bool((wo[:, 2] < 0).all())
    R['transmit_weight_vs_1_over_eta2'] = float(np.abs(np.array(w[0]) - 1 / 1.5 ** 2).max())   # radiance mode: T/(T) * 1/eta^2
    bs2, w2 = b.sample(ctx, si, Float(np.full(len(th), 1e-7)), mi.Point2f(0.5, 0.5))
    R['reflect_is_mirror'] = float(np.abs(np.array(bs2.wo.z) - np.cos(th)).max())
    R['fresnel_pdf_vs_closed_form'] = float(np.abs(np.array(bs2.pdf) - Fr).max())
    R['R_plus_T'] = float(np.abs(np.array(bs2.pdf) + np.array(bs.pdf) - 1).max())
    # TIR from inside (wi.z < 0, eta 1.5 -> 1/1.5)
    th_in = np.array([0.2, 0.6, 0.75, 0.9, 1.2]); crit = math.asin(1 / 1.5)
    si2 = dr.zeros(mi.SurfaceInteraction3f, len(th_in)); si2.wi = mi.Vector3f(Float(np.sin(th_in)), 0.0, Float(-np.cos(th_in)))
    si2.n = mi.Normal3f(0, 0, 1); si2.sh_frame = mi.Frame3f(mi.Vector3f(0, 0, 1))
    bs3, _ = b.sample(ctx, si2, Float(np.full(len(th_in), 0.999999)), mi.Point2f(0.5, 0.5))
    tir = np.array(bs3.wo.z) < 0      # stays inside = reflection
    R['TIR_critical_rad'] = crit; R['TIR_correct'] = bool(np.array_equal(tir, th_in > crit))
    bm = mi.load_dict({'type': 'dielectric', 'int_ior': 1.0, 'ext_ior': 1.0})
    bs4, w4 = bm.sample(ctx, si, Float(np.full(len(th), 0.5)), mi.Point2f(0.5, 0.5))
    R['ior1_passthrough_dir_err'] = float(np.abs(np.array(bs4.wo.x) + np.sin(th)).max() + np.abs(np.array(bs4.wo.z) + np.cos(th)).max())
    R['ior1_weight_err'] = float(np.abs(np.array(w4[0]) - 1).max())
    R['ok'] = bool(R['snell_max_rad'] < 1e-4 and R['R_plus_T'] < 1e-4 and R['fresnel_pdf_vs_closed_form'] < 1e-4 and R['TIR_correct']
                   and R['transmit_weight_vs_1_over_eta2'] < 1e-4 and R['ior1_passthrough_dir_err'] < 1e-4 and R['transmit_dir_opposite_side'])
    return R


if __name__ == '__main__':
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'tests':
        r = tests(); json.dump(r, open(out / 'tests_dielectric_bsdf.json', 'w'), indent=1); print(json.dumps(r, indent=1))
    elif sys.argv[1] == 'decompose':
        fix, var, light, spp, seed = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
        fn = out / f'dec_{fix}_{var}_{light}_spp{spp}_s{seed}.npy'
        if not fn.exists():
            t0 = time.perf_counter(); img = decompose(fix, var, light, spp, seed); np.save(fn, img)
            print('DEC', fn.name, round(time.perf_counter() - t0, 1), float(img[..., :12, :].sum(2).mean() / 2 + img[..., 12, :].mean()), flush=True)
    elif sys.argv[1] == 'masks':
        for fix in ('A', 'B', 'C'):
            for var in ('diel', 'moved'):
                for res in (256, 512):
                    c, p = masks(fix, var, res); np.savez_compressed(out / f'mask_{fix}_{var}_{res}.npz', cls=c, p=p)
        print('MASKS done', flush=True)
