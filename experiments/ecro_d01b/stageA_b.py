"""WL119B (D01B) Stage A / B jobs: extended ownership tags of the complete estimator, references for new fixture-views, deployable-LOW
noise per rule, masks, and lens light-tracing maps. One job per call; atomic outputs; existing outputs are skipped (resumable). WL119A
references are read from ROOT/wl119a/A (read-only) and not re-rendered.

  python stageA_b.py ROOT masks FIX CAM                       primary-ray class map, hit points, through-lens floor points   A/masks_*.npz
  python stageA_b.py ROOT ref FIX CAM INTEGRATOR PASS SPP     native Mitsuba reference pass (new fixture-views only)         A/ref_*_p<PASS>.npy
  python stageA_b.py ROOT dec FIX CAM SEEDIDX SPP             Q with WL119B tags + per-launch ROI / block sums               A/dec_*.npz
  python stageA_b.py ROOT deploy FIX CAM SPP NREP             deployable LOW per rule, NREP replicas (ROI and block sums)    A/deploy_*.npz
  python stageA_b.py ROOT photons FIX SEED NPHOT              floor irradiance by light tracing (lens window)                B/photons_*.npz
  python stageA_b.py ROOT nullaudit                           ECRO interface audit of M / LZ_M vs N (null_audit)            A/nullaudit.json
Seeds: WL119A fixture-views re-rendered with the WL119A dec seeds (seed_of_wl119a) reproduce WL119A's buckets exactly (tags consume no
random numbers); every other job uses the WL119B seed base 1191000000 (disjoint from WL119A's 1190000000 + base * 1e6 seeds).
ROI masks of a fixture-view come from the masks of its ROI source fixture (common_b.ROI_SOURCE; WL119A's V1 views use the fixture
itself), so that compared fixtures share identical ROIs.
"""
import json, math, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import lens_b as LB  # noqa: E402

RES = 256
FIXI_A = {k: i for i, k in enumerate(C.FIXTURES)}         # WL119A fixture index (seed formula of stageA_d01)
CAMI_A = {'V0': 0, 'V1': 1}


def seed_of_wl119a(kind, fix, cam, a):
    base = {'ref_path': 11, 'ref_ptracer': 12, 'dec': 13, 'barm': 14, 'deploy': 15}[kind]
    return 1190000000 + base * 1000000 + FIXI_A[fix] * 10000 + CAMI_A[cam] * 1000 + int(a)


def seed_of(kind, fix, cam, a):
    """WL119B seeds: 1191000000 + kind * 1e6 + crc(fix, cam) % 997 * 1000 + a (disjoint from WL119A's 1190000000 + base * 1e6 ...)."""
    base = {'ref_path': 31, 'ref_ptracer': 32, 'dec': 33, 'barm': 34, 'deploy': 35, 'photons': 36}[kind]
    return 1191000000 + base * 1000000 + (zlib.crc32(f'{fix}|{cam}'.encode()) % 997) * 1000 + int(a)


def is_wl119a_view(fix, cam):
    return fix in C.FIXTURES and cam in ('V0', 'V1')


def roi_source(fix, cam):
    return fix if cam == 'V1' else CB.ROI_SOURCE.get(fix, fix)


def save(path, arr):
    tmp = Path(str(path) + '.tmp.npy'); np.save(tmp, arr); os.replace(tmp, path)


def savez(fn, **kw):
    fn = Path(fn); fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


def lens_dir(root):
    return str(Path(root) / 'C')


def _rois_of(root, src, cam):
    z = np.load(Path(root) / 'A' / f'masks_{src}_{cam}.npz')
    th = z['through'] if 'through' in z.files and np.isfinite(z['through']).any() else None
    R = CB.rois(z['cls'], z['P'], CB.FIX[src], th)
    return {k: v for k, v in R.items() if v.sum() > 0}


def roi_masks(root, fix, cam):
    """{name: bool [RES, RES]} for a fixture-view, from the masks of its ROI source fixture (A/masks_<src>_<cam>.npz). The empty room N
    at V0 also carries the lens ROIs (prefix 'LZ:') for the lens null comparison LZ_M vs N."""
    R = _rois_of(root, roi_source(fix, cam), cam)
    if fix == 'N' and cam == 'V0':
        R.update({f'LZ:{k}': v for k, v in _rois_of(root, 'LZ', 'V0').items()})
    return R


def block_buckets(TB):
    """Buckets kept as per-launch 8 x 8-block sums: total, R1 HIGH (REACH, UNREACH), RdtA event 1 (REACH, UNREACH: the camera's floor
    first-event radiance including lens-mediated direct light, compared with the photon maps in Stage B)."""
    r1 = TB.RULES.index('R1'); ra = TB.RULES.index('RdtA')
    return [TB.B_TOTAL, TB.B_RULE + r1 * 6 + 2, TB.B_RULE + r1 * 6 + 5, TB.B_RULE + ra * 6 + 0, TB.B_RULE + ra * 6 + 3]


NA_PTS, NA_LS, NA_SEED = 64, 64, 1191490001    # null audit (i): uniform points per room patch, light-cone samples per point, seed


def null_source_rays(L, light, npts=NA_PTS, nls=NA_LS, seed=NA_SEED):
    """Rays of the null-audit source estimator (numpy; independent of the scene and of the layout's object patches): per room patch of
    layout L (the first L.NRECT patches), npts uniform points o + a e1 + b e2 (offset 1e-4 m along the patch normal) x nls directions
    uniform in the cone that the spherical light (radius C.R_LIGHT) subtends there. Returns, patch-major (patch, point, sample), origins
    O [n, 3], directions D [n, 3], shadow-ray lengths T [n] (to the light sphere's near surface, shortened by 1e-4 relative) and weights
    W [n] = cone solid angle x max(cos, 0), so that the patch irradiance is L x mean over its rays of W x visibility."""
    nr = L.NRECT
    rs = np.random.default_rng(seed)
    ab = rs.random((2, nr, npts))
    P = L.PO[:nr, None] + ab[0][..., None] * L.PE1[:nr, None] + ab[1][..., None] * L.PE2[:nr, None]       # [nr, npts, 3]
    nrm = np.broadcast_to(np.asarray(L.PN[:nr], np.float64)[:, None], P.shape)
    O = P + 1e-4 * nrm
    ax = np.asarray(light['pos'], np.float64) - O
    dist = np.linalg.norm(ax, axis=-1); ax = ax / dist[..., None]
    cos_a = np.sqrt(np.maximum(1.0 - (C.R_LIGHT / dist) ** 2, 0.0))                                             # cone half-angle cosine
    ref = np.where(np.abs(ax[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    t = np.cross(ax, ref); t /= np.linalg.norm(t, axis=-1, keepdims=True); b = np.cross(ax, t)
    u = rs.random((2, nr, npts, nls))
    ct = 1.0 - u[0] * (1.0 - cos_a[..., None]); st = np.sqrt(np.maximum(1.0 - ct * ct, 0.0)); ph = 2 * math.pi * u[1]
    D = (st * np.cos(ph))[..., None] * t[:, :, None] + (st * np.sin(ph))[..., None] * b[:, :, None] + ct[..., None] * ax[:, :, None]
    cosn = np.einsum('pqkj,pqj->pqk', D, nrm)
    T = dist[..., None] * ct - np.sqrt(np.maximum(C.R_LIGHT ** 2 - dist[..., None] ** 2 * (1.0 - ct * ct), 0.0))
    W = (2 * math.pi * (1.0 - cos_a))[..., None] * np.maximum(cosn, 0.0)
    n = nr * npts * nls
    return np.repeat(O.reshape(-1, 3), nls, axis=0), D.reshape(n, 3), (T * (1.0 - 1e-4)).reshape(n), W.reshape(n)


def shadow_visible(ctx, O, D, T, W):
    """Opaque shadow-ray visibility (True = unoccluded; any surface blocks, the ECRO source convention) of the rays in ctx's scene; rays
    with W = 0 are not traced. One scene per kernel (the rays are rebuilt from numpy for every scene)."""
    import tracer_b as TB
    mi, dr = TB.mi, TB.dr
    f = lambda a: TB.F(np.ascontiguousarray(a, np.float32))
    ray = mi.Ray3f(mi.Point3f(f(O[:, 0]), f(O[:, 1]), f(O[:, 2])), mi.Vector3f(f(D[:, 0]), f(D[:, 1]), f(D[:, 2])))
    ray.maxt = f(T)
    occ = ctx.scene.ray_test(ray, f(W) > 0.0)
    dr.eval(occ); dr.sync_thread()
    return ~np.asarray(occ, bool)


def null_audit(root):
    """ECRO interface audit of the index-matched controls (items i-iii of the protocol):
    (i) the null object's effect on the ECRO source on the room patches: per room patch, the direct irradiance of the fixture light with
        the null object present (M / LZ_M) vs absent (N), estimated with IDENTICAL rays in both scenes (null_source_rays: 64 uniform
        points x 64 light-cone samples per patch; opaque shadow rays as tracer_d01.source, so the index-matched object occludes them)
        and traced in each scene; the per-patch relative difference is the null object's opaque shadow on these rays, free of
        point-set / light-sample noise (the irradiance is not binned by incident direction);
    (ii) share of the room state rays (E1 quadrature weight) whose first hit is the null object;
    (iii) table rows the ECRO interface creates on the null object (object patches x bins).
    Written atomically (tmp + os.replace): nullaudit.json is the job's skip marker."""
    import tracer_b as TB
    out = {}
    names = [r[0] for r in C.rects()]
    Lr = float(np.mean(C.FIX_LIGHT['L']))                     # white light: the irradiance of one channel
    for fix in ('M', 'LZ_M'):
        cm = TB.Ctx(CB.FIX[fix], None, 32, root=lens_dir(root)); cn = TB.Ctx(CB.FIX['N'], None, 32, root=lens_dir(root))
        nr = cn.L.NRECT
        assert cm.L.NRECT == nr and all(np.array_equal(getattr(cm.L, k)[:nr], getattr(cn.L, k)[:nr]) for k in ('PO', 'PE1', 'PE2', 'PN')), \
            'room patches differ between the null fixture and N'
        O, D, T, W = null_source_rays(cn.L, C.FIX_LIGHT)
        e = {}
        for tag, ctx in (('null', cm), ('empty', cn)):
            vis = shadow_visible(ctx, O, D, T, W)
            e[tag] = Lr * (W * vis).reshape(nr, -1).mean(1)        # [nr] patch irradiance (W/m^2 per channel)
        em, en = e['null'], e['empty']
        de = em - en                                              # <= 0 ray by ray: the same rays, one more occluder in the null scene
        lit = en > 0
        rel = np.where(lit, de / np.maximum(en, 1e-30), 0.0)
        rect = np.asarray(cn.L.PRECT[:nr])
        hit, dbin, cz = cm.state_rays()
        room = hit[:nr]; w = cz[:nr].astype(np.float64)
        out[fix] = {'s_room_rel_l1': float(np.abs(de).sum() / max(en.sum(), 1e-30)),
                    's_room_patches_changed_gt_1pct': int((np.abs(de) > 0.01 * np.maximum(en, 1e-30)).sum()),
                    's_room_rel_diff_per_patch_max': float(np.abs(rel).max()),
                    's_room_rel_diff_per_patch_q99': float(np.quantile(np.abs(rel[lit]), 0.99)) if lit.any() else None,
                    's_room_rel_l1_by_surface': {nm: float(np.abs(de[rect == i]).sum() / max(en[rect == i].sum(), 1e-30))
                                                 for i, nm in enumerate(names)},
                    's_room_patches': int(nr), 's_room_patches_lit': int(lit.sum()),
                    's_estimator': (f'per room patch {NA_PTS} uniform points x {NA_LS} light-cone samples of the fixture light, opaque shadow '
                                    f'rays, identical rays traced in both scenes (seed {NA_SEED}); per-patch direct irradiance (not binned by '
                                    'direction); relative difference null-object scene minus N'),
                    'room_state_rays_hitting_null_object_weight_share': float((w * (room >= nr)).sum() / max((w * (room >= 0)).sum(), 1e-30)),
                    'null_object_table_rows': int((cm.L.N - nr) * C.NB), 'null_object_patches': int(cm.L.N - nr)}
        del cm, cn
    fn = Path(root) / 'A' / 'nullaudit.json'
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(out, indent=1)); os.replace(tmp, fn)
    return out


def main():
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    out = root / 'A'; out.mkdir(parents=True, exist_ok=True)
    import tracer_b as TB
    t0 = time.perf_counter(); info = {}
    if job == 'masks':
        fix, cam = a[0], a[1]
        fn = out / f'masks_{fix}_{cam}.npz'
        if fn.exists():
            return
        ctx = TB.Ctx(CB.FIX[fix], cam, RES, root=lens_dir(root))
        cls, P = ctx.masks()
        th = ctx.through_floor() if CB.FIX[fix]['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
        savez(fn, cls=cls, P=P, through=th.astype(np.float32))
    elif job == 'ref':
        fix, cam, integ, pas, spp = a[0], a[1], a[2], int(a[3]), int(a[4])
        assert not is_wl119a_view(fix, cam), 'WL119A references are reused (ROOT/wl119a/A)'
        fn = out / f'ref_{fix}_{cam}_{integ}_p{pas}.npy'
        if fn.exists():
            return
        save(fn, TB.reference(CB.FIX[fix], cam, RES, spp, seed_of('ref_' + integ, fix, cam, pas), integ, root=lens_dir(root)))
    elif job == 'dec':
        fix, cam, k, spp = a[0], a[1], int(a[2]), int(a[3])
        fn = out / f'dec_{fix}_{cam}_s{k}.npz'
        if fn.exists():
            return
        wl = is_wl119a_view(fix, cam)
        seed = seed_of_wl119a('dec', fix, cam, k) if wl else seed_of('dec', fix, cam, k)
        rois = roi_masks(root, fix, cam)
        ctx = TB.Ctx(CB.FIX[fix], cam, RES, root=lens_dir(root))
        bb = block_buckets(TB)
        o = ctx.camera_b(spp, seed, roi_masks=rois, roi_buckets=list(range(TB.NBUCK)), launch_blocks=bb)
        savez(fn, dec=o['dec'].astype(np.float32), rc=o['rc'].astype(np.float32), seed=seed, wl119a_seed=wl,
              launch_roi=o['launch_roi'], roi_names=np.array(o['roi_names']), launch_blk=o['launch_blk'], blk_buckets=np.array(bb),
              launch_spp=np.array(o['launch_spp']), nbuck=TB.NBUCK)
        info = {'seed': seed, 'n_launch': int(o['n_launch'])}
    elif job == 'deploy':
        fix, cam, spp, nrep = a[0], a[1], int(a[2]), int(a[3])
        fn = out / f'deploy_{fix}_{cam}_spp{spp}.npz'
        if fn.exists():
            return
        rois = roi_masks(root, fix, cam); names = list(rois)
        rm = np.stack([rois[k].ravel() for k in names]).astype(np.float64)
        ctx = TB.Ctx(CB.FIX[fix], cam, RES, root=lens_dir(root))
        nbs = RES // 8
        lowR, lowB, emR, rcR = [], [], [], []
        for rep in range(nrep):
            o = ctx.camera_b(spp, seed_of('deploy', fix, cam, spp * 100 + rep), chunk=min(spp, 32))
            d = o['dec']
            # per rule LOW = REACH e1 + e2 + UNREACH e1 + e2 (EMITVIS separate); [res, res, NRULE, 3]
            low = np.stack([d[..., [TB.B_RULE + r * 6 + q for q in (0, 1, 3, 4)], :].sum(2) for r in range(TB.NRULE)], 2)
            lowR.append(np.einsum('rp,pkc->rkc', rm, low.reshape(-1, TB.NRULE, 3)))
            lowB.append(low.reshape(nbs, 8, nbs, 8, TB.NRULE, 3).sum((1, 3)).reshape(nbs * nbs, TB.NRULE, 3).astype(np.float32))
            emR.append(np.einsum('rp,pc->rc', rm, d[..., TB.B_EMITVIS, :].reshape(-1, 3)))
            rcR.append(np.einsum('rp,pk->rk', rm, o['rc'].reshape(-1, TB.NRC)))
        savez(fn, low_roi=np.stack(lowR), low_blk=np.stack(lowB), emit_roi=np.stack(emR), rc_roi=np.stack(rcR), roi_names=np.array(names),
              roi_npix=rm.sum(1), spp=spp, nrep=nrep, rules=np.array(TB.RULES))
    elif job == 'nullaudit':
        fn = out / 'nullaudit.json'
        if fn.exists():
            return
        info = null_audit(root)
    elif job == 'photons':
        fix, sd, nph = a[0], int(a[1]), int(a[2])
        ob = root / 'B'; ob.mkdir(parents=True, exist_ok=True)
        fn = ob / f'photons_{fix}_s{sd}.npz'
        if fn.exists():
            return
        cfg = CB.FIX[fix]
        centre = (LB.LENS_C[0], LB.LENS_C[2])
        r = TB.floor_photons(cfg, nph, seed_of('photons', fix, 'floor', sd), centre, half=0.5, cell=0.005, root=lens_dir(root))
        savez(fn, direct=r['direct'], object=r['object'], grid=json.dumps(r['grid']), n_photons=nph)
    else:
        raise ValueError(job)
    rec = {'job': job, 'args': a, 's': round(time.perf_counter() - t0, 2), 'info': info, 't': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(out / 'jobs.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
