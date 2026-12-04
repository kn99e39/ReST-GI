"""WL113 (Denoise_Reconstructor) common layer over the imported WL115 stack (read-only use of ecro_sr115 / ecro_fd114 /
ecro_sss113 / ecro_sss112 / ecro_material100 / ecro86; nothing imported is edited).

Adds, experiment-locally:
  * Ctx113(tracer115.Ctx115): a camera-frame program whose statements are those of Ctx115.prefix2 / readout_multi, plus
      - a capture of the camera-event-1 query (pid, bin of the direction toward the camera, (a, b), activity), and
      - launch seeds either 'native' (seed * 1000003 + launch, as readout_multi) or 'splitmix' (splitmix64((seed << 16) + launch),
        the WL111 / WL112 rule against consecutive-seed correlation);
  * prior_pass: a deterministic primary-vertex readout of any table representation on a fixed nsub x nsub sub-pixel lattice
    (no random number; depends only on camera, geometry and the table, i.e. the transport revision);
  * learned tables of an imported checkpoint at a state: the CAR readout representation (= evalD115.learned_car + CA.rep), the
    coarse model86 head B and the coarse once-scattered response Bq = a . (c . s) (model86 docstring).
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in (EXP / 'ecro_sr115', EXP / 'ecro_fd114', EXP / 'ecro_sss113', EXP / 'ecro_sss112', EXP / 'ecro86', EXP / 'ecro_material100'):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
import common115 as C  # noqa: E402
import tracer115 as T  # noqa: E402
import candidate115 as CA  # noqa: E402
import geomdesc115 as GD  # noqa: E402
import evalD115 as ED  # noqa: E402

PT, dr, mi, F, U = T.PT, T.dr, T.mi, T.F, T.U
N, NB = 1270, T.NB
RES = C.RES
OUT = Path(os.environ.get('REP113_OUT', REPO / 'results' / 'ecro_rep113'))
SR115 = REPO / 'results' / 'ecro_sr115' / 'primary'
MANIFEST = HERE / 'upstream' / 'manifest113.json'
M64 = (1 << 64) - 1


def jd(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + '\n')
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def launch_seed(seed, launch, mode):
    if mode == 'native':
        return (seed * 1000003 + launch) & M64
    if mode == 'splitmix':
        return splitmix64(((seed << 16) + launch) & M64)
    raise KeyError(mode)


def views():
    """tag -> dict(key, cls, g, l, cam, seeds, seq): every WL115 evaluation view (SELECTION, HELD_SEEN, FRESH)."""
    return ED.all_views(SR115)


def arms():
    return ED.arms(SR115)


class Ctx113(T.Ctx115):

    def prefix2c(self, ray, rng, lights):
        """Ctx115.prefix2 statements unchanged, plus the camera-event-1 query capture cap1."""
        thr = mi.Color3f(1.)
        active = mi.Bool(True)
        out = {}; cap = {}; cap1 = {}

        def add(name, color):
            for c, ch in enumerate((color.x, color.y, color.z)):
                key = f'{name}{c}'
                out[key] = out.get(key, F(0.)) + ch
        for k in (1, 2):
            si = self.scene.ray_intersect(ray, active)
            active &= si.is_valid()
            sid = self.shape_id(si); pid, bn = self.patch_bin(si, sid, -ray.d)
            mid = dr.gather(U, self.PMATU, pid, active)
            wi = si.to_local(-ray.d)
            active &= wi.z > 1e-6; wi = dr.select(active, wi, mi.Vector3f(0, 0, 1))
            if k == 1:
                a1, b1 = self.subcoord(si, pid)
                cap1.update(pid=pid, bin=bn, a=a1, b=b1, w=mi.Vector3f(-ray.d), act=mi.Bool(active))
            if k == 2:
                a, b = self.subcoord(si, pid)
                cap.update(pid=pid, bin=bn, a=a, b=b, p=mi.Point3f(si.p), w=mi.Vector3f(-ray.d), thr=mi.Color3f(thr), act=mi.Bool(active))
            cl = PT.CD.DrClosure83('ER', self.mats.states, mid)
            is_sss = active & dr.eq(mid, 2)
            qs, ep, ew, eb = self.sss_walk(si, ray, rng, lights, is_sss)
            d, ballistic = self.direct(si, wi, cl, lights, active, ~is_sss)
            add('e1' if k == 1 else 'e2', thr * (d + qs))
            if k == 1:
                add('e2', thr * ballistic)
            if k == 2:
                break
            wo, pdf, weight, valid = cl.sample(wi, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), active & ~is_sss)
            newray, hs = self.spawn(si, si.to_world(wo))
            eo, es = self.exit_origin(ep, ew)
            newray.o = dr.select(is_sss, eo, newray.o)
            newray.d = dr.select(is_sss, ew, newray.d)
            weight = dr.select(is_sss, eb, weight)
            valid = dr.select(is_sss, dr.max(eb) > 0., valid)
            valid = valid & ~(hs & ~is_sss) & ~(es & is_sss)
            thr *= dr.select(valid, weight, 0.); active &= valid; ray = newray
        return out, cap, cap1

    def frame(self, lights, cam, res, spp, seed, reps, seed_mode='splitmix', b=64, group=8, per_launch=False):
        """readout_multi with a selectable launch-seed rule. Returns {'e1','e2', rep names} [res,res,3] pixel means
        (and, with per_launch, the list of per-launch sums for variance work)."""
        n = res * res
        img = {}
        for launch, done in enumerate(range(0, spp, b)):
            bb = min(b, spp - done); Nl = n * bb
            sd = dr.opaque(mi.UInt64, launch_seed(seed, launch, seed_mode))
            rng = mi.PCG32(size=Nl, initstate=sd, initseq=mi.UInt64(0))
            ray, pix = PT.gen_rays(cam, res, bb, rng)
            out, cap = self.prefix2(ray, rng, lights)          # native Ctx115.prefix2 (WL113 execution fix r2, see protocol)
            dr.eval(cap['pid'], cap['bin'], cap['a'], cap['b'], cap['p'], cap['w'], cap['thr'], cap['act'], pix, list(out.values()))
            dr.sync_thread()
            a = self.accum(out, pix, n)
            for k_, v in a.items():
                img[k_] = img.get(k_, 0.) + v
            th = cap['thr']; act = cap['act']
            names = list(reps)
            for g0 in range(0, len(names), group):
                vals = {}
                for name in names[g0:g0 + group]:
                    val = self.lookup(reps[name], cap)
                    vals.update({f'{name}|{c}': dr.select(act, tc * vc, 0.) for c, (tc, vc) in enumerate(zip((th.x, th.y, th.z), val))})
                a2 = self.accum(vals, pix, n)
                for k_, v in a2.items():
                    img[k_] = img.get(k_, 0.) + v
        res_img = {}
        for nm in ('e1', 'e2'):
            res_img[nm] = np.stack([img[f'{nm}{c}'] for c in range(3)], -1).reshape(res, res, 3) / spp
        for name in reps:
            res_img[name] = np.stack([img[f'{name}|{c}'] for c in range(3)], -1).reshape(res, res, 3) / spp
        dr.flush_malloc_cache()
        return res_img

    def guides(self, cam, res, nsub=4):
        """Deterministic geometry guides on the same sub-pixel lattice as prior_pass: sub-pixel means of the shading normal,
        hit distance and hit position (misses count 0, `cov` is the hit fraction), and the shape / patch / material id of the
        sub-pixel (nsub // 2, nsub // 2) (missing: 2**31). Fixed-order host reduction."""
        o, fwd, right, up, s = PT.cam_basis(cam)
        n = res * res; m = nsub * nsub
        lane = dr.arange(U, n * m)
        pix = lane % n; sub = lane // n
        ii, jj = pix // res, pix % res
        jx = (F(sub % nsub) + 0.5) / nsub; jy = (F(sub // nsub) + 0.5) / nsub
        x = (F(jj) + jx) * (2.0 / res) - 1.0
        y = 1.0 - (F(ii) + jy) * (2.0 / res)
        d = dr.normalize(mi.Vector3f(*[float(fwd[k]) + s * x * float(right[k]) + s * y * float(up[k]) for k in range(3)]))
        ray = mi.Ray3f(mi.Point3f(*[F(float(o[k])) for k in range(3)]), d)
        si = self.scene.ray_intersect(ray, mi.Bool(True))
        act = si.is_valid()
        sid = self.shape_id(si); pid, bn = self.patch_bin(si, sid, -ray.d)
        mid = dr.gather(U, self.PMATU, pid, act)
        f = {'cov': dr.select(act, F(1.), F(0.)), 'dep': dr.select(act, si.t, 0.)}
        for c, comp in enumerate((si.sh_frame.n.x, si.sh_frame.n.y, si.sh_frame.n.z)):
            f[f'n{c}'] = dr.select(act, comp, 0.)
        for c, comp in enumerate((si.p.x, si.p.y, si.p.z)):
            f[f'p{c}'] = dr.select(act, comp, 0.)
        big = U(2 ** 31)
        ids = {'sid': dr.select(act, U(sid), big), 'pid': dr.select(act, U(pid), big), 'mid': dr.select(act, U(mid), big)}
        dr.eval(list(f.values()), list(ids.values())); dr.sync_thread()
        acc = {k: np.asarray(v, np.float64).reshape(m, n).sum(0) / m for k, v in f.items()}
        c0 = (nsub // 2) * nsub + nsub // 2
        out = {'cov': acc['cov'].reshape(res, res), 'dep': acc['dep'].reshape(res, res),
               'nrm': np.stack([acc[f'n{c}'] for c in range(3)], -1).reshape(res, res, 3),
               'pos': np.stack([acc[f'p{c}'] for c in range(3)], -1).reshape(res, res, 3)}
        for k, v in ids.items():
            out[k] = np.asarray(v, np.int64).reshape(m, n)[c0].reshape(res, res)
        dr.flush_malloc_cache()
        return out

    def prior_pass(self, cam, res, reps, nsub=4):
        """Deterministic primary-vertex readout: for every pixel the mean over an nsub x nsub sub-pixel-centre lattice of
        rep(event-1 query) (0 where the primary ray misses or is back-facing, as in the radiance mean). Also returns the hit
        coverage. No random number, no light, no reference: a function of camera, geometry and table only."""
        o, fwd, right, up, s = PT.cam_basis(cam)
        n = res * res; m = nsub * nsub
        lane = dr.arange(U, n * m)
        pix = lane % n; sub = lane // n
        ii, jj = pix // res, pix % res
        jx = (F(sub % nsub) + 0.5) / nsub; jy = (F(sub // nsub) + 0.5) / nsub
        x = (F(jj) + jx) * (2.0 / res) - 1.0
        y = 1.0 - (F(ii) + jy) * (2.0 / res)
        d = dr.normalize(mi.Vector3f(*[float(fwd[k]) + s * x * float(right[k]) + s * y * float(up[k]) for k in range(3)]))
        ray = mi.Ray3f(mi.Point3f(*[F(float(o[k])) for k in range(3)]), d)
        active = mi.Bool(True)
        si = self.scene.ray_intersect(ray, active)
        active &= si.is_valid()
        sid = self.shape_id(si); pid, bn = self.patch_bin(si, sid, -ray.d)
        wi = si.to_local(-ray.d)
        active &= wi.z > 1e-6
        a, b = self.subcoord(si, pid)
        cap1 = dict(pid=pid, bin=bn, a=a, b=b, w=mi.Vector3f(-ray.d), act=active)
        vals = {'cov': dr.select(active, F(1.), F(0.)), 'sph': dr.select(active & dr.eq(sid, T.SID_SPHERE), F(1.), F(0.))}
        for name, rep in reps.items():
            v = self.lookup(rep, cap1)
            for c in range(3):
                vals[f'{name}|{c}'] = dr.select(active, v[c], 0.)
        # Deterministic reduction (WL113 Stage B amendment 1): the lanes are ordered sub-major (lane = sub * n + pix), so the
        # per-pixel mean is a fixed-order float64 sum over the m sub-pixel rows on the host. GPU atomic scatter-add (accum) has
        # a run-dependent summation order and made the prior non-bitwise-reproducible (B_cycle).
        keys = sorted(vals)
        dr.eval([vals[k] for k in keys]); dr.sync_thread()
        acc = {k: np.asarray(vals[k], np.float64).reshape(m, n).sum(0) for k in keys}
        outp = {'cov': acc['cov'].reshape(res, res) / m, 'sph': acc['sph'].reshape(res, res) / m}
        for name in reps:
            outp[name] = np.stack([acc[f'{name}|{c}'] for c in range(3)], -1).reshape(res, res, 3) / m
        dr.flush_malloc_cache()
        return outp


def learned_tables(path, geom, light_cfg, kind='car'):
    """Tables of an imported checkpoint at the current geometry / source.
    kind 'car':   {'rep': CAR readout rep (= CA.rep of evalD115.learned_car), 'T4','T16','w','pids', 'B': coarse B [N,NB,3],
                   'Bq': coarse once-scattered response a . (c . s) [N,NB,3]}
    kind 'dense': {'rep': pc_uniform 4 x 4, 'T': [N,16,NB,3]}  (WL114 B1 / B2 via eval113.learned_table)"""
    import torch
    if kind == 'dense':
        t_ = ED.learned_dense(path, geom, light_cfg)
        return {'rep': T.pc_uniform(t_, 4), 'T': t_}
    import model86 as M
    import model115 as MC
    ctx = T.Ctx115(geom, 'C')
    hit, bn, _ = ctx.state_rays()
    gs = M.GeoState(ctx.G, hit, bn, torch.device('cuda'))
    src = torch.as_tensor(ctx.source(PT.Lights(light_cfg)), device='cuda').unsqueeze(0)
    if kind == 'hist':          # historical coarse model86 (WL100 checkpoint): B = events 2..5 at the patch, Bq once-scattered
        model = M.ECRO().cuda()
        model.mat_states = torch.as_tensor(T.C100.materials('sss'), device='cuda')
        model.load_state_dict(torch.load(path, map_location='cuda')); model.eval()
        with torch.no_grad():
            f = model.factors(gs)
            B = model.apply(f, gs, src)
            u = torch.einsum('nmcr,lnmc->lncr', f['c'], src)
            Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u)
        out = {'B': B[0].float().cpu().numpy().astype(np.float32), 'Bq': Bq[0].float().cpu().numpy().astype(np.float32)}
        del ctx, model, f, gs
        torch.cuda.empty_cache()
        out['rep'] = coarse_rep(out['B'])
        return out
    desc = ctx.vhs()
    gs.sup = torch.as_tensor(np.arange(N), device='cuda'); gs.desc = torch.as_tensor(desc, device='cuda')
    w, pids, m = CA.support(ctx)
    cd = np.concatenate([GD.vhs_k(ctx, 16, pids), GD.prox_other(ctx, 16, pids=pids, ells=(CA.ELL,))], -1)
    loc = -np.ones(N, np.int64); loc[pids] = np.arange(len(pids))
    ap, asub = np.nonzero(w > 0)
    gs.act_pid = torch.as_tensor(ap, device='cuda'); gs.act_sub = torch.as_tensor(asub, device='cuda')
    gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], ED.CHILD[asub]], device='cuda')
    model = MC.ECROCAR().cuda()
    model.mat_states = torch.as_tensor(T.C100.materials('sss'), device='cuda')
    model.load_state_dict(torch.load(path, map_location='cuda')); model.eval()
    with torch.no_grad():
        f = model.factors(gs)
        B, Bs, Bc = model.outputs_car(f, gs, src)
        u = torch.einsum('nmcr,lnmc->lncr', f['c'], src)
        Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u)
    T4 = Bs[0].float().cpu().numpy()
    T16 = T.upsample(T4[pids], 4, 16).copy()
    Bc = Bc[0].float().cpu().numpy()
    for a_, (p, s_) in enumerate(zip(ap, asub)):
        T16[loc[p], ED.CHILD[s_]] = Bc[a_]
    out = {'T4': T4.astype(np.float32), 'T16': T16.astype(np.float32), 'w': w, 'pids': pids,
           'B': B[0].float().cpu().numpy().astype(np.float32), 'Bq': Bq[0].float().cpu().numpy().astype(np.float32)}
    del ctx, model, f, gs
    torch.cuda.empty_cache()
    out['rep'] = CA.rep(out['T4'], out['T16'], out['w'], out['pids'])
    return out


def shape_permutation(psid, seed):
    """Permutation of the patches that only exchanges patches of the same shape id (fixed seed; no patch maps to itself where
    the shape has more than one patch)."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(psid))
    for s_ in np.unique(psid):
        idx = np.flatnonzero(psid == s_)
        if len(idx) > 1:
            q = idx[rng.permutation(len(idx))]
            perm[q] = np.roll(q, -1)            # one cycle through the shuffled order: a derangement within the shape
    return perm


def corrupt_car(tb, psid, seed=113990001):
    """Structure-preserving semantic corruption of a CAR table set: every per-patch table (T4 rows, coarse B / Bq) is read
    from another patch of the same shape id; the fine tables are exchanged among the support patches of the same shape id
    (support, blend weights and all value statistics unchanged; only the patch correspondence is wrong)."""
    perm = shape_permutation(psid, seed)
    out = {'T4': tb['T4'][perm], 'B': tb['B'][perm], 'Bq': tb['Bq'][perm], 'w': tb['w'], 'pids': tb['pids']}
    pids = tb['pids']
    fperm = shape_permutation(psid[pids], seed + 1) if len(pids) else np.arange(0)
    out['T16'] = tb['T16'][fperm]
    out['rep'] = CA.rep(out['T4'], out['T16'], out['w'], out['pids'])
    out['perm'] = perm
    return out


def coarse_rep(Tc):
    """'pc' rep of a coarse per-patch table [N, NB, 3] (one cell per patch)."""
    return T.pc_uniform(np.asarray(Tc, np.float32)[:, None], 1)


def release():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    dr.flush_malloc_cache()
