"""WL116 focused tests (written before any WL116 evidence stream).

  python tests116.py A ROOT    Stage A / B physical-representation tests -> ROOT/tests/tests116_A.json
T1 joint construction: slot addressing (mismatch <= 1e-4), per-slot counts = n (no lost proposals beyond the counted / buried rule),
   nested pooling (Ka 8 -> 1 and K 16 -> 4 sums are exact re-groupings).
T2 within_bin / sub_bin consistency: floor(within_bin * Ka) == tracerA2_115.sub_bin for random directions, incl. the sphere's extended
   first ring.
T3 'mod' readout lookup == host evaluation of M * Tb at the same queries.
T4 'mod' linearity in the base table (scale and sum) and non-negativity for g >= 0.
T5 'pca' with Ka = 1 == 'pc' hybrid lookup.
T6 basis / fit: partition of unity (identity coefficients -> M = 1); an exactly representable hat profile is recovered (sub-bin error
   <= 1e-5); a non-representable step is NOT (error reported > 0); pcs4 reproduces a step on its own sub-bin boundary exactly.
T7 capture_j pooled over sub-bins == tracer115 deep_capture at the same seed (statement identity; counts exact, images <= 1e-6 rel).

  python tests116.py D ROOT    Stage D learned-representation tests (selected rung) -> ROOT/tests/tests116_D.json
D1 ECRO-CARM initialisation: every ECRO-CAR parameter equals a fresh ECRO-CAR with the same seed; shared parameters equal WL114 B1's
   recorded init hash (seed 11330001).
D2 modulation normalisation: within-bin uniform mean of M = sum_j g~_j E[h_j] = 1 for every (child, bin, colour).
D3 learned table linear in the source and source-independent state (random-init model): T(L_a + L_b) = T(L_a) + T(L_b), T(2 L_a) =
   2 T(L_a) (<= 1e-5 rel), factors (incl. g) bit-identical across sources.
D4 identity modulation: the 'mod' readout with M = 1 equals the WL115 CAR readout (candidate115.rep) of the same tables.
D5 predicted moments with M = 1 equal T16 x E[h_j]; D116 moments of a sub-bin-constant field sum (over j) to its mean.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import candidate115 as CA  # noqa: E402
import stageA115 as SA5  # noqa: E402

T, PT, mi, dr, F, U, S = T6.T, T6.PT, T6.mi, T6.dr, T6.F, T6.U, T6.S
A2 = T6.A2
NB = T6.NB


def entry(ok, **kw):
    return {'pass': bool(ok), **kw}


def random_queries(ctx, pids, n, rng):
    """Synthetic event-2 queries: patch in pids, (a, b) uniform, bin uniform, direction uniform inside the bin (tracer construction
    formulas incl. the sphere's extended first ring); returns a cap dict like tracer115.prefix2."""
    pid = rng.choice(pids, n).astype(np.uint32); a = rng.random(n).astype(np.float32); b = rng.random(n).astype(np.float32)
    bn = rng.integers(0, NB, n).astype(np.uint32); u2 = rng.random(n).astype(np.float32) * 0.999 + 0.0005; u3 = rng.random(n).astype(np.float32) * 0.999 + 0.0005
    P_, BN = U(pid), U(bn)
    t, bv, nn = ctx.patch_frame(P_)
    local = ctx.dir_in_bin(BN, F(u2), F(u3))
    sid = dr.gather(U, ctx.PSIDU, P_)
    z = 1.25 * F(u2) - 1.
    ph = (F(BN % S.NPHI) + F(u3)) * (2 * math.pi / S.NPHI) - math.pi
    rr_ = dr.sqrt(dr.maximum(1 - z * z, 0.))
    local = dr.select(dr.eq(sid, S.SID_SPHERE) & (BN < S.NPHI), mi.Vector3f(rr_ * dr.cos(ph), rr_ * dr.sin(ph), z), local)
    w = t * local.x + bv * local.y + nn * local.z
    cap = {'pid': P_, 'bin': BN, 'a': F(a), 'b': F(b), 'w': w}
    return cap, {'pid': pid, 'a': a, 'b': b, 'bn': bn, 'u2': u2, 'u3': u3}


def tA(root):
    out = {}
    rng = np.random.default_rng(1160001)
    key, dg, g, l = SA5.geoms()[0]
    ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
    w4, pids, m = CA.support(ctx)
    sub = pids[:2]
    # T1
    W, Sm, d = ctx.construct_j(light, 2, 1169001, 16, 8, sub, 16, b=1)
    wsum = W.sum(-1).astype(np.int64)
    counted_ok = int(((wsum >= 0) & (wsum <= 2)).all())
    frac_full = float((wsum == 2).mean())
    pooled = T6.pool_sp(A2.pool_ang(wsum.astype(np.float64), 8, 1), 16, 4)
    out['T1_joint_construction'] = entry(d['mismatch'] / max(d['counted'], 1) <= 1e-4 and counted_ok and abs(pooled.sum() - wsum.sum()) < 1e-6,
                                         mismatch=d['mismatch'] / max(d['counted'], 1), frac_slots_full=frac_full, total=float(wsum.sum()))
    # T2
    cap, h = random_queries(ctx, pids, 20000, rng)
    fz, fp = ctx.within_bin(cap['pid'], cap['w'], cap['bin'])
    ok = True; worst = 0
    for Ka in (2, 4, 8):
        sb = np.asarray(A2.sub_bin(ctx, cap['pid'], cap['w'], cap['bin'], Ka))
        az = np.minimum((np.asarray(fz) * Ka).astype(int), Ka - 1); ap = np.minimum((np.asarray(fp) * Ka).astype(int), Ka - 1)
        agree = (az * Ka + ap == sb)
        worst = max(worst, float(1 - agree.mean())); ok &= agree.mean() >= 0.999
    exp_fz = h['u2']; dfz = float(np.abs(np.asarray(fz) - exp_fz).max()); dfp = float(np.abs(np.asarray(fp) - h['u3']).max())
    out['T2_within_bin'] = entry(ok and dfz < 2e-3 and dfp < 2e-3, disagreement=worst, max_abs_fz_vs_proposal=dfz, max_abs_fp_vs_proposal=dfp)
    # T3 / T4
    N = ctx.N
    T4 = rng.random((N, 16, NB, 3)).astype(np.float32) + 0.1
    P_ = len(pids)
    Tb16 = rng.random((P_, 256, NB, 3)).astype(np.float32) + 0.1
    w4s = w4[pids]
    res3 = {}
    for name in ('hat2x1', 'hat3x2', 'hat5x3'):
        J = T6.nbasis(name); _, nz, np_ = T6.BASES[name]
        gco = (rng.random((P_, 256, NB, 3, J)) * 2).astype(np.float32)
        rep = T6.mod_rep(T4, Tb16, w4s, pids, gco, name)
        val = np.stack([np.asarray(v) for v in ctx.lookup(rep, cap)], -1)
        # host evaluation
        loc = -np.ones(N, np.int64); loc[pids] = np.arange(P_)
        pid = h['pid'].astype(np.int64); a, b = h['a'], h['b']; bn = h['bn'].astype(np.int64)
        child = np.minimum((a * 16).astype(int), 15) + 16 * np.minimum((b * 16).astype(int), 15)
        cell = np.minimum((a * 4).astype(int), 3) + 4 * np.minimum((b * 4).astype(int), 3)
        lp = loc[pid]; on = lp >= 0
        wc = np.where(on, T6.child_w(w4s)[np.maximum(lp, 0), child], 0.)
        base = T4[pid, cell, bn]
        blend = (1 - wc)[:, None] * base + wc[:, None] * np.where(on[:, None], Tb16[np.maximum(lp, 0), child, bn], 0.)
        base = np.where(on[:, None], blend, base)
        H = T6.hat2(np.asarray(fz), np.asarray(fp), nz, np_)                         # [n, J]
        gq = gco[np.maximum(lp, 0), child, bn]                                         # [n, 3, J]
        M = np.where(on[:, None], (1 - wc)[:, None] + wc[:, None] * np.einsum('ncj,nj->nc', gq, H), 1.)
        ref = base * M
        res3[name] = float(np.abs(val - ref).max() / np.abs(ref).max())
        if name == 'hat3x2':
            rep2 = T6.mod_rep(2 * T4, 2 * Tb16, w4s, pids, gco, name)
            v2 = np.stack([np.asarray(v) for v in ctx.lookup(rep2, cap)], -1)
            T4b = rng.random(T4.shape).astype(np.float32); Tbb = rng.random(Tb16.shape).astype(np.float32)
            va = np.stack([np.asarray(v) for v in ctx.lookup(T6.mod_rep(T4 + T4b, Tb16 + Tbb, w4s, pids, gco, name), cap)], -1)
            vb = np.stack([np.asarray(v) for v in ctx.lookup(T6.mod_rep(T4b, Tbb, w4s, pids, gco, name), cap)], -1)
            out['T4_mod_linear_nonneg'] = entry(np.abs(v2 - 2 * val).max() <= 1e-5 * np.abs(val).max() and
                                                np.abs(va - val - vb).max() <= 1e-5 * np.abs(va).max() and val.min() >= 0,
                                                scale_err=float(np.abs(v2 - 2 * val).max() / np.abs(val).max()),
                                                sum_err=float(np.abs(va - val - vb).max() / np.abs(va).max()), min_value=float(val.min()))
    out['T3_mod_lookup_vs_host'] = entry(max(res3.values()) <= 1e-5, rel_err=res3)
    # T5
    Tf = rng.random((P_, 256, NB, 1, 3)).astype(np.float32)
    v_pca = np.stack([np.asarray(v) for v in ctx.lookup(T6.pca_rep(T4, Tf, 16, 1, pids), cap)], -1)
    v_pc = np.stack([np.asarray(v) for v in ctx.lookup(T.pc_hybrid(T4, 4, Tf[:, :, :, 0, :], 16, pids), cap)], -1)
    out['T5_pca_ka1_equals_pc'] = entry(np.array_equal(v_pca, v_pc), max_abs=float(np.abs(v_pca - v_pc).max()))
    # T6
    res6 = {}
    for name in T6.LADDER:
        A, G, gm = T6.subbin_design(name, 8)
        ident = np.linalg.lstsq(A, np.ones(64), rcond=None)[0]
        unity = float(np.abs(A @ ident - 1).max())
        gtrue = rng.random(A.shape[1]) + 0.2
        prof = (A @ gtrue)
        Tm = np.ones((1, 1, 1, 3)); T8 = np.broadcast_to(prof[None, None, None, :, None], (1, 1, 1, 64, 3)) * Tm[..., None, :]
        gfit = T6.fit_modulation(T8, Tm, name)
        rec = T6.modulated_subbins(gfit, name)[0, 0, 0, :, 0]
        res6[name] = {'unity_err': unity, 'repr_err': float(np.abs(rec - prof).max() / prof.max())}
    fz8 = (np.arange(64) // 8 + 0.5) / 8
    step = np.where(fz8 > 0.9, 0.2, 1.0); step = step / step.mean()
    T8s = np.broadcast_to(step[None, None, None, :, None], (1, 1, 1, 64, 3)); Tm = np.ones((1, 1, 1, 3))
    nonrep = float(np.abs(T6.modulated_subbins(T6.fit_modulation(T8s, Tm, 'hat2x1'), 'hat2x1')[0, 0, 0, :, 0] - step).max())
    step4 = np.where(fz8 >= 0.75, 0.2, 1.0); step4 = step4 / step4.mean()
    exact4 = float(np.abs(T6.modulated_subbins(T6.fit_modulation(np.broadcast_to(step4[None, None, None, :, None], (1, 1, 1, 64, 3)), Tm, 'pcs4'), 'pcs4')[0, 0, 0, :, 0] - step4).max())
    hat_ok = all(v['unity_err'] <= 1e-9 and v['repr_err'] <= 1e-5 for v in res6.values())
    out['T6_basis_fit'] = entry(hat_ok and nonrep > 1e-2 and exact4 <= 1e-6, per_basis=res6, nonrepresentable_step_err_hat2x1=nonrep, pcs4_step_err=exact4)
    # T7
    cam = SA5.views()['F0_V0'][4]
    resn = 32
    img_a, cells = ctx.capture_j(light, dict(cam, res=resn), resn, 4, 1169007, pids, 16, 4, b=4)
    loc = -np.ones(N, np.int64); loc[pids] = np.arange(P_)
    img_b, cb = ctx.deep_capture(light, dict(cam, res=resn), resn, 4, 1169007, {'q': (16, loc)}, b=4)
    n_a = cells['n'].sum(3); n_b = cb['q']['n']
    h_a = cells['h0'].sum(3); h_b = cb['q']['h0']
    im = max(float(np.abs(img_a[k] - img_b[k]).max() / max(np.abs(img_b[k]).max(), 1e-12)) for k in img_b)
    out['T7_capture_statement_identity'] = entry(np.array_equal(n_a, n_b) and np.abs(h_a - h_b).max() <= 1e-6 * max(h_b.max(), 1e-12) + 1e-9 and im <= 1e-6,
                                                 counts_equal=bool(np.array_equal(n_a, n_b)), h_rel=float(np.abs(h_a - h_b).max() / max(h_b.max(), 1e-12)), image_rel=im)
    return out


def tD(root):
    import torch
    sys.path.insert(0, str(HERE.parent / 'ecro_sss113')); sys.path.insert(0, str(HERE.parent / 'ecro86')); sys.path.insert(0, str(HERE.parent / 'ecro_material100'))
    import model115 as MC
    import model116 as MM
    import model86 as M
    import stageC116 as SC
    import data116 as DD
    import geomdesc115 as GD
    import hashlib
    out = {}
    rung = SC.selection()
    sha = lambda ps: hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in ps)).hexdigest()
    torch.manual_seed(11330001); ref = MC.ECROCAR(); r_sha = sha(ref.parameters())
    torch.manual_seed(11330001); mdl = MM.ECROCARM(rung)
    ifile = root / 'stageD' / 'init' / f'init_CAM1_{rung}.pt'
    if ifile.exists():                                     # initialisation written by the controls' torch build (execution fix)
        man = json.loads((root / 'stageD' / 'init' / 'init_manifest.json').read_text())[f'CAM1_{rung}']
        mdl.load_state_dict(torch.load(ifile, map_location='cpu')); r_sha = man['car_ref_sha256']
    car = [p for n_, p in mdl.named_parameters() if not n_.startswith('head_m')]
    shared = [p for n_, p in mdl.named_parameters() if not (n_.startswith('head_r') or n_ == 'child_emb' or n_.startswith('head_m'))]
    bref = json.loads((C.WL114_ROOT / 'stageC' / 'B1' / 'training.json').read_text())['init_param_sha256']
    out['D1_init'] = entry(sha(car) == r_sha and sha(shared) == bref, car_equal=sha(car) == r_sha, shared_equal_B1=sha(shared) == bref)
    mdl = mdl.cuda(); mdl.mat_states = torch.as_tensor(T.C100.materials('sss'), device='cuda'); mdl.eval()
    key, dg, g, l = SA5.geoms()[0]
    ctx = T6.Ctx116(g, 'C')
    hit, bn, _ = ctx.state_rays(); gs = M.GeoState(ctx.G, hit, bn, torch.device('cuda'))
    gs.sup = torch.arange(1270, device='cuda'); gs.desc = torch.as_tensor(ctx.vhs(), device='cuda')
    w, pids, m = CA.support(ctx)
    cd = np.concatenate([GD.vhs_k(ctx, 16, pids), GD.prox_other(ctx, 16, pids=pids, ells=(CA.ELL,))], -1)
    loc = -np.ones(1270, np.int64); loc[pids] = np.arange(len(pids)); ap, asub = np.nonzero(w > 0)
    gs.act_pid = torch.as_tensor(ap, device='cuda'); gs.act_sub = torch.as_tensor(asub, device='cuda')
    gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], CA.child_index_maps()[asub]], device='cuda')
    lb = C.probe_lights(g, 1, 999)[0]
    srcs = {'a': l, 'b': lb, 'ab': l + lb, '2a': [dict(x, rgb=[2 * c for c in x['rgb']]) for x in l]}
    res = {}; facs = {}
    with torch.no_grad():
        for k, L in srcs.items():
            s_ = torch.as_tensor(ctx.source(PT.Lights(L)), device='cuda').unsqueeze(0)
            f = mdl.factors(gs); B, Bs, Bc = mdl.outputs_car(f, gs, s_)
            res[k] = (Bs[0].double().cpu().numpy(), Bc[0].double().cpu().numpy()); facs[k] = {n_: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest() for n_, v in f.items()}
        gnorm = float((f['g_ch'] * mdl.gmean).sum(-1).sub(1).abs().max())
    rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))
    add = max(rel(res['ab'][i], res['a'][i] + res['b'][i]) for i in (0, 1)); hom = max(rel(res['2a'][i], 2 * res['a'][i]) for i in (0, 1))
    same = all(facs[k] == facs['a'] for k in facs)
    out['D2_modulation_mean_one'] = entry(gnorm <= 1e-5, max_abs_mean_minus_1=gnorm)
    out['D3_source_linear_state_independent'] = entry(add <= 1e-5 and hom <= 1e-5 and same, additivity=add, homogeneity=hom, factors_identical=same)
    # D4: identity modulation readout == CAR readout
    T4 = res['a'][0].astype(np.float32); T16 = T.upsample(T4[pids], 4, 16).copy()
    for a_, (p, s_) in enumerate(zip(ap, asub)):
        T16[loc[p], CA.child_index_maps()[s_]] = res['a'][1][a_]
    A_, Gm, gm = T6.subbin_design(rung, 8)
    ident = np.linalg.lstsq(A_, np.ones(A_.shape[0]), rcond=None)[0].astype(np.float32)
    Gi = np.broadcast_to(ident, (len(pids), 256, NB, 3, T6.nbasis(rung))).copy()
    rng = np.random.default_rng(1160002)
    cap, _ = random_queries(ctx, pids, 20000, rng)
    v_mod = np.stack([np.asarray(x) for x in ctx.lookup(T6.mod_rep(T4, T16, w[pids], pids, Gi, rung), cap)], -1)
    v_car = np.stack([np.asarray(x) for x in ctx.lookup(CA.rep(T4, T16, w, pids), cap)], -1)
    out['D4_identity_modulation_equals_CAR'] = entry(np.abs(v_mod - v_car).max() <= 1e-5 * max(np.abs(v_car).max(), 1e-12), max_rel=float(np.abs(v_mod - v_car).max() / max(np.abs(v_car).max(), 1e-12)))
    # D5
    Bc = torch.rand(1, 3, 16, NB, 3); gid = torch.as_tensor(np.broadcast_to(ident, (3, 16, NB, 3, len(ident))).copy()).float()
    pm = mdl.cpu().moments(Bc, gid / (gid * mdl.gmean.cpu()).sum(-1, keepdim=True))
    e5a = float((pm - Bc.unsqueeze(-1) * mdl.gmean.cpu()).abs().max())
    A4, _, _ = T6.subbin_design(rung, 4)
    Wt = np.full((1, 1, 1, 16, 2), 1, np.uint8); St = np.zeros((1, 1, 1, 16, 3, 2), np.float32); St[..., 0] = rng.random((1, 1, 1, 16, 3))
    mm, cnt = DD.moments(Wt, St, A4)
    e5b = float(np.abs(mm.sum(-1) - St.sum(-1).sum(3) / 2 / 16).max())
    out['D5_moments'] = entry(e5a <= 1e-5 and e5b <= 1e-6, model_identity_err=e5a, data_partition_err=e5b)
    return out


def main(mode, root):
    root = Path(root); d = root / 'tests'; d.mkdir(parents=True, exist_ok=True)
    res = {'A': tA, 'D': tD}[mode](root)
    res = {'tests': res, 'all_pass': all(v['pass'] for v in res.values())}
    C.jd(res, d / f'tests116_{mode}.json')
    print(json.dumps({k: v['pass'] for k, v in res['tests'].items()}), 'ALL', res['all_pass'], flush=True)
    if not res['all_pass']:
        sys.stdout.flush(); os._exit(1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
    sys.stdout.flush(); os._exit(0)
