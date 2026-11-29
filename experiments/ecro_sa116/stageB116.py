"""WL116 Stage B - physical compressibility and mechanical representation selection (SELECTION only; protocol stage_B).

  python stageB116.py probes  ROOT     joint construction J under 2 independent probe lights for each PROBE_KEYS geometry
  python stageB116.py streams ROOT     readout of every ladder rung CMP_<rung> (compact oracle: CAR blend x fitted modulation) on every
                                       SELECTION view (WL114 reference seeds; PC4 / CAR / CARA8 come from the Stage A streams)
  python stageB116.py tensor  ROOT     table-level analyses -> analysis/stageB_tensor.json (spectra, separability, position / geometry /
                                       source dependence, bin-row breakdown, per-rung tensor errors and the s5 source-transfer test)
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import stageA116 as SA  # noqa: E402
import candidate115 as CA  # noqa: E402

T, PT = T6.T, T6.PT
A2 = T6.A2
NB = T6.NB
SPP = C.dv(4096, 64)
LUMW = np.array([0.2126, 0.7152, 0.0722])


def probe_geoms():
    G = {k: (dg, g, l) for k, dg, g, l in SA.geoms()}
    out = []
    for i, key in enumerate(C.PROBE_KEYS):
        dg, g, l = G[key]
        out.append((i, key, dg, g, l, C.probe_lights(g, 2, i)))
    return out


def probes(root):
    for i, key, dg, g, l, pls in probe_geoms():
        ctx = None
        for k, pl in enumerate(pls):
            d = root / 'stageB' / 'probeJ' / f'{dg}_L{k + 1}'
            if (d / 'DONE').exists():
                continue
            ctx = ctx or T6.Ctx116(g, 'C')
            meta = SA.construct_geometry(ctx, PT.Lights(pl), C.SEED_J_PROBE + 100 * i + 10 * k + C.SO, d,
                                         {'key': key, 'digest': dg, 'probe_light': k + 1, 'light': pl})
            print('PROBEJ', key, k + 1, round(meta['seconds'], 1), flush=True)
        del ctx


# ---------------------------------------------------------------------------------------------------- compact oracle representations
def compact_reps(T4, Ft, rungs=None):
    """CMP_<rung> for the ladder: hat rungs as 'mod' (CAR blend x fitted modulation), pcs rungs as explicit 'pca' (CAR blend x
    sub-bin profile with the same (1 - w) + w P continuity form)."""
    pids, w4 = Ft['pids'], Ft['w4']
    T16 = Ft['J16_1'][:, :, :, 0, :]; T8 = Ft['J16_8']
    reps = {}
    for name in (rungs or T6.LADDER):
        g = T6.fit_modulation(T8, T16, name)
        kind, nz, np_ = T6.BASES[name]
        if kind == 'hat':
            reps[f'CMP_{name}'] = T6.mod_rep(T4, T16, w4[pids], pids, g, name)
        else:
            Ka = nz
            Pk = T6.modulated_subbins(g, name, 8)                                 # [P,256,NB,64,3] relative modulation at Ka = 8
            Pk = A2.pool_ang(Pk, 8, Ka) / float((8 // Ka) ** 2)                   # [P,256,NB,Ka^2,3]
            wc = T6.child_w(w4[pids])[:, :, None, None, None]
            base = T6.blend_fine(T4[pids], T16[:, :, :, None, :], w4[pids])          # [P,256,NB,1,3]
            fine = (base * ((1.0 - wc) + wc * Pk)).astype(np.float32)
            reps[f'CMP_{name}'] = T6.pca_rep(T4, fine, 16, Ka, pids)
    return reps


def streams(root, only=None):
    d = root / 'stageB' / 'streams'; d.mkdir(parents=True, exist_ok=True)
    V = SA.views()
    bykey = {}
    for tag, v in V.items():
        if only and not any(tag.startswith(o) for o in only):
            continue
        bykey.setdefault(v[0], []).append(tag)
    for key, tags in bykey.items():
        g, l, dg = V[tags[0]][2], V[tags[0]][3], V[tags[0]][1]
        todo = [(tag, j, s) for tag in tags for j, s in enumerate(V[tag][5]) if not (d / f'stream_{tag}_{j}.npz').exists()]
        if not todo:
            continue
        ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
        T4 = SA.dense_T4(dg); Ft = SA.fine_tables(root, dg)
        reps = compact_reps(T4, Ft)
        for tag, j, s in todo:
            cam = V[tag][4]
            t0 = time.perf_counter()
            img = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, reps, b=64, group=5)
            rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32)}
            rec.update({f'hl|{nm}': img[nm].astype(np.float32) for nm in reps})
            tmp = d / f'stream_{tag}_{j}.tmp.npz'
            np.savez_compressed(tmp, meta=json.dumps({'tag': tag, 'seed': s, 'spp': SPP, 'reps': list(reps), 'seconds': time.perf_counter() - t0}), **rec)
            os.replace(tmp, d / f'stream_{tag}_{j}.npz')
            print('STREAMB', tag, j, round(time.perf_counter() - t0, 1), flush=True)
        del ctx, reps, Ft
        import gc; gc.collect(); T.dr.flush_malloc_cache()             # execution fix: release Dr.Jit memory between geometries (VRAM)


# ---------------------------------------------------------------------------------------------------- table-level analyses
def lum(x):
    return x @ LUMW


def qw_rel_l1(pred, truth, q):
    """query-weighted relative L1 of luminance tables (already luminance, or RGB in the last axis) with weights q of the same shape."""
    a = lum(pred) if pred.shape[-1] == 3 and pred.ndim == q.ndim + 1 else pred
    b = lum(truth) if truth.shape[-1] == 3 and truth.ndim == q.ndim + 1 else truth
    return float((q * np.abs(a - b)).sum() / max((q * np.abs(b)).sum(), 1e-30))


def ka4(x8):
    """pool a Ka = 8 sub-bin table (means) to Ka = 4 means."""
    return A2.pool_ang(x8, 8, 4) / 4.0


def q8_from_q4(q4):
    """Ka = 4 query weights spread uniformly over their 2 x 2 Ka = 8 sub-bins: [P,256,NB,16] -> [P,256,NB,64]."""
    P_, K2, nb, _ = q4.shape
    q = q4.reshape(P_, K2, nb, 4, 1, 4, 1) / 4.0
    return np.broadcast_to(q, (P_, K2, nb, 4, 2, 4, 2)).reshape(P_, K2, nb, 64).astype(np.float32)


def capture_weights(root, tag):
    with np.load(root / 'stageA' / 'capture' / f'capj_{tag}.npz') as z:
        return z['n'].astype(np.float64), z['pids']


def tables_light(root, dg, sub, parity=None):
    d = SA.jdir(root, dg, sub)
    W, Sm, meta = SA.load_j(d)
    w, L = T6.jsums(np.asarray(W), np.asarray(Sm), parity)
    T8 = T6.tables_ka(w, L, 16, 8, 8); T1 = T6.tables_ka(w, L, 16, 1, 8)[:, :, :, 0, :]
    return {'T8': T8, 'T1': T1, 'L8': lum(T8).astype(np.float32), 'w4': np.load(d / 'w4.npy'), 'pids': np.asarray(meta['pids'], np.int64)}


def rung_error(g, name, T1, L8, q8):
    """query-weighted relative L1 (Ka = 8 sub-bins, luminance) of the child-level modulated table T1 x M vs the truth L8."""
    M = T6.modulated_subbins(g, name, 8)                                      # [P,256,NB,64,3]
    pred = (M * (T1 * LUMW).astype(np.float32)[:, :, :, None, :]).sum(-1)     # luminance of T1_c M_c
    return qw_rel_l1(pred, L8, q8)


def tensor(root):
    an = root / 'analysis'; an.mkdir(parents=True, exist_ok=True)
    G = {k: (dg, g, l) for k, dg, g, l in SA.geoms()}
    capkey = {SA.views()[t][0]: t for t in C.CAPTURE_VIEWS}
    out = {'spectra': {}, 'separability': {}, 'position': {}, 'rows': {}, 'rung_errors': {}, 's5': {}, 'source_dependence': {}, 'geometry_dependence': {}}
    for i, key, dg, g, l, pls in probe_geoms():
        tag = capkey[key]
        if not ((root / 'stageA' / 'capture' / f'capj_{tag}.npz').exists() and all((root / 'stageB' / 'probeJ' / f'{dg}_L{k + 1}' / 'DONE').exists() for k in range(len(pls)))):
            print('TENSOR skip (inputs missing)', key, flush=True)
            continue
        q4, qp = capture_weights(root, tag)
        L0 = tables_light(root, dg, 'stageA/conJ')
        assert np.array_equal(qp, L0['pids'])
        h0 = tables_light(root, dg, 'stageA/conJ', 0); h1 = tables_light(root, dg, 'stageA/conJ', 1)
        P_ = len(L0['pids']); sph = L0['pids'] >= 1238; wmax = L0['w4'][L0['pids']].max(1)
        # spectra of [children x (bin, sub-bin)] luminance per patch
        sp = []
        for p in range(P_):
            X = lum(L0['T8'][p]).reshape(256, -1)
            s = np.linalg.svd(X, compute_uv=False); e = np.sqrt(np.maximum(1 - np.cumsum(s ** 2) / max((s ** 2).sum(), 1e-30), 0))
            rk = {f'rank_for_{int(t * 100)}pct': int(np.argmax(e <= t) + 1) if (e <= t).any() else 256 for t in (0.01, 0.02, 0.05)}
            sp.append(dict(rk, sphere=bool(sph[p]), contact=bool(wmax[p] >= 0.5), queries=float(q4[p].sum())))
        out['spectra'][key] = sp
        # within-bin separability (8 x 8 fz x fp) and bin-row breakdown, query-weighted (Ka = 4 weights broadcast to Ka = 8)
        q8 = q8_from_q4(q4)
        prof = L0['L8'] / np.maximum(lum(L0['T1'])[..., None], 1e-30)
        M = prof.reshape(*prof.shape[:3], 8, 8)
        s = np.linalg.svd(M, compute_uv=False)
        r1 = s[..., 0] ** 2 / np.maximum((s ** 2).sum(-1), 1e-30)
        qcb = q4.sum(-1)
        out['separability'][key] = {'rank1_energy_query_weighted': float((r1 * qcb).sum() / max(qcb.sum(), 1)),
                                    'fz_profile_query_weighted': [float(x) for x in (M.mean(-1) * qcb[..., None]).sum((0, 1, 2)) / max(qcb.sum(), 1)],
                                    'fp_profile_query_weighted': [float(x) for x in (M.mean(-2) * qcb[..., None]).sum((0, 1, 2)) / max(qcb.sum(), 1)]}
        rows = np.arange(NB) // 16
        dev = np.abs(prof - 1)
        out['rows'][key] = {cls: [float((dev[sel][:, :, rows == r] * q8[sel][:, :, rows == r]).sum() / max(q8[sel][:, :, rows == r].sum(), 1))
                                  for r in range(4)] for cls, sel in (('sphere', sph), ('floor', ~sph))}
        # position: child profile vs its parent-cell (4 x 4) mean profile
        cm = CA.child_index_maps()
        par = np.zeros_like(prof)
        for c in range(16):
            par[:, cm[c]] = prof[:, cm[c]].mean(1, keepdims=True)
        out['position'][key] = {'child_vs_parent_profile_rel_l1_qw': float((np.abs(prof - par) * q8).sum() / max((prof * q8).sum(), 1e-30)),
                                'noise_half_profiles_rel_l1_qw': float(0.5 * (np.abs(h0['L8'] / np.maximum(lum(h0['T1'])[..., None], 1e-30) -
                                                                                     h1['L8'] / np.maximum(lum(h1['T1'])[..., None], 1e-30)) * q8).sum() /
                                                                       max((prof * q8).sum(), 1e-30))}
        # rung errors (same light) and s5 transfer
        e_noise = 0.5 * qw_rel_l1(h0['L8'], h1['L8'], q8)
        re = {}
        G0 = {name: T6.fit_modulation(L0['T8'], L0['T1'], name) for name in T6.LADDER}
        for name in T6.LADDER:
            re[name] = rung_error(G0[name], name, L0['T1'], L0['L8'], q8)
        re['CAR_no_modulation'] = qw_rel_l1(np.broadcast_to(lum(L0['T1'])[..., None], L0['L8'].shape), L0['L8'], q8)
        re['truth_half_noise'] = e_noise
        out['rung_errors'][key] = re
        s5 = {}; sd = {}
        for k in range(len(pls)):
            dk = root / 'stageB' / 'probeJ' / f'{dg}_L{k + 1}'
            W, Sm, meta = SA.load_j(dk)
            assert np.array_equal(np.asarray(meta['pids']), L0['pids']), 'probe support differs'
            wk, Lsum = T6.jsums(np.asarray(W), np.asarray(Sm))
            T8k = T6.tables_ka(wk, Lsum, 16, 8, 8); T1k = T6.tables_ka(wk, Lsum, 16, 1, 8)[:, :, :, 0, :]; L8k = lum(T8k).astype(np.float32)
            del wk, Lsum
            wa, La = T6.jsums(np.asarray(W), np.asarray(Sm), 0); La8 = lum(T6.tables_ka(wa, La, 16, 8, 8)); del wa, La
            wb, Lb = T6.jsums(np.asarray(W), np.asarray(Sm), 1); Lb8 = lum(T6.tables_ka(wb, Lb, 16, 8, 8)); del wb, Lb
            en = 0.5 * qw_rel_l1(La8, Lb8, q8); del La8, Lb8
            pk = L8k / np.maximum(lum(T1k)[..., None], 1e-30)
            sd[f'L{k + 1}'] = {'profile_rel_l1_vs_fixture_light_qw': float((np.abs(pk - prof) * q8).sum() / max((prof * q8).sum(), 1e-30)),
                               'profile_half_noise_qw': out['position'][key]['noise_half_profiles_rel_l1_qw']}
            per = {}
            for name in T6.LADDER:
                gk = T6.fit_modulation(T8k, T1k, name)
                e_same = rung_error(gk, name, T1k, L8k, q8)
                e_trans = rung_error(G0[name], name, T1k, L8k, q8)
                per[name] = {'e_same': e_same, 'e_trans': e_trans, 'e_noise': en, 'ratio': e_trans / max(e_same, en, 1e-30)}
            s5[f'L{k + 1}'] = per
            del W, Sm, T8k, T1k, L8k
        out['s5'][key] = s5; out['source_dependence'][key] = sd
        print('TENSOR', key, {n: round(re[n], 4) for n in re}, flush=True)
        del L0, h0, h1, G0
    # geometry dependence: SEQ_A states (support patches in common), fixture-light profiles, uniform weights over common slots
    sq = C.C115.sequences()['SEQ_A_lift']
    dgs = [C.gdigest(gs) for gs in sq['states']]
    base = None
    for t, dgt in enumerate(dgs):
        d = SA.jdir(root, dgt)
        if not (d / 'DONE').exists():
            continue
        Lt = tables_light(root, dgt, 'stageA/conJ')
        pr = Lt['L8'] / np.maximum(lum(Lt['T1'])[..., None], 1e-30)
        if base is None:
            base = (Lt['pids'], pr, t)
            continue
        common = np.intersect1d(base[0], Lt['pids'])
        ia = np.searchsorted(base[0], common); ib = np.searchsorted(Lt['pids'], common)
        out['geometry_dependence'][f'SEQ_A_state{base[2]}_vs_{t}'] = {'gap_m': float(sq['states'][t]['S']['c'][2] - C.R_SPHERE), 'patches_common': int(len(common)),
                                                                        'profile_rel_l1': float(np.abs(pr[ib] - base[1][ia]).mean() / max(np.abs(base[1][ia]).mean(), 1e-30))}
    C.jd(out, an / 'stageB_tensor.json')
    print('TENSOR DONE', flush=True)


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    if cmd == 'streams':
        streams(Path(root), rest or None)
    else:
        {'probes': probes, 'tensor': tensor}[cmd](Path(root))
    sys.stdout.flush(); os._exit(0)
