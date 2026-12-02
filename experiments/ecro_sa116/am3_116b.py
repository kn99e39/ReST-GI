"""WL116B Amendment 3 (the owner's brief 'WL116B Amendment 1 - Evidence-efficient Execution and Representation-neutral Oracle
Qualification', received after Amendments 1 and 2 were in force; protocol/sa116b_amendment3.json). Experiment-local; it never writes
the formal Stage B outputs (analysis/stageB_tensor.json, stageB_metrics.json, stageB_decision.json).

  python am3_116b.py inventory ROOT   Stage 0 evidence inventory -> analysis/am3/inventory.json (sha256 / size of every evidence file,
                                      per-geometry levels, pieces, seeds, construction seconds, P1-P3 status per view)
  python am3_116b.py splithalf ROOT   Stage 1A exploratory table-level split-half diagnostic -> analysis/am3/splithalf.json
  python am3_116b.py s5early ROOT     Stage 1B exploratory source transfer on the predeclared probe lights -> analysis/am3/s5_early.json
  python am3_116b.py early ROOT       Stage 1A formal-quantity s1-s4 per rung (original analyzeB116 formulas on the Stage A + Stage B
                                      streams) and the predeclared Stage 1C outcome -> analysis/am3/early_s14.json, early_decision.json
"""
import hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115')); sys.path.insert(0, str(HERE.parent / 'ecro_sss113'))
sys.path.insert(0, str(HERE.parent / 'ecro_fd114'))
import common116 as C  # noqa: E402
import stageA116 as SA  # noqa: E402
import tracer116 as T6  # noqa: E402
import stageB116 as SB  # noqa: E402

LUMW = SB.LUMW
CMP = tuple(f'CMP_{r}' for r in T6.LADDER)
# Stage 1B: exactly the probe lights that were complete or in flight when the amendment was received (2026-12-02 ~20:45 KST); they were
# not chosen by any CARM result (main walked the probe list forward, the Amendment 2 worker backward).
S5_EARLY_LIGHTS = (('F0', 1), ('F0', 2), ('SEQ_C_independent_1', 2))
# Stage 1C (predeclared before any CARM / CMP quantity was computed)
S5_LIMIT = 1.25            # original s5 limit (median ratio)
S5_MATERIAL = 2.0          # early falsification needs a material transfer failure: median available ratio >= 2.0 for every s1-s4 rung
PROFILE_SRC_FACTOR = 2.0   # ... and a source-dependent within-bin profile: change vs the fixture light > 2 x its half-noise at every light
MECH_MIN_GEOMS = 5         # gate failure of every rung needs a table-level mechanism at >= 5 of the 8 captured geometries


def out_dir(root):
    d = Path(root) / 'analysis' / 'am3'; d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------- Stage 0: inventory
def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def inventory(root):
    root = Path(root); t0 = time.time()
    files = {}
    for sub in ('stageA', 'stageB/probeJ', 'refs', 'analysis', 'tests', 'stage0', 'stageD', 'stageC'):
        base = root / sub
        if not base.exists():
            continue
        for dp, dns, fns in os.walk(base, followlinks=False):
            dns[:] = [x for x in dns if not x.endswith('.lock') and x != 'am3']
            for fn in fns:
                p = Path(dp) / fn
                rel = p.relative_to(root).as_posix()
                if p.is_symlink():
                    files[rel] = {'symlink': os.readlink(p)}
                    continue
                st = p.stat()
                files[rel] = {'bytes': st.st_size, 'mtime': st.st_mtime, 'sha256': sha256(p)}
    for dp in (root / 'stageA' / 'conJ', root / 'stageA' / 'streams'):        # link trees: record the directory links
        if dp.exists():
            for x in dp.iterdir():
                if x.is_symlink():
                    files[x.relative_to(root).as_posix()] = {'symlink': os.readlink(x)}
    geo = {}
    lv = json.loads((root / 'analysis' / 'levels.json').read_text())
    for key, dg, g, l in SA.geoms():
        rec = {'digest': dg, 'final_level': lv.get(key, {}).get('N'), 'levels': {}}
        for sub in ('stageA/conJ_n2048', 'stageA/conJ_n4096'):
            d = root / sub / dg
            if (d / 'DONE').exists():
                m = json.loads((d / 'meta.json').read_text())
                rec['levels'][sub.split('_n')[-1]] = {
                    'n': m.get('n'), 'support_patches': m.get('support_patches'), 'support_cells': m.get('support_cells'),
                    'pieces': [{k: p.get(k) for k in ('source', 'family', 'm', 'n', 'seed', 'chunk', 'b', 'seconds')} for p in m.get('pieces', [])],
                    'piece_seconds_total': float(sum(p.get('seconds', 0) or 0 for p in m.get('pieces', [])))}
        rec['views'] = [t for t, v in SA.views().items() if v[1] == dg]
        geo[key] = rec
    prec = {}
    for nm in ('precision_a1_n2048', 'precision_a2_n2048', 'precision_a2_n4096'):
        p = root / 'analysis' / f'{nm}.json'
        if p.exists():
            d = json.loads(p.read_text())
            prec[nm] = {'N': d['N'], 'PRECISION_QUALIFIED': d['PRECISION_QUALIFIED'], 'failing_keys': d['failing_keys'],
                        'views': {t: {'contact_valid': v.get('contact_valid'),
                                      **{a: {k: v[a][k] for k in ('P1', 'P2', 'P3', 'qualified', 'P1_sil_noise_rmse', 'P1_limit_half',
                                                                    'P2_window_noise_sd_p99', 'P3_max_half_bias_diff') if k in v[a]}
                                         for a in ('J16_8', 'CARA8') if a in v}} for t, v in d['views'].items()}}
    probes = {}
    for d in sorted((root / 'stageB' / 'probeJ').iterdir()):
        if d.is_dir() and not d.name.endswith('.lock') and (d / 'DONE').exists():
            m = json.loads((d / 'meta.json').read_text())
            probes[d.name] = {k: m.get(k) for k in ('key', 'digest', 'probe_light', 'n', 'seed', 'seconds', 'con_b', 'chunk', 'execution')}
    locks = sorted(x.name for x in (root / 'stageB' / 'probeJ').iterdir() if x.name.endswith('.lock'))
    out = {'root': str(root), 'time': time.strftime('%F %T'), 'files': files, 'n_files': len(files),
           'bytes_total': int(sum(v.get('bytes', 0) for v in files.values())), 'geometries': geo, 'precision': prec,
           'stageB_probes_done': probes, 'stageB_probe_locks_at_inventory': locks,
           'protocol_sha256': {p.name: sha256(p) for p in sorted((HERE / 'protocol').glob('*.json'))},
           'seconds': time.time() - t0}
    C.jd(out, out_dir(root) / 'inventory.json')
    print('INVENTORY', out['n_files'], 'files', round(out['bytes_total'] / 2 ** 30, 2), 'GiB', round(out['seconds'], 1), 's', flush=True)


# ---------------------------------------------------------------------------------------------------- tables
def halves_and_pooled(root, dg, sub='stageA/conJ'):
    W, Sm, meta = SA.load_j(SA.jdir(root, dg, sub))
    out = []
    for par in (0, 1, None):
        w, L = T6.jsums(np.asarray(W), np.asarray(Sm), par)
        T8 = T6.tables_ka(w, L, 16, 8, 8); T1 = T6.tables_ka(w, L, 16, 1, 8)[:, :, :, 0, :]
        out.append({'T8': T8.astype(np.float32), 'T1': T1.astype(np.float32), 'L8': SB.lum(T8).astype(np.float32)})
        del w, L, T8, T1
    return out, meta


def pred_lum(g, name, T1):
    M = T6.modulated_subbins(g, name, 8)
    return (M * (T1 * LUMW).astype(np.float32)[:, :, :, None, :]).sum(-1)


def qw(pred, truth, q):
    return float((q * np.abs(pred - truth)).sum() / max((q * np.abs(truth)).sum(), 1e-30))


def bound_fraction(T8, T1, name):
    """fraction of fitted coefficients (slots with T1 > 0) held at the g >= 0 bound, and the query-free relative change of the
    least-squares modulation caused by the projection (fitting / numerical error indicator)."""
    A, _, _ = T6.subbin_design(name, 8)
    pinv = np.linalg.pinv(A).astype(np.float32)
    ok = T1 > 0
    prof = np.where(ok[..., None, :], T8 / np.where(ok, T1, 1.0)[..., None, :], 1.0).astype(np.float32)
    sh = prof.shape
    g = (np.swapaxes(prof, -1, -2).reshape(-1, sh[3]) @ pinv.T).reshape(sh[0], sh[1], sh[2], 3, -1)
    okc = np.broadcast_to(ok[..., None], g.shape)
    neg = (g < 0) & okc
    gp = np.maximum(g, 0)
    dm = np.abs((gp - g).reshape(-1, g.shape[-1]) @ A.T.astype(np.float32)).sum()
    mm = np.abs(g.reshape(-1, g.shape[-1]) @ A.T.astype(np.float32)).sum()
    return float(neg.sum() / max(okc.sum(), 1)), float(dm / max(mm, 1e-30))


# ---------------------------------------------------------------------------------------------------- Stage 1A: split-half (exploratory)
def splithalf(root):
    """Per SELECTION geometry at its final level: CARM fitted on one parity half evaluated against the other half (both directions),
    with the explicit Ka = 8 table and the unmodulated CAR child mean as controls fitted on the same half. Query weights (capture view)
    on the 8 captured geometries; uniform weights over every support slot on all 11 geometries (secondary)."""
    root = Path(root); V = SA.views(); out = {}
    capt = {V[t][0]: t for t in C.CAPTURE_VIEWS}
    for key, dg, g, l in SA.geoms():
        t0 = time.time()
        H, meta = halves_and_pooled(root, dg)
        P_ = H[2]['L8'].shape[0]
        weights = {'uniform': np.ones_like(H[2]['L8'])}
        if key in capt:
            q4, qp = SB.capture_weights(root, capt[key])
            assert np.array_equal(qp, np.asarray(meta['pids'], np.int64)), 'capture support differs'
            weights['query'] = SB.q8_from_q4(q4).astype(np.float32)
        rec = {'digest': dg, 'N': meta.get('n'), 'patches': int(P_), 'capture_view': capt.get(key)}
        car = [np.broadcast_to(SB.lum(h['T1'])[..., None], h['L8'].shape) for h in H]
        for wn, q in weights.items():
            rec[wn] = {'truth_half_noise': 0.5 * qw(H[0]['L8'], H[1]['L8'], q),
                       'explicit_Ka8_cross': 0.5 * (qw(H[0]['L8'], H[1]['L8'], q) + qw(H[1]['L8'], H[0]['L8'], q)),
                       'CAR_nomod_cross': 0.5 * (qw(car[0], H[1]['L8'], q) + qw(car[1], H[0]['L8'], q)),
                       'CAR_nomod_pooled_same': qw(car[2], H[2]['L8'], q), 'rungs': {}}
        del car
        for name in T6.LADDER:
            G = [T6.fit_modulation(h['T8'], h['T1'], name) for h in H]
            full = [pred_lum(G[a], name, H[a]['T1']) for a in (0, 1)]
            shape = [pred_lum(G[a], name, H[1 - a]['T1']) for a in (0, 1)]
            pooled = pred_lum(G[2], name, H[2]['T1'])
            for wn, q in weights.items():
                rr = {'cross': 0.5 * (qw(full[0], H[1]['L8'], q) + qw(full[1], H[0]['L8'], q)),
                      'shape_cross': 0.5 * (qw(shape[0], H[1]['L8'], q) + qw(shape[1], H[0]['L8'], q)),
                      'half_same': 0.5 * (qw(full[0], H[0]['L8'], q) + qw(full[1], H[1]['L8'], q)),
                      'pooled_same': qw(pooled, H[2]['L8'], q)}
                rr['excess_over_explicit_cross'] = rr['cross'] - rec[wn]['explicit_Ka8_cross']
                rec[wn]['rungs'][name] = rr
            rec.setdefault('fit', {})[name] = dict(zip(('bound_fraction', 'projection_rel_change'), bound_fraction(H[2]['T8'], H[2]['T1'], name)))
            del G, full, shape, pooled
        out[key] = rec
        print('SPLITHALF', key, round(time.time() - t0, 1), 's', {wn: {n: round(rec[wn]['rungs'][n]['excess_over_explicit_cross'], 4)
                                                                     for n in ('hat2x1', 'hat3x3', 'pcs4')} for wn in weights}, flush=True)
        del H
    C.jd(out, out_dir(root) / 'splithalf.json')
    print('SPLITHALF DONE', flush=True)


# ---------------------------------------------------------------------------------------------------- Stage 1B: s5 on the early lights
def s5early(root):
    """The original s5 quantities (stageB116.tensor formulas: e_same, e_trans, e_noise, ratio per rung; within-bin profile source
    dependence vs its half-noise) on the predeclared early probe lights only."""
    root = Path(root); out = {}
    probe = {key: (i, dg) for i, key, dg, g, l, pls in SB.probe_geoms()}
    capkey = {SA.views()[t][0]: t for t in C.CAPTURE_VIEWS}
    for key in sorted({k for k, _ in S5_EARLY_LIGHTS}):
        i, dg = probe[key]
        q4, qp = SB.capture_weights(root, capkey[key]); q8 = SB.q8_from_q4(q4)
        L0 = SB.tables_light(root, dg, 'stageA/conJ')
        assert np.array_equal(qp, L0['pids'])
        h0 = SB.tables_light(root, dg, 'stageA/conJ', 0); h1 = SB.tables_light(root, dg, 'stageA/conJ', 1)
        prof = L0['L8'] / np.maximum(SB.lum(L0['T1'])[..., None], 1e-30)
        noise_prof = float(0.5 * (np.abs(h0['L8'] / np.maximum(SB.lum(h0['T1'])[..., None], 1e-30) -
                                         h1['L8'] / np.maximum(SB.lum(h1['T1'])[..., None], 1e-30)) * q8).sum() / max((prof * q8).sum(), 1e-30))
        G0 = {name: T6.fit_modulation(L0['T8'], L0['T1'], name) for name in T6.LADDER}
        rec = {'digest': dg, 'fixture_N': json.loads((SA.jdir(root, dg) / 'meta.json').read_text()).get('n'),
               'profile_half_noise_qw': noise_prof, 'lights': {}}
        del h0, h1
        for k in sorted(L for kk, L in S5_EARLY_LIGHTS if kk == key):
            dk = root / 'stageB' / 'probeJ' / f'{dg}_L{k}'
            if not (dk / 'DONE').exists():
                rec['lights'][f'L{k}'] = None
                print('S5EARLY missing', key, k, flush=True)
                continue
            W, Sm, meta = SA.load_j(dk)
            assert np.array_equal(np.asarray(meta['pids']), L0['pids']), 'probe support differs'
            wk, Ls = T6.jsums(np.asarray(W), np.asarray(Sm))
            T8k = T6.tables_ka(wk, Ls, 16, 8, 8); T1k = T6.tables_ka(wk, Ls, 16, 1, 8)[:, :, :, 0, :]; L8k = SB.lum(T8k).astype(np.float32)
            del wk, Ls
            wa, La = T6.jsums(np.asarray(W), np.asarray(Sm), 0); La8 = SB.lum(T6.tables_ka(wa, La, 16, 8, 8)); del wa, La
            wb, Lb = T6.jsums(np.asarray(W), np.asarray(Sm), 1); Lb8 = SB.lum(T6.tables_ka(wb, Lb, 16, 8, 8)); del wb, Lb
            en = 0.5 * SB.qw_rel_l1(La8, Lb8, q8); del La8, Lb8
            pk = L8k / np.maximum(SB.lum(T1k)[..., None], 1e-30)
            per = {}
            for name in T6.LADDER:
                gk = T6.fit_modulation(T8k, T1k, name)
                e_same = SB.rung_error(gk, name, T1k, L8k, q8)
                e_trans = SB.rung_error(G0[name], name, T1k, L8k, q8)
                per[name] = {'e_same': e_same, 'e_trans': e_trans, 'e_noise': en, 'ratio': e_trans / max(e_same, en, 1e-30)}
            rec['lights'][f'L{k}'] = {'n': meta.get('n'), 'con_b': meta.get('con_b', 16), 'seed': meta.get('seed'),
                                      'profile_rel_l1_vs_fixture_light_qw': float((np.abs(pk - prof) * q8).sum() / max((prof * q8).sum(), 1e-30)),
                                      'rungs': per}
            print('S5EARLY', key, k, {n: round(per[n]['ratio'], 3) for n in per}, flush=True)
            del W, Sm, T8k, T1k, L8k
        out[key] = rec
        del L0, G0
    C.jd(out, out_dir(root) / 's5_early.json')
    print('S5EARLY DONE', flush=True)


# ---------------------------------------------------------------------------------------------------- Stage 1A formal quantities + 1C
def early(root):
    import analyzeA116 as AA
    root = Path(root); od = out_dir(root)
    V = SA.views(); rows = {}
    dirs = [root / 'stageA' / 'streams', root / 'stageB' / 'streams']
    missing = []
    for tag, (key, dg, g, l, cam, seeds) in V.items():
        if not all((dd / f'stream_{tag}_1.npz').exists() for dd in dirs):
            missing.append(tag)
            continue
        r = AA.view_metrics(root, tag, {'g': g, 'l': l, 'cls': 'SELECTION', 'key': key}, dirs, ('PC4', 'CAR', 'CARA8', 'J16_8') + CMP)
        r['key'] = key
        rows[tag] = r
    assert not missing, f'Stage B streams missing for {missing}'
    C.jd(rows, od / 'early_s14_metrics.json')
    R = list(rows.values())
    S = {a: AA.summary(R, a) for a in ('PC4', 'CAR', 'CARA8', 'J16_8') + CMP}
    seqs = {k: v for k, v in C.C115.sequences().items() if k in C.SELECTION_SEQ}
    track = AA.tracking(rows, seqs, ('CARA8',) + CMP)
    ref = S['CARA8']; n = ref['n']
    rule = {}
    for rung in T6.LADDER:
        s = S[f'CMP_{rung}']
        r = {'s1': s['all_pass'] >= ref['all_pass'] - max(2, math.ceil(0.05 * n)),
             's2': s['R1L_failing_total'] <= 1.25 * ref['R1L_failing_total'] + 50,
             's3': abs(s['near_bias_mean'] - ref['near_bias_mean']) <= 0.005,
             's4': AA.r7_all(track, f'CMP_{rung}')}
        rule[rung] = dict({k: bool(v) for k, v in r.items()}, all_pass=s['all_pass'], R1L=s['R1L_failing_total'], near_bias=s['near_bias_mean'],
                          J=T6.nbasis(rung))
    R14 = [r for r in T6.LADDER if all(rule[r][k] for k in ('s1', 's2', 's3', 's4'))]
    C.jd({'n_contact_valid': n, 'summary': S, 'tracking_R7': track, 'rule_s1_s4': rule, 'R14': R14, 'reference_CARA8': ref}, od / 'early_s14.json')
    # ---- Stage 1C (predeclared)
    sh = json.loads((od / 'splithalf.json').read_text()) if (od / 'splithalf.json').exists() else None
    s5 = json.loads((od / 's5_early.json').read_text()) if (od / 's5_early.json').exists() else None
    dec = {'R14': R14, 'formal_quantities': 'original analyzeB116 s1-s4 formulas on all contact-valid SELECTION views (complete set)'}
    if not R14:
        mech = {}
        if sh:
            for rung in T6.LADDER:
                pos = [k for k, v in sh.items() if 'query' in v and v['query']['rungs'][rung]['excess_over_explicit_cross'] > 0]
                mech[rung] = {'geometries_with_positive_excess': pos, 'n': len(pos)}
        dec['mechanism'] = mech
        ok = bool(sh) and all(mech[r]['n'] >= MECH_MIN_GEOMS for r in T6.LADDER)
        dec['OUTCOME'] = 'EARLY_FALSIFICATION_SUPPORTED' if ok else 'EARLY_DIAGNOSTIC_INCONCLUSIVE'
        dec['formal_consequence'] = ('no ladder rung satisfies s1-s4, so no rung can satisfy s1-s5: the original Stage B rule gives '
                                     'STOP_COMPRESSION_INADEQUATE whatever s5 is (s5 NOT_RUN, logically non-decisive)')
    else:
        if not s5:
            dec['OUTCOME'] = 'PENDING_S5_EARLY'
        else:
            avail = {}
            for rung in R14:
                rat, src = [], []
                for key, L in S5_EARLY_LIGHTS:
                    x = s5.get(key, {}).get('lights', {}).get(f'L{L}')
                    if x:
                        rat.append(x['rungs'][rung]['ratio'])
                        src.append(x['profile_rel_l1_vs_fixture_light_qw'] > PROFILE_SRC_FACTOR * s5[key]['profile_half_noise_qw'])
                avail[rung] = {'ratios': rat, 'median': float(np.median(rat)) if rat else None, 'profile_source_dependent': src,
                               'geometries': sorted({k for k, L in S5_EARLY_LIGHTS if s5.get(k, {}).get('lights', {}).get(f'L{L}')})}
            dec['s5_early'] = avail
            feas = [r for r in R14 if avail[r]['ratios'] and avail[r]['median'] <= S5_LIMIT]
            fals = all(avail[r]['ratios'] and min(avail[r]['ratios']) > S5_LIMIT and avail[r]['median'] >= S5_MATERIAL
                       and len(avail[r]['geometries']) >= 2 and all(avail[r]['profile_source_dependent']) for r in R14)
            dec['OUTCOME'] = ('EARLY_FEASIBILITY_SUPPORTED' if feas else 'EARLY_FALSIFICATION_SUPPORTED' if fals else 'EARLY_DIAGNOSTIC_INCONCLUSIVE')
            dec['feasible_rungs'] = feas
    dec['label'] = 'EXPLORATORY (WL116B Amendment 3 Stage 1C); not a formal Stage B selection; the original frozen rules remain the formal decision'
    C.jd(dec, od / 'early_decision.json')
    print('EARLY', json.dumps({'R14': R14, 'OUTCOME': dec['OUTCOME'], 'rule': {k: {kk: v[kk] for kk in ('s1', 's2', 's3', 's4', 'all_pass', 'R1L')}
                                                                             for k, v in rule.items()}}), flush=True)


if __name__ == '__main__':
    cmd, root = sys.argv[1:3]
    {'inventory': inventory, 'splithalf': splithalf, 's5early': s5early, 'early': early}[cmd](Path(root))
    sys.stdout.flush(); os._exit(0)
