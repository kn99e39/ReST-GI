"""WL114C Stage C / D (image) / E analysis: frozen criteria of protocol/wl114c.json.
  python analyze114c.py ROOT WL114A_PRIMARY_ROOT
ROOT holds eval/ (eval114c renders + eval_meta.json), server/ (<RECIPE>/<D6|F>_<seed>/training.json, gate_<RECIPE>.json), dark.json
(dark114c), prep/data_manifest.json. Writes ROOT/analysis/wl114c_metrics.json and wl114c_maps.npz.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import analyze114a as A  # noqa: E402  (metrics102 definitions, unchanged)

SEEDS = (10202, 10203, 10208)
PATCH = (slice(94, 116), slice(317, 327))          # known platform direct-light wall patch (rows 94-115, cols 317-326)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def h1(rA, rB, bB, lA, lB, colA, colB):
    crit = {'rmse_B_le_half_A': bool(rB <= 0.5 * rA), 'abs_bias_B_le_5pct': bool(abs(bB) <= 0.05), 'learned_B_le_1p5_A_plus_0005': bool(lB <= 1.5 * lA + 0.005),
            'no_collapse': bool(not colA and not colB)}
    if not crit['no_collapse']:
        v = 'NOT EVALUABLE (collapse)'
    elif all(crit.values()):
        v = 'SUPPORTED'
    elif rB >= 0.9 * rA or abs(bB) >= 0.15 or lB >= 2 * lA + 0.01:
        v = 'NOT SUPPORTED'
    else:
        v = 'INCONCLUSIVE'
    return {'criteria': crit, 'gi_ldr_rmse_vs_ref65': {'A': rA, 'B': rB}, 'bias_B': bB, 'learned_ldr_rmse': {'A': lA, 'B': lB}, 'verdict': v}


def main(root, a_root):
    root, a_root = Path(root), Path(a_root); ev = root / 'eval'; an = root / 'analysis'; an.mkdir(parents=True, exist_ok=True)
    man = json.loads((root / 'prep' / 'data_manifest.json').read_text())
    oracle_ok = all(sha(a_root / 'eval' / n) == h for n, h in man['oracle'].items() if n.startswith('oracle_') and n.endswith('.npz') and 'spp512' in n)
    R65, R7 = np.load(A.REFD / 'static_V0.npz'), np.load(A.REFD / 'static_V0_d7.npz')
    mk = np.load(A.MASKS); masks = {k[5:]: mk[k] for k in mk.files if k.startswith('mask_') and mk[k].sum() >= 500}
    keep = np.ones(R65['gi'].shape[:2], bool); keep[PATCH] = False
    meta = json.loads((ev / 'eval_meta.json').read_text())
    est, noise, halves = {}, {}, {}
    for tag in [t for t in meta if not t.startswith('oracle_')]:
        hs = [np.load(ev / f'{tag}_spp512_h{i}.npz') for i in (0, 1)]
        g = [h['e2'] + h['hl'] for h in hs]; est[tag] = 0.5 * (g[0] + g[1]); halves[tag] = g
        noise[tag] = float(np.sqrt(((g[0] - g[1]) ** 2).mean()) / 2)
    res_src = {}
    for o in ('oracle_D6', 'oracle_F'):
        od = ev if (ev / f'{o}_spp512_h0.npz').exists() else a_root / 'eval'   # Amendment 1: re-rendered on the evaluation machine if present
        res_src[o] = str(od)
        hs = [np.load(od / f'{o}_spp512_h{i}.npz') for i in (0, 1)]
        g = [h['e2'] + h['hl'] for h in hs]; est[o] = 0.5 * (g[0] + g[1]); halves[o] = g; noise[o] = float(np.sqrt(((g[0] - g[1]) ** 2).mean()) / 2)
    q = a_root.parent / 'qual'
    a2 = np.load(q / 'a2_halves.npz'); est['phys_D6_local'] = 0.5 * (a2['e2_0'] + a2['h_0'] + a2['e2_1'] + a2['h_1'])
    dd = [np.load(q / f'deep96_h{i}.npz') for i in (0, 1)]
    est['phys_deep96_local'] = 0.5 * sum(sum(d[n] for n in ('e2', 'h', 'c7_12', 'c13_24', 'c25_48', 'c49_96') if n in d.files) for d in dd)
    op = {t: (lambda z: z['e2'] + z['hl'])(np.load(ev / f'{t}_spp4.npz')) for t in meta}
    refnoise = {n: {'hdr_rmse': float(np.sqrt(((z['gi_A'] - z['gi_B']) ** 2).mean()) / 2),
                    'ldr_rmse_A_vs_B_over_2': float(np.sqrt(((A.ldr(z['gi_A']) - A.ldr(z['gi_B'])) ** 2).mean()) / 2)} for n, z in (('Ref65', R65), ('Ref7', R7))}
    meta = {k: v for k, v in meta.items() if not k.startswith('oracle_')}
    res = {'oracle_readouts_hash_ok': oracle_ok, 'oracle_readout_source': res_src, 'reference_noise': refnoise, 'readout_noise_hdr_rmse': noise,
           'vs_Ref65': {k: A.score(v, R65['gi'], masks) for k, v in est.items()},
           'vs_Ref65_without_platform_patch': {k: A.metrics(v, R65['gi'], keep) for k, v in est.items()},
           'vs_Ref7': {k: A.metrics(v, R7['gi']) for k, v in est.items()},
           'operating_point_4spp_vs_Ref65': {k: A.metrics(v, R65['gi']) for k, v in op.items()},
           'learned_vs_own_oracle': {}, 'eval_meta': meta}
    depth_of = {}
    for t in meta:
        depth_of[t] = 'F' if (t.endswith('_B') or '_F_' in t) else 'D6'
        o = 'oracle_F' if depth_of[t] == 'F' else 'oracle_D6'
        res['learned_vs_own_oracle'][t] = A.metrics(est[t], est[o])
    # dark pixels (D3)
    lum = R65['gi'].mean(-1); pos = lum > 0; thr = np.quantile(lum[pos], 0.10); dark = pos & (lum <= thr)
    res['dark_pixels'] = {'count': int(dark.sum()), 'ref65_lum_threshold': float(thr), 'in_platform_patch': int((dark & ~keep).sum())}
    d3 = {}
    for t in meta:
        o = 'oracle_F' if depth_of[t] == 'F' else 'oracle_D6'
        e_or = est[t][dark] - est[o][dark]; e_ref = est[t][dark] - R65['gi'][dark]
        rn = float(np.abs(halves[t][0][dark] - halves[t][1][dark]).mean() / 2)
        d3[t] = {'signed_mean_vs_own_oracle': float(e_or.mean()), 'own_oracle_dark_mean': float(est[o][dark].mean()),
                 'signed_rel_vs_own_oracle': float(e_or.mean() / est[o][dark].mean()), 'mae_vs_ref65': float(np.abs(e_ref).mean()),
                 'signed_mean_vs_ref65': float(e_ref.mean()), 'ref65_dark_mean': float(R65['gi'][dark].mean()), 'readout_noise_mae': rn}
    res['D3'] = d3
    # training / stability
    gates = {r: json.loads((root / 'server' / f'gate_{r}.json').read_text()) for r in ('VDEN', 'VLR') if (root / 'server' / f'gate_{r}.json').exists()}
    res['gates'] = {r: {'recipe_STABLE': g['recipe_STABLE'], 'matched_init': g['matched_init_within_pairs'],
                        'runs': {k: {kk: v.get(kk) for kk in ('stable', 'S1_finite', 'S2_not_collapsed', 'S3_no_transient_collapse', 'S4_no_dead_head',
                                                                'final_val_whole_rel_l1', 'min_pred_over_target', 'step_of_min', 'train_s', 'peak_mib', 'resumed_from_step')}
                                 for k, v in g['runs'].items()}} for r, g in gates.items()}
    if gates.get('VDEN', {}).get('recipe_STABLE'):
        rec, pairs = 'VDEN', list(SEEDS)
    elif gates.get('VLR', {}).get('recipe_STABLE'):
        rec, pairs = 'VLR', list(SEEDS)
    else:
        rec = 'VDEN'; g = gates.get('VDEN', {'runs': {}})
        pairs = [s for s in SEEDS if g['runs'].get(f'D6_{s}', {}).get('stable') and g['runs'].get(f'F_{s}', {}).get('stable')]
    res['comparison_recipe'] = rec; res['comparison_pairs'] = pairs
    dk = json.loads((root / 'dark.json').read_text()) if (root / 'dark.json').exists() else {'models': {}}
    hist = dk['models'].get('HIST_B'); hd3 = d3.get('HIST_B')
    s65 = res['vs_Ref65']; L = res['learned_vs_own_oracle']
    pair_v, repro, dark_acc = {}, {}, {}
    for s in SEEDS:
        tA, tB = f'{rec}_D6_{s}', f'{rec}_F_{s}'
        if tA not in est or tB not in est:
            continue
        g = gates.get(rec, {'runs': {}})['runs']
        pair_v[s] = h1(s65[tA]['full_frame']['ldr_rmse'], s65[tB]['full_frame']['ldr_rmse'], s65[tB]['full_frame']['bias_rel'],
                       L[tA]['ldr_rmse'], L[tB]['ldr_rmse'], not g.get(f'D6_{s}', {}).get('S2_not_collapsed', False), not g.get(f'F_{s}', {}).get('S2_not_collapsed', False))
        pair_v[s]['evaluable_pair'] = s in pairs
        repro[s] = {'ldr_rmse_vs_ref65': s65[tB]['full_frame']['ldr_rmse'], 'bias': s65[tB]['full_frame']['bias_rel'], 'learned': L[tB]['ldr_rmse']}
        repro[s]['ok'] = bool(repro[s]['ldr_rmse_vs_ref65'] <= 0.0200 and abs(repro[s]['bias']) <= 0.05 and repro[s]['learned'] <= 0.0060)
    for t in [t for t in meta if t.startswith(('VDEN_', 'VLR_'))]:
        m = dk['models'].get(t)
        if m is None:
            continue
        isB = depth_of[t] == 'F'
        sdl = m['probe']['categories']['SD']['pred_frac_of_total']; lp = m['probe']['categories']['LP']
        D1 = sdl <= 0.01 and (not isB or hist is None or sdl <= 2 * hist['probe']['categories']['SD']['pred_frac_of_total'] + 0.001)
        if isB and hist is not None:
            hl = hist['probe']['categories']['LP']
            D2 = abs(lp['bias_rel']) <= max(0.20, 1.25 * abs(hl['bias_rel'])) and lp['rel_l1'] <= 1.25 * hl['rel_l1'] + 0.02
        else:
            D2 = abs(lp['bias_rel']) <= 0.20
        x = d3[t]
        D3 = abs(x['signed_rel_vs_own_oracle']) <= 0.10 and (not isB or hd3 is None or x['mae_vs_ref65'] <= 1.25 * hd3['mae_vs_ref65'] + 2 * x['readout_noise_mae'])
        dark_acc[t] = {'D1': bool(D1), 'D2': bool(D2), 'D3': bool(D3), 'accept': bool(D1 and D2 and D3), 'SD_leak_probe': sdl,
                       'LP_bias_probe': lp['bias_rel'], 'LP_rel_l1_probe': lp['rel_l1'], 'D3_signed_rel_vs_oracle': x['signed_rel_vs_own_oracle'],
                       'D3_mae_vs_ref65': x['mae_vs_ref65']}
    ev_pairs = [s for s in pairs if s in pair_v]
    vs = [pair_v[s]['verdict'] for s in ev_pairs]
    if len(ev_pairs) < 2:
        agg = 'NOT EVALUABLE'
    elif len(ev_pairs) == 3 and all(v == 'SUPPORTED' for v in vs):
        agg = 'SUPPORTED'
    elif sum(v == 'NOT SUPPORTED' for v in vs) >= 2:
        agg = 'NOT SUPPORTED'
    else:
        agg = 'INCONCLUSIVE'
    nrep = sum(repro[s]['ok'] for s in SEEDS if s in repro and s in pairs)
    rep = 'REPRODUCED' if nrep == 3 else ('PARTIAL' if nrep >= 1 else 'NOT REPRODUCED')
    rec_arms = [t for t in dark_acc if t.startswith(rec + '_')]
    stable = bool(gates.get(rec, {}).get('recipe_STABLE'))
    elig = stable and rep == 'REPRODUCED' and len(rec_arms) == 6 and all(dark_acc[t]['accept'] for t in rec_arms)
    blockers = ([] if stable else ['recipe not STABLE']) + ([] if rep == 'REPRODUCED' else [f'reproduction {rep}']) + \
               [f'dark-region acceptance fails for {t}' for t in rec_arms if not dark_acc[t]['accept']]
    res['H1_LR3_pairs'] = pair_v; res['H1_LR3_WL114C'] = agg
    res['reproduction'] = {'per_seed': repro, 'verdict': rep}
    res['dark_acceptance'] = dark_acc
    res['recipe_eligibility'] = {'recipe': rec, 'eligible': bool(elig), 'blockers': blockers, 'note': 'eligibility is not adoption'}
    json.dump(res, open(an / 'wl114c_metrics.json', 'w'), indent=1)
    np.savez_compressed(an / 'wl114c_maps.npz', ref65_gi=R65['gi'], ref7_gi=R7['gi'], dark=dark, **{k: v.astype(np.float32) for k, v in est.items()})
    print(json.dumps({'recipe': rec, 'pairs': {s: pair_v[s]['verdict'] for s in pair_v}, 'H1_LR3_WL114C': agg, 'reproduction': rep,
                      'eligibility': res['recipe_eligibility']}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
