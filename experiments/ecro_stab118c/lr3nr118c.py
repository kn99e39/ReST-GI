"""WL118C Stage D LR3 non-regression (frozen N1-N4 of protocol/stageCD_118c.json), CPU only; WL114C definitions verbatim
(analyze114a.metrics / score, analyze114c dark acceptance D1-D3 with the historical WL114A B).

  N1  per seed: GI LDR RMSE vs Ref-65 <= 0.0200, |HDR bias| <= 5 %, learned vs own oracle (oracle_F) LDR RMSE <= 0.0060
  N2  GI LDR RMSE <= same-seed VDEN F + 2 x range(VDEN F x 3); learned vs oracle <= VDEN F + 2 x range; |bias| <= |VDEN F bias| + 0.01
  N3  D1-D3 (WL114C rules; dark json of this batch for the candidates and the CTRL re-run, WL114C dark.json for HIST_B)
  N4  fresh held-out table rel L1 per component <= 1.10 x same-seed VDEN F + 0.01 (evaltab118c tab_lr3_held.json)
  verdict: SUPPORTED all seeds pass; CONDITIONAL if every miss is also missed by the same-seed VDEN F; NOT_SUPPORTED otherwise

    python lr3nr118c.py <eval_dir: lr3_render> <wl114c_root: results/ecro_lr3_114c> <dark_lr3.json> <tab_lr3_held.json> <out.json>
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114a'))
import analyze114a as A  # noqa: E402

SEEDS = (10202, 10203, 10208)


def main(edir, wroot, darkp, tabp, outp):
    edir, wroot = Path(edir), Path(wroot); wev = wroot / 'eval'
    R65 = np.load(A.REFD / 'static_V0.npz')['gi']
    gi = lambda d, t: (lambda hs: 0.5 * (hs[0]['e2'] + hs[0]['hl'] + hs[1]['e2'] + hs[1]['hl']))([np.load(d / f'{t}_spp512_h{i}.npz') for i in (0, 1)])
    halves = lambda d, t: [(lambda z: z['e2'] + z['hl'])(np.load(d / f'{t}_spp512_h{i}.npz')) for i in (0, 1)]
    orF = gi(wev, 'oracle_F')
    tags = {f'VDEN_F_{s}': wev for s in SEEDS}; tags['HIST_B'] = wev; tags['CTRL_VDEN_F_10202'] = edir
    tags.update({f'FULL_lr3_s{s}': edir for s in SEEDS})
    est = {t: gi(d, t) for t, d in tags.items()}
    met = {t: {'gi_vs_ref65': A.metrics(v, R65), 'learned_vs_oracle': A.metrics(v, orF)} for t, v in est.items()}
    for t in met:
        for k in met[t]:
            met[t][k].pop('ldr_ssim', None)
    ctrl_eq = float(np.abs(est['CTRL_VDEN_F_10202'] - est['VDEN_F_10202']).max())
    r = lambda t: met[t]['gi_vs_ref65']['ldr_rmse']; lo = lambda t: met[t]['learned_vs_oracle']['ldr_rmse']; bi = lambda t: met[t]['gi_vs_ref65']['bias_rel']
    rng_r = max(r(f'VDEN_F_{s}') for s in SEEDS) - min(r(f'VDEN_F_{s}') for s in SEEDS)
    rng_l = max(lo(f'VDEN_F_{s}') for s in SEEDS) - min(lo(f'VDEN_F_{s}') for s in SEEDS)
    # D3 inputs (analyze114c definitions)
    lum = R65.mean(-1); pos = lum > 0; thr = np.quantile(lum[pos], 0.10); dark = pos & (lum <= thr)
    def d3(t, d):
        h = halves(d, t); e_or = est[t][dark] - orF[dark]; e_ref = est[t][dark] - R65[dark]
        return {'signed_rel_vs_own_oracle': float(e_or.mean() / orF[dark].mean()), 'mae_vs_ref65': float(np.abs(e_ref).mean()),
                'readout_noise_mae': float(np.abs(h[0][dark] - h[1][dark]).mean() / 2)}
    D3 = {t: d3(t, d) for t, d in tags.items()}
    dk = json.loads(Path(darkp).read_text())['models']; dk_w = json.loads((wroot / 'dark.json').read_text())['models']
    hist = dk_w['HIST_B']
    def dark_acc(t, m):
        sdl = m['probe']['categories']['SD']['pred_frac_of_total']; lp = m['probe']['categories']['LP']; hl_ = hist['probe']['categories']['LP']
        D1 = sdl <= 0.01 and sdl <= 2 * hist['probe']['categories']['SD']['pred_frac_of_total'] + 0.001
        D2 = abs(lp['bias_rel']) <= max(0.20, 1.25 * abs(hl_['bias_rel'])) and lp['rel_l1'] <= 1.25 * hl_['rel_l1'] + 0.02
        x = D3[t]
        D3_ = abs(x['signed_rel_vs_own_oracle']) <= 0.10 and x['mae_vs_ref65'] <= 1.25 * D3['HIST_B']['mae_vs_ref65'] + 2 * x['readout_noise_mae']
        return {'D1': bool(D1), 'D2': bool(D2), 'D3': bool(D3_), 'SD_leak': sdl, 'LP_bias': lp['bias_rel'], 'LP_rel_l1': lp['rel_l1']}
    tab = json.loads(Path(tabp).read_text())
    res = {'ctrl_rerender_max_abs_diff_vs_WL114C': ctrl_eq, 'vden_ranges': {'gi_ldr_rmse': rng_r, 'learned_ldr_rmse': rng_l}, 'metrics': met, 'D3_inputs': D3,
           'dark_ctrl_vs_wl114c': {'ctrl': dark_acc('CTRL_VDEN_F_10202', dk['CTRL_VDEN_F_10202']) if 'CTRL_VDEN_F_10202' in dk else None,
                                   'wl114c': dark_acc('VDEN_F_10202', dk_w['VDEN_F_10202'])}, 'seeds': {}}
    allpass, cond = True, True
    for s in SEEDS:
        c, b = f'FULL_lr3_s{s}', f'VDEN_F_{s}'
        o = {}
        for who in (c, b):
            n1 = bool(r(who) <= 0.0200 and abs(bi(who)) <= 0.05 and lo(who) <= 0.0060)
            da = dark_acc(who, dk[who] if who in dk else dk_w[who])
            o[who] = {'N1': n1, 'N3': da, 'N3_pass': bool(da['D1'] and da['D2'] and da['D3']), 'gi_ldr_rmse': r(who), 'bias': bi(who), 'learned_ldr_rmse': lo(who)}
        o['N2'] = bool(r(c) <= r(b) + 2 * rng_r and lo(c) <= lo(b) + 2 * rng_l and abs(bi(c)) <= abs(bi(b)) + 0.01)
        tc, tb = tab[c]['rel_l1'], tab[f'VDEN_F_lr3_s{s}']['rel_l1']
        o['N4'] = {'cand': tc, 'base': tb, 'pass': bool(all(tc[k] <= 1.10 * tb[k] + 0.01 for k in ('whole', 'single', 'global')))}
        miss = [k for k, v in (('N1', o[c]['N1']), ('N2', o['N2']), ('N3', o[c]['N3_pass']), ('N4', o['N4']['pass'])) if not v]
        base_miss = {'N1': not o[b]['N1'], 'N3': not o[b]['N3_pass'], 'N2': False, 'N4': False}
        o['misses'] = miss; o['all_misses_shared_by_baseline'] = bool(all(base_miss[k] for k in miss))
        allpass = allpass and not miss; cond = cond and o['all_misses_shared_by_baseline']
        res['seeds'][s] = o
    res['verdict'] = 'SUPPORTED' if allpass else ('CONDITIONAL' if cond else 'NOT_SUPPORTED')
    Path(outp).write_text(json.dumps(res, indent=1))
    print(json.dumps({'verdict': res['verdict'], 'ctrl_diff': ctrl_eq, **{s: res['seeds'][s]['misses'] for s in SEEDS}}))


if __name__ == '__main__':
    main(*sys.argv[1:])
