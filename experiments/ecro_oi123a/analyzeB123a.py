"""WL123A Stage B analysis (CPU): candidate R (selective two-tier refinement of the ECRO output tables) with the EXACT source.
  python analyzeB123a.py ROOT PLAN.json  -> ROOT/B/stageB.json

Metric: the Stage A metric (analyzeD_b debiased block metric, two camera seeds, launch jackknife, parts pooled; paired differences with
the paired launch jackknife; three-state verdict at tol 0.05). Reference: the exact probes (c1_ref + c2_ref).
Combined HIGH arm X = c1_X + c2_<C2_OF[X]> (jobsB123a: sel / sel0 / uni / base with their own class-2 arm; selS with c2_sel; selR / uniR
with the exact class 2; uniS with c2_uni). Estimands c1 / c2 / high / img as Stage A.
Quantities per ROI: e_<X>; d_gain = e_base - e_sel; d_mask = e_sel - e_uni (selection loss); d_tier = e_sel0 - e_sel (finer tiers
beyond the Stage A maxima); d_snd_only = e_base - e_selS... (paired, with CI).
State (per workload, floats; descriptive and the cost rule): object table base n_slots1 x 3; selective (n_slots1 - n_flag) x 3 +
n_fine_realised x 3 + n_slots1 (flag / index), n_fine_realised = the fine entries whose domain meets a flagged ECRO slot
(tracerB123a.realised_fine: the fine sub-bins are taken in the fine cell's frame and straddle ECRO slots, so the realisable table is
larger than n_flag x B, B = l^2 m = 4096; the nominal n_flag x B count is reported as obj_sel_nominal); uniform n_slots1 x B x 3; room
base NR x 3; selective (NR - n_flag + n_flag x L^2) x 3 + NR (room sub-cells nest); uniform NR x L^2 x 3 (L = 16).
d_gain_snd (base vs selS) and d_gain_room (base vs selR) change one factor to selective and make the other exact: descriptive
contrasts, not single-factor attributions (d_mask_snd / d_mask_room hold the other factor exact on both sides)."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import common_b as CB  # noqa: E402
import analyzeD_b as AD  # noqa: E402
import analyze123 as A3  # noqa: E402
import analyze123a as AA  # noqa: E402
import jobsB123a as JB  # noqa: E402

GATED, CONTROL, DESCR = A3.GATED, A3.CONTROL, A3.DESCR
B_TOTAL, B_C1, B_C2 = A3.B_TOTAL, A3.B_C1, A3.B_C2
LOSS_ROIS = ['S_ZC:floor_caustic', 'L_VTLL:through_focal']      # the Stage A out_loss gated ROIs (frozen Stage A outcome A_PARTIAL)
COST_MAX = 0.25
EXH_MAX = AA.EXH_MAX
ARMS = [a for a in JB.ARMS if a != 'ref']
DIFFS = {'d_gain': ('base', 'sel'), 'd_mask': ('sel', 'uni'), 'd_tier': ('sel0', 'sel'), 'd_gain_snd': ('base', 'selS'),
         'd_gain_room': ('base', 'selR'), 'd_mask_snd': ('selS', 'uniS'), 'd_mask_room': ('selR', 'uniR')}
RULES = {
    'adequate': AA.RULES['adequate'] + '; an arm with pooled sender-entry exhaustion > 1e-3 (class 1) or read exhaustion > 1e-3 cannot '
                'count as adequate',
    'loss_rois': f'{LOSS_ROIS} (the gated ROIs with Stage A out_loss)',
    'regression': 'on a gated or control ROI, sel verdict INADEQUATE where base is ADEQUATE',
    'cost': f'per dielectric family (S, L): median over its workloads (one value per workload) of the selective / uniform-fine total '
            f'output state (object + room, incl. flags; object = realised fine entries) <= {COST_MAX}',
    'outcome': 'first match: B_NOT_EVALUABLE (a focused test failed, a planned workload / seed missing, a gated or control ROI missing, '
               'an arm missing on a gated or control ROI, or the exact-probe contract failing on a gated ROI); B_REGRESSION; B_SUFFICIENT (sel adequate on every loss ROI and the cost rule '
               'holds) -> Stage D; B_COSTLY (sel adequate on every loss ROI, cost rule fails); B_PARTIAL (sel adequate on some loss ROI); '
               'B_INSUFFICIENT (on none). Every quantity is reported whatever the label.',
    'tol': AD.TOL}


def load(root, wl, view):
    fs = [Path(root) / 'B' / f'prB_{wl}_{view}_s{k}.npz' for k in (0, 1)]
    if not all(f.exists() for f in fs):
        return None
    zs = [np.load(f) for f in fs]
    cfg = json.loads(str(zs[0]['cfg']))
    th = zs[0]['through'] if np.isfinite(zs[0]['through']).any() else None
    R = CB.rois(zs[0]['cls'], zs[0]['P'], cfg, th)
    if 'receiver' in R and 'floor_caustic' in R:
        R['receiver_minus_caustic'] = R['receiver'] & ~R['floor_caustic']
    names = [str(x) for x in zs[0]['probe_names']]
    assert names == [str(x) for x in zs[1]['probe_names']]
    assert np.array_equal(zs[0]['mask_slot'], zs[1]['mask_slot']) and np.array_equal(zs[0]['mask_room'], zs[1]['mask_room'])
    sp = [float(z['spp']) for z in zs]
    keep = [int(x) for x in zs[0]['dec_keep']]; lbk = [int(x) for x in zs[0]['launch_blk_buckets']]
    fine = json.loads(str(zs[0]['fine']))
    return {'rois': R, 'names': names, 'cfg': cfg, 'n_room': int(zs[0]['n_room_patches']), 'n_slots1': int(zs[0]['n_slots1']),
            'nflag_slot': int(zs[0]['mask_slot'].sum()), 'nflag_room': int(zs[0]['mask_room'].sum()), 'fine': fine,
            'n_fine_realised': int(zs[0]['n_fine_realised']), 'n_fine0_realised': int(zs[0]['n_fine0_realised']),
            'flux_stats': json.loads(str(zs[0]['flux_stats'])),
            'img': [{n: z['probe_img'][i].astype(np.float64).sum(2) for i, n in enumerate(names)} for z in zs],
            'blk': [{n: AD.pad_launch(z['probe_blk'], z['launch_blk'].shape[0])[i].astype(np.float64).sum((-2, -1)) for i, n in enumerate(names)}
                    for z in zs],
            'cam': [{b: z['dec'][..., keep.index(b), :].astype(np.float64) for b in keep} for z in zs],
            'camblk': [{b: z['launch_blk'][:, :, lbk.index(b), :].astype(np.float64).sum(-1) / sp[k] for b in lbk} for k, z in enumerate(zs)],
            'exh': [dict(zip(names, z['probe_exhausted'].tolist())) for z in zs],
            'entry': [{n: (int(e), int(x)) for n, e, x in zip(names, z['probe_entries'], z['probe_entry_exhausted'])} for z in zs],
            'probe_s': [dict(zip(names, z['probe_s'].tolist())) for z in zs], 'time': [float(z['s']) for z in zs],
            's_mask': float(zs[0]['s_mask'])}


def has_c2(V):
    return 'c2_ref' in V['names']


def comb(V, k, kind, est, arm):
    if est == 'c2':
        var, ref = [f'c2_{arm}'], ['c2_ref']
    elif est == 'c1':
        var, ref = [f'c1_{arm}'], ['c1_ref']
    else:
        var, ref = [f'c1_{arm}'], ['c1_ref']
        if has_c2(V):
            var.append(f'c2_{JB.C2_OF[arm]}'); ref.append('c2_ref')
    d = V['img' if kind == 'i' else 'blk'][k]
    if any(n not in d for n in var + ref):
        return None
    x = sum(d[n] for n in var); h = sum(d[n] for n in ref)
    if est == 'img':
        tot = V['cam'][k][B_TOTAL] if kind == 'i' else V['camblk'][k][B_TOTAL]
        return tot + x - h, tot
    return x, h


def parts(Vs, roi, est, arm):
    lp, ip = [], []
    for V in Vs:
        m = V['rois'].get(roi)
        if m is None or m.sum() < 64:
            continue
        ci = [comb(V, k, 'i', est, arm) for k in (0, 1)]; cb = [comb(V, k, 'b', est, arm) for k in (0, 1)]
        if any(c is None for c in ci + cb):
            return None, None
        xi, hi = zip(*ci); xb, hb = zip(*cb)
        lp.append(AD.lpart(m, list(xb), list(hb))); ip.append(AD.ipart(m, list(xi), list(hi)))
    return lp, ip


def err(Vs, roi, est, arm):
    lp, ip = parts(Vs, roi, est, arm)
    if not lp:
        return None
    return A3.row(AD.judge(AD.metric(lp, ip)))


def diff(Vs, roi, est, a, b):
    la, ia = parts(Vs, roi, est, a); lb, ib = parts(Vs, roi, est, b)
    if not la or not lb:
        return None
    r = AD.metric_diff(la, ia, lb, ib)
    return {k: r.get(k) for k in ('delta', 'se', 'ci95', 'se_kind')}


def state(V):
    S, NR = V['n_slots1'], V['n_room']
    l, m = V['fine'][1], V['fine'][2]; Bo = l * l * m; Br = JB.R_FINE ** 2
    nfs, nfr = V['nflag_slot'], V['nflag_room']
    o_sel = (S - nfs + V['n_fine_realised']) * 3 + S; o_uni = S * Bo * 3; o_base = S * 3
    o_nom = (S - nfs + nfs * Bo) * 3 + S; o_sel0 = (S - nfs + V['n_fine0_realised']) * 3 + S
    r_sel = (NR - nfr + nfr * Br) * 3 + NR; r_uni = NR * Br * 3; r_base = NR * 3
    return {'obj_base': o_base, 'obj_sel': o_sel, 'obj_uni': o_uni, 'obj_sel_nominal': o_nom, 'obj_sel0': o_sel0,
            'realised_over_nominal_fine': V['n_fine_realised'] / max(nfs * Bo, 1), 'room_base': r_base, 'room_sel': r_sel, 'room_uni': r_uni,
            'flag_slot_frac': nfs / S, 'flag_room_frac': nfr / NR, 'nflag_slot': nfs, 'nflag_room': nfr,
            'ratio_sel_uni': (o_sel + r_sel) / (o_uni + r_uni), 'ratio_sel_base': (o_sel + r_sel) / (o_base + r_base)}


def roi_block(Vs, roi, exh):
    out = {'n_parts': sum(1 for V in Vs if V['rois'].get(roi) is not None and V['rois'][roi].sum() >= 64)}
    if out['n_parts'] == 0:
        return None
    ests = ('c2', 'c1', 'high', 'img') if has_c2(Vs[0]) else ('c1', 'high', 'img')
    for est in ests:
        e = {}
        arms = ['base', 'sel', 'sel0', 'uni'] if est == 'c2' else ARMS
        for a in arms:
            r = err(Vs, roi, est, a)
            if r is None:
                out.setdefault('arms_missing', []).append(f'{est}:{a}')
            else:
                e[a] = r
        out[est] = e
        if est != 'c2':
            out[f'{est}_diff'] = {k: diff(Vs, roi, est, a, b) for k, (a, b) in DIFFS.items()}
    h = out['high']
    bad = lambda a: (exh.get(f'c1_{a}', 0.0) > EXH_MAX) or (exh.get(f'c2_{JB.C2_OF[a]}', 0.0) > EXH_MAX)
    out['exhaustion_flagged'] = [a for a in ARMS if bad(a)]
    out['adequate_high'] = [a for a in ARMS if AA.adequate(h.get(a)) and not bad(a)]
    out['sel_adequate'] = 'sel' in out['adequate_high']
    out['regression'] = bool(h.get('base') and h.get('sel') and AA.adequate(h['base']) and AA.inadequate(h['sel']))
    return out


def contract(Vs, roi):
    lp, ip = [], []
    for V in Vs:
        m = V['rois'].get(roi)
        if m is None or m.sum() < 64:
            continue
        nm = ['c1_ref'] + (['c2_ref'] if has_c2(V) else [])
        x = [sum(V['img'][k][n] for n in nm) for k in (0, 1)]; h = [V['cam'][k][B_C1] + V['cam'][k][B_C2] for k in (0, 1)]
        xb = [sum(V['blk'][k][n] for n in nm) for k in (0, 1)]; hb = [V['camblk'][k][B_C1] + V['camblk'][k][B_C2] for k in (0, 1)]
        lp.append(AD.lpart(m, xb, hb)); ip.append(AD.ipart(m, x, h))
    if not lp:
        return None
    r = AD.metric(lp, ip)
    ts = max(AD.Z_FW * r['signed_sq_se'], AD.SSQ_FLOOR) if np.isfinite(r.get('signed_sq_se', np.nan)) else float('nan')
    ok_s = bool(abs(r['signed_sq']) <= ts); ok_e = bool(abs(r['energy_ratio'] - 1) <= AD.CONTRACT['energy_abs'] + AD.Z_FW * r['energy_se'])
    return {'signed_sq': r['signed_sq'], 'signed_sq_bound': ts, 'energy_ratio': r['energy_ratio'], 'energy_se': r['energy_se'],
            'ok_signed_sq': ok_s, 'ok_energy': ok_e, 'ok': ok_s and ok_e}


def main(root, plan):
    P = json.loads(Path(plan).read_text())
    data = {(wl, v): load(root, wl, v) for wl, views in P['workloads'].items() for v in views}
    groups = {}
    for fam, wls in P['families'].items():
        for view in {v for wl in wls for v in P['workloads'][wl]}:
            groups[(fam, view)] = [data[(wl, view)] for wl in wls if data.get((wl, view)) is not None]
    res = {'rules': RULES, 'plan': P, 'rois': {}, 'contract': {}, 'missing_workloads': [f'{wl}_{v}' for (wl, v), d in data.items() if d is None]}
    ent = {}; exr = {}
    for d in data.values():
        if d is None:
            continue
        for k in (0, 1):
            for n, (e, x) in d['entry'][k].items():
                a = ent.setdefault(n, [0, 0]); a[0] += e; a[1] += x
            for n, x in d['exh'][k].items():
                exr.setdefault(n, []).append(x)
    res['entry_stats'] = {n: {'entries': a[0], 'exhausted_frac': a[1] / max(a[0], 1)} for n, a in ent.items() if a[0] > 0}
    res['read_exhausted_max'] = {n: max(v) for n, v in exr.items()}
    exh = {n: v['exhausted_frac'] for n, v in res['entry_stats'].items()}
    for n, v in res['read_exhausted_max'].items():
        exh[n] = max(exh.get(n, 0.0), v)
    for fam, view, roi in GATED + CONTROL + DESCR:
        Vs = groups.get((fam, view), []); key = f'{fam}_{view}:{roi}'
        b = roi_block(Vs, roi, exh) if Vs else None
        if b is None:
            continue
        res['rois'][key] = b
        if (fam, view, roi) in GATED:
            res['contract'][key] = contract(Vs, roi)
    st = {f'{wl}_{v}': state(d) for (wl, v), d in data.items() if d is not None}
    res['state'] = st
    # one state per workload (masks and tables do not depend on the view; the first planned view with data)
    st_wl = {}
    for (wl, v), d in data.items():
        if d is not None and wl not in st_wl:
            st_wl[wl] = st[f'{wl}_{v}']
    fam_ratio = {}
    for fam in ('S', 'L'):
        ws = [x for k, x in st_wl.items() if k.startswith(fam)]
        med = lambda q: float(np.median([x[q] for x in ws])) if ws else None
        fam_ratio[fam] = {'n_workloads': len(ws), 'median_ratio_sel_uni': med('ratio_sel_uni'), 'median_ratio_sel_base': med('ratio_sel_base'),
                          'median_flag_slot_frac': med('flag_slot_frac'), 'median_flag_room_frac': med('flag_room_frac'),
                          'median_realised_over_nominal_fine': med('realised_over_nominal_fine')}
    res['state_family'] = fam_ratio
    cost_ok = all(v['median_ratio_sel_uni'] is not None and v['median_ratio_sel_uni'] <= COST_MAX for v in fam_ratio.values())
    tf = Path(root) / 'B' / 'testsB.json'
    res['tests'] = json.loads(tf.read_text()) if tf.exists() else None
    gk = [f'{f}_{v}:{r}' for f, v, r in GATED]; ck = [f'{f}_{v}:{r}' for f, v, r in CONTROL]
    miss = [k for k in gk + ck if k not in res['rois']]
    amiss = [k for k in gk + ck if k in res['rois'] and res['rois'][k].get('arms_missing')]
    cok = all(res['contract'].get(k) and res['contract'][k]['ok'] for k in gk if k in res['rois'])
    tok = bool(res['tests'] and res['tests'].get('all_pass'))
    if miss or amiss or not cok or not tok or res['missing_workloads']:
        out = 'B_NOT_EVALUABLE'
    elif any(res['rois'][k]['regression'] for k in gk + ck):
        out = 'B_REGRESSION'
    else:
        ok = [k for k in LOSS_ROIS if res['rois'][k]['sel_adequate']]
        if len(ok) == len(LOSS_ROIS):
            out = 'B_SUFFICIENT' if cost_ok else 'B_COSTLY'
        else:
            out = 'B_PARTIAL' if ok else 'B_INSUFFICIENT'
    res.update({'gated_missing': miss, 'gated_arms_missing': amiss, 'contract_ok': cok, 'tests_ok': tok, 'cost_ok': cost_ok, 'outcome': out})
    res['timing'] = {f'{wl}_{v}': {'s': d['time'], 's_mask': d['s_mask'], 'probe_s': d['probe_s'][0]} for (wl, v), d in data.items() if d is not None}
    res['flux_stats'] = {f'{wl}_{v}': d['flux_stats'] for (wl, v), d in data.items() if d is not None}
    (Path(root) / 'B' / 'stageB.json').write_text(json.dumps(A3.fin(res), indent=1))
    print('outcome', out, 'missing', miss, 'arms_missing', amiss, 'contract_ok', cok, 'tests_ok', tok, 'cost_ok', cost_ok)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
