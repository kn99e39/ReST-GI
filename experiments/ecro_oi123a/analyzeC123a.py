"""WL123A Stage C analysis (CPU): candidate F (one zero-mean first-order sub-slot term on the ECRO output tables) with the EXACT source.
  python analyzeC123a.py ROOT PLAN.json  -> ROOT/C/stageC.json

Metric: the Stage A / B metric (analyzeD_b debiased block metric, two camera seeds, launch jackknife, parts pooled; paired differences
with the paired launch jackknife; three-state verdict at tol 0.05). Reference: the exact probes (c1_ref + c2_ref). Combined HIGH arm
X = c1_X + c2_<C2_OF[X]> (jobsC123a). Paired contrasts: d_gain = e_base - e_F; d_F_vs_sel = e_sel - e_F (positive: F better than the
Stage B candidate on the same reads); d_F_vs_uni = e_uni - e_F; d_snd = e_base - e_FS (descriptive: FS also makes the readout exact);
d_rd = e_base - e_FR (descriptive: FR also makes the sender exact); d_sp_ang = e_Fang - e_Fsp.
Non-negativity (jobsC123a nonneg, per dielectric workload, N_NN draws per ECRO slot / room patch, luminance): per family and part
(object sender class 2 / class 1 counting, room readout), the pooled negative integral of L_F over the slots' valid sets / pooled
absolute integral, minus the same pooled ratio with the values permuted among each slot's valid draws (noise floor of the estimated
gradients).
State (floats): object ECRO n_slots1 x 3; F n_slots1 x (3 + 3 x 4); room ECRO NR x 3; F NR x (3 + 3 x 2); plus the geometry-only
valid-set moments of the object slots (mu 4 + symmetric Sigma^-1 10 per slot; shared by every scene with the same object shape)."""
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
import analyzeB123a as AB  # noqa: E402
import jobsC123a as JC  # noqa: E402

GATED, CONTROL, DESCR = A3.GATED, A3.CONTROL, A3.DESCR
B_TOTAL, B_C1, B_C2 = A3.B_TOTAL, A3.B_C1, A3.B_C2
LOSS_ROIS = AB.LOSS_ROIS
EXH_MAX = AA.EXH_MAX
NONNEG_MAX = 0.01
ARMS = [a for a in JC.ARMS if a != 'ref']
DIFFS = {'d_gain': ('base', 'F'), 'd_F_vs_sel': ('sel', 'F'), 'd_F_vs_uni': ('uni', 'F'), 'd_snd': ('base', 'FS'), 'd_rd': ('base', 'FR'),
         'd_sp_ang': ('Fang', 'Fsp')}
RULES = {
    'adequate': AA.RULES['adequate'] + '; an arm with pooled sender-entry exhaustion > 1e-3 (class 1) or read exhaustion > 1e-3 cannot '
                'count as adequate',
    'loss_rois': f'{LOSS_ROIS} (the gated ROIs with Stage A out_loss; Stage B: the sphere floor caustic not resolved by candidate R)',
    'regression': 'on a gated or control ROI, F verdict INADEQUATE where base is ADEQUATE',
    'nonneg': f'per dielectric family (S, L) and for each part (object sender under the class-2 and the class-1 counting conventions, '
              f'room readout): pooled negative integral fraction of L_F minus its pooled permuted-draw noise floor <= {NONNEG_MAX}; the '
              f'family holds when every part holds; a family without nonneg data is not evaluable',
    'outcome': 'first match: C_NOT_EVALUABLE (a focused test failed, a planned workload / seed / nonneg record missing, a gated or control '
               'ROI missing, an arm missing on a gated or control ROI, or the exact-probe contract failing on a gated ROI); C_REGRESSION; '
               'C_SUFFICIENT (F adequate on every loss ROI and the nonneg rule holds for both families) -> Stage D with F; '
               'C_NONNEG_FAIL (F adequate on every loss ROI, the nonneg rule fails); C_PARTIAL (F adequate on some loss ROI); '
               'C_INSUFFICIENT (on none). Every quantity is reported whatever the label.',
    'tol': AD.TOL}


def load(root, wl, view):
    fs = [Path(root) / 'C' / f'prC_{wl}_{view}_s{k}.npz' for k in (0, 1)]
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
    sp = [float(z['spp']) for z in zs]
    keep = [int(x) for x in zs[0]['dec_keep']]; lbk = [int(x) for x in zs[0]['launch_blk_buckets']]
    return {'rois': R, 'names': names, 'cfg': cfg, 'n_room': int(zs[0]['n_room_patches']), 'n_slots1': int(zs[0]['n_slots1']),
            'img': [{n: z['probe_img'][i].astype(np.float64).sum(2) for i, n in enumerate(names)} for z in zs],
            'blk': [{n: AD.pad_launch(z['probe_blk'], z['launch_blk'].shape[0])[i].astype(np.float64).sum((-2, -1)) for i, n in enumerate(names)}
                    for z in zs],
            'cam': [{b: z['dec'][..., keep.index(b), :].astype(np.float64) for b in keep} for z in zs],
            'camblk': [{b: z['launch_blk'][:, :, lbk.index(b), :].astype(np.float64).sum(-1) / sp[k] for b in lbk} for k, z in enumerate(zs)],
            'exh': [dict(zip(names, z['probe_exhausted'].tolist())) for z in zs],
            'entry': [{n: (int(e), int(x)) for n, e, x in zip(names, z['probe_entries'], z['probe_entry_exhausted'])} for z in zs],
            'probe_s': [dict(zip(names, z['probe_s'].tolist())) for z in zs], 'time': [float(z['s']) for z in zs]}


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
            var.append(f'c2_{JC.C2_OF[arm]}'); ref.append('c2_ref')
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
    return {'obj_base': S * 3, 'obj_F': S * 15, 'room_base': NR * 3, 'room_F': NR * 9,
            'ratio_F_base': (S * 15 + NR * 9) / (S * 3 + NR * 3),
            'obj_geometry_moments': S * 14,
            'ratio_F_base_with_moments': (S * 29 + NR * 9) / (S * 3 + NR * 3)}


def roi_block(Vs, roi, exh):
    out = {'n_parts': sum(1 for V in Vs if V['rois'].get(roi) is not None and V['rois'][roi].sum() >= 64)}
    if out['n_parts'] == 0:
        return None
    ests = ('c2', 'c1', 'high', 'img') if has_c2(Vs[0]) else ('c1', 'high', 'img')
    for est in ests:
        e = {}
        arms = ['base', 'F', 'Fsp', 'Fang', 'sel', 'uni'] if est == 'c2' else ARMS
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
    bad = lambda a: (exh.get(f'c1_{a}', 0.0) > EXH_MAX) or (exh.get(f'c2_{JC.C2_OF[a]}', 0.0) > EXH_MAX)
    out['exhaustion_flagged'] = [a for a in ARMS if bad(a)]
    out['adequate_high'] = [a for a in ARMS if AA.adequate(h.get(a)) and not bad(a)]
    out['F_adequate'] = 'F' in out['adequate_high']
    out['regression'] = bool(h.get('base') and h.get('F') and AA.adequate(h['base']) and AA.inadequate(h['F']))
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


NN_PARTS = ('obj_c2', 'obj_c1', 'room')


def nonneg(root, P):
    out = {}
    for fam in ('S', 'L'):
        recs = {}
        for wl in P['families'].get(fam, []):
            f = Path(root) / 'C' / f'nn_{wl}.json'
            recs[wl] = json.loads(f.read_text()) if f.exists() else None
        miss = [w for w, r in recs.items() if r is None]
        ok_r = [r for r in recs.values() if r is not None]
        if not ok_r or miss:
            out[fam] = {'missing': miss, 'ok': None}
            continue
        nnp = {}
        for k in NN_PARTS:
            frac = sum(r[k]['neg_sum'] for r in ok_r) / max(sum(r[k]['abs_sum'] for r in ok_r), 1e-30)
            floor = sum(r[k]['floor_neg_sum'] for r in ok_r) / max(sum(r[k]['floor_abs_sum'] for r in ok_r), 1e-30)
            nnp[k] = {'pooled_neg_frac': frac, 'pooled_noise_floor': floor, 'excess': frac - floor,
                        'max_workload_neg_frac': max(r[k]['neg_integral_frac'] for r in ok_r), 'ok': bool(frac - floor <= NONNEG_MAX)}
        out[fam] = {'n_workloads': len(ok_r), 'parts': nnp,
                    'median_valid_frac': float(np.median([r['valid_frac'] for r in ok_r])),
                    'slots_without_term_max': max(r['moments']['slots_without_term'] for r in ok_r),
                    'missing': [], 'ok': all(v['ok'] for v in nnp.values())}
    return out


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
    res['state'] = {f'{wl}_{v}': state(d) for (wl, v), d in data.items() if d is not None}
    res['nonneg'] = nonneg(root, P)
    nn_ok = all(v.get('ok') for v in res['nonneg'].values())
    nn_eval = all(v.get('ok') is not None for v in res['nonneg'].values())
    tf = Path(root) / 'C' / 'testsC.json'
    res['tests'] = json.loads(tf.read_text()) if tf.exists() else None
    gk = [f'{f}_{v}:{r}' for f, v, r in GATED]; ck = [f'{f}_{v}:{r}' for f, v, r in CONTROL]
    miss = [k for k in gk + ck if k not in res['rois']]
    amiss = [k for k in gk + ck if k in res['rois'] and res['rois'][k].get('arms_missing')]
    cok = all(res['contract'].get(k) and res['contract'][k]['ok'] for k in gk if k in res['rois'])
    tok = bool(res['tests'] and res['tests'].get('all_pass'))
    if miss or amiss or not cok or not tok or res['missing_workloads'] or not nn_eval:
        out = 'C_NOT_EVALUABLE'
    elif any(res['rois'][k]['regression'] for k in gk + ck):
        out = 'C_REGRESSION'
    else:
        ok = [k for k in LOSS_ROIS if res['rois'][k]['F_adequate']]
        if len(ok) == len(LOSS_ROIS):
            out = 'C_SUFFICIENT' if nn_ok else 'C_NONNEG_FAIL'
        else:
            out = 'C_PARTIAL' if ok else 'C_INSUFFICIENT'
    res.update({'gated_missing': miss, 'gated_arms_missing': amiss, 'contract_ok': cok, 'tests_ok': tok, 'nonneg_ok': nn_ok,
                'nonneg_evaluable': nn_eval, 'outcome': out})
    res['timing'] = {f'{wl}_{v}': {'s': d['time'], 'probe_s': d['probe_s'][0]} for (wl, v), d in data.items() if d is not None}
    (Path(root) / 'C' / 'stageC.json').write_text(json.dumps(A3.fin(res), indent=1), newline='\n')
    print('outcome', out, 'missing', miss, 'arms_missing', amiss, 'contract_ok', cok, 'tests_ok', tok, 'nonneg', res['nonneg'])
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
