"""WL123A Stage A analysis (CPU): attribution of the ECRO output-chain loss with the EXACT source and exact local transport.
  python analyze123a.py ROOT PLAN.json  -> ROOT/A/stageA.json

Metric: the WL119B Stage D / WL123 metric (analyzeD_b debiased block metric of two camera seeds, launch-jackknife SE, parts pooled over a
family's workloads; paired differences with the paired launch jackknife; three-state verdict ADEQUATE / INADEQUATE / NOT_EVALUABLE at
tol 0.05). Reference of every arm: the exact probes (class 1 c1_pt_x, class 2 c2_pt).
Combined arm (readout r, sender s): class 1 c1_<r>_<s> + class 2 c2_<s> (c2_pt for s = x); estimands c1 / c2 / high (classes 1 + 2) /
img (the camera image with the HIGH reads replaced), as WL123. The ECRO output chain of WL123 (its arm E with the exact source X) is
(R1, SA1m1); WL123's Stage A output arm A.X is (R1, x).
Attribution quantities (per ROI and estimand, all relative to the exact output):
  e_out = eps(R1, SA1m1)         the complete ECRO output chain;
  e_rd  = eps(R1, x)             room readout alone (the object transport exact);
  e_snd = eps(pt, SA1m1)         the sender alone (exact room read point);
  e_S / e_A = eps(pt, S1) / eps(pt, A1)   spatial / angular sender averaging alone;
  ladders: eps(R<L>, x), eps(R<L>, SA1m1), eps(pt, s) for every sender spec, eps(R8 / R4, s) for the tested subsets;
  paired differences d(a, b) = eps(a) - eps(b) for the contrasts in DIFFS; descriptive squared-domain interactions
  int_SA = e_snd^2 - e_S^2 - e_A^2 and int_out = e_out^2 - e_rd^2 - e_snd^2 (no SE).
State of a uniform output layout (descriptive, per workload family): room entries n_room_patches x L^2 x 3, sender entries
n_cells(l) x 64 m x 3 (sphere n_cells = 32 l^2, lens 72 l^2)."""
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

GATED, CONTROL, DESCR = A3.GATED, A3.CONTROL, A3.DESCR
B_TOTAL, B_C1, B_C2 = A3.B_TOTAL, A3.B_C1, A3.B_C2
BASE = ('R1', 'SA1m1')
EXACT = ('pt', 'x')
DIFFS = {'d_out_vs_rd': (BASE, ('R1', 'x')), 'd_out_vs_snd': (BASE, ('pt', 'SA1m1')),
         'd_snd_vs_S': (('pt', 'SA1m1'), ('pt', 'S1')), 'd_snd_vs_A': (('pt', 'SA1m1'), ('pt', 'A1')),
         'g_R8_x': (BASE, ('R8', 'x')), 'g_pt_SA4m16': (BASE, ('pt', 'SA4m16')), 'g_pt_SA8m64': (BASE, ('pt', 'SA8m64')),
         'g_R8_SA4m16': (BASE, ('R8', 'SA4m16')), 'g_R8_SA8m64': (BASE, ('R8', 'SA8m64'))}
RULES = {
    'adequate': 'AD three-state verdict ADEQUATE (eps <= 0.05 and SE <= se_max) and eps + SE <= 0.05 (the WL119B selection margin)',
    'out_loss': 'e_out (HIGH) verdict INADEQUATE (eps - 2 SE > 0.05): the ECRO output chain with the exact source is inadequate on the ROI',
    'finite': 'a combination with a finite readout (R1, R2, R4, R8) and a finite sender table (SA<l>m<m>, l <= 8, m <= 64)',
    'exhaustion': f'an arm whose pooled sender-entry exhaustion fraction (re-draws without a valid sample after 16 tries; the lane scores '
                  'zero) exceeds 1e-3 over the plan cannot count as adequate (conservative; the fraction is reported for every arm)',
    'outcome': 'first match: A_NOT_EVALUABLE (a focused test failed, a planned workload / seed file missing, a gated ROI missing, an arm '
               'missing on a gated ROI, or the exact-probe contract failing on a gated ROI); '
               'A_NO_OUTPUT_LOSS (no gated ROI with out_loss); A_REFINEMENT_FEASIBLE (every gated ROI with out_loss has >= 1 adequate '
               'finite combination); A_PARTIAL (some but not all); A_REFINEMENT_INSUFFICIENT (none). Every ROI quantity is reported '
               'whatever the label. The label decides only what Stage B may use: an ROI without an adequate finite uniform combination '
               'cannot be made adequate by a selective refinement of the same tested resolutions (selective <= uniform at equal maxima).',
    'tol': AD.TOL}


def parse(name):
    """variant name -> ('c1', r, s) / ('c2', s)."""
    t = name.split('_')
    if t[0] == 'c2':
        return ('c2', 'x' if t[1] == 'pt' else t[1])
    return ('c1', t[1], t[2])


def load(root, wl, view):
    fs = [Path(root) / 'A' / f'prA_{wl}_{view}_s{k}.npz' for k in (0, 1)]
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
    return {'rois': R, 'names': names, 'cfg': cfg, 'n_room': int(zs[0]['n_room_patches']),
            'img': [{n: z['probe_img'][i].astype(np.float64).sum(2) for i, n in enumerate(names)} for z in zs],
            'blk': [{n: AD.pad_launch(z['probe_blk'], z['launch_blk'].shape[0])[i].astype(np.float64).sum((-2, -1)) for i, n in enumerate(names)}
                    for z in zs],
            'cam': [{b: z['dec'][..., keep.index(b), :].astype(np.float64) for b in keep} for z in zs],
            'camblk': [{b: z['launch_blk'][:, :, lbk.index(b), :].astype(np.float64).sum(-1) / sp[k] for b in lbk} for k, z in enumerate(zs)],
            'exh': [dict(zip(names, z['probe_exhausted'].tolist())) for z in zs],
            'entry': [{n: (int(e), int(x)) for n, e, x in zip(names, z['probe_entries'], z['probe_entry_exhausted'])} for z in zs],
            'probe_s': [dict(zip(names, z['probe_s'].tolist())) for z in zs], 'time': [float(z['s']) for z in zs],
            's_camera': [float(z['s_camera']) for z in zs]}


def has_c2(V):
    return 'c2_pt' in V['names']


def c2name(s):
    return 'c2_pt' if s == 'x' else f'c2_{s}'


def c1name(r, s):
    return f'c1_{r}_{s}'


def comb(V, k, kind, est, arm):
    """arm = (r, s) for c1 / high / img, s for c2."""
    if est == 'c2':
        var, ref = [c2name(arm)], ['c2_pt']
    elif est == 'c1':
        var, ref = [c1name(*arm)], [c1name(*EXACT)]
    else:
        var, ref = [c1name(*arm)], [c1name(*EXACT)]
        if has_c2(V):
            var.append(c2name(arm[1])); ref.append('c2_pt')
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


def arms_of(V):
    c1 = sorted({(p[1], p[2]) for p in map(parse, V['names']) if p[0] == 'c1'})
    c2 = sorted({p[1] for p in map(parse, V['names']) if p[0] == 'c2'})
    return c1, c2


def akey(arm):
    return arm if isinstance(arm, str) else f'{arm[0]}|{arm[1]}'


EXH_MAX = 1e-3


def adequate(r):
    return bool(r and r.get('verdict') == 'ADEQUATE' and r['eps'] is not None and r['se'] is not None and r['eps'] + r['se'] <= AD.TOL)


def inadequate(r):
    return bool(r and r.get('verdict') == 'INADEQUATE')


def finite(arm):
    return arm[0] != 'pt' and arm[1].startswith('SA')


def snd_cells(shape, l):
    return (32 if shape == 'sphere' else 72) * l * l


def state(V, arm):
    """(room entries, sender entries) of a uniform output layout of the combination (descriptive)."""
    r, s = arm
    room = None if r == 'pt' else V['n_room'] * int(r[1:]) ** 2 * 3
    if s == 'x':
        snd = None
    elif s.startswith('SA'):
        l, m = s[2:].split('m'); snd = snd_cells(V['cfg']['object']['shape'], int(l)) * 64 * int(m) * 3
    else:
        snd = None
    return room, snd


def roi_block(Vs, roi, exh=None):
    out = {'n_parts': sum(1 for V in Vs if V['rois'].get(roi) is not None and V['rois'][roi].sum() >= 64)}
    if out['n_parts'] == 0:
        return None
    c1arms, c2arms = arms_of(Vs[0])
    assert all(arms_of(V) == (c1arms, c2arms) for V in Vs), 'variant sets differ within a family / view'
    exh = exh or {}
    ests = ('c2', 'c1', 'high', 'img') if has_c2(Vs[0]) else ('c1', 'high', 'img')
    for est in ests:
        e = {}
        for arm in (c2arms if est == 'c2' else c1arms):
            if (est != 'c2' and arm == EXACT) or (est == 'c2' and arm == 'x'):
                continue
            r = err(Vs, roi, est, arm)
            if r is not None:
                e[akey(arm)] = r
            else:
                out.setdefault('arms_missing', []).append(f'{est}:{akey(arm)}')
        d = {}
        if est != 'c2':
            for k, (a, b) in DIFFS.items():
                r = diff(Vs, roi, est, a, b)
                if r is not None:
                    d[k] = r
            g = lambda a: (e.get(akey(a)) or {}).get('eps')
            q = {'e_out': g(BASE), 'e_rd': g(('R1', 'x')), 'e_snd': g(('pt', 'SA1m1')), 'e_S': g(('pt', 'S1')), 'e_A': g(('pt', 'A1'))}
            if None not in (q['e_snd'], q['e_S'], q['e_A']):
                q['int_SA'] = q['e_snd'] ** 2 - q['e_S'] ** 2 - q['e_A'] ** 2
            if None not in (q['e_out'], q['e_rd'], q['e_snd']):
                q['int_out'] = q['e_out'] ** 2 - q['e_rd'] ** 2 - q['e_snd'] ** 2
            out[f'{est}_attr'] = q
        out[est] = e
        if d:
            out[f'{est}_diff'] = d
    h = out['high']
    hi_exh = lambda a: exh.get(c1name(*a), 0.0) > EXH_MAX or exh.get(c2name(a[1]), 0.0) > EXH_MAX
    out['exhaustion_flagged'] = [akey(a) for a in c1arms if a != EXACT and hi_exh(a)]
    ad = [a for a in c1arms if a != EXACT and adequate(h.get(akey(a))) and not hi_exh(a)]
    out['adequate_high'] = [akey(a) for a in ad]
    out['adequate_finite_high'] = [akey(a) for a in ad if finite(a)]
    st = {akey(a): state(Vs[0], a) for a in c1arms if a != EXACT}
    out['state'] = st
    fin = [(st[akey(a)][0] + st[akey(a)][1], akey(a)) for a in ad if finite(a)]
    out['min_state_adequate_finite'] = min(fin)[1] if fin else None
    out['out_loss'] = inadequate(h.get(akey(BASE))) if h.get(akey(BASE)) else None
    return out


def contract(Vs, roi):
    """Exact probes (c1_pt_x + c2_pt) vs the camera's R1 HIGH of classes 1 + 2 on the ROI (pooled over parts; WL123 A3.contract form)."""
    lp, ip = [], []
    for V in Vs:
        m = V['rois'].get(roi)
        if m is None or m.sum() < 64:
            continue
        nm = [c1name(*EXACT)] + (['c2_pt'] if has_c2(V) else [])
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
    res = {'rules': RULES, 'plan': P, 'rois': {}, 'contract': {}, 'missing': []}
    res['missing_workloads'] = [f'{wl}_{v}' for (wl, v), d in data.items() if d is None]
    ent = {}
    for d in data.values():
        if d is None:
            continue
        for k in (0, 1):
            for n, (e, x) in d['entry'][k].items():
                a = ent.setdefault(n, [0, 0]); a[0] += e; a[1] += x
    res['entry_stats'] = {n: {'entries': a[0], 'exhausted_frac': a[1] / max(a[0], 1)} for n, a in ent.items() if a[0] > 0}
    exh = {n: v['exhausted_frac'] for n, v in res['entry_stats'].items()}
    for fam, view, roi in GATED + CONTROL + DESCR:
        Vs = groups.get((fam, view), []); key = f'{fam}_{view}:{roi}'
        b = roi_block(Vs, roi, exh) if Vs else None
        if b is None:
            res['missing'].append(key); continue
        res['rois'][key] = b
        if (fam, view, roi) in GATED:
            res['contract'][key] = contract(Vs, roi)
    tf = Path(root) / 'A' / 'testsA.json'
    res['tests'] = json.loads(tf.read_text()) if tf.exists() else None
    gk = [f'{f}_{v}:{r}' for f, v, r in GATED]
    miss = [k for k in gk if k not in res['rois']]
    cok = all(res['contract'].get(k) and res['contract'][k]['ok'] for k in gk if k in res['rois'])
    tok = bool(res['tests'] and res['tests'].get('all_pass'))
    amiss = [k for k in gk if k in res['rois'] and (res['rois'][k].get('arms_missing') or res['rois'][k]['out_loss'] is None)]
    res['gated_arms_missing'] = amiss
    if miss or not cok or not tok or res['missing_workloads'] or amiss:
        out = 'A_NOT_EVALUABLE'
    else:
        L = [k for k in gk if res['rois'][k]['out_loss']]
        F = [k for k in L if res['rois'][k]['adequate_finite_high']]
        out = ('A_NO_OUTPUT_LOSS' if not L else 'A_REFINEMENT_FEASIBLE' if len(F) == len(L) else 'A_PARTIAL' if F
               else 'A_REFINEMENT_INSUFFICIENT')
        res['out_loss_rois'] = L; res['feasible_rois'] = F
    res.update({'gated_missing': miss, 'contract_ok': cok, 'tests_ok': tok, 'outcome': out})
    res['timing'] = {f'{wl}_{v}': {'s': d['time'], 's_camera': d['s_camera'], 'probe_s': d['probe_s'][0]} for (wl, v), d in data.items()
                     if d is not None}
    res['exhausted_max'] = max((max(d['exh'][k].values()) for d in data.values() if d is not None for k in (0, 1)), default=None)
    (Path(root) / 'A' / 'stageA.json').write_text(json.dumps(A3.fin(res), indent=1))
    print('outcome', out, 'missing', miss, 'contract_ok', cok, 'tests_ok', tok)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
