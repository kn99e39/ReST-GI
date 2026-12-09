"""WL123 Stage B analysis (CPU): utility of the candidate source encoding cd16 (G_R at the ECRO encoding, G_S at 16 angular sub-bins)
under the existing ECRO output, with ideal (oracle) tables, practical acquisition and a bounded EXC fit.
  python analyze123b.py ROOT PLAN.json  -> ROOT/B/stageB.json

Metric: the Stage A metric (analyzeD_b debiased block metric of two camera seeds, launch-jackknife SE, parts pooled; paired differences
with the paired launch jackknife). Reference of every contrast: the exact probes pt.X.
Combined outputs (class-1 probe out, class-2 probe out):
  P = (pt, pt)  exact output;
  A = (ec, ec)  the Stage A ECRO output arm (class 1: S1 25 cm read cell; class 2: the object's SA table);
  E = (es, ec)  the ECRO output chain: class 1 adds the object's outgoing sender table (SA level 1 m 1) where the room reads the object;
  F = (ef, ef)  E with the sender table fitted: T = EXC_A x G from one finite chain realisation (the existing ECRO EXC mechanism).
Inputs: X exact, c1 (ECRO encoding, oracle), c16 (both parts m 16, oracle), cd16 (candidate, oracle), p1 / pd16 (practical: G_S from the
existing recipe, one shared realisation; G_R oracle c1). Estimands c2 / c1 / high / img as Stage A.
Quantities (per ROI, estimand): e_<o>_<i> = eps(o.i); pot_E = e_E_c1 - e_E_X; gid_E = e_E_c1 - e_E_cd16 (ideal candidate gain under the
ECRO output chain); gid_A (same under the Stage A output); g16_E = e_E_c1 - e_E_c16; gp_E = e_E_p1 - e_E_pd16 (practical); gf = e_F_p1 -
e_F_pd16 (practical + fitted); gfo = e_F_c1 - e_F_cd16; descriptive: snd = e_E_X - e_A_X (what the sender table adds), prac = e_E_pd16 -
e_E_cd16, fitc = e_F_pd16 - e_E_pd16, keep = e_E_cd16 - e_E_c16.
First-object (B/first_<FAM>.npz; WL119B C.5 form): per light the debiased bin metric over the object's output slots of the direct-light
outgoing table, sqrt(sum (P_A - F_A)(P_B - F_B) / sum F_A F_B) with two chain realisations A / B (oracle tables: replica 0 with A, 1 with
B; practical: the shared realisation), pooled over the family's lights (sum / sum) with a light bootstrap CI."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import common_b as CB  # noqa: E402
import analyzeD_b as AD  # noqa: E402
import analyze123 as A3  # noqa: E402

OUTMAP = {'P': ('pt', 'pt'), 'A': ('ec', 'ec'), 'E': ('es', 'ec'), 'F': ('ef', 'ef')}
IN_ALL = ('X', 'c1', 'c16', 'cd16', 'p1', 'pd16')
GATED, CONTROL, DESCR = A3.GATED, A3.CONTROL, A3.DESCR
MAT = 0.02
OUT_SHARE = 0.5
COST_MAX = 16.0
RULES = {
    'G_ideal': f'gid_E (HIGH) ci95 lower bound > {MAT}',
    'G_prac': f'gp_E (HIGH) ci95 lower bound > {MAT}',
    'G_fit': f'gf (HIGH) ci95 lower bound > {MAT}',
    'masked': f'gid_A (HIGH) ci95 lower bound > {MAT} and not G_ideal (the improvement exists under the Stage A output but not under the '
              'output chain with the sender table)',
    'out_dom': f'e_E_X (HIGH) - 2 SE > {AD.TOL} and e_E_X >= {OUT_SHARE} e_E_c1 (with an exact source the ECRO output chain alone is '
               'inadequate and carries at least half of the baseline chain error)',
    'pot_material': f'pot_E (HIGH) ci95 lower bound > {MAT}',
    'harm': f'gid_E (HIGH) ci95 upper bound < -{MAT} (the candidate materially worsens the ROI); gated and control ROIs',
    'residual': f'e_F_pd16 (HIGH) - 2 SE > {AD.TOL} (the practical fitted candidate chain still inadequate)',
    'cost': f'candidate input state and EXC entries each <= {COST_MAX} x the ECRO encoding (measured from the built operators)',
    'outcome': 'first match: NOT_EVALUABLE (a focused test failed, a gated ROI missing, or the Stage A pt.X contract failing on a gated ROI); '
               'STOP_REGRESSION (harm on a gated or control ROI); STOP_OUTPUT_DOMINANT (out_dom on every gated ROI with pot_material, at '
               'least one such ROI; or no ROI with pot_material and out_dom on >= 1 gated ROI); STOP_OUTPUT_MASKS (no gated ROI with '
               'G_ideal and >= 1 masked gated ROI); STOP_NO_GAIN (no gated ROI with G_ideal); STOP_PRACTICAL (no gated ROI with G_ideal and '
               'G_prac); STOP_FITTING (no gated ROI with G_ideal, G_prac and G_fit); STOP_COST (cost rule fails); STOP_BOTTLENECK_MOVES '
               '(every gated ROI with G_ideal, G_prac and G_fit has residual); else SOURCE_PRESERVATION_SUPPORTED. All gates are reported '
               'whatever the label.',
    'tol': AD.TOL, 'material': MAT}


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
    sp = [float(z['spp']) for z in zs]
    keep = [int(x) for x in zs[0]['dec_keep']]; lbk = [int(x) for x in zs[0]['launch_blk_buckets']]
    return {'rois': R, 'names': names, 'cfg': cfg,
            'img': [{n: z['probe_img'][i].astype(np.float64).sum(2) for i, n in enumerate(names)} for z in zs],
            'blk': [{n: AD.pad_launch(z['probe_blk'], z['launch_blk'].shape[0])[i].astype(np.float64).sum((-2, -1)) for i, n in enumerate(names)}
                    for z in zs],
            'cam': [{b: z['dec'][..., keep.index(b), :].astype(np.float64) for b in keep} for z in zs],
            'camblk': [{b: z['launch_blk'][:, :, lbk.index(b), :].astype(np.float64).sum(-1) / sp[k] for b in lbk} for k, z in enumerate(zs)],
            'exh': [dict(zip(names, z['probe_exhausted'].tolist())) for z in zs],
            'entry': [{n: (int(e), int(x)) for n, e, x in zip(names, z['probe_entries'], z['probe_entry_exhausted'])} for z in zs],
            'probe_s': [dict(zip(names, z['probe_s'].tolist())) for z in zs], 'time': [float(z['s']) for z in zs]}


def has_c2(V):
    return 'c2_pt_X' in V['names']


def comb(V, k, kind, est, o, i):
    o1, o2 = OUTMAP[o]
    cl = (['c1', 'c2'] if has_c2(V) else ['c1']) if est in ('high', 'img') else [est]
    var = [f'{c}_{o1 if c == "c1" else o2}_{i}' for c in cl]; ref = [f'{c}_pt_X' for c in cl]
    d = V['img' if kind == 'i' else 'blk'][k]
    if any(n not in d for n in var):
        return None
    x = sum(d[n] for n in var); h = sum(d[n] for n in ref)
    if est == 'img':
        tot = V['cam'][k][A3.B_TOTAL] if kind == 'i' else V['camblk'][k][A3.B_TOTAL]
        return tot + x - h, tot
    return x, h


def parts(Vs, roi, est, o, i):
    lp, ip = [], []
    for V in Vs:
        m = V['rois'].get(roi)
        if m is None or m.sum() < 64:
            continue
        ci = [comb(V, k, 'i', est, o, i) for k in (0, 1)]; cb = [comb(V, k, 'b', est, o, i) for k in (0, 1)]
        if any(c is None for c in ci + cb):
            return None, None
        xi, hi = zip(*ci); xb, hb = zip(*cb)
        lp.append(AD.lpart(m, list(xb), list(hb))); ip.append(AD.ipart(m, list(xi), list(hi)))
    return lp, ip


def err(Vs, roi, est, o, i):
    lp, ip = parts(Vs, roi, est, o, i)
    if not lp:
        return None
    return A3.row(AD.judge(AD.metric(lp, ip)))


def diff(Vs, roi, est, a, b):
    la, ia = parts(Vs, roi, est, *a); lb, ib = parts(Vs, roi, est, *b)
    if not la or not lb:
        return None
    r = AD.metric_diff(la, ia, lb, ib)
    return {k: r.get(k) for k in ('delta', 'se', 'ci95', 'se_kind')}


DIFFS = {'pot_E': (('E', 'c1'), ('E', 'X')), 'pot_A': (('A', 'c1'), ('A', 'X')),
         'gid_E': (('E', 'c1'), ('E', 'cd16')), 'gid_A': (('A', 'c1'), ('A', 'cd16')), 'g16_E': (('E', 'c1'), ('E', 'c16')),
         'gp_E': (('E', 'p1'), ('E', 'pd16')), 'gf': (('F', 'p1'), ('F', 'pd16')), 'gfo': (('F', 'c1'), ('F', 'cd16')),
         'snd': (('E', 'X'), ('A', 'X')), 'prac': (('E', 'pd16'), ('E', 'cd16')), 'fitc': (('F', 'pd16'), ('E', 'pd16')),
         'keep': (('E', 'cd16'), ('E', 'c16'))}


def roi_block(Vs, roi):
    out = {'n_parts': sum(1 for V in Vs if V['rois'].get(roi) is not None and V['rois'][roi].sum() >= 64)}
    if out['n_parts'] == 0:
        return None
    ests = ('c2', 'c1', 'high', 'img') if has_c2(Vs[0]) else ('c1', 'high', 'img')
    for est in ests:
        e = {}
        for o in OUTMAP:
            for i in IN_ALL:
                r = err(Vs, roi, est, o, i)
                if r is not None:
                    e[f'e_{o}_{i}'] = r
        for k, (a, b) in DIFFS.items():
            r = diff(Vs, roi, est, a, b)
            if r is not None:
                e[k] = r
        out[est] = e
    return out


def lo(d):
    return d['ci95'][0] if d and d.get('ci95') is not None else None


def hi(d):
    return d['ci95'][1] if d and d.get('ci95') is not None else None


def gates(b):
    h = b['high']
    g = lambda k: (lo(h.get(k)) is not None and lo(h.get(k)) > MAT)
    eX, e1 = h.get('e_E_X'), h.get('e_E_c1')
    od = bool(eX and e1 and eX['eps'] is not None and eX['se'] is not None and e1['eps'] is not None
              and eX['eps'] - 2 * eX['se'] > AD.TOL and eX['eps'] >= OUT_SHARE * e1['eps'])
    ef = h.get('e_F_pd16')
    return {'G_ideal': g('gid_E'), 'G_prac': g('gp_E'), 'G_fit': g('gf'), 'pot_material': g('pot_E'),
            'masked': bool(g('gid_A') and not g('gid_E')), 'out_dom': od,
            'harm': bool(hi(h.get('gid_E')) is not None and hi(h.get('gid_E')) < -MAT),
            'residual': bool(ef and ef['eps'] is not None and ef['se'] is not None and ef['eps'] - 2 * ef['se'] > AD.TOL)}


def contract(Vs, roi):
    return A3.contract(Vs, roi)


def first_object(root, fam, nboot=2000):
    fn = Path(root) / 'B' / f'first_{fam}.npz'
    if not fn.exists():
        return None
    z = np.load(fn); wls = [str(w) for w in z['workloads']]
    out = {}
    for nm in ('c1', 'd16', 'p1', 'pd16'):
        num, den, fl = [], [], []
        for wl in wls:
            FA, FB = z[f'{wl}_FA'], z[f'{wl}_FB']; PA, PB = z[f'{wl}_PA_{nm}'], z[f'{wl}_PB_{nm}']
            num.append(float(((PA - FA) * (PB - FB)).sum())); den.append(float((FA * FB).sum()))
            fl.append(float((PA + PB).sum() / max((FA + FB).sum(), 1e-30)))
        num, den = np.array(num), np.array(den)
        rng = np.random.default_rng(123)
        bs = []
        for _ in range(nboot):
            ii = rng.integers(0, len(wls), len(wls))
            bs.append(np.sqrt(max(num[ii].sum(), 0) / den[ii].sum()))
        per = np.sqrt(np.maximum(num, 0) / np.maximum(den, 1e-300))
        out[nm] = {'pooled': float(np.sqrt(max(num.sum(), 0) / den.sum())), 'ci95': [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                   'per_light_q90': float(np.quantile(per, 0.9)), 'flux_median_unweighted': float(np.median(fl)), 'n_lights': len(wls)}
    return out


def main(root, plan):
    P = json.loads(Path(plan).read_text())
    data = {(wl, v): load(root, wl, v) for wl, views in P['workloads'].items() for v in views}
    groups = {}
    for fam, wls in P['families'].items():
        for view in {v for wl in wls for v in P['workloads'][wl]}:
            groups[(fam, view)] = [data[(wl, view)] for wl in wls if data.get((wl, view)) is not None]
    res = {'rules': RULES, 'plan': P, 'rois': {}, 'gates': {}, 'contract': {}, 'missing': []}
    for fam, view, roi in GATED + CONTROL + DESCR:
        Vs = groups.get((fam, view), []); key = f'{fam}_{view}:{roi}'
        b = roi_block(Vs, roi) if Vs else None
        if b is None:
            res['missing'].append(key); continue
        res['rois'][key] = b
        if (fam, view, roi) in GATED + CONTROL:
            res['gates'][key] = gates(b)
        if (fam, view, roi) in GATED:
            res['contract'][key] = contract(Vs, roi)
    res['first_object'] = {fam: first_object(root, fam) for fam in ('S', 'L')}
    res['cost'] = {fam: json.loads((Path(root) / 'B' / f'cost_{fam}.json').read_text()) if (Path(root) / 'B' / f'cost_{fam}.json').exists()
                   else None for fam in ('S', 'L')}
    tf = Path(root) / 'B' / 'testsB.json'
    res['tests'] = json.loads(tf.read_text()) if tf.exists() else None
    gk = [f'{f}_{v}:{r}' for f, v, r in GATED]; ck = [f'{f}_{v}:{r}' for f, v, r in CONTROL]
    miss = [k for k in gk if k not in res['rois']]
    cok = all(res['contract'].get(k) and res['contract'][k]['ok'] for k in gk if k in res['rois'])
    tok = bool(res['tests'] and res['tests'].get('all_pass'))
    G = res['gates']
    cost_ok = all(c is not None and c['state_ratio_cd16_vs_c1'] <= COST_MAX and c['operator_ratio_cd16_vs_c1'] <= COST_MAX
                  for c in res['cost'].values())
    if miss or not cok or not tok:
        out = 'NOT_EVALUABLE'
    elif any(G[k]['harm'] for k in gk + ck if k in G):
        out = 'STOP_REGRESSION'
    else:
        M = [k for k in gk if G[k]['pot_material']]
        if (M and all(G[k]['out_dom'] for k in M)) or (not M and any(G[k]['out_dom'] for k in gk)):
            out = 'STOP_OUTPUT_DOMINANT'
        elif not any(G[k]['G_ideal'] for k in gk) and any(G[k]['masked'] for k in gk):
            out = 'STOP_OUTPUT_MASKS'
        elif not any(G[k]['G_ideal'] for k in gk):
            out = 'STOP_NO_GAIN'
        elif not any(G[k]['G_ideal'] and G[k]['G_prac'] for k in gk):
            out = 'STOP_PRACTICAL'
        elif not any(G[k]['G_ideal'] and G[k]['G_prac'] and G[k]['G_fit'] for k in gk):
            out = 'STOP_FITTING'
        elif not cost_ok:
            out = 'STOP_COST'
        elif all(G[k]['residual'] for k in gk if G[k]['G_ideal'] and G[k]['G_prac'] and G[k]['G_fit']):
            out = 'STOP_BOTTLENECK_MOVES'
        else:
            out = 'SOURCE_PRESERVATION_SUPPORTED'
    res.update({'gated_missing': miss, 'contract_ok': cok, 'tests_ok': tok, 'cost_ok': cost_ok, 'outcome': out})
    res['timing'] = {f'{wl}_{v}': {'s': d['time'], 'probe_s': d['probe_s'][0]} for (wl, v), d in data.items() if d is not None}
    res['exhausted_max'] = max((max(d['exh'][k].values()) for d in data.values() if d is not None for k in (0, 1)), default=None)
    ent = {}
    for d in data.values():
        if d is None:
            continue
        for k in (0, 1):
            for n, (e, x) in d['entry'][k].items():
                a = ent.setdefault(n, [0, 0]); a[0] += e; a[1] += x
    res['entry_stats'] = {n: {'entries': a[0], 'exhausted_frac': a[1] / max(a[0], 1)} for n, a in ent.items() if a[0] > 0}
    (Path(root) / 'B' / 'stageB.json').write_text(json.dumps(A3.fin(res), indent=1))
    print('outcome', out, 'missing', miss, 'contract_ok', cok, 'tests_ok', tok, 'cost_ok', cost_ok)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
