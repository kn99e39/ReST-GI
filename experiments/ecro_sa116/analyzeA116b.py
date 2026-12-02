"""WL116B Stage A1 / A2 / A3 analysis (protocol protocol/sa116b.json).

  python analyzeA116b.py precision ROOT N LABEL TAG ...  frozen WL116A precision (analyzeA116a.precision_view, authoritative) of the
                                                         level-N tables at the listed SELECTION views (contact-valid only)
                                                         -> analysis/precision_{LABEL}.json; prints the geometry keys with >= 1 unqualified view
  python analyzeA116b.py failing  ROOT LABEL            print the geometry keys with an unqualified contact-valid view in precision_{LABEL}
  python analyzeA116b.py tags     ROOT [PILOT] KEY ...   print the SELECTION view tags (or only the pilot view tags) of the listed keys
  python analyzeA116b.py finalize ROOT                  per-geometry final level (analysis/levels.json), final precision matrix, and the
                                                         final-level link trees stageA/conJ/<digest> and stageA/streams/<file> for the
                                                         unchanged WL116 Stage B-H code
  python analyzeA116b.py decide   ROOT                  the ORIGINAL WL116 Stage A rule on the final tables + the predeclared WL116B outcome
                                                         mapping -> analysis/stageA3_decision.json (+ the stageA_decision.json bridge)
P2 reliability diagnostic (descriptive, no decision role): tile-block bootstrap (32 x 32 px tiles, 400 resamples, fixed seed) of the P2
99th percentile and the 1 / sqrt(2) nested-level consistency of P1 / P2 (N -> 2 N).
"""
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro_fd114'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import analyzeA116a as AX  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import metrics113 as MX  # noqa: E402
import stageA116 as SA  # noqa: E402
from a1_116a import window_stats  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

PILOT_KEYS = ('F3', 'F0', 'SEQ_A_lift_3', 'SEQ_B_slide_2')
PILOT_TAGS = ('F3_W0', 'F0_V0', 'SEQ_A_lift_3_V0', 'SEQ_B_slide_2_V0')
ARMS = AX.ARMS
WL116A_ROOT = C.REPO / 'results' / 'ecro_sa116a' / 'primary'


def vdict(tag):
    key, dg, g, l, cam, seeds = SA.views()[tag]
    return {'g': g, 'l': l, 'key': key, 'cls': 'SELECTION'}


def geometry_views(keys):
    """Amendment 1 (execution fix): the SELECTION view tags whose geometry (digest) is constructed under one of the listed geometry keys.
    A sequence state that repeats another state's geometry (same digest, same light) has no table of its own; its views are read from
    that geometry's table, so they belong to that geometry's view set (streams, precision, escalation, final level)."""
    dgs = {dg for k, dg, g, l in SA.geoms() if k in keys}
    return [t for t, v in SA.views().items() if v[1] in dgs]


def geometry_key_of_digest():
    return {dg: k for k, dg, g, l in SA.geoms()}


# ---------------------------------------------------------------------------------------------------- precision (generic, formula-identical)
def precision_generic(Mc, Rf, g3, kap, pc4, arm, boot=False):
    """the frozen P1-P3 of analyzeA116a.precision_view for one arm with half tables Mc[arm + 'h0'], Mc[arm + 'h1'] (tested equal to it)."""
    cen = g3['win_floor'] | g3['win_sphere_low'] | g3['silhouette']; sil = g3['silhouette']
    ref = 0.5 * (Rf[0] + Rf[1]); refm = float(np.mean(ref[sil] ** 2)) ** 0.5 if sil.any() else float('nan')
    limit = 1.10 * MX.rel_rmse(Mc[pc4], Rf, sil)
    h0, h1 = Mc[f'{arm}h0'], Mc[f'{arm}h1']
    dimg = (0.5 * (h0[0] + h0[1]) - 0.5 * (h1[0] + h1[1])) / 2
    p1 = math.sqrt(float(np.mean(dimg[sil] ** 2))) / refm if sil.any() else 0.0
    e0, _, _ = window_stats(h0, Rf, cen, kap); e1, _, _ = window_stats(h1, Rf, cen, kap)
    ys, xs = np.nonzero(cen)
    iv = np.zeros(cen.shape); im = np.zeros(cen.shape); iv[ys, xs] = ((e0 - e1) / 2) ** 2; im[ys, xs] = 1
    vs = np.sqrt((uniform_filter(iv, 5) / np.maximum(uniform_filter(im, 5), 1e-12))[ys, xs])
    p2 = float(np.percentile(vs, 99))
    p3 = []
    for m in ([g3['near']] if g3['near'].any() else []) + [x for x in g3['rings'] if x.any()]:
        p3.append(abs(MX.rel_bias(h0, Rf, m, kap)['b'] - MX.rel_bias(h1, Rf, m, kap)['b']) / 2)
    p3m = max(p3) if p3 else 0.0
    r = {'P1_sil_noise_rmse': p1, 'P1_limit_half': 0.5 * limit, 'P1': bool(p1 <= 0.5 * limit),
         'P2_window_noise_sd_p99': p2, 'P2': bool(p2 <= 0.005), 'P3_max_half_bias_diff': p3m, 'P3': bool(p3m <= 0.003)}
    r['qualified'] = bool(r['P1'] and r['P2'] and r['P3'])
    if boot:                                                   # diagnostic: tile-block bootstrap of the P2 percentile
        rng = np.random.default_rng(116002)
        tile = (ys // 32) * 1000 + (xs // 32); ut, inv = np.unique(tile, return_inverse=True)
        groups = [np.nonzero(inv == t)[0] for t in range(len(ut))]
        bs = []
        for _ in range(400):
            pick = rng.integers(0, len(groups), len(groups))
            bs.append(float(np.percentile(vs[np.concatenate([groups[t] for t in pick])], 99)))
        r['P2_boot_p05_p50_p95'] = [float(np.percentile(bs, q)) for q in (5, 50, 95)]
        r['P2_boot_frac_above_limit'] = float(np.mean(np.array(bs) > 0.005))
    return r


def precision(root, N, label, tags):
    root = Path(root); N = int(N); out = {}
    for tag in tags:
        v = vdict(tag)
        r = AX.precision_view(root, N, tag, v)                 # authoritative frozen implementation
        if not r['contact_valid']:
            out[tag] = r; continue
        st, gb = AB.load_refs(root, tag, dict(v, cls='HELD_SEEN'))
        ex = []
        for j in range(2):
            with np.load(root / 'stageA' / f'streams_n{N}' / f'stream_{tag}_{j}.npz') as z:
                ex.append({k: z[k] for k in z.files if k.startswith('hl|') or k.startswith('ro_')})
        _, g3, reg, Rf, Mc, kap = AB.view_gate(st, gb, v, ['PC4', 'J16_8', 'J16_8h0', 'J16_8h1', 'CARA8', 'CARA8h0', 'CARA8h1'], ex)
        for a in ('J16_8', 'CARA8'):
            gr = precision_generic(Mc, Rf, g3, kap, 'PC4', a, boot=True)
            assert all(abs(gr[k] - r[a][k]) <= 1e-12 * max(1.0, abs(r[a][k])) for k in ('P1_sil_noise_rmse', 'P2_window_noise_sd_p99', 'P3_max_half_bias_diff')), \
                'generic precision differs from the frozen implementation'
            r[a].update({k: gr[k] for k in gr if k.startswith('P2_boot')})
        out[tag] = r
        print('PRECISION', N, tag, {a: (r[a]['qualified'], round(100 * r[a]['P1_sil_noise_rmse'], 3), round(100 * r[a]['P1_limit_half'], 3),
                                        round(100 * r[a]['P2_window_noise_sd_p99'], 3), round(100 * r[a]['P3_max_half_bias_diff'], 3)) for a in ('J16_8', 'CARA8')}, flush=True)
    cv = {t: r for t, r in out.items() if r['contact_valid']}
    q = bool(cv) and all(cv[t][a]['qualified'] for t in cv for a in ('J16_8', 'CARA8'))
    V = SA.views(); dk = geometry_key_of_digest()                  # Amendment 1: failing GEOMETRY keys (via the view digest)
    failing = sorted({dk[V[t][1]] for t in cv if not all(cv[t][a]['qualified'] for a in ('J16_8', 'CARA8'))})
    res = {'N': N, 'label': label, 'views': out, 'PRECISION_QUALIFIED': q, 'failing_keys': failing}
    (root / 'analysis').mkdir(parents=True, exist_ok=True)
    C.jd(res, root / 'analysis' / f'precision_{label}.json')
    print('PRECISION_QUALIFIED', label, N, q, 'failing', ' '.join(failing), flush=True)
    return res


def failing(root, label):
    print(' '.join(json.loads((Path(root) / 'analysis' / f'precision_{label}.json').read_text())['failing_keys']))


# ---------------------------------------------------------------------------------------------------- final levels and link trees
def dlink(link, target):
    """directory link: POSIX symlink (Linux) or NTFS junction (Windows); execution only."""
    link, target = Path(link), Path(target)
    if link.exists():
        return
    if os.name == 'nt':
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], check=True, capture_output=True)
    else:
        os.symlink(target, link)


def levels(root):
    """final level per SELECTION geometry = the highest WL116B level whose streams exist for every view of the geometry."""
    root = Path(root); V = SA.views(); out = {}
    for key, dg, g, l in SA.geoms():
        tags = [t for t, v in V.items() if v[1] == dg]                # Amendment 1: every view read from this geometry's table
        lv = [N for N in (4096, 2048) if (root / 'stageA' / f'conJ_n{N}' / dg / 'DONE').exists() and
              all((root / 'stageA' / f'streams_n{N}' / f'stream_{t}_{j}.npz').exists() for t in tags for j in (0, 1))]
        out[key] = {'digest': dg, 'N': lv[0] if lv else None, 'views': tags}
    return out


def finalize(root):
    root = Path(root); L = levels(root)
    assert all(x['N'] for x in L.values()), 'a SELECTION geometry has no complete WL116B level'
    C.jd(L, root / 'analysis' / 'levels.json')
    (root / 'stageA' / 'conJ').mkdir(parents=True, exist_ok=True); (root / 'stageA' / 'streams').mkdir(parents=True, exist_ok=True)
    for key, x in L.items():
        dlink(root / 'stageA' / 'conJ' / x['digest'], root / 'stageA' / f'conJ_n{x["N"]}' / x['digest'])
        for t in x['views']:
            for j in (0, 1):
                dst = root / 'stageA' / 'streams' / f'stream_{t}_{j}.npz'
                if not dst.exists():
                    os.link(root / 'stageA' / f'streams_n{x["N"]}' / f'stream_{t}_{j}.npz', dst)
    dlink(root / 'stageA' / 'capture', C.REPO / 'results' / 'ecro_sa116' / 'primary' / 'stageA' / 'capture')
    print('FINALIZE', {k: x['N'] for k, x in L.items()}, flush=True)


# ---------------------------------------------------------------------------------------------------- A3 decision
def decide(root):
    root = Path(root); L = json.loads((root / 'analysis' / 'levels.json').read_text()); V = SA.views()
    Ld = {x['digest']: x['N'] for x in L.values()}                    # Amendment 1: level of the view's geometry (digest)
    rows, prec = {}, {}
    for tag, (key, dg, g, l, cam, seeds) in V.items():
        N = Ld[dg]; sd = root / 'stageA' / f'streams_n{N}'
        v = {'g': g, 'l': l, 'cls': 'SELECTION', 'key': key}
        r = AA.view_metrics(root, tag, v, sd, ARMS)
        r['key'] = key; r['capture'] = tag in C.CAPTURE_VIEWS; r['N'] = N
        rows[tag] = r
        if r['contact_valid']:
            prec[tag] = AX.precision_view(root, N, tag, v)
        print('A3', N, tag, r['contact_valid'], {a: (r['arms'][a]['R1L']['failing'], round(100 * (r['arms'][a]['b_near'] or 0), 2), r['arms'][a]['all_pass'])
                                                 for a in ('J16_4', 'J16_8', 'CARA8') if a in r['arms']}, flush=True)
    C.jd({'rows': rows, 'precision': prec}, root / 'analysis' / 'stageA3_metrics.json')
    R = list(rows.values())
    S = {a: AA.summary(R, a) for a in ARMS}
    seqs = {k: v for k, v in C.C115.sequences().items() if k in C.SELECTION_SEQ}
    track = AA.tracking(rows, seqs, ('PC4', 'CAR', 'J16_1', 'J16_4', 'J16_8', 'CARA4', 'CARA8'))
    n_cv = S['J16_8']['n']; need = math.ceil(0.9 * n_cv)
    cvt = [t for t, r in rows.items() if r['contact_valid']]
    out = {}
    for a in ('J16_8', 'CARA8'):
        unq = [t for t in cvt if not prec[t][a]['qualified']]
        fail_unq = [t for t in unq if not rows[t]['arms'][a]['all_pass']]
        r7 = AA.r7_all(track, a)
        out[a] = {'all_pass': S[a]['all_pass'], 'R7_all': r7, 'rule': bool(S[a]['all_pass'] >= need and r7),
                  'n_unqualified': len(unq), 'unqualified_views': unq, 'fraction_qualified': 1 - len(unq) / max(n_cv, 1),
                  'fails_even_if_unqualified_failures_passed': bool(S[a]['all_pass'] + len(fail_unq) < need or not r7)}
    J, F = out['J16_8'], out['CARA8']
    if J['rule'] and F['rule'] and J['n_unqualified'] == 0 and F['n_unqualified'] == 0:
        outcome = 'D_JOINT_AND_FORM_ADEQUATE'
    elif (not J['rule']) and J['fraction_qualified'] >= 0.9 and J['fails_even_if_unqualified_failures_passed']:
        outcome = 'B_JOINT_REPRESENTATION_NOT_ADEQUATE'
    elif J['rule'] and J['n_unqualified'] == 0 and (not F['rule']) and F['fraction_qualified'] >= 0.9 and F['fails_even_if_unqualified_failures_passed']:
        outcome = 'C_FORM_NOT_ADEQUATE'
    else:
        outcome = 'A_PRECISION_UNRESOLVED'
    agree = {a: float(np.mean([r['arms'][f'{a}h0']['all_pass'] == r['arms'][f'{a}h1']['all_pass'] for r in R if r['contact_valid'] and f'{a}h0' in r['arms']]))
             for a in ('J16_8', 'CARA8')}
    hist = json.loads(AX.WL116_METRICS.read_text())
    a1024 = WL116A_ROOT / 'analysis' / 'posthoc_pilot_gate_by_N.json'
    p1024 = json.loads(a1024.read_text())['views'] if a1024.exists() else {}
    per_view = {}
    for t, r in rows.items():
        if not r['contact_valid']:
            continue
        per_view[t] = {'N': r['N'], 'key': r['key'],
                       'WL116_n64': {a: {'all_pass': hist[t]['arms'][a]['all_pass'], 'R1L': hist[t]['arms'][a]['R1L']['failing'], 'b_near': hist[t]['arms'][a]['b_near']}
                                     for a in ('J16_4', 'J16_8', 'CARA8') if t in hist},
                       'WL116A_n1024': ({a: {'all_pass': p1024[t]['1024']['arms'][a]['all_pass'], 'R1L': p1024[t]['1024']['arms'][a]['R1L_failing'],
                                             'b_near': p1024[t]['1024']['arms'][a]['b_near']} for a in ('J16_4', 'J16_8', 'CARA8')} if t in p1024 else None),
                       'final': {a: {'all_pass': r['arms'][a]['all_pass'], 'R1L': r['arms'][a]['R1L']['failing'], 'b_near': r['arms'][a]['b_near'],
                                     'failing': [k for k, x in r['arms'][a]['pass'].items() if not x]} for a in ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8')}}
    dec = {'levels': {k: x['N'] for k, x in L.items()}, 'n_contact_valid': n_cv, 'need_all_pass': need, 'summary': S, 'tracking_R7': track,
           'R7_all': {a: AA.r7_all(track, a) for a in ('PC4', 'CAR', 'J16_1', 'J16_4', 'J16_8', 'CARA4', 'CARA8')},
           'JOINT_ADEQUATE': J['rule'], 'FORM_ADEQUATE': F['rule'], 'precision_vs_rule': out, 'OUTCOME': outcome, 'PROCEED': outcome.startswith('D_'),
           'replica_gate_agreement': agree, 'per_view': per_view, 'max_low_pairing_rel_l1': max(r['low_pairing_rel_l1'] for r in R)}
    C.jd(dec, root / 'analysis' / 'stageA3_decision.json')
    C.jd({'PROCEED': dec['PROCEED'], 'JOINT_ADEQUATE': J['rule'], 'FORM_ADEQUATE': F['rule'], 'mechanism_if_not_adequate': outcome, 'need_all_pass': need,
          'summary': S, 'source': 'WL116B stageA3_decision.json (per-geometry levels %s)' % dec['levels']}, root / 'analysis' / 'stageA_decision.json')
    print(json.dumps({k: dec[k] for k in ('levels', 'n_contact_valid', 'need_all_pass', 'JOINT_ADEQUATE', 'FORM_ADEQUATE', 'OUTCOME')}), flush=True)
    print(json.dumps({a: (S[a]['all_pass'], S[a]['R1L_failing_total'], round(100 * S[a]['near_bias_mean'], 2)) for a in ('PC4', 'CAR', 'J16_4', 'J16_8', 'CARA4', 'CARA8')}), flush=True)


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    if cmd == 'precision':
        precision(root, rest[0], rest[1], rest[2:])
    elif cmd == 'failing':
        failing(root, rest[0])
    elif cmd == 'tags':                                       # all SELECTION view tags of the listed geometry keys (pilot views if 'PILOT')
        V = SA.views()
        print(' '.join(geometry_views(rest)) if rest[0] != 'PILOT' else          # Amendment 1: views by geometry digest
              ' '.join(t for t in PILOT_TAGS if V[t][0] in rest[1:]))
    elif cmd == 'finalize':
        finalize(root)
    elif cmd == 'decide':
        decide(root)
    sys.stdout.flush(); os._exit(0)
