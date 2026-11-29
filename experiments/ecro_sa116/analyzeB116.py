"""WL116 Stage B analysis and the frozen mechanical selection (protocol stage_B.selection_rule; SELECTION views only).

  python analyzeB116.py ROOT   -> analysis/stageB_metrics.json, analysis/stageB_decision.json
For every ladder rung CMP_<rung>: approved-gate quantities at every SELECTION view (Stage B streams merged with the Stage A streams of
the same seeds: PC4 is the R5 RMSE control, CARA8 the explicit joint deployable form), R7 over the tracked SELECTION sequences, and the
s5 source-transfer ratio from analysis/stageB_tensor.json. The selected rung is the FIRST in ladder order satisfying s1-s5; otherwise
STOP_COMPRESSION_INADEQUATE.
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115')); sys.path.insert(0, str(HERE.parent / 'ecro_sss113'))
sys.path.insert(0, str(HERE.parent / 'ecro_fd114'))
import common116 as C  # noqa: E402
import analyzeA116 as AA  # noqa: E402
import stageA116 as SA  # noqa: E402
import tracer116 as T6  # noqa: E402

CMP = tuple(f'CMP_{r}' for r in T6.LADDER)


def main(root):
    root = Path(root); an = root / 'analysis'
    V = SA.views(); rows = {}
    dirs = [root / 'stageA' / 'streams', root / 'stageB' / 'streams']
    for tag, (key, dg, g, l, cam, seeds) in V.items():
        if not all((dd / f'stream_{tag}_1.npz').exists() for dd in dirs):
            continue
        v = {'g': g, 'l': l, 'cls': 'SELECTION', 'key': key}
        r = AA.view_metrics(root, tag, v, dirs, ('PC4', 'CAR', 'CARA8', 'J16_8') + CMP)
        r['key'] = key
        rows[tag] = r
        print('B', tag, r['contact_valid'], {a: (r['arms'][a]['R1L']['failing'], round(100 * (r['arms'][a]['b_near'] or 0), 2), r['arms'][a]['all_pass'])
                                             for a in ('CARA8', 'CMP_hat2x1', 'CMP_hat3x1', 'CMP_pcs4') if a in r['arms']}, flush=True)
    C.jd(rows, an / 'stageB_metrics.json')
    R = list(rows.values())
    S = {a: AA.summary(R, a) for a in ('PC4', 'CAR', 'CARA8', 'J16_8') + CMP}
    seqs = {k: v for k, v in C.C115.sequences().items() if k in C.SELECTION_SEQ}
    track = AA.tracking(rows, seqs, ('CARA8',) + CMP)
    tz = json.loads((an / 'stageB_tensor.json').read_text()) if (an / 'stageB_tensor.json').exists() else {}
    n = S['CARA8']['n'] if S.get('CARA8') else 0
    ref = S.get('CARA8')
    rule = {}; selected = None
    for rung in T6.LADDER:
        a = f'CMP_{rung}'; s = S.get(a)
        if not (s and ref):
            rule[rung] = None
            continue
        ratios = [tz['s5'][k][L][rung]['ratio'] for k in tz.get('s5', {}) for L in tz['s5'][k]]
        med = float(np.median(ratios)) if ratios else float('nan')
        r = {'s1': s['all_pass'] >= ref['all_pass'] - max(2, math.ceil(0.05 * n)),
             's2': s['R1L_failing_total'] <= 1.25 * ref['R1L_failing_total'] + 50,
             's3': abs(s['near_bias_mean'] - ref['near_bias_mean']) <= 0.005,
             's4': AA.r7_all(track, a),
             's5': bool(ratios) and med <= 1.25}
        r = {k: bool(v) for k, v in r.items()}
        rule[rung] = dict(r, s5_median_ratio=med, n_s5=len(ratios), all_pass=s['all_pass'], R1L=s['R1L_failing_total'], near_bias=s['near_bias_mean'],
                          J=T6.nbasis(rung))
        if selected is None and all(r.values()):
            selected = rung
    dec = {'n_contact_valid': n, 'summary': S, 'tracking_R7': track, 'rule': rule, 'reference_CARA8': ref,
           'SELECTED': selected, 'STOP_COMPRESSION_INADEQUATE': selected is None,
           'selected_J': T6.nbasis(selected) if selected else None,
           'tensor_rung_errors': tz.get('rung_errors'), 'ladder_order': list(T6.LADDER)}
    C.jd(dec, an / 'stageB_decision.json')
    print(json.dumps({'SELECTED': selected, 'rule': {k: (None if v is None else {kk: v[kk] for kk in ('s1', 's2', 's3', 's4', 's5', 'all_pass', 'R1L')})
                                                      for k, v in rule.items()}}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    import os; sys.stdout.flush(); os._exit(0)
