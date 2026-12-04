"""WL116B POST HOC (descriptive; no decision role; written 2026-12-04 after the formal Stage B STOP_COMPRESSION_INADEQUATE).

Matched-noise source-transfer null for the s5 quantity. The formal s5 compares e_trans (modulation fitted on the FULL fixture-light table,
applied to the probe light) with e_same (fitted IN-SAMPLE on the full probe table). Part of e_trans / e_same > 1 is expected from estimator
noise alone (out-of-sample vs in-sample fit). This script separates the two at matched noise, using only existing tables (no construction):

  for each probe geometry, probe light k, rung n, evaluation half b of the probe table (a = 1 - b):
    e_fix   = error on probe half b of the modulation fitted on a fixture-light half table (mean over both fixture halves)
    e_indep = error on probe half b of the modulation fitted on the OTHER probe half a (same light, independent samples, same sample count)
    e_in    = error on probe half b of the modulation fitted on probe half b itself (in sample)
  M = mean(e_fix) / mean(e_indep): ~1 if the geometry-only modulation transfers across lights as well as across independent same-light
  samples; > 1 measures light dependence beyond estimator noise (the fixture and probe tables can differ in relative noise: sigma_f, sigma_p
  are reported). ratio_null = e_indep / max(e_in, sqrt2 sigma_p) is the same-light s5 analogue at half-table noise, ratio_h = e_fix / (same
  denominator) the cross-light one.

Errors are the frozen stageB116.rung_error (query-weighted relative L1 of the Ka = 8 luminance sub-bin table; capture-view weights).
One process per probe geometry (4 in parallel, OMP threads 4 each).

  python posthocB116b.py ROOT
"""
import json, math, os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = Path(__file__).resolve().parent


def _halves(T6, lum, W, Sm):
    out = []
    for par in (0, 1):
        w, L = T6.jsums(np.asarray(W), np.asarray(Sm), par)
        T8 = T6.tables_ka(w, L, 16, 8, 8); T1 = T6.tables_ka(w, L, 16, 1, 8)[:, :, :, 0, :]
        out.append({'T8': T8, 'T1': T1, 'L8': lum(T8).astype(np.float32)})
        del w, L
    return out


def work(args):
    root, gi = args
    sys.path.insert(0, str(HERE))
    import stageB116 as B
    T6, SA, C = B.T6, B.SA, B.C
    t0 = time.perf_counter()
    i, key, dg, g, l, pls = B.probe_geoms()[gi]
    tag = {SA.views()[t][0]: t for t in C.CAPTURE_VIEWS}[key]
    q4, qp = B.capture_weights(root, tag); q8 = B.q8_from_q4(q4)
    W, Sm, meta = SA.load_j(SA.jdir(root, dg, 'stageA/conJ'))
    assert np.array_equal(np.asarray(meta['pids']), qp)
    F = _halves(T6, B.lum, W, Sm); del W, Sm
    sig_f = 0.5 * B.qw_rel_l1(F[0]['L8'], F[1]['L8'], q8)
    GF = [{n: T6.fit_modulation(F[h]['T8'], F[h]['T1'], n) for n in T6.LADDER} for h in (0, 1)]
    out = {'key': key, 'digest': dg, 'capture_view': tag, 'sigma_fixture_full_table': sig_f, 'lights': {}}
    for k in range(len(pls)):
        W, Sm, mk = SA.load_j(root / 'stageB' / 'probeJ' / f'{dg}_L{k + 1}')
        assert np.array_equal(np.asarray(mk['pids']), qp)
        P = _halves(T6, B.lum, W, Sm); del W, Sm
        sig_p = 0.5 * B.qw_rel_l1(P[0]['L8'], P[1]['L8'], q8)
        GP = [{n: T6.fit_modulation(P[h]['T8'], P[h]['T1'], n) for n in T6.LADDER} for h in (0, 1)]
        per = {}
        for n in T6.LADDER:
            e_fix, e_ind, e_in = [], [], []
            for b in (0, 1):
                a = 1 - b
                e_fix += [B.rung_error(GF[h][n], n, P[b]['T1'], P[b]['L8'], q8) for h in (0, 1)]
                e_ind.append(B.rung_error(GP[a][n], n, P[b]['T1'], P[b]['L8'], q8))
                e_in.append(B.rung_error(GP[b][n], n, P[b]['T1'], P[b]['L8'], q8))
            den = max(float(np.mean(e_in)), math.sqrt(2) * sig_p, 1e-30)
            per[n] = {'J': int(T6.nbasis(n)), 'e_fix': float(np.mean(e_fix)), 'e_indep': float(np.mean(e_ind)), 'e_in': float(np.mean(e_in)),
                      'M_fix_over_indep': float(np.mean(e_fix) / max(np.mean(e_ind), 1e-30)),
                      'ratio_h_cross_light': float(np.mean(e_fix) / den), 'ratio_null_same_light': float(np.mean(e_ind) / den)}
        out['lights'][f'L{k + 1}'] = {'sigma_probe_full_table': sig_p, 'sigma_ratio_probe_over_fixture': sig_p / max(sig_f, 1e-30), 'rungs': per}
        del P, GP
    out['seconds'] = time.perf_counter() - t0
    print('POSTHOC_B', key, round(out['seconds'], 1),
          {L: round(v['rungs']['hat5x3']['M_fix_over_indep'], 4) for L, v in out['lights'].items()}, flush=True)
    return out


def main(root):
    root = Path(root)
    sys.path.insert(0, str(HERE))
    import stageB116 as B
    n = len(B.probe_geoms())
    with ProcessPoolExecutor(max_workers=n) as ex:
        res = list(ex.map(work, [(root, gi) for gi in range(n)]))
    od = root / 'analysis' / 'posthoc_B'; od.mkdir(parents=True, exist_ok=True)
    doc = {'label': 'POST HOC, descriptive, written after the formal Stage B STOP_COMPRESSION_INADEQUATE; no decision role; does not change any '
                    'frozen rule or verdict', 'method': __doc__, 'geometries': {r['key']: r for r in res}}
    (od / 's5_matched_noise_null.json').write_text(json.dumps(doc, indent=1))
    print('POSTHOC_B DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    sys.stdout.flush(); os._exit(0)
