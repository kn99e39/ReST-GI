"""WL122 Stage B analysis: pooled debiased errors against the physical composition P, matched-budget paired comparisons, the
SEQ - DIR intermediate-projection split, state / byte / time accounting and the frozen Stage B verdicts. Writes tableB.json and
verdictsB.json. usage: analyzeb122.py run=<run dir>  (reads <run>/B/B_heldout_*.npz, <run>/B/metaB_heldout.json, <run>/testsB.json)"""
import glob, json, math, re, sys, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import verdictsb122 as VB

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ecro_rc121'))
import eval121 as E  # noqa: E402
import analyze122 as A  # noqa: E402


def seed_of(s):
    return zlib.crc32(s.encode()) % 100003


def main(run, split='heldout'):
    run = Path(run)
    tests = json.loads((run / 'testsB.json').read_text()) if (run / 'testsB.json').exists() else {}
    meta = json.loads((run / 'B' / f'metaB_{split}.json').read_text())
    opbytes = meta['ops']['A']['bytes']
    arm_bytes = {a: sum(opbytes['/'.join(map(str, k))] for k in ks) for a, ks in
                 ((a, [tuple(x) for x in v]) for a, v in meta['arms'].items())}
    parts = defaultdict(list); neg = defaultdict(list); tim = defaultdict(list); state = {}
    files = sorted(glob.glob(f'{run}/B/B_{split}_*.npz'))
    for fn in files:
        z = np.load(fn)
        keys = sorted({k.rsplit('/', 1)[0] for k in z.files if k.endswith('/A') and k.split('/')[0] in VB.SCEN and k.split('/')[1] != 'REF'})
        for k in keys:
            sc, arm, est = k.split('/')
            e, num, den, vr, va = E.debiased((z[f'{k}/A'], z[f'{k}/B']), (z[f'{sc}/REF/{est}/A'], z[f'{sc}/REF/{est}/B']))
            parts[(sc, est, arm)].append((num, den, vr, va))
        for k in z.files:
            if k.startswith('neg/') and k.endswith('/A'):
                neg[k[4:-2]].append(z[k].tolist())
            if k.startswith('time/') and k.endswith('/A'):
                tim[k[5:-2]].append(float(z[k][0]))
            if k.startswith('state/') and k.endswith('/A'):
                state[k[6:-2]] = z[k].tolist()
    T = {}
    for (sc, est, arm), p in parts.items():
        r = A.row(p, seed_of(f'{sc}/{est}/{arm}'))
        r['bytes'] = arm_bytes.get(f'{sc}/{arm}')
        T[f'{sc}|{est}|{arm}'] = r

    def g_rows(sc, est):
        return [(T[f'{sc}|{est}|{a}']['eps'], T[f'{sc}|{est}|{a}']['bytes'], a) for (s, e, a) in parts if s == sc and e == est and a.startswith('GSEQ_')]

    def compare(sc, est, arm, tag):
        g = VB.matched_grid(g_rows(sc, est), T[f'{sc}|{est}|{arm}']['bytes'])
        pr = A.paired(parts[(sc, est, arm)], parts[(sc, est, g)], seed_of(f'{tag}/{sc}/{est}/{arm}/{g}'))
        return dict(est=f'{sc}|{est}', arm=arm, matched_g=g, eps=T[f'{sc}|{est}|{arm}']['eps'], eps_g=T[f'{sc}|{est}|{g}']['eps'],
                    bytes=T[f'{sc}|{est}|{arm}']['bytes'], g_bytes=T[f'{sc}|{est}|{g}']['bytes'], state=T[f'{sc}|{est}|{arm}']['state'], **pr)
    rows, H = {}, {}
    for sc in VB.SCEN:
        for arm in ('SEQ_C11_2', 'DIR_C11_2', 'SEQ_C22_2', 'DIR_C22_2'):
            rows[f'{sc}/{arm}'] = [compare(sc, est, arm, 'b') for est in VB.GATED if (sc, est, arm) in parts]
            rows[f'{sc}/{arm}/floor_caustic'] = [compare(sc, 'floor_caustic', arm, 'bc')] if (sc, 'floor_caustic', arm) in parts else []
        H[sc] = {'H_COMP': VB.h_comp(rows[f'{sc}/SEQ_C11_2']), 'H_COMP_DIR': VB.h_comp(rows[f'{sc}/DIR_C11_2']),
                 'H_COMP_C22_2 (descriptive)': VB.h_comp(rows[f'{sc}/SEQ_C22_2'])}
        H[sc]['H_INTER'] = VB.h_inter(H[sc]['H_COMP'], H[sc]['H_COMP_DIR'])
    stage = VB.stage_b(H['B1']['H_COMP'], H['B2']['H_COMP'], H['B1']['H_INTER'], H['B2']['H_INTER'])
    # intermediate projection split: SEQ - DIR (same bases) and the grid's own GSEQ - GDIR at each level
    split = {}
    for sc in VB.SCEN:
        for est in VB.GATED + ('floor_caustic',):
            for a, b in (('SEQ_C11_2', 'DIR_C11_2'), ('SEQ_C22_2', 'DIR_C22_2')) + tuple((f'GSEQ_E_{l}', f'GDIR_{l}') for l in (1, 2, 4, 8)):
                if (sc, est, a) in parts and (sc, est, b) in parts:
                    split[f'{sc}|{est}|{a}-{b}'] = A.paired(parts[(sc, est, a)], parts[(sc, est, b)], seed_of(f'split/{sc}/{est}/{a}'))
    negs = {k: float(np.median(np.array(v)[:, 0] / np.maximum(np.array(v)[:, 1], 1e-300))) for k, v in neg.items()}
    D = {'tests_ok': bool(tests.get('all_ok')), 'H': H, 'STAGE_B': stage, 'rows': rows, 'split_seq_minus_dir': split,
         'arm_bytes': arm_bytes, 'intermediate_state_bytes (per stage, float32)': state, 'neg_frac_median': negs,
         'apply_secs_median': {k: float(np.median(v)) for k, v in tim.items()}, 'n_lights': len(files),
         'operator_build_secs': {r: {k: v for k, v in meta['ops'][r].items() if k != 'bytes'} for r in meta['ops']}}
    (run / 'tableB.json').write_text(json.dumps(T, indent=1, default=str))
    (run / 'verdictsB.json').write_text(json.dumps(D, indent=1, default=str))
    print('tests_ok', D['tests_ok']); print(json.dumps(H, indent=1)); print('STAGE_B', stage)
    for k, rr in rows.items():
        for r in rr:
            print(f"{r['est']:16s} {r['arm']:10s} {r['eps']:.4f} ({r['bytes']}) vs {r['matched_g']:10s} {r['eps_g']:.4f} ({r['g_bytes']})"
                  f"  d [{r['dlo']:+.4f}, {r['dhi']:+.4f}]")


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'], kw.get('split', 'heldout'))
