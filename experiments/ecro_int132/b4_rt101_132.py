"""WL132 Stage B check B4: scene86 dynamic parity (WL100 checkpoints, WL101 rt101 arm B vs frozen arm A), run unchanged.
Arm A (frozen stack, legacy venv, Mitsuba 3.5.1): experiments/ecro_dyn101/dump_a101.py <case> <dump.npz> test:0,1,2.
Arm B (new venv, Mitsuba 3.9.1, frozen replay FREEZE=1): experiments/ecro_dyn101/cmp_b101.py <case> <dump.npz> <cmp.json>.
Judged with the frozen WL101 correctness tolerances (experiments/ecro_dyn101/protocol/dyn101.json 'correctness'):
  state hit/bin mismatch fraction <= 1e-4; source max rel <= 1e-5; table rel L1 <= 1e-4 and max rel <= 1e-2;
  same-seed frame per component mean|B-A|/mean|A| <= 1e-4 at 1 and 4 spp; selective update equals full rebuild.
  python b4_rt101_132.py --out DIR      (exit 0 iff every case passes)
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DYN = REPO / 'experiments' / 'ecro_dyn101'
NEW = r'C:\Users\dna10\rest_rt117_venv\Scripts\python.exe'
LEG = str(REPO / 'external' / '8dna26' / '.venv-cu128' / 'Scripts' / 'python.exe')
SPEC = 'test:0,1,2'


def run(py, args, log, env_extra=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', **(env_extra or {}))
    with open(log, 'w', encoding='utf-8') as f:
        return subprocess.run([py, '-B'] + args, cwd=str(DYN), stdout=f, stderr=subprocess.STDOUT, env=env, timeout=3600).returncode


def judge(cmp, dump):
    import numpy as np
    Z = np.load(dump)
    rows = []
    ok = True
    for n, r in enumerate(cmp['states']):
        nrec = Z[f's{n}_hit'].size
        c = {'config': r['config'],
             'hit_mismatch_frac': r['hit_mismatch'] / nrec, 'state_ok': r['hit_mismatch'] / nrec <= 1e-4,
             'src_rel_max': r['src_rel_max'], 'src_ok': r['src_rel_max'] <= 1e-5,
             'B_rel_l1': r['B_rel_l1'], 'B_rel_max': r['B_rel_max'], 'table_ok': r['B_rel_l1'] <= 1e-4 and r['B_rel_max'] <= 1e-2,
             'selective_equals_full': r['selective_equals_full']}
        fr = {}
        for spp in (1, 4):
            for comp, v in r[f'frame{spp}'].items():
                fr[f'{spp}spp_{comp}'] = v['mean_abs_over_mean']
        c['frame_mean_abs_over_mean'] = fr
        c['frame_ok'] = all(v <= 1e-4 for v in fr.values())
        c['pass'] = bool(c['state_ok'] and c['src_ok'] and c['table_ok'] and c['frame_ok'] and c['selective_equals_full'])
        ok &= c['pass']
        rows.append(c)
    return ok, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', nargs='*', default=['near', 'sss'])
    A = ap.parse_args()
    out = Path(A.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    res = {'check': 'B4 scene86 dynamic parity (WL101 rt101 arm B vs arm A)', 'spec': SPEC, 'cases': {}}
    allok = True
    for case in A.cases:
        dump = out / f'a101_{case}.npz'; cmpj = out / f'cmp_b101_{case}.json'
        rc_a = run(LEG, [str(DYN / 'dump_a101.py'), case, str(dump), SPEC], out / f'dump_a101_{case}.log', {'D01_LOOP_RECORD': '0'})
        rc_b = run(NEW, [str(DYN / 'cmp_b101.py'), case, str(dump), str(cmpj)], out / f'cmp_b101_{case}.log', {'FREEZE': '1'}) if rc_a == 0 else None
        c = {'rc_dump_a': rc_a, 'rc_cmp_b': rc_b}
        if rc_a == 0 and rc_b == 0 and cmpj.exists():
            ok, rows = judge(json.loads(cmpj.read_text()), dump)
            c.update(pass_=ok, states=rows)
        else:
            c['pass_'] = False
        allok &= c['pass_']
        res['cases'][case] = c
    res['pass'] = bool(allok)
    (out / 'b4_result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('B4', 'PASS' if allok else 'FAIL')
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
