"""WL122 Stage B protocol: writes protocol/cl122_stageB.json (scenarios, operators, budgets, seeds, estimands, rules, tests, code
sha256 including the frozen Stage A files) or checks the code against it. Stage A's protocol/cl122.json is not modified.

usage: make_protocolb122.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ['stageb122.py', 'testb122.py', 'analyzeb122.py', 'verdictsb122.py', 'chainb122.sh', 'make_protocolb122.py',
        'op122.py', 'jobs122.py', 'analyze122.py', 'verdicts122.py']
SHARED = ['../ecro_rc121/geom121.py', '../ecro_rc121/layout121.py', '../ecro_rc121/rep121.py', '../ecro_rc121/eval121.py',
          '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py', '../ecro_d01b/lens_b.py', '../ecro_d01b/lens_analytic_b.py']
PRES = ['figb122.py']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import stageb122 as B, verdictsb122 as VB, testb122 as TB
    return {
        'batch': 'WL122 Stage B (composition), entered through the frozen Stage A gate (STAGE_A = PROCEED_TO_B, rung C11_2)',
        'stage_a_result_known_at_this_freeze': 'yes (Stage A verdicts were computed before Stage B was designed; Stage B design, '
                                              'rules and budgets are fixed here before any Stage B evidence)',
        'design (stageb122 docstring)': B.__doc__,
        'object': B.OBJ, 'rung (gated)': B.RUNG, 'descriptive rung': B.DESC_RUNG, 'grid family': B.GRID, 'budget': B.BUDB,
        'lights': 'held-out common_d01.c2_lights()[128:160] (Stage A queries: eval121.queries with the Stage A seeds)',
        'seeds': 'Stage A seeds for T_S and the practical source; stageb122.seedB for every Stage B operator, source and reference',
        'rules': {'module': VB.__doc__, 'GATED': VB.GATED,
                  'text': {n: getattr(VB, n).__doc__ for n in ('h_comp', 'h_inter', 'stage_b')}},
        'tests': TB.__doc__,
        'development_before_freeze (dev lights only)': [
            'testb122 passes (TB1 0.023 / 1.000; TB2 0.040 / 0.981; TB3 B1 seq 1.026 dir 1.004, B2 seq 0.984 dir 1.010)',
            'diagnostic of the TB2 total ratio (dev, no estimand): A_rs at input level E integrates the incident flux over the E '
            'direction bins, which are defined about the PATCH-CENTRE normal (layout121, as in Stage A), so at E part of the local '
            'outward hemisphere of a large curved patch lies in no bin: A_rs(E) total / forward-encoded total 0.979 / 0.983 (two '
            'seeds), at level S 0.996 / 1.000. Kept unchanged (it is the Stage A object-cell domain); it enters the measured '
            'SEQ - DIR intermediate-projection difference',
            'one dev light at full scale for time / memory (development exposure: one dev light)'],
        'code_sha256': {f: sha(HERE / f) for f in CODE + SHARED},
        'presentation_sha256': {f: sha(HERE / f) for f in PRES if (HERE / f).exists()},
    }


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent / 'ecro_rc121'))
    out = HERE / 'protocol' / 'cl122_stageB.json'
    if sys.argv[1] == 'write':
        assert not out.exists(), 'frozen protocol exists; use amend'
        out.write_text(json.dumps(protocol(), indent=1, default=str), newline='\n')
        print('written', out)
    elif sys.argv[1] == 'amend':
        n = int(sys.argv[2]); fa = HERE / 'protocol' / f'cl122_stageB_amendment{n}.json'
        assert not fa.exists(), fa
        fa.write_text(json.dumps({'amendment': n, 'text': sys.argv[3], 'code_sha256': {f: sha(HERE / f) for f in CODE + SHARED}},
                                 indent=1), newline='\n')
        print('written', fa)
    else:
        p = json.loads(out.read_text())
        for fa in sorted((HERE / 'protocol').glob('cl122_stageB_amendment*.json'), key=lambda q: int(q.stem.split('amendment')[1])):
            p['code_sha256'].update(json.loads(fa.read_text())['code_sha256'])
            print('applied', fa.name)
        bad = [f for f, h in p['code_sha256'].items() if sha(HERE / f) != h]
        print('hash mismatch:', bad) if bad else print('code matches protocol')
        sys.exit(1 if bad else 0)
