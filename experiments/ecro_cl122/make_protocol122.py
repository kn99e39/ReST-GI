"""WL122 protocol: writes protocol/cl122.json (candidate, ladder, budgets, seeds, estimands, rules, code sha256) or checks the code
against it (append-only amendments).

usage: make_protocol122.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ['op122.py', 'jobs122.py', 'test122.py', 'analyze122.py', 'verdicts122.py', 'chain122.sh', 'make_protocol122.py']
SHARED = ['../ecro_rc121/geom121.py', '../ecro_rc121/layout121.py', '../ecro_rc121/rep121.py', '../ecro_rc121/eval121.py',
          '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py', '../ecro_d01b/lens_b.py', '../ecro_d01b/lens_analytic_b.py']
PRES = ['fig122.py', 'dev122.py']             # presentation / development only; hashed, not decision inputs


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import op122 as P, jobs122 as J, verdicts122 as V, test122 as T
    import eval121 as E
    return {
        'batch': 'WL122 continuous local transport operator, rapid feasibility (Stage A; Stage B only through the frozen gate, '
                 'implemented and frozen separately before its evidence)',
        'branch': 'ecro_dielectric', 'machine': 'local RTX 5080 (owner placement)',
        'candidate (op122 docstring)': P.__doc__,
        'ladder (din, dout, room level) at the primary input level E (O: E1)': J.LADDER,
        'constant-basis control': 'd = 0 of the same construction = WL121 cell table G (test T1, max rel 2e-8)',
        'grid refinement family': {'input levels': 'E / S / F (O: E1 / S1)', 'room levels': J.BUD['G_LEVELS']},
        'objects': {k: list(map(str, v)) for k, v in E.OBJECTS.items()},
        'gated concentrated': V.GATED_CONC, 'descriptive concentrated': V.DESC_CONC, 'distributed': V.DIST,
        'lights': {'heldout': 'common_d01.c2_lights()[128:160] (WL121 held-out)', 'dev (development exposure only)': 'c2_lights()[96:128]',
                   'fixture (renders, descriptive)': 'FIX_LIGHT'},
        'reference reuse': 'held-out / fixture REF halves, query points, Gstar and the relation arm R are read from the WL121 run '
                           '(LabServer69); the job checks query equality and read pixel counts; every G and C arm is computed here on '
                           'identical samples (sources regenerated with the WL121 seeds; practical sphere source bitwise identical across '
                           'machines, lens / dense sources not bitwise, so R is descriptive only)',
        'budget': J.BUD,
        'seeds': 'eval121.seed121 (WL121 seeds; construction seed cons/<obj>/<level>/<A|B>)',
        'rules': {'TOL': V.TOL, 'DIST_MARGIN': V.DIST_MARGIN, 'COEF_CAP': V.COEF_CAP, 'bootstrap': 'cluster over the 32 held-out lights, 2000',
                  'module': V.__doc__,
                  'text': {n: getattr(V, n).__doc__ for n in ('three_state', 'matched_grid', 'h_eff', 'h_dist', 'h_src', 'stage_b_gate', 'stage_a')}},
        'tests': T.__doc__,
        'development_changes_before_freeze (dev exposure: dev lights only; no held-out evidence seen)': [
            'construction completes T = K G^-1 per input-cell chunk in float32 and stores it on the host; application moves one '
            'configuration to the GPU at a time (the first dev probe accumulated level-8 full-dimension moments in float64 and '
            'overcommitted the 16 GB card; killed)',
            'painting integrates the reconstructed irradiance exactly over each evaluation bin (midpoint rule gave a 1e-5 energy error)',
            'T4 first compared the operator against a practical source (a representation-error measurement, not the contract); '
            'replaced by projection exactness in expectation for a source in the polynomial span; T4 sample count raised for O '
            '(32 cells: the first count was noise-limited at 0.12 against 0.05)',
            'refinement grids (input levels S / F) are built by the d = 0 path of op122 (identical to WL121 G on the same samples, '
            'T1) instead of rep121.construct, whose int64 / float64 GPU storage reached 15.9 GB on the 16 GB card',
            'empty branch / chunk guard in construct (a lens chunk had no valid room hit in one branch: reshape error)',
            'ladder (din, dout, level) = (1,1,2), (1,1,4), (2,2,2), (2,2,4); level-8 outputs with dout > 0 not included (the d = 0 '
            'level-8 table is 2.9x the level-4 one, so (2,2,8) would be about 9-11 GB per dielectric object, above COEF_CAP)',
            'COEF_CAP = 4 GiB set after the development size probe (operator sizes S / LZ / O: (2,2,4) 3.17 / 3.76 / 0.05 GB; '
            '(2,2,2) 0.93 / 1.19 / 0.014 GB); every ladder rung is below it; the development probe (4 dev lights) also showed '
            'dev-light errors (disclosed in the worklog), which did not change the ladder or any rule',
            'EXPOSURE DISCLOSURE: the end-to-end pipeline smoke test (jobs -> analyze -> figures) was run on 2 HELD-OUT lights at '
            'scale 0.02 (instead of development lights) and its analysis output was printed before this freeze; nothing (ladder, '
            'rules, thresholds, cap, estimands) was changed after it; the smoke files are not part of the evidence'],
        'code_sha256': {f: sha(HERE / f) for f in CODE + SHARED},
        'presentation_sha256': {f: sha(HERE / f) for f in PRES if (HERE / f).exists()},
    }


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent / 'ecro_rc121'))
    out = HERE / 'protocol' / 'cl122.json'
    if sys.argv[1] == 'write':
        out.parent.mkdir(exist_ok=True)
        assert not out.exists(), 'frozen protocol exists; use amend'
        out.write_text(json.dumps(protocol(), indent=1, default=str), newline='\n')
        print('written', out)
    elif sys.argv[1] == 'amend':
        n = int(sys.argv[2]); fa = HERE / 'protocol' / f'cl122_amendment{n}.json'
        assert not fa.exists(), fa
        fa.write_text(json.dumps({'amendment': n, 'text': sys.argv[3], 'code_sha256': {f: sha(HERE / f) for f in CODE + SHARED}},
                                 indent=1), newline='\n')
        print('written', fa)
    else:
        p = json.loads(out.read_text())
        for fa in sorted((HERE / 'protocol').glob('cl122_amendment*.json'), key=lambda q: int(q.stem.split('amendment')[1])):
            p['code_sha256'].update(json.loads(fa.read_text())['code_sha256'])
            print('applied', fa.name)
        bad = [f for f, h in p['code_sha256'].items() if sha(HERE / f) != h]
        print('hash mismatch:', bad) if bad else print('code matches protocol')
        sys.exit(1 if bad else 0)
