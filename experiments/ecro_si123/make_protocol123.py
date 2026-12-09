"""WL123 protocol: writes protocol/si123.json (Stage A design, workloads, seeds, estimands, rules, code sha256) or checks the code
against it (append-only amendments).

usage: make_protocol123.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CODE = ['tracer123.py', 'jobs123.py', 'test123.py', 'analyze123.py', 'chain123.sh', 'make_protocol123.py', 'protocol/plan123.json']
SHARED = ['../ecro_d01b/tracer_b.py', '../ecro_d01/tracer_d01.py', '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py',
          '../ecro_d01b/lens_b.py', '../ecro_d01b/analyzeD_b.py', '../ecro_d01b/stats_b.py', '../ecro_d01b/stageD_b.py']
PRES = ['dev123_t0.py', 'dev123_t1.py', 'dev123_diag.py', 'dev123_energy.py', 'dev123_roi.py']     # development only; hashed, not decision inputs
PFILE = HERE / 'protocol' / 'si123.json'


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import tracer123 as T, jobs123 as J, analyze123 as A, test123 as TT
    plan = json.loads((HERE / 'protocol' / 'plan123.json').read_text())
    return {
        'batch': 'WL123 ECRO source information preservation, Stage A (bottleneck attribution; Stage B only through the frozen outcome, '
                 'designed and frozen separately before its evidence)',
        'branch': 'ecro_dielectric', 'machine': 'local RTX 5080 (owner placement 2026-12-08)',
        'tracer (tracer123 docstring)': T.__doc__, 'jobs (jobs123 docstring)': J.__doc__, 'analysis (analyze123 docstring)': A.__doc__,
        'encodings (level, m)': T.ENC, 'incident-table sampling level': T.FINE, 'state size relative to ECRO': A.STATE_X,
        'probe variants': [list(map(str, v)) for v in J.variants('S128')], 'probe K': J.K_PROBE,
        'plan': plan,
        'gated ROIs (family, view, roi)': A.GATED, 'control ROIs': A.CONTROL, 'descriptive ROIs': A.DESCR,
        'rules': A.RULES, 'tests': TT.__doc__,
        'existing evidence reused (not re-measured)': {
            'first-object / operator (WL119B Stage C)': 'linear decoder floor 0.027; cell-uniform chain predictor 0.4455; encoding ladder '
                                                       'spr_m16 0.075 at 256x the state, lens: no encoding passes; E1 decoder transfer 0.394',
            'output representation (WL119B Stage D)': 'floor caustic spatial 0.471 / 0.171 / 0.066 (coarse / spr / f8), angular m1 0.224, '
                                                      'best candidate f8_m4 0.147; coarse oracle table read at the camera 0.446-0.477; '
                                                      'through-lens class 1: 25 cm 0.434, 6.25 cm 0.0996',
            'fitting (WL119B Stage E)': 'held-out ~0.11 for every input contract incl. the oracle; fitted tables exceed the oracle table at '
                                        'the camera by 0.020-0.031',
            'room E1 input (WL120 Stage C)': 'light-side push 0.012 / 0.04 (patch / bin), binned glass sender F1_8 0.49 / 0.67, opaque '
                                             'control 0.09 / 0.34'},
        'development_changes_before_freeze (training light 0 / lens fixture with development seeds; no held-out evidence seen)': [
            'incident tables sample directions uniformly in the hemisphere of the true normal (cos-weighted means) instead of cosine '
            'sampling: the lowest rings of the m16 encodings were empty with cosine sampling; the slot measure W uses 4x untraced '
            'directions',
            'ndir raised from 2048 to 65536 per fine cell after the development check (s16 median traced samples per slot 2 -> ~64; empty '
            'traced slots bias G_R low)',
            'the class-1 binned walk records no first-interaction lobe (the WL119B class-1 probe has none)',
            'a 1,509-read subset comparison suggested a 15 % binned deficit; the full per-exit diagnostic (212k class-2 reads) gave G / '
            'exact continuation 0.985 (c1) -> 1.0016 (s16): the subset result was noise',
            'G_S energy against the ECRO source() recipe (16 points per patch) differed by 6 %: the 16-point recipe sampling error (with '
            '256 / 1024 points 0.998 / 1.008); T4 uses 1024 points',
            'the lens workload: the development passes ran the lens fixture LZ (fixture light, development seeds) and showed a large '
            'source-side term on the through-lens focal ROI; LZ is therefore excluded from the evidence and the gated lens workloads are '
            'the WL121 held-out lens configurations L<li> (fixture lens + C2 held-out light li) with the light-relative through-lens camera '
            'VTLL (WL121 eval121.read_camera); VTLL lights = the 20 lights whose through_focal ROI has >= 64 px (geometry only, '
            'dev123_roi.py); no rule, tolerance or estimand was changed after the development passes (the outcome rule text was drafted '
            'before them)',
            'development exposure (training light 0 / 1, lens fixture; dev seeds): sphere floor caustic HIGH e_out 0.261, e_in c1 0.216, '
            'e_comb c1 0.287, pot 0.026; lens fixture through_focal HIGH e_out 0.434, e_in c1 0.559, e_comb c1 0.648, pot 0.214, gain c16 '
            '0.167; opaque control pot ~0; disclosed in the worklog',
            'probe passes run NPAR = 4 concurrent processes (host-bound walks; GPU 18 % with one process; 3 concurrent passes took 153 s '
            'for 3 passes vs ~110 s each alone, peak 8.5 GB)',
            'tests: T3 first checked B(2a + 3b) = 2 B(a) + 3 B(b) and failed on class 1 (0.41): the class-1 probe is affine in the table '
            '(contributions before the first object visit do not depend on it); corrected to B(2a + 3b) = 2 B(a) + 3 B(b) - 4 B(0) '
            '(passes, 2e-7); T5 first required bit identity and failed at 1e-7 relative (order of atomic float accumulation, '
            'nondeterministic); tolerance 1e-5 of the image maximum'],
        'code_sha256': {p: sha(p) for p in CODE + SHARED + PRES},
        'amendments': []}


def main():
    cmd = sys.argv[1]
    if cmd == 'write':
        if PFILE.exists():
            raise SystemExit('protocol exists (append-only: use amend)')
        PFILE.write_text(json.dumps(protocol(), indent=1, default=str))
        print('written', PFILE)
    elif cmd == 'check':
        P = json.loads(PFILE.read_text())
        bad = [p for p, h in P['code_sha256'].items() if sha(p) != h]
        for a in P['amendments']:
            for p, h in a.get('code_sha256', {}).items():
                if sha(p) == h and p in bad:
                    bad.remove(p)
        print('mismatch', bad)
        sys.exit(1 if bad else 0)
    elif cmd == 'amend':
        P = json.loads(PFILE.read_text())
        P['amendments'].append({'n': int(sys.argv[2]), 'text': sys.argv[3], 'code_sha256': {p: sha(p) for p in CODE + SHARED + PRES}})
        PFILE.write_text(json.dumps(P, indent=1, default=str))
        print('amended', sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
