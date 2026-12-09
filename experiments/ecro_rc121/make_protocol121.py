"""WL121 protocol: writes protocol/rc121.json (constants, budgets, seeds, estimands, rules, code sha256) or checks the code against it.

usage: make_protocol121.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = ['geom121.py', 'layout121.py', 'rep121.py', 'eval121.py', 'jobs121.py', 'test121.py', 'bench121.py', 'analyze121.py',
        'verdicts121.py', 'chain121.sh', 'make_protocol121.py']
SHARED = ['../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py', '../ecro_d01b/lens_b.py', '../ecro_d01b/lens_analytic_b.py']
PRES = ['fig121.py']                       # presentation only (figures); hashed, not a decision input


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import eval121 as E, jobs121 as J, rep121 as R, verdicts121 as V, geom121 as G
    return {
        'batch': 'WL121 relationship-centric transport representation, rapid feasibility',
        'branch': 'ecro_dielectric',
        'objects': {k: list(map(str, v)) for k, v in E.OBJECTS.items()},
        'rois': E.ROIS, 'concentrated': sorted(map(list, E.CONCENTRATED)), 'control': sorted(map(list, E.CONTROL)),
        'reads': E.READS, 'renders': E.RENDERS, 'render_res': E.RENDER_RES, 'nq': E.NQ, 'room_levels': E.ROOM_LEVELS,
        'lights': {'heldout': 'common_d01.c2_lights()[128:160]', 'dev (development exposure only)': 'c2_lights()[96:128] and FIX_LIGHT',
                   'fixture (renders, descriptive)': 'FIX_LIGHT', 'dict (G_fit only)': 'sample_lights(default_rng(1210601), 1536, FIX_SPHERE_C)'},
        'arms_and_sources (rep121 docstring)': R.__doc__,
        'estimands (eval121 docstring)': E.__doc__,
        'read_camera': E.read_camera.__doc__,
        'arm naming': {'C_<lv>_<s>': 'primary candidate: relations with a KMIX-component mixture response',
                       'C1_<lv>_<s>': 'ablation: one Gaussian per relation', 'Cb_<lv>_p': 'C fed the binned (cell-uniform) source',
                       'G_<lv>_<room level>_<s>': 'ECRO-compatible cell table', 'Gfit_<s>': 'ridge table on ECRO input',
                       'Gstar_<room level>': 'reference cell average (information limit of the room cells; diagnostic)',
                       'O_<s>': 'exact per-ray correspondence (dielectric only)',
                       '<s>': "p = ECRO's practical NEE budget, d = dense constructible NEE set (2^20 rays)"},
        'development_changes_before_freeze (dev exposure: dev lights c2[96:128] + FIX_LIGHT only)': [
            'primary C = KMIX = 4 Gaussian mixture per relation (weighted EM); K = 1 kept as ablation C1 (diffuse dev: K = 1 poor)',
            'LZ through-lens read camera follows the light (read_camera); identical to WL119B VTL at FIX_LIGHT',
            'dense source regime renamed _d (constructible NEE set, not an oracle field); H_SRC three-state',
            'object job evaluates one input level at a time (LZ out of GPU memory with all levels resident)',
            'deterministic torch algorithms + host CDF sampling (T6 failed on CUDA atomic accumulation order)',
            'analytic 2x2 eig / Cholesky / inverse (cuSOLVER batched eigh failed at 3.8 M matrices)',
            'C_bin splat gets the same total sample budget as C (its MC noise exceeded its error)',
            'bootstrap seeds via crc32 (Python str hash is randomised per process)',
            'T4 revised twice: a 2 mm single-ray criterion and then a single-ray Mahalanobis criterion replaced by a 64-ray near-axis '
            'bundle + population calibration (relations calibrated: median Mahalanobis 1.09 / 0.93; single lens ray 14.1)'],
        'budget': J.BUD,
        'constants': {'PSRC': R.PSRC, 'NEM': R.NEM, 'SRC_POINT_SEED': R.SRC_POINT_SEED, 'SIGMA_MIN': R.SIGMA_MIN, 'R_DISK': R.R_DISK,
                      'GROUPS_DIEL': R.GROUPS_DIEL, 'N_FIT_MIN': R.N_FIT_MIN, 'W_MIN': R.W_MIN, 'KMIX': R.KMIX, 'EM_ITERS': R.EM_ITERS, 'SIG_FLOOR': R.SIG_FLOOR, 'HB': G.HB,
                      'KMAX': G.KMAX, 'IOR': G.IOR, 'FACE_RHO': G.FACE_RHO},
        'seeds': 'eval121.seed121: 1211000000 + base(kind) * 10^6 + (crc32(key) mod 997) * 1000 + idx',
        'rules': {'TOL': V.TOL, 'DIST_MARGIN': V.DIST_MARGIN, 'MIN_WINS': V.MIN_WINS, 'bootstrap': 'cluster over the 32 held-out lights, 2000',
                  'text': {n: getattr(V, n).__doc__ for n in ('three_state', 'h_conc', 'h_dist', 'h_src', 'h_reloc', 'material', 'architecture')}},
        'code_sha256': {f: sha(HERE / f) for f in CODE + SHARED},
        'presentation_sha256': {f: sha(HERE / f) for f in PRES if (HERE / f).exists()},
    }


if __name__ == '__main__':
    out = HERE / 'protocol' / 'rc121.json'
    if sys.argv[1] == 'write':
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(protocol(), indent=1, default=str), newline='\n')
        print('written', out)
    elif sys.argv[1] == 'amend':
        # amend <n> <text>: append-only amendment record with the current hashes of every code file (the frozen rc121.json is
        # never rewritten); check applies the amendments in order
        n = int(sys.argv[2]); fa = HERE / 'protocol' / f'rc121_amendment{n}.json'
        assert not fa.exists(), fa
        fa.write_text(json.dumps({'amendment': n, 'text': sys.argv[3], 'code_sha256': {f: sha(HERE / f) for f in CODE + SHARED}},
                                 indent=1), newline='\n')
        print('written', fa)
    else:
        p = json.loads(out.read_text())
        for fa in sorted((HERE / 'protocol').glob('rc121_amendment*.json'), key=lambda q: int(q.stem.split('amendment')[1])):
            am = json.loads(fa.read_text())
            p['code_sha256'].update(am['code_sha256'])
            print('applied', fa.name)
        bad = [f for f, h in p['code_sha256'].items() if sha(HERE / f) != h]
        print('hash mismatch:', bad) if bad else print('code matches protocol')
        sys.exit(1 if bad else 0)
