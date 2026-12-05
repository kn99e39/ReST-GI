"""WL119B (D01B) job plans (frozen sample budgets; see protocol/d01b.json). Writes job files for jobs_b.py.
  python plan_b.py ROOT STAGE [scale]
STAGE: A0 A C0 Csrc Cmisc Cpost Cver D Dpr Dho Dval Dval2 E0 Efit Ecam
  Efit reads ROOT/E/ladder_next.json (written by analyzeE_b.py ladder): the fits of the next ladder step.
  Ecam reads ROOT/E/ladder_state.json final_tags: camera passes with seeds 0 and 1 per fitted tag, held-out light and view.
scale (development only): divides every sample budget (default 1 = the frozen budgets)."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402

# ------------------------------------------------------------------------------------------------ frozen budgets
B = {
    'ref_spp_pass': 32768, 'ref_passes': 4,            # new fixture-views: 4 independent passes (jackknife sigma)
    'dec_spp_v0': 2048, 'dec_spp_other': 1024,         # WL119A budgets (V0 / other cameras), 2 seeds
    'deploy_spp': [1, 4, 16], 'deploy_reps': 16,
    'photons': 1 << 26, 'photon_reps': 4,
    'lens_analytic_n': 1 << 24, 'lens_analytic_reps': 4,
    'tab_room': 65536, 'tab_glass': 16384,             # WL119A coarse table budget (D tables: LZ, M, N)
    'probe_spp': 512, 'null_spp': 1024,
    'gtab_glass': 4096, 'dval_spp': 512,
    'ecam_spp': 512,
    'colv_reps': 4,
}
WL_V0 = ['S', 'R', 'M', 'N', 'L', 'S_moved']            # WL119A fixture-views re-rendered (integrity) with WL119A seeds
WL_V1 = ['S', 'R']
NEW_FV = [('S105', 'V0'), ('R001', 'V0')] + [(f, c) for c in ('V0', 'VCL') for f in ('LZ', 'LZ_O', 'LZ_M', 'LZ_moved', 'LZ_P')] + \
         [(f, 'VTL') for f in ('LZ', 'LZ_M', 'LZ_P')] + [('S', 'VCS'), ('S', 'VCC')]
PTRACER_FV = [('LZ', 'V0'), ('LZ', 'VCL'), ('LZ_M', 'VCL')]
DEPLOY_FV = [('S', 'V0'), ('R', 'V0'), ('M', 'V0'), ('N', 'V0'), ('LZ', 'V0'), ('LZ', 'VTL'), ('LZ_P', 'VTL')]
PHOTON_FIX = ['LZ', 'LZ_O', 'LZ_M', 'LZ_P', 'LZ_moved', 'N']
SRCAN = [('sph', 1), ('sph', 4), ('lens', 1), ('sph_moved', 1), ('lens_moved', 1)]
D_TABLES = [('LZ', 'coarse'), ('M', 'coarse'), ('N', 'coarse')]
D_VIEWS = ['S_V0', 'S_VCS', 'S_VCC', 'S105_V0', 'LZ_V0', 'LZ_VCL', 'LZ_VTL', 'S_moved_V0']
D_VIEWS_COND = ['S_V0_cond', 'S_VCS_cond', 'S_VCC_cond']
ROUGH_CHAIN_SAMPLES = 1024


def sc(x, s):
    return max(1, int(x) // s)


def write(root, name, lines):
    p = Path(root) / 'plans'; p.mkdir(parents=True, exist_ok=True)
    (p / f'{name}.jobs').write_text('\n'.join(lines) + ('\n' if lines else ''))
    print(name, len(lines))


def fv_all():
    return [(f, 'V0') for f in WL_V0] + [(f, 'V1') for f in WL_V1] + NEW_FV


def roi_src(fix, cam):
    import common_b as CB
    return fix if cam == 'V1' else CB.ROI_SOURCE.get(fix, fix)


def stage_A0(root, s):
    pairs = sorted({(roi_src(f, c), c) for f, c in fv_all()} | set(fv_all()))
    write(root, 'A0', [f'stageA_b.py {root} masks {f} {c}' for f, c in pairs])


def stage_A(root, s):
    J = []
    for fix, cam in NEW_FV:
        for p in range(B['ref_passes']):
            J.append(f'stageA_b.py {root} ref {fix} {cam} path {p} {sc(B["ref_spp_pass"], s)}')
    for fix, cam in PTRACER_FV:
        for p in range(B['ref_passes']):
            J.append(f'stageA_b.py {root} ref {fix} {cam} ptracer {p} {sc(B["ref_spp_pass"], s)}')
    for fix, cam in fv_all():
        spp = B['dec_spp_v0'] if cam == 'V0' else B['dec_spp_other']
        for k in (0, 1):
            J.append(f'stageA_b.py {root} dec {fix} {cam} {k} {sc(spp, s)}')
    for fix, cam in DEPLOY_FV:
        for spp in B['deploy_spp']:
            J.append(f'stageA_b.py {root} deploy {fix} {cam} {spp} {B["deploy_reps"]}')
    J.append(f'stageA_b.py {root} nullaudit')
    for fix in PHOTON_FIX:
        for r in range(B['photon_reps']):
            J.append(f'stageA_b.py {root} photons {fix} {r} {sc(B["photons"], s)}')
    for pose, ior in (('LZ', 1.5), ('LZ_moved', 1.5), ('LZ', 1.0)):
        tag = f'{pose}_ior{ior:g}'
        J.append(f'lens_analytic_b.py {root}/B/analytic_{tag}.json --pose {pose} --ior {ior} --n {sc(B["lens_analytic_n"], s)} '
                 f'--reps {B["lens_analytic_reps"]}')
    # longest first (references, then decompositions) so that the short jobs fill the tail
    J.sort(key=lambda j: (0 if ' ref ' in j else 1 if ' dec ' in j else 2))
    write(root, 'A', J)


def stage_C0(root, s):
    J = [f'eprep_b.py {root} exc2', f'eprep_b.py {root} state coarse diel', f'eprep_b.py {root} state coarse opaque',
         f'stageC_b.py {root} chains sph 1 {sc(ROUGH_CHAIN_SAMPLES, s)} 1191460001',
         f'stageC_b.py {root} chains sphR 1 {sc(ROUGH_CHAIN_SAMPLES, s)} 1191460001']
    write(root, 'C0', J)


def stage_Csrc(root, s):
    # one at a time (GPU memory: the ladder fields of one job use up to ~12 GB)
    write(root, 'Csrc', [f'srcan_b.py {root} {o} {l} {s}' for o, l in SRCAN])


def stage_Cmisc(root, s):
    J = [f'f2_b.py {root} {s}', f'stageC_b.py {root} rough 1191460001',
         f'eprep_b.py {root} r2o coarse 0', f'eprep_b.py {root} r2o coarse 1',
         f'eprep_b.py {root} f2o coarse 0', f'eprep_b.py {root} f2o coarse 1']
    write(root, 'Cmisc', J)


def stage_Cpost(root, s):
    J = [f'infofloor_b.py {root} {o} {j}' for o in ('sph', 'lens') for j in ('ridge', 'collide')]
    write(root, 'Cpost', J)


def stage_Cver(root, s):
    """In-room verification of every collision candidate infofloor_b lists per eps level (top_<eps>: the LP results that exceed the
    linear-propagation bound by the materiality, ranked by margin and capped there: sphere 4, lens 2) and the physical superposition
    test."""
    J = []
    for obj in ('sph', 'lens'):
        fn = Path(root) / 'C' / f'collide_{obj}.json'
        if not fn.exists():
            continue
        res = json.loads(fn.read_text())
        for en in res['eps_levels']:
            for r in res.get(f'top_{en}', []):
                idx = res['results'].index(r)
                for side in ('a', 'b'):
                    J.append(f'stageC_b.py {root} colverify {obj} {idx} {side} {B["colv_reps"]}')
    J.append(f'stageC_b.py {root} linpair {B["colv_reps"]}')
    write(root, 'Cver', sorted(set(J)))


def stage_D(root, s):
    J = []
    for fix, lay in D_TABLES:
        for rep in (0, 1):
            J.append(f'stageD_b.py {root} table {fix} {lay} 1 {rep} {sc(B["tab_room"], s)} {sc(B["tab_glass"], s)}')
    write(root, 'D', J)


def stage_Dpr(root, s):
    J = []
    cond = json.loads((Path(root) / 'D' / 'cond_views.json').read_text()) if (Path(root) / 'D' / 'cond_views.json').exists() else []
    for v in D_VIEWS + [c for c in D_VIEWS_COND if c in cond]:
        for k in (0, 1):
            J.append(f'stageD_b.py {root} probe {v} {k} {sc(B["probe_spp"], s)}')
    if not cond:
        for k in (0, 1):
            J.append(f'stageD_b.py {root} nullro {k} {sc(B["null_spp"], s)}')
    write(root, 'Dpr', J)


def stage_Dho(root, s):
    """Held-out replication of the table attribution (descriptive, selection-independent): WL119A coarse and SPR tables of the held-out
    C2 configurations l128 / l129 read on V0 and the caustic zoom ZC, camera seeds 0 and 1."""
    write(root, 'Dho', [f'stageD_b.py {root} hoattr {li} {view} {k} {sc(B["dval_spp"], s)}'
                        for li in (128, 129) for view in ('V0', 'ZC') for k in (0, 1)])


def stage_Dval(root, s):
    """Validation of the D-selected candidate on independent configurations (held-out lights 128-131)."""
    sel = json.loads((Path(root) / 'D' / 'stageD.json').read_text())['selection']
    J = []
    if sel.get('candidate'):
        lev, m = sel['candidate']['level'], sel['candidate']['m']
        for li in (128, 129, 130, 131):
            for rep in (0, 1):
                J.append(f'stageD_b.py {root} gtablecfg {li} {lev} {m} {rep} {sc(B["gtab_glass"], s)}')
    write(root, 'Dval', J)


def stage_Dval2(root, s):
    sel = json.loads((Path(root) / 'D' / 'stageD.json').read_text())['selection']
    J = []
    if sel.get('candidate'):
        lev, m = sel['candidate']['level'], sel['candidate']['m']
        for li in (128, 129, 130, 131):
            for view in ('V0', 'ZC'):
                for k in (0, 1):
                    J.append(f'stageD_b.py {root} dval {li} {view} {lev} {m} {k} {sc(B["dval_spp"], s)}')
    write(root, 'Dval2', J)


def stage_E0(root, s):
    write(root, 'E0', [f'fit_b.py {root} equiv'])


def stage_Efit(root, s):
    """The fits of the next adaptive ladder step (analyzeE_b.py ladder -> E/ladder_next.json)."""
    nxt = json.loads((Path(root) / 'E' / 'ladder_next.json').read_text())
    J = [f'fit_b.py {root} fit {f["set"]} {f["arm"]} {f["seed"]} {max(200, f["steps"] // s)}' for f in nxt['fits']]
    write(root, 'Efit', J)


def stage_Ecam(root, s):
    """Descriptive camera check of the final rung of every fitted arm: held-out lights 128-131, V0 and a zoom on each light's caustic,
    camera seeds 0 and 1 (analyzeE_b.camera_check: fit vs camera debiased seed 0 x seed 1; oracle floor r0 on seed 0 x r1 on seed 1)."""
    fin = json.loads((Path(root) / 'E' / 'ladder_state.json').read_text())['final_tags']
    J = []
    for tag in fin:
        for li in (128, 129, 130, 131):
            for view in ('V0', 'ZC'):
                for k in (0, 1):
                    J.append(f'stageD_b.py {root} ecam {tag} {li} {view} {k} {sc(B["ecam_spp"], s)}')
    write(root, 'Ecam', J)


if __name__ == '__main__':
    root, stage = sys.argv[1], sys.argv[2]
    s = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    globals()[f'stage_{stage}'](root, s)
