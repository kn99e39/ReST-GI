"""WL123A Stage B protocol: writes protocol/oi123a_b.json (Stage B design, candidate, arms, workloads, seeds, rules, code sha256) or
checks the code against it (append-only amendments).

usage: make_protocolB123a.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CODE = ['tracerB123a.py', 'jobsB123a.py', 'testB123a.py', 'analyzeB123a.py', 'chainB123a.sh', 'make_protocolB123a.py', 'protocol/planA.json',
        'protocol/planA_dev.json']
STAGE_A = ['tracer123a.py', 'jobs123a.py', 'test123a.py', 'analyze123a.py', 'protocol/oi123a.json']   # imported unchanged (frozen in Stage A)
WL123 = ['../ecro_si123/tracer123.py', '../ecro_si123/tracer123b.py', '../ecro_si123/jobs123.py', '../ecro_si123/analyze123.py']
SHARED = ['../ecro_d01b/tracer_b.py', '../ecro_d01/tracer_d01.py', '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py',
          '../ecro_d01b/lens_b.py', '../ecro_d01b/analyzeD_b.py', '../ecro_d01b/stats_b.py', '../ecro_d01b/stageD_b.py']
PFILE = HERE / 'protocol' / 'oi123a_b.json'
DEV_NOTES = HERE / 'protocol' / 'oi123a_b_dev_notes.json'


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import tracerB123a as T, jobsB123a as J, analyzeB123a as A, testB123a as TT
    SA = json.loads((HERE / 'protocol' / 'oi123a.json').read_text())
    return {
        'batch': 'WL123A ECRO output information preservation, Stage B: one minimal ECRO-compatible refinement (selective two-tier '
                 'refinement of the existing output tables), entered through the frozen Stage A outcome A_PARTIAL (protocol oi123a.json, '
                 'freeze 10fb0fc9, amendment 1 5542b315; results/oi123a/primary/A/stageA.json)',
        'branch': 'ecro_dielectric (worktree d01)', 'machine': 'local RTX 5080 (owner placement 2026-12-08)',
        'stage A evidence used for the design': {
            'S_ZC:floor_caustic': 'e_out 0.425 = sender only (readout 0.000); sender spatial S1 0.406 >> angular A1 0.131; adequate only '
                                  'with SA8m64 (R1 / R8: 0.049 +- 0.001, at the margin)',
            'L_VTLL:through_focal': 'e_out 0.607; readout alone 0.414, sender alone 0.508 (angular A1 0.473 >> spatial S1 0.094); R8 alone '
                                    '0.037, SA8m64 alone 0.032; combined (R8, SA8m64) 0.057 INADEQUATE: no adequate finite combination',
            'outcome': 'A_PARTIAL (out_loss: S_ZC floor_caustic, L_VTLL through_focal; feasible: S_ZC floor_caustic)'},
        'candidate R': {
            'definition': J.__doc__,
            'selection rule (why)': 'the WL123 / Stage A losses sit where the direct source is concentrated by the dielectric (floor caustic, '
                                    'through-lens focal spot); the relative-L2 error of a coarse table entry grows with the squared '
                                    'intensity of the structure it averages, so entries are ranked by squared flux density of the light-'
                                    'traced direct-source flux (object exits; first room hit) and the smallest set holding Q = 0.999 of it '
                                    'is refined. Development mask sizes (training lights 0-2, before the freeze): sphere ~140-190 of 2048 '
                                    'ECRO slots, 2-6 of 576 room patches; lens ~385 of 4608 slots, 130-160 room patches. Plain flux '
                                    'coverage (q 0.99) was inspected first and rejected before any Stage B error was measured: it flagged '
                                    '74 % of the room patches on the sphere (smooth Fresnel-reflected light)',
            'fine tier rule (why)': 'block of 4096 sub-slots per flagged ECRO slot (= the Stage A finest tested block SA8m64); (l, m) on '
                                    'l^2 m = 4096 minimising the predicted eps_S(l)^2 + eps_A(m)^2 from the Stage A single-factor ladders '
                                    '(sphere: class-2 S / A ladders of S_ZC floor_caustic; lens: class-1 pt ladders of L_VTLL '
                                    'through_focal), one geometric extrapolation step (last tested ratio) beyond the tested range. Sphere: '
                                    '(8, 64) 0.049, (16, 16) 0.028, (32, 4) 0.060 -> SA16m16; lens: (8, 64) 0.026, (4, 256) 0.012, '
                                    '(2, 1024) 0.028 -> SA4m256. Room: R16 (readout ladder 0.414 / 0.176 / 0.088 / 0.037 -> ~0.016)',
            'state': 'selective = ECRO entries of the unflagged slots + the realised fine entries (every fine entry whose domain meets a '
                     'flagged ECRO slot: the fine angular sub-bins are taken in the fine cell frame and straddle ECRO bins, so the table is '
                     'larger than one 4096 block per flagged slot; development 1.07x (lens) to 1.27x (sphere) the nominal count) + a flag '
                     'per ECRO slot; room: one 16 x 16 block per flagged patch (room sub-cells nest) + a flag per patch (analysis '
                     'docstring); masks depend on the source (per light) and the geometry; for a fixed mask every arm is linear in the '
                     'source (TB5)'},
        'arms': J.ARMS, 'class-2 arm of each HIGH arm': J.C2_OF, 'fine tiers': {'object': J.FINE, 'object control': J.FINE0,
                                                                              'room': J.R_FINE, 'room control': J.R_FINE0},
        'photons per mask': J.N_PHOT, 'Q': J.Q,
        'tracer (docstring)': T.__doc__, 'analysis (docstring)': A.__doc__, 'tests': TT.__doc__, 'rules': A.RULES, 'diffs': A.DIFFS,
        'workloads': 'the Stage A / WL123 held-out plan unchanged (protocol/planA.json); two camera seeds per view; new seeds (bases cam 82, '
                     'probe 83, mask 84); the confirmation set (S144-S159, the moved lens) stays reserved for Stage D',
        'gated ROIs': A.GATED, 'control ROIs': A.CONTROL, 'descriptive ROIs': A.DESCR, 'loss ROIs': A.LOSS_ROIS,
        'disclosures': [
            'the candidate (selection rule, Q, fine tiers, cost rule) was fixed after the Stage A results were known (Stage A is the '
            'brief\'s attribution gate); the Stage B workloads are the Stage A workloads with new seeds',
            'the fine tiers go one step beyond the Stage A tested range (sphere level 16, lens m 256, room L 16): their errors are '
            'predicted by extrapolation, measured here for the first time',
            'the selection input is the exact light-traced direct-source flux (oracle selection); the probes realise ideal (infinitely '
            'sampled) tables; practical acquisition, finite-chain (EXC) estimation of the refined blocks, rigid updates and runtime are '
            'Stage D questions',
            'Stage A analysis code is imported unchanged (adequacy rule, exhaustion limit)',
            'code review before the freeze (independent reviewer; no high-severity finding) changed: (1) the state count, from one 4096 '
            'block per flagged slot to the realised fine entries (the measured errors are those of a global fine table used where the '
            'read ECRO slot is flagged, which is exactly what the realised table stores); (2) the object slot weight, from f^2 to '
            '(f / A_cell)^2 A_cell (lens rim cells are 0.38x the cap cells; the sphere is unchanged); (3) the cost median, one value per '
            'workload instead of per (workload, view); (4) tests TB6 (partial-mask per-lane selection) and TB7 (the realised table covers '
            'every flagged sample); (5) the outcome rule text (control ROIs / arms in the NOT_EVALUABLE condition, as the code); the '
            'development probes were re-run with these changes before the freeze',
            'the realised count is evaluated on a direction grid: development doubling of the grid added 0.5 % (sphere) / 0.6 % (lens) '
            'entries, a small undercount of sliver overlaps',
            'the selection rule ranks slots by flux density, not radiance (the cos theta factor between rings is not applied): a stated '
            'design choice, not optimised'],
        'development (dev seeds, training lights, before the freeze)': json.loads(DEV_NOTES.read_text()) if DEV_NOTES.exists() else None,
        'stage A protocol code hashes': SA['code_sha256'],
        'code_sha256': {p: sha(p) for p in CODE + STAGE_A + WL123 + SHARED + (['protocol/oi123a_b_dev_notes.json'] if DEV_NOTES.exists() else [])},
        'amendments': []}


def main():
    cmd = sys.argv[1]
    if cmd == 'write':
        if PFILE.exists():
            raise SystemExit('protocol exists (append-only: use amend)')
        PFILE.write_text(json.dumps(protocol(), indent=1, default=str), newline='\n')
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
        P['amendments'].append({'n': int(sys.argv[2]), 'text': sys.argv[3], 'code_sha256': {p: sha(p) for p in P['code_sha256']}})
        PFILE.write_text(json.dumps(P, indent=1, default=str), newline='\n')
        print('amended', sys.argv[2])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
