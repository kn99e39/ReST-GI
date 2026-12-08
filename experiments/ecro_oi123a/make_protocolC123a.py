"""WL123A Stage C protocol: writes protocol/oi123a_c.json (Stage C entry evidence, candidate, arms, workloads, seeds, rules, code sha256)
or checks the code against it (append-only amendments).

usage: make_protocolC123a.py write | check | amend <n> <text>
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CODE = ['tracerC123a.py', 'jobsC123a.py', 'testC123a.py', 'analyzeC123a.py', 'chainC123a.sh', 'make_protocolC123a.py', 'protocol/planA.json',
        'protocol/planA_dev.json']
STAGE_AB = ['tracer123a.py', 'jobs123a.py', 'test123a.py', 'analyze123a.py', 'protocol/oi123a.json',
            'tracerB123a.py', 'jobsB123a.py', 'testB123a.py', 'analyzeB123a.py', 'protocol/oi123a_b.json']   # imported unchanged (frozen)
WL123 = ['../ecro_si123/tracer123.py', '../ecro_si123/tracer123b.py', '../ecro_si123/jobs123.py', '../ecro_si123/analyze123.py']
SHARED = ['../ecro_d01b/tracer_b.py', '../ecro_d01/tracer_d01.py', '../ecro_d01/common_d01.py', '../ecro_d01b/common_b.py',
          '../ecro_d01b/lens_b.py', '../ecro_d01b/analyzeD_b.py', '../ecro_d01b/stats_b.py', '../ecro_d01b/stageD_b.py']
PFILE = HERE / 'protocol' / 'oi123a_c.json'
DEV_NOTES = HERE / 'protocol' / 'oi123a_c_dev_notes.json'


def sha(p):
    return hashlib.sha256((HERE / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def protocol():
    import tracerC123a as T, jobsC123a as J, analyzeC123a as A, testC123a as TT
    SB = json.loads((HERE / 'protocol' / 'oi123a_b.json').read_text())
    return {
        'batch': 'WL123A ECRO output information preservation, Stage C: ONE additive sub-cell functional component L_base + R(z) on the '
                 'existing ECRO output tables, oracle first, entered through the frozen Stage B outcome B_PARTIAL (protocol oi123a_b.json, '
                 'freeze 4db98195; results/oi123a/primary/B/stageB.json)',
        'branch': 'ecro_dielectric (worktree d01)', 'machine': 'local RTX 5080 (owner placement 2026-12-08)',
        'stage B evidence (frozen B_PARTIAL)': {
            'L_VTLL:through_focal': 'candidate R (selective refinement) 0.027 ADEQUATE (ECRO 0.608); uniform fine 0.025',
            'S_ZC:floor_caustic': 'candidate R 0.096 INADEQUATE (ECRO 0.425); the same fine tiers on every slot 0.033 ADEQUATE; readout part '
                                  '0.001: the remaining loss is the sender table outside the selected slots (selection loss d_mask 0.063)',
            'cost': 'median selective / uniform output state 0.10 (sphere), 0.08 (lens) <= 0.25'},
        'stage C entry (the brief: only if B is insufficient and there is evidence for a compact functional form)': [
            'B is insufficient on the sphere floor caustic, and the loss sits in many sender slots (only the all-slot fine tier recovers it): '
            'a per-slot representation of the sub-slot structure on every slot is the matching target, a further selective tier is not',
            'the Stage A class-2 spatial ladder of the sphere floor caustic decreases about as h (S1 0.448, S2 0.253, S4 0.121, S8 0.048; ratios '
            '0.56, 0.48, 0.40 per halving of the cell size), the behaviour of piecewise-constant approximation of a field that is smooth on '
            'the sub-cell scale; its first-order (linear) part is the smallest functional form with that content. This is an inference from '
            'convergence rates, not a direct measurement of the sub-slot field; the oracle arms below are its test'],
        'candidate F': {'definition': T.__doc__, 'jobs': J.__doc__,
                        'state': 'object n_slots1 x (3 + 12) floats (5x the ECRO object table), room NR x (3 + 6) (3x); every slot carries the '
                                 'term (no selection); plus geometry-only valid-set moments n_slots1 x 14 (shared per object shape)',
                        'one family': 'first-order (linear) sub-slot term; Fsp / Fang / FS / FR are ablations of the same family (descriptive)'},
        'arms': J.ARMS, 'class-2 arm of each HIGH arm': J.C2_OF, 'non-negativity draws per slot': J.N_NN,
        'tracer (docstring)': T.__doc__, 'analysis (docstring)': A.__doc__, 'tests': TT.__doc__, 'rules': A.RULES, 'diffs': A.DIFFS,
        'workloads': 'the Stage A / B held-out plan unchanged (protocol/planA.json); two camera seeds per view; new seeds (bases cam 92, '
                     'probe 93, nonneg 94; the sel / uni arms use the Stage B masks: mask seed base 84); the confirmation set (S144-S159, '
                     'the moved lens) stays reserved for Stage D',
        'gated ROIs': A.GATED, 'control ROIs': A.CONTROL, 'descriptive ROIs': A.DESCR, 'loss ROIs': A.LOSS_ROIS,
        'disclosures': [
            'Stage C was designed after the Stage B results were known (Stage B is the brief\'s refinement gate; the Stage C workloads are '
            'the Stage A / B workloads with new seeds); the entry argument and the candidate form are the designer\'s choice',
            'oracle: the term is estimated per read from infinitely sampled table probes; with the WL119B validity rule the table probe '
            'samples the valid set V of the slot, so the term is the least-squares linear fit on V with geometry-only per-slot moments '
            '(mu_V, Sigma_V from a jittered 12^4 grid per slot; exact box moments for fully valid slots; a slot with valid fraction < 0.05 '
            'or min eigenvalue of Sigma_V[D, D] < 0.05 / 12 carries no term). The moment tables are extra geometry state (14 floats per '
            'object slot) and their grid estimate leaves a small residual mean of w - 1 (TC6). Practical acquisition and finite-chain '
            '(EXC) estimation of the coefficients are Stage D questions',
            'pre-freeze code review (independent subagent) found that the first-draft weight 1 + 12 sum (u - 1/2)(r - 1/2) is not zero-mean '
            'on partially valid slots (sphere grazing ring: about +25 % for a constant field) and that the non-negativity input omitted the '
            'class-1 sender convention and the room readout; corrected before the freeze (valid-set moments; non-negativity on object class 2, '
            'object class 1 and room readout parts)',
            'non-negativity is not guaranteed by the form and is checked on draws of the object slots (both counting conventions) and of the '
            'room patches (readout with the F sender) (luminance), with a noise floor from values permuted among the valid draws of each slot; '
            'a family passing the rule may still hold negative values locally; RGB channels are not checked separately; every slot counts '
            'with the box measure of its valid set (cell areas unequal on the lens)',
            'the per-read estimator carries signed weights (box slots: 1 + 12 sum (u - 1/2)(r - 1/2), range [-11, 13] for four dims; '
            'partially valid slots larger): higher variance than the ECRO probe, absorbed by the debiased metric (SE)',
            'Stage A / B analysis and tracer code is imported unchanged; tracerC123a re-implements tracer123b probe_reads_b / _walk_sb for the '
            'exact-field branches with weight hooks (TC1 reproduces the originals on the same scene instance)'],
        'development (dev seeds, training lights, before the freeze)': json.loads(DEV_NOTES.read_text()) if DEV_NOTES.exists() else None,
        'stage B protocol code hashes': SB['code_sha256'],
        'code_sha256': {p: sha(p) for p in CODE + STAGE_AB + WL123 + SHARED + (['protocol/oi123a_c_dev_notes.json'] if DEV_NOTES.exists() else [])},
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
