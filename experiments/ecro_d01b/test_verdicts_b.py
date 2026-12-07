"""WL119B pre-freeze test of the frozen decision code on synthetic decision files (numpy only; no GPU):
  * stats_b.three_state: ADEQUATE / INADEQUATE / PRECISION_LIMITED / NOT_EVALUABLE cases; stats_b.support_gate (pre-freeze decision D1:
    the n_eff gate applies to block-bootstrap SEs only) and its use in the null criterion and the Q4 terms;
  * analyzeE_b ladder classification: PASS, FAIL_capacity, FAIL_generalization, UNDECIDED -> next rung, INCONCLUSIVE at the cap, the
    conditional-arm triggers (orcF after an E3e glass FAIL_capacity; orcFG after an E3x failure), H_FAC;
  * analyzeE_b H_OPT (decided on S:full and S:exc): S0 INCONCLUSIVE + exc FAIL_capacity -> INCONCLUSIVE; S0 failing at 20k then PASS ->
    SUPPORTED; split (S:full NOT_SUPPORTED, S:exc SUPPORTED) -> CONDITIONAL; the verdict row carries stageE's why / rule;
  * analyzeE_b H_FAC / completion mapping: an orcF / orcFG FAIL_capacity -> CONDITIONAL; an orc1a PASS without a Stage D ADEQUATE
    validation of (coarse, m1) -> INCONCLUSIVE (with it -> NOT_SUPPORTED); an orc1a FAIL_capacity outside the glass region ->
    INCONCLUSIVE; S0 INCONCLUSIVE at the 80k cap -> completion 'confound: S0 undecided at the 80k cap (...)' naming H_OPT, orc1a and the
    output contract;
  * verdicts_d01b: H_OWN three-state branches (SUPPORTED, CONDITIONAL incl. 'rough: no consistent rule', NOT_SUPPORTED, SE large ->
    INCONCLUSIVE, a missing null readout never passes, a NOT_EVALUABLE null ROI never decides, FV drops), R1_suitable_repeated_F4c, Q2
    (via R1 or the R1n audit), Q4 (attribution label, readout contract, noise, table semantics support gate), Q5 (SUPPORTED /
    NOT_SUPPORTED / INCONCLUSIVE / NOT_EVALUABLE, deployable label), Q7 lens information (collision clause), Q8 (encoding listed only
    when its Stage E arm passes; C.10 operator check), the consequences (WL119A integrity at SCALE 1 / development scale, Stage E
    reproduction and opaque-control flags), labels from the allowed set on every answer, equal stop-table keys, stop handling, NOT_RUN
    for missing stages.
  python test_verdicts_b.py   (exit 1 on failure)"""
import json, math, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
os.environ.pop('D01B_LADDER_SCALE', None)
import stats_b as SB  # noqa: E402
import analyzeE_b as AE  # noqa: E402
import verdicts_d01b as VD  # noqa: E402

FAILS = []
# synthetic stageC: oracle arms on; no deployable encoding confirmed; the C.7 deployable single-flight rung far above 0.07
SYN_C = {'decisions': {'E_triggers': {'oracle_arms': True, 'x1a': False, 'fine1a': False}, 'locality_necessity': False, 'S2_encoding': None,
                       'C1_qualified_coarse': True},
         'C5_ladder': {'selection': {'confirmed_on_set2': None}}, 'C7_f2': {'rungs': {'state_E1': {'bin_pooled_heldout': 0.2}}}}
JK = {'se_kind': 'launch_jackknife', 'blocks': 300, 'n_launch': [16, 16]}            # a launch-jackknife row (support gate not applied)
BOOT = {'se_kind': 'block_bootstrap (fallback: < 2 launches per seed)', 'blocks': 300}  # a block-bootstrap row (support gate applied)


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name)
    if not cond:
        FAILS.append(name)


def fit_json(root, sset, arm, seed, steps, ho, tr):
    """Synthetic fit file: ho / tr dicts region -> error (num / den per light consistent with the pooled value)."""
    def reg(e):
        den = np.ones(32); num = np.full(len(den), e * e)
        return {'rel_rms_debiased': e, 'num': num.tolist(), 'den': den.tolist()}
    regions = ('all', 'room', 'glass', 'floor_caustic', 'room_nocaustic', 'glass_floorbins')
    f = {'set': sset, 'arm': arm, 'seed': seed, 'steps': steps, 'fit_s': 1.0, 'n_params': 1,
         'heldout': {r: reg(ho.get(r, ho['all'])) for r in regions}, 'train': {r: reg(tr.get(r, tr['all'])) for r in regions}}
    (root / 'E').mkdir(exist_ok=True)
    (root / 'E' / f'fit_{AE.tag(sset, arm, seed, steps)}.json').write_text(json.dumps(f))


def no_camera(*a, **k):
    return {'note': 'synthetic', 'per_tag': {}}


def ent(status, classes, fail20, last=40000, nxt=None):
    """Synthetic analyzeE_b ladder status entry (final unless nxt is given)."""
    return {'status': status, 'regions': {r: {'class': c} for r, c in classes.items()}, 'regions_failing_at_20k': fail20,
            'last_rung': last, 'next_rung': nxt, 'rungs_complete': [st for st in AE.RUNGS if st <= last]}


def labels_ok(V):
    """Every hypothesis, answer Q1-Q9 and failure category carries a label from the allowed set."""
    keys = ['H_OWN', 'H_SRC', 'H_EXC', 'H_OUT', 'H_FAC', 'H_OPT', 'Q1_ownership', 'Q2_null', 'Q3_source_vs_excursion', 'Q4_output',
            'Q5_improvement', 'Q6_factorization', 'Q7_lens', 'Q8_minimum_change', 'Q9_stage_F']
    bad = [k for k in keys if V[k].get('label') not in VD.LABELS]
    bad += [f'failure_categories.{k}' for k, v in V['failure_categories'].items() if v.get('label') not in VD.LABELS]
    bad += [] if V['Q4_output']['attribution'].get('label') in VD.LABELS else ['Q4 attribution']
    bad += [] if V['Q5_improvement'].get('deployable_label') in VD.LABELS else ['Q5 deployable']
    return bad


class Root:
    """A temporary run root with the stage files of one synthetic case (verdicts_d01b.main writes ROOT/verdicts.json)."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp())

    def run(self, A_=None, D_=None, B_=None, C_=None, E_=None, scale=None):
        for sub, x in (('A', A_), ('D', D_), ('B', B_), ('C', C_), ('E', E_)):
            fn = self.root / sub / f'stage{sub}.json'
            if x is None:
                if fn.exists():
                    fn.unlink()
            else:
                fn.parent.mkdir(exist_ok=True); fn.write_text(json.dumps(x))
        sc = self.root / 'SCALE'
        if scale is None:
            sc.unlink(missing_ok=True)
        else:
            sc.write_text(f'{scale}\n')
        VD.main(self.root)
        return json.loads((self.root / 'verdicts.json').read_text())

    def close(self):
        shutil.rmtree(self.root)


def test_three_state():
    check('three_state ADEQUATE', SB.three_state(0.03, 0.01, 0.05) == 'ADEQUATE')
    check('three_state INADEQUATE', SB.three_state(0.12, 0.02, 0.05) == 'INADEQUATE')
    check('three_state PRECISION_LIMITED (value ok, SE large)', SB.three_state(0.04, 0.03, 0.05) == 'PRECISION_LIMITED')
    check('three_state PRECISION_LIMITED (value - 2SE <= tol)', SB.three_state(0.08, 0.02, 0.05) == 'PRECISION_LIMITED')
    check('three_state NOT_EVALUABLE (n_eff)', SB.three_state(0.01, 0.001, 0.05, n_eff=10) == 'NOT_EVALUABLE')
    check('three_state NOT_EVALUABLE (nan)', SB.three_state(float('nan'), 0.01, 0.05) == 'NOT_EVALUABLE')
    # support gate (D1): block-bootstrap SEs keep the n_eff gate, a launch-jackknife SE does not
    check('support_gate: launch jackknife -> no n_eff gate', SB.support_gate(10.0, 'launch_jackknife + table_replicas') is None)
    check('support_gate: block bootstrap -> n_eff gate', SB.support_gate(10.0, 'block_bootstrap (fallback: < 20 full blocks)') == 10.0)
    check('support_gate: unknown SE kind -> n_eff gate', SB.support_gate(10.0, None) == 10.0)
    check('support_gate: launch jackknife on < 20 full blocks -> gated', SB.support_gate(10.0, 'launch_jackknife', blocks=12) == 10.0)
    check('support_gate: launch jackknife with 1 launch on a seed -> gated', SB.support_gate(10.0, 'launch_jackknife', n_launch=[1, 16]) == 10.0)
    check('three_state with the support gate: launch-jackknife n_eff 12 ADEQUATE',
          SB.three_state(0.03, 0.004, 0.05, SB.support_gate(12.0, 'launch_jackknife'), se_max=0.015) == 'ADEQUATE')
    check('three_state with the support gate: block-bootstrap n_eff 12 NOT_EVALUABLE',
          SB.three_state(0.03, 0.004, 0.05, SB.support_gate(12.0, 'block_bootstrap'), se_max=0.015) == 'NOT_EVALUABLE')
    m_jk = VD.mat_label(dict(JK, eps=0.05, se=0.005, n_eff=12.0))
    m_bt = VD.mat_label(dict(BOOT, eps=0.05, se=0.005, n_eff=12.0))
    check('Q4 term (mat_label): launch-jackknife n_eff 12 labelled (material), block-bootstrap n_eff 12 NOT_EVALUABLE',
          m_jk['label'] == 'material' and m_jk['n_eff_gate_applied'] is False and m_bt['label'] == 'NOT_EVALUABLE' and m_bt['n_eff_gate_applied'] is True)


def test_h_opt_unit():
    """H_OPT (analyzeE_b.h_opt) on synthetic ladder states: decided on S:full and S:exc; the other arms descriptive."""
    full_cap = ent('INCONCLUSIVE', {'all': 'UNDECIDED', 'room': 'UNDECIDED', 'glass': 'UNDECIDED'}, ['all', 'room', 'glass'], last=80000)
    st = {'S:full': full_cap,
          'S:exc': ent('FAIL_capacity', {'all': 'FAIL_capacity', 'room': 'FAIL_capacity', 'glass': 'FAIL_capacity'}, ['all', 'room', 'glass']),
          'S:exc1a': ent('FAIL_capacity', {'all': 'FAIL_capacity', 'room': 'FAIL_capacity', 'glass': 'UNDECIDED'}, ['all', 'room', 'glass'],
                         last=80000)}
    h = AE.h_opt(st)
    check('H_OPT INCONCLUSIVE (S0 INCONCLUSIVE at the cap + S:exc FAIL_capacity: the dev pattern)',
          h['label'] == 'INCONCLUSIVE' and h['per_arm'].get('S:exc') == 'NOT_SUPPORTED' and 'S:exc1a' in h['other_arms']
          and 'S:exc1a' not in h['per_arm'])
    st = {'S:full': ent('PASS', {'all': 'PASS', 'room': 'PASS', 'glass': 'PASS'}, ['all', 'glass']),
          'S:exc': ent('PASS', {'all': 'PASS', 'room': 'PASS', 'glass': 'PASS'}, [])}
    h = AE.h_opt(st)
    check('H_OPT SUPPORTED (S0 fails at 20k and PASSes at its last rung; S:exc passing at 20k not informative)',
          h['label'] == 'SUPPORTED' and h['per_arm']['S:full'] == 'SUPPORTED' and h['per_arm']['S:exc'].startswith('NOT_EVALUABLE'))
    st = {'S:full': ent('FAIL_capacity', {'all': 'FAIL_capacity', 'room': 'PASS', 'glass': 'FAIL_capacity'}, ['all', 'glass']),
          'S:exc': ent('PASS', {'all': 'PASS', 'room': 'PASS', 'glass': 'PASS'}, ['all', 'room', 'glass'])}
    h = AE.h_opt(st)
    check('H_OPT CONDITIONAL on a split (S:full NOT_SUPPORTED, S:exc SUPPORTED), the arms named',
          h['label'] == 'CONDITIONAL' and 'S:exc' in h['why'] and 'S:full' in h['why'] and h['inputs']['supported_arms'] == ['S:exc'])
    st = {'S:full': ent('INCONCLUSIVE', {'all': 'UNDECIDED', 'room': 'PASS', 'glass': 'UNDECIDED'}, ['all', 'glass'], last=40000, nxt=80000),
          'S:exc': ent('PASS', {'all': 'PASS', 'room': 'PASS', 'glass': 'PASS'}, ['all'])}
    check('H_OPT INCONCLUSIVE while S0 is not final', AE.h_opt(st)['label'] == 'INCONCLUSIVE')


def test_ladder():
    root = Path(tempfile.mkdtemp())
    try:
        (root / 'C').mkdir()
        (root / 'C' / 'stageC.json').write_text(json.dumps(SYN_C))
        F = AE.Fits(root)
        # O control: held-out 0.027 -> tol all / room = 0.05, glass 0.10
        for s in AE.SEEDS:
            for st in (20000, 40000):
                fit_json(root, 'O', 'full', s, st, {'all': 0.027, 'room': 0.027}, {'all': 0.002, 'room': 0.002})
        tol = AE.tolerances(F)
        check('tolerances from O', abs(tol['all'] - 0.05) < 1e-12 and tol['glass'] == 0.10)
        # PASS arm
        for s in AE.SEEDS:
            fit_json(root, 'S', 'exc', s, 20000, {'all': 0.06, 'room': 0.06, 'glass': 0.12}, {'all': 0.05, 'room': 0.05, 'glass': 0.09})
            fit_json(root, 'S', 'exc', s, 40000, {'all': 0.045, 'room': 0.04, 'glass': 0.09}, {'all': 0.03, 'room': 0.03, 'glass': 0.06})
        c = AE.classify(F, 'S', 'exc', tol)
        check('ladder PASS', c['status'] == 'PASS' and c['pass_at_20k'] is False)
        # FAIL_capacity: training converged (ratio 0.95) far above tol
        for s, e in zip(AE.SEEDS, (0.20, 0.205)):
            fit_json(root, 'S', 'full', s, 20000, {'all': e + 0.02, 'room': 0.1, 'glass': e + 0.05},
                     {'all': e / 0.95, 'room': 0.09, 'glass': (e + 0.02) / 0.95})
            fit_json(root, 'S', 'full', s, 40000, {'all': e + 0.01, 'room': 0.095, 'glass': e + 0.04}, {'all': e, 'room': 0.085, 'glass': e + 0.02})
        c = AE.classify(F, 'S', 'full', tol)
        check('ladder FAIL_capacity', c['status'] == 'FAIL_capacity')
        # FAIL_generalization: training passes, held-out flat and high
        for s in AE.SEEDS:
            fit_json(root, 'S', 'exc1a', s, 20000, {'all': 0.15, 'room': 0.15, 'glass': 0.2}, {'all': 0.03, 'room': 0.03, 'glass': 0.05})
            fit_json(root, 'S', 'exc1a', s, 40000, {'all': 0.149, 'room': 0.149, 'glass': 0.199}, {'all': 0.02, 'room': 0.02, 'glass': 0.04})
        c = AE.classify(F, 'S', 'exc1a', tol)
        check('ladder FAIL_generalization', c['status'] == 'FAIL_generalization')
        # UNDECIDED at 40k (still improving) -> next rung 80k; INCONCLUSIVE at the 80k cap
        for s in AE.SEEDS:
            fit_json(root, 'S', 'orc1a', s, 20000, {'all': 0.2, 'room': 0.1, 'glass': 0.3}, {'all': 0.2, 'room': 0.1, 'glass': 0.3})
            fit_json(root, 'S', 'orc1a', s, 40000, {'all': 0.1, 'room': 0.06, 'glass': 0.16}, {'all': 0.1, 'room': 0.05, 'glass': 0.15})
        c = AE.classify(F, 'S', 'orc1a', tol)
        check('ladder UNDECIDED -> 80k', c['status'] == 'UNDECIDED' and c['next_rung'] == 80000)
        for s in AE.SEEDS:
            fit_json(root, 'S', 'orc1a', s, 80000, {'all': 0.07, 'room': 0.055, 'glass': 0.12}, {'all': 0.07, 'room': 0.04, 'glass': 0.11})
        c = AE.classify(F, 'S', 'orc1a', tol)
        check('ladder INCONCLUSIVE at cap', c['status'] == 'INCONCLUSIVE' and c['next_rung'] is None)
        # conditional triggers: make orc1a FAIL_capacity in glass -> orcF active
        for s in AE.SEEDS:
            fit_json(root, 'S', 'orc1a', s, 80000, {'all': 0.2, 'room': 0.05, 'glass': 0.3}, {'all': 0.19, 'room': 0.04, 'glass': 0.29})
            fit_json(root, 'S', 'orc1a', s, 40000, {'all': 0.2, 'room': 0.05, 'glass': 0.31}, {'all': 0.2, 'room': 0.042, 'glass': 0.30})
        AE.ladder(root)
        st = json.loads((root / 'E' / 'ladder_state.json').read_text())
        nx = json.loads((root / 'E' / 'ladder_next.json').read_text())
        check('trigger orcF after E3e glass FAIL_capacity', 'S:orcF' in st['arms'] and any(f['arm'] == 'orcF' for f in nx['fits']))
        check('reproduction fit scheduled', any(f['arm'] == 'full@g0' for f in nx['fits']))
        # E3x fails -> orcFG + O fullG; E3x passes -> orcXs
        for s in AE.SEEDS:
            fit_json(root, 'S', 'orcF', s, 20000, {'all': 0.2, 'room': 0.05, 'glass': 0.3}, {'all': 0.2, 'room': 0.04, 'glass': 0.3})
            fit_json(root, 'S', 'orcF', s, 40000, {'all': 0.2, 'room': 0.05, 'glass': 0.3}, {'all': 0.19, 'room': 0.04, 'glass': 0.29})
        AE.ladder(root)
        st = json.loads((root / 'E' / 'ladder_state.json').read_text())
        check('trigger orcFG + O fullG after E3x failure', 'S:orcFG' in st['arms'] and 'O:fullG' in st['arms'] and 'S:orcXs' not in st['arms'])
        # final verdicts: H_FAC CONDITIONAL from orcF / orcFG FAIL_capacity
        for s in AE.SEEDS:
            for arm in ('orcFG',):
                fit_json(root, 'S', arm, s, 20000, {'all': 0.2, 'room': 0.05, 'glass': 0.3}, {'all': 0.2, 'room': 0.04, 'glass': 0.3})
                fit_json(root, 'S', arm, s, 40000, {'all': 0.2, 'room': 0.05, 'glass': 0.3}, {'all': 0.19, 'room': 0.04, 'glass': 0.29})
            fit_json(root, 'O', 'fullG', s, 20000, {'all': 0.027, 'room': 0.027}, {'all': 0.002, 'room': 0.002})
            fit_json(root, 'O', 'fullG', s, 40000, {'all': 0.027, 'room': 0.027}, {'all': 0.002, 'room': 0.002})
        fit_json(root, 'S', 'full@g0', 1, 20000, {'all': 0.11, 'room': 0.09, 'glass': 0.16}, {'all': 0.08, 'room': 0.06, 'glass': 0.12})
        (root / 'wl119a' / 'C2F').mkdir(parents=True)
        for s, e in ((1, 0.1099), (2, 0.1136)):
            (root / 'wl119a' / 'C2F' / f'fit_S_full_s{s}.json').write_text(json.dumps(
                {'heldout': {'all': {'rel_rms_debiased': e}, 'room': {'rel_rms_debiased': 0.09}, 'glass': {'rel_rms_debiased': 0.16}}}))
        AE.ladder(root)
        # final() renders a camera check from Ecam files: run it without them
        AE.camera_check = no_camera
        AE.final(root)
        E = json.loads((root / 'E' / 'stageE.json').read_text())
        check('H_FAC CONDITIONAL (orcFG FAIL_capacity, both seeds converged)', E['H_FAC'] == 'CONDITIONAL')
        check('H_OPT CONDITIONAL: S:full FAIL_capacity in its 20k-failing regions (NOT_SUPPORTED), S:exc fails at 20k and passes (SUPPORTED)',
              E['H_OPT'] == 'CONDITIONAL' and E['H_OPT_per_arm'] == {'S:full': 'NOT_SUPPORTED', 'S:exc': 'SUPPORTED'})
        check('reproduction within limit', E['reproduction']['ok'] is True)
        check('completion names the factorization limitation', E['completion'].startswith('factorization limitation remains'))
        check('G triggered (H_FAC CONDITIONAL)', E['G_triggered'] is True)
        VD.main(root)
        V = json.loads((root / 'verdicts.json').read_text())
        check('verdicts H_OPT row: label, why and rule from stageE (no control flag raised)',
              V['H_OPT']['label'] == 'CONDITIONAL' and V['H_OPT']['why'] == E['H_OPT_why'] and V['H_OPT']['rule'] == AE.H_OPT_RULE
              and V['H_OPT']['flags'] == [] and V['Q6_factorization']['H_OPT'] == 'CONDITIONAL')
        check('verdicts H_FAC row carries stageE rule and output contract; Q6 label = H_FAC',
              V['H_FAC']['rule'] == AE.H_FAC_RULE and V['Q6_factorization']['label'] == 'CONDITIONAL'
              and V['Q6_factorization']['controls']['reproduction']['state'] == 'PASS')
    finally:
        shutil.rmtree(root)


def test_hfac_completion():
    """G1 mapping: an orc1a PASS without a Stage D ADEQUATE validation of (coarse, m1) -> INCONCLUSIVE (with it -> NOT_SUPPORTED); an
    orc1a FAIL_capacity only outside the glass region -> INCONCLUSIVE; S0 INCONCLUSIVE at the 80k cap -> completion 'confound'; the Q5
    labels from the stageE Q5_contrasts that final() writes."""
    root = Path(tempfile.mkdtemp())
    try:
        (root / 'C').mkdir()
        (root / 'C' / 'stageC.json').write_text(json.dumps(SYN_C))
        for s in AE.SEEDS:
            for st in (20000, 40000):
                fit_json(root, 'O', 'full', s, st, {'all': 0.027, 'room': 0.027}, {'all': 0.002, 'room': 0.002})
        # S0 not converged (the synthesis #3 extrapolation): held-out all 0.110 -> 0.075 -> 0.052 against tol 0.05, training still falling
        # (ratio 0.56), glass 0.105 against 0.10 -> UNDECIDED at the 80k cap -> INCONCLUSIVE
        for s in AE.SEEDS:
            fit_json(root, 'S', 'full', s, 20000, {'all': 0.110, 'room': 0.09, 'glass': 0.16}, {'all': 0.078, 'room': 0.06, 'glass': 0.12})
            fit_json(root, 'S', 'full', s, 40000, {'all': 0.075, 'room': 0.06, 'glass': 0.13}, {'all': 0.045, 'room': 0.04, 'glass': 0.095})
            fit_json(root, 'S', 'full', s, 80000, {'all': 0.052, 'room': 0.048, 'glass': 0.105}, {'all': 0.025, 'room': 0.02, 'glass': 0.075})
        for arm in ('exc', 'exc1a', 'orc1a'):
            for s in AE.SEEDS:
                fit_json(root, 'S', arm, s, 20000, {'all': 0.06, 'room': 0.06, 'glass': 0.12}, {'all': 0.05, 'room': 0.05, 'glass': 0.09})
                fit_json(root, 'S', arm, s, 40000, {'all': 0.045, 'room': 0.04, 'glass': 0.09}, {'all': 0.03, 'room': 0.03, 'glass': 0.06})
        AE.camera_check = no_camera
        AE.ladder(root); AE.final(root)
        E = json.loads((root / 'E' / 'stageE.json').read_text())
        check('S0 INCONCLUSIVE at the 80k cap', E['status']['S:full']['status'] == 'INCONCLUSIVE')
        check('orc1a PASS', E['status']['S:orc1a']['status'] == 'PASS')
        check('H_FAC INCONCLUSIVE (orc1a PASS without a Stage D ADEQUATE validation of coarse_m1)', E['H_FAC'] == 'INCONCLUSIVE')
        c = E['completion']
        check("completion: 'confound: S0 undecided at the 80k cap (...)' naming H_OPT by its label, orc1a and the output contract; no "
              "'optimization-limited'", c.startswith('confound: S0 undecided at the 80k cap (') and 'optimization-limited' not in c
              and 'H_OPT INCONCLUSIVE' in c and 'orc1a PASS' in c and 'output contract unresolved' in c)
        check('oracle-contract pass reported separately', 'orc1a' in (E.get('oracle_contract_pass') or []))
        q = VD.q5(E, None, [], {'failed_arms': []})
        p = q['primary']
        check('Q5 from final(): full -> orc1a SUPPORTED (attributed and substantial where S0 does not PASS: all, glass; room excluded)',
              q['label'] == 'SUPPORTED' and 'all' in p['deciding_regions'] and 'room' not in p['regions_S0_not_PASS']
              and p['regions']['all']['converged_pair'] is not None)
        check('Q5 from final(): deployable label SUPPORTED (exc1a), x1a / fine1a not run',
              q['deployable_label'] == 'SUPPORTED' and q['deployable_arms']['full->x1a']['ran'] is False
              and q['deployable_best_region']['contrast'] == 'full->exc1a')
        (root / 'D').mkdir()
        (root / 'D' / 'stageD.json').write_text(json.dumps({'validation': {'coarse_m1': {'verdict': 'ADEQUATE'}}}))
        AE.final(root)
        E = json.loads((root / 'E' / 'stageE.json').read_text())
        check('H_FAC NOT_SUPPORTED (orc1a PASS, coarse_m1 validated ADEQUATE by Stage D)', E['H_FAC'] == 'NOT_SUPPORTED')
        # orc1a FAIL_capacity in room / all only (glass passes: the extension ladder is not triggered)
        for s in AE.SEEDS:
            fit_json(root, 'S', 'orc1a', s, 20000, {'all': 0.10, 'room': 0.11, 'glass': 0.08}, {'all': 0.09, 'room': 0.095, 'glass': 0.07})
            fit_json(root, 'S', 'orc1a', s, 40000, {'all': 0.095, 'room': 0.105, 'glass': 0.075}, {'all': 0.085, 'room': 0.09, 'glass': 0.065})
        AE.ladder(root); AE.final(root)
        E = json.loads((root / 'E' / 'stageE.json').read_text())
        so = E['status']['S:orc1a']
        check('orc1a FAIL_capacity outside the glass region, orcF not triggered',
              so['status'] == 'FAIL_capacity' and so['regions']['glass']['class'] != 'FAIL_capacity' and 'S:orcF' not in E['status'])
        check('H_FAC INCONCLUSIVE (E3e FAIL_capacity outside the glass region)', E['H_FAC'] == 'INCONCLUSIVE')
    finally:
        shutil.rmtree(root)


def q5row(delta, lo, hi, thr=0.02, att=True, conv=True):
    sub = bool(att and delta >= thr)
    return {'rung': 40000, 'delta': delta, 'ci95': [lo, hi], 'substantial_threshold': thr, 'attributed': att, 'size_substantial': delta >= thr,
            'substantial': sub, 'ci_upper_below_substantial': hi < thr, 'converged_pair': conv, 'attributed_converged': bool(att and conv),
            'class_a': 'UNDECIDED', 'class_b': 'PASS'}


def q5stage(orc_rows, exc_rows=None, s0_cls=None, orc_eval=True, s0_final=True):
    """A synthetic stageE with Q5_contrasts (analyzeE_b.q5_contrasts layout)."""
    s0_cls = s0_cls or {'all': 'UNDECIDED', 'room': 'PASS', 'glass': 'UNDECIDED'}
    small = q5row(0.002, -0.001, 0.005)
    full_rows = lambda d: {r: d.get(r, small) for r in AE.REPORT_REGIONS}
    con = {'full->orc1a': ({'kind': 'oracle', 'ran': True, 'evaluable': True, 'arm_status': 'PASS', 'arm_final': True, 'rung': 40000,
                            'regions': full_rows(orc_rows)} if orc_eval else
                           {'kind': 'oracle', 'ran': False, 'evaluable': False, 'why': 'oracle arms need C.1 (coarse) qualified'}),
           'full->exc1a': {'kind': 'deployable', 'ran': True, 'evaluable': True, 'arm_status': 'FAIL_capacity', 'arm_final': True, 'rung': 40000,
                           'regions': full_rows(exc_rows or {})},
           'full->x1a': {'kind': 'deployable', 'ran': True, 'evaluable': True, 'arm_status': 'FAIL_capacity', 'arm_final': True, 'rung': 40000,
                         'regions': full_rows({})},
           'full->fine1a': {'kind': 'deployable', 'ran': False, 'evaluable': False, 'why': 'fine1a not run'}}
    return {'Q5_contrasts': {'regions': list(AE.REPORT_REGIONS), 'class_region': AE.CLASS_REGION,
                             'S0': {'status': 'INCONCLUSIVE', 'final': s0_final, 'last_rung': 80000, 'region_class_last_rung': s0_cls},
                             'contrasts': con}}


def test_q5_unit():
    c10 = {'failed_arms': []}
    q = VD.q5(q5stage({'glass': q5row(0.05, 0.03, 0.07, thr=0.03)}), None, [], c10)
    check('Q5 SUPPORTED: full -> orc1a attributed and substantial in glass (S0 not PASS)',
          q['label'] == 'SUPPORTED' and q['primary']['deciding_regions'] == ['glass'])
    q = VD.q5(q5stage({'room': q5row(0.05, 0.03, 0.07)}), None, [], c10)
    check('Q5 NOT_SUPPORTED: substantial only where S0 PASSes (room); CI upper below the threshold in every region where S0 does not',
          q['label'] == 'NOT_SUPPORTED' and 'room' not in q['primary']['regions_S0_not_PASS']
          and 'floor_caustic' not in q['primary']['regions_S0_not_PASS'] and 'glass_floorbins' in q['primary']['regions_S0_not_PASS'])
    q = VD.q5(q5stage({'glass': q5row(0.015, 0.012, 0.025)}), None, [], c10)
    check('Q5 INCONCLUSIVE: attributed but not substantial, CI upper above the threshold', q['label'] == 'INCONCLUSIVE')
    q = VD.q5(q5stage({'glass': q5row(0.05, -0.01, 0.11, att=False)}), None, [], c10)
    check("Q5 INCONCLUSIVE: 'substantial' requires 'attributed' (large but not attributed)", q['label'] == 'INCONCLUSIVE')
    q = VD.q5(q5stage({}, orc_eval=False), None, [], c10)
    check('Q5 NOT_EVALUABLE: orc1a did not run (C.1 not qualified)', q['label'] == 'NOT_EVALUABLE' and 'C.1' in q['why'])
    q = VD.q5(q5stage({}, s0_cls={'all': 'PASS', 'room': 'PASS', 'glass': 'PASS'}), None, [], c10)
    check('Q5 NOT_EVALUABLE: S0 PASSes in every region (no failing fit to improve)', q['label'] == 'NOT_EVALUABLE')
    q = VD.q5(q5stage({'glass': q5row(0.05, 0.03, 0.07, thr=0.03)}, s0_final=False), None, [], c10)
    check('Q5 INCONCLUSIVE while S0 is not final', q['label'] == 'INCONCLUSIVE')
    q = VD.q5(q5stage({}, exc_rows={'all': q5row(0.04, 0.03, 0.05)}), None, ['WL119A S0 not reproduced (x)'], {'failed_arms': ['x1a']})
    check('Q5 deployable SUPPORTED (exc1a), best region reported; primary NOT_SUPPORTED; flags carried; x1a flagged (C.10)',
          q['deployable_label'] == 'SUPPORTED' and q['label'] == 'NOT_SUPPORTED'
          and q['deployable_best_region']['contrast'] == 'full->exc1a' and q['flags'] == ['WL119A S0 not reproduced (x)']
          and VD.LINEARITY_FLAG in q['deployable_arms']['full->x1a']['flags'])
    q = VD.q5(q5stage({}), None, [], c10)
    check('Q5 deployable NOT_SUPPORTED (every deployable arm that ran below the threshold)', q['deployable_label'] == 'NOT_SUPPORTED')
    check('Q5 NOT_RUN without stageE; NOT_EVALUABLE after a Stage E stop',
          VD.q5(None, None, [], c10)['label'] == 'NOT_RUN' and VD.q5(None, 'operator equivalence gate failed', [], c10)['label'] == 'NOT_EVALUABLE')


def base_A():
    def fv(c3, se=0.0):
        return {'identity_ok': True, 'rois': {'receiver': {rn: {'addr_c3_over_HIGH': [c3, se]} for rn in ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')}}}
    return {'fixture_views': {'S_V0': fv(0.0), 'R_V0': fv(0.01), 'LZ_V0': fv(0.0)},
            'null_invariance': {'M_vs_N_V0': {'rule_invariant': {'R1': True, 'R1n': True}}, 'LZ_M_vs_N_V0': {'rule_invariant': {'R1': True}}},
            'null_interface_audit': {'M': {'s_room_rel_l1': 0.0, 'null_object_table_rows': 2048}}, 'lens_gates': {'all_ok': True}, 'low_burden': {},
            'address_class3_max': {}}


def nro(r1c, r1n, extra=None, kind=None):
    """Null readout: receiver component / complete_vs_P (eps, se, n_eff) under R1 and R1n (+ extra ROIs)."""
    k = kind or {}
    def rows(x):
        d = {'receiver': {'component': dict(k, eps=0.02, se=0.004, n_eff=400.0), 'complete_vs_P': dict(k, eps=x[0], se=x[1], n_eff=400.0)}}
        d.update(extra or {})
        return d
    return {'null_readout': {'R1': rows(r1c), 'R1n': rows(r1n)}}


def test_verdicts():
    R = Root()
    try:
        A = base_A()

        def c3(A_, f, rn, v, se=0.0):
            A_['fixture_views'][f]['rois']['receiver'][rn]['addr_c3_over_HIGH'] = [v, se]
        # rough: R1 INADEQUATE, R1x ADEQUATE
        c3(A, 'R_V0', 'R1x', 0.0)
        V = R.run(A)
        check('H_OWN CONDITIONAL (rough only: R1 INADEQUATE, R1x ADEQUATE), why names the null criterion and identity_ok',
              V['H_OWN']['label'] == 'CONDITIONAL' and 'null criterion INCONCLUSIVE' in V['H_OWN']['why'] and 'identity_ok True' in V['H_OWN']['why'])
        check('missing stages NOT_RUN', V['H_SRC']['label'] == 'NOT_RUN' and V['H_FAC']['label'] == 'NOT_RUN' and V['H_OUT']['label'] == 'NOT_RUN'
              and V['Q5_improvement']['label'] == 'NOT_RUN' and V['Q8_minimum_change']['label'] == 'NOT_RUN' and V['completion'] == 'NOT_RUN')
        check('lens FV dropped without qualified lens references (recorded)', 'LZ_V0' in V['H_OWN']['dropped_fixture_views'])
        check('every failure category labelled from the allowed set', all(v.get('label') in VD.LABELS for v in V['failure_categories'].values()))
        check('labels from the allowed set on every hypothesis and answer', labels_ok(V) == [])
        check('stop-table keys equal (stop_table, stop_table_applied, VD.STOP_TABLE)',
              set(V['stop_table']) == set(V['stop_table_applied']) == set(VD.STOP_TABLE))
        check('Q9 NOT_SUPPORTED with decision NOT_ADMITTED (Stage F predeclared)',
              V['Q9_stage_F']['label'] == 'NOT_SUPPORTED' and V['Q9_stage_F']['decision'] == 'NOT_ADMITTED')
        c3(A, 'R_V0', 'R1x', 0.01)
        V = R.run(A)
        check("H_OWN CONDITIONAL 'rough: no consistent rule' (rough INADEQUATE under R1 and R1x)",
              V['H_OWN']['label'] == 'CONDITIONAL' and 'no consistent rule' in V['H_OWN']['why'])
        c3(A, 'R_V0', 'R1x', 0.0)
        c3(A, 'S_V0', 'R1', 0.002)
        V = R.run(A)
        check('H_OWN SUPPORTED (smooth address inconsistency, R1 INADEQUATE)', V['H_OWN']['label'] == 'SUPPORTED')
        c3(A, 'S_V0', 'R1', 0.002, 0.001)
        V = R.run(A)
        check('H_OWN INCONCLUSIVE (class-3 0.002 +- 0.001: value - 2 SE <= tol)', V['H_OWN']['label'] == 'INCONCLUSIVE')
        c3(A, 'S_V0', 'R1', 0.0008, 0.0004)
        V = R.run(A)
        check('H_OWN INCONCLUSIVE (class-3 0.0008 +- 0.0004: SE > tol / 3)', V['H_OWN']['label'] == 'INCONCLUSIVE')
        c3(A, 'S_V0', 'R1', float('nan'), float('nan'))
        V = R.run(A)
        check('H_OWN: an undefined class-3 share (no HIGH radiance) is NOT_EVALUABLE and never passes',
              V['H_OWN']['label'] == 'INCONCLUSIVE' and 'S_V0:receiver' in V['H_OWN']['facts']['smooth_R1_not_evaluable']
              and V['H_OWN']['facts']['R1_class3_max_smooth'] == 0.0)
        c3(A, 'S_V0', 'R1', 0.0); c3(A, 'R_V0', 'R1', 0.0)
        V = R.run(A)
        check('H_OWN INCONCLUSIVE (address-consistent, null readout missing: never passing)', V['H_OWN']['label'] == 'INCONCLUSIVE')
        # null readout evaluable and not met; the 6-block floor caustic (n_eff < 20, block bootstrap) with a large R1 error never decides
        bad_small = {'floor_caustic': {'component': dict(BOOT, eps=0.4, se=0.05, n_eff=5.0), 'complete_vs_P': dict(BOOT, eps=0.4, se=0.05, n_eff=5.0)}}
        D = nro((0.03, 0.005), (0.03, 0.005))
        D['null_readout']['R1'].update(bad_small)
        A['fixture_views']['S_V1'] = {'identity_ok': True, 'rois': {'receiver': {rn: {'addr_c3_over_HIGH': [0.002, 0.0]}
                                                                                for rn in ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')}}}
        A['fixture_views']['S_V1']['rois']['receiver']['Q_qualified'] = False          # INADEQUATE but Q not qualified -> dropped
        V = R.run(A, D)
        check('H_OWN NOT_SUPPORTED (consistent, identities exact, null criterion evaluable and not met)', V['H_OWN']['label'] == 'NOT_SUPPORTED')
        check('NOT_EVALUABLE null ROI recorded, not deciding', 'floor_caustic:complete_vs_P' in V['H_OWN']['null_criterion']['not_evaluable'])
        check('FV with Q not qualified dropped (recorded)', 'S_V1' in V['H_OWN']['dropped_fixture_views'])
        check('Q2 SUPPORTED via R1 (null invariance holds); R1n interface audit ADEQUATE',
              V['Q2_null']['label'] == 'SUPPORTED' and V['Q2_null']['via'] == 'R1' and V['Q2_null']['R1n_interface_audit']['label'] == 'ADEQUATE')
        # support gate in the null criterion: the same small ROI with a launch-jackknife SE is evaluable (n_eff 5 descriptive)
        D2 = nro((0.03, 0.005), (0.03, 0.005))
        D2['null_readout']['R1'].update({'floor_caustic': {'component': dict(JK, eps=0.02, se=0.004, n_eff=5.0),
                                                           'complete_vs_P': dict(JK, eps=0.02, se=0.004, n_eff=5.0)}})
        D2['null_readout']['R1n'].update({'floor_caustic': {'component': dict(JK, eps=0.02, se=0.004, n_eff=5.0),
                                                            'complete_vs_P': dict(JK, eps=0.02, se=0.004, n_eff=5.0)}})
        V = R.run(A, D2)
        nc = V['H_OWN']['null_criterion']
        check('null criterion: a launch-jackknife ROI with n_eff 5 is evaluable (support gate not applied)',
              'floor_caustic:complete_vs_P' in nc['evaluable'] and nc['per_roi']['floor_caustic']['complete_vs_P']['R1_n_eff_gate_applied'] is False)
        V = R.run(A, nro((0.15, 0.01), (0.03, 0.005)))
        check('H_OWN SUPPORTED (null criterion: R1 complete readout INADEQUATE while R1n ADEQUATE)', V['H_OWN']['label'] == 'SUPPORTED')
        V = R.run(A, nro((0.15, 0.06), (0.03, 0.005)))
        check('null criterion undecided when R1 is only PRECISION_LIMITED (0.15 +- 0.06) while R1n is ADEQUATE: H_OWN INCONCLUSIVE (never passing)',
              V['H_OWN']['label'] == 'INCONCLUSIVE' and V['H_OWN']['null_criterion']['state'] == 'INCONCLUSIVE')
        A['fixture_views']['S_V0']['identity_ok'] = False
        V = R.run(A, D)
        check('H_OWN INCONCLUSIVE (accounting identity not exact)', V['H_OWN']['label'] == 'INCONCLUSIVE')
        A['fixture_views']['S_V0']['identity_ok'] = True
        # Q2: R1 changes ownership on the null object; the R1n audit decides (ADEQUATE -> SUPPORTED via R1n, INADEQUATE -> NOT_SUPPORTED)
        A['null_invariance']['M_vs_N_V0']['rule_invariant']['R1'] = False
        V = R.run(A, D)
        check('Q2 SUPPORTED via R1n (R1 invariance fails, R1n audit ADEQUATE), R1 part NOT_SUPPORTED',
              V['Q2_null']['label'] == 'SUPPORTED' and V['Q2_null']['via'].startswith('R1n')
              and V['Q2_null']['R1_preserves_null_semantics'] == 'NOT_SUPPORTED')
        V = R.run(A, nro((0.03, 0.005), (0.20, 0.01)))
        check('Q2 NOT_SUPPORTED (R1 fails and the R1n audit is INADEQUATE)', V['Q2_null']['label'] == 'NOT_SUPPORTED')
        A['null_invariance']['M_vs_N_V0']['rule_invariant']['R1'] = True
        # lens FVs: kept with qualified lens references and gates, dropped otherwise
        c3(A, 'LZ_V0', 'R1', 0.002)
        V = R.run(A, D, {'lens_references_qualified': True})
        check('H_OWN SUPPORTED from a kept lens FV (lens references qualified, gates ok)', V['H_OWN']['label'] == 'SUPPORTED')
        A['lens_gates']['all_ok'] = False
        V = R.run(A, D, {'lens_references_qualified': True})
        check('lens FV dropped when a lens gate fails', V['H_OWN']['label'] == 'NOT_SUPPORTED' and 'LZ_V0' in V['H_OWN']['dropped_fixture_views'])
        A['lens_gates']['all_ok'] = True; c3(A, 'LZ_V0', 'R1', 0.0)
        # Q4 attribution labels (contract ok): material / immaterial; frame-clamping; readout contract; noise; table semantics support gate
        ts_ok = {'checks': {lv: dict(JK, eps=0.005, se=0.002, signed_sq=2.5e-5, signed_sq_se=2e-5, signed_sq_bound=1e-4, ok=True, n_eff=12.0,
                                     se_camera=0.0015, se_table=0.0013) for lv in ('coarse', 'spr')}, 'ok': True}
        vpt = dict(JK, eps=0.01, se=0.003, signed_sq=1e-4, signed_sq_se=5e-5, signed_sq_bound=1.4e-4, energy_ratio=1.0, energy_se=0.002,
                   ok=True, ok_signed_sq=True, ok_energy=True, n_eff=12.0)
        roi = {'class2_share_of_HIGH': 0.5, 'e[S_coarse]': {'eps': 0.10, 'se': 0.01, 'n_eff': 300.0},
               'e[A_coarse_m1]': {'eps': 0.05, 'se': 0.005, 'n_eff': 300.0}, 'e[Aloc_m1]': {'eps': 0.045, 'se': 0.005, 'n_eff': 300.0},
               'interaction[coarse,1]': {'eps': 0.01, 'se': 0.002, 'n_eff': 300.0}, 'table_semantics': ts_ok, 'v_pt_contract': vpt,
               'e[SA_coarse_m1]': dict(JK, eps=0.06, se=0.004, n_eff=12.0, se_camera=0.004, se_table=None)}
        D4 = dict(D, contract_ok=True, H_OUT='INCONCLUSIVE', H_OUT_why={'text': 'INADEQUATE on no gated ROI: coarse_m1'},
                  heldout_attribution={'state': 'RUN', 'per_view': {'V0': {'roi': 'receiver_minus_caustic', 'pooled': {
                      'coarse': dict(JK, eps=0.12, se=0.01, verdict='INADEQUATE'), 'spr': dict(JK, eps=0.05, se=0.01, verdict='PRECISION_LIMITED'),
                      'coarse_minus_spr': {'delta': 0.07, 'se': 0.01, 'ci95': [0.05, 0.09]}}}}},
                  views={'S_V0': {'table_semantics_ok': True, 'zneg_frac': 0.01, 'rois': {'receiver_minus_caustic': roi}}})
        V = R.run(A, D4, {'lens_references_qualified': True})
        q4 = V['Q4_output']['attribution']
        t = q4['rois']['S_V0:receiver_minus_caustic']['terms']
        check('Q4 attribution: spatial / angular material, interaction / frame-clamping / table semantics / readout contract immaterial',
              t['spatial e[S_coarse]']['label'] == 'material' and t['angular e[A_coarse_m1]']['label'] == 'material'
              and t['interaction interaction[coarse,1]']['label'] == 'immaterial'
              and t['frame_clamping e[A_coarse_m1] - e[Aloc_m1]']['label'] == 'immaterial' and t['table_semantics']['label'] == 'immaterial'
              and t['readout_contract']['label'] == 'immaterial')
        check('Q4 attribution label SUPPORTED (material terms listed); noise row immaterial (2 SE <= 0.02) with se_camera / se_table',
              q4['label'] == 'SUPPORTED' and 'S_V0:receiver_minus_caustic' in q4['material_terms']
              and q4['rois']['S_V0:receiver_minus_caustic']['noise']['label'] == 'immaterial'
              and q4['rois']['S_V0:receiver_minus_caustic']['noise']['table_semantics_checks']['coarse']['se_table'] == 0.0013)
        check('Q4 = H_OUT with why; held-out replication carried (descriptive)',
              V['Q4_output']['label'] == 'INCONCLUSIVE' and V['H_OUT']['why'].startswith('INADEQUATE on no gated ROI')
              and V['Q4_output']['heldout_replication']['state'] == 'RUN'
              and V['Q4_output']['heldout_replication']['per_view']['V0']['coarse_minus_spr']['delta'] == 0.07)
        roi['table_semantics'] = {'checks': {'coarse': dict(ts_ok['checks']['coarse'], **BOOT, n_eff=10.0), 'spr': ts_ok['checks']['spr']}, 'ok': True}
        roi['e[SA_coarse_m1]'] = dict(JK, eps=0.06, se=0.02, n_eff=12.0, se_camera=0.02, se_table=None)
        V = R.run(A, D4, {'lens_references_qualified': True})
        rr = V['Q4_output']['attribution']['rois']['S_V0:receiver_minus_caustic']
        check("Q4 table semantics NOT_EVALUABLE when a check fails the support gate (block bootstrap, n_eff 10), never 'immaterial' (V11)",
              rr['terms']['table_semantics']['label'] == 'NOT_EVALUABLE')
        check('Q4 noise row material when 2 SE of a decisive row > 0.02', rr['noise']['label'] == 'material')
        V = R.run(A, dict(D4, contract_ok=False, contract_fail_reason='table semantics failed on S_VCS:floor_caustic (spr)'))
        check('Q4 attribution NOT_EVALUABLE when the Stage D contract failed (reason named); H_OUT NOT_EVALUABLE',
              V['Q4_output']['attribution']['label'] == 'NOT_EVALUABLE' and 'S_VCS:floor_caustic' in V['Q4_output']['attribution']['why']
              and V['H_OUT']['label'] == 'NOT_EVALUABLE' and V['stop_table_applied']['D_contract_fail'] is True)
        # stop-table consequences: C.1 not qualified -> Q8 source encoding NOT_EVALUABLE (C.1); lens references not qualified -> Q7 lens rows
        C = {'decisions': {'C1_qualified_coarse': False, 'S2_encoding': 'coarse_m1', 'H_SRC': 'NOT_EVALUABLE', 'H_EXC': 'NOT_EVALUABLE'}}
        V = R.run(A, D4, None, C)
        q7 = V['Q7_lens']
        check('Q8 source encoding NOT_EVALUABLE (C.1)', V['Q8_minimum_change']['source_encoding'] == 'NOT_EVALUABLE (C.1)')
        check('Q7 lens rows NOT_EVALUABLE without qualified lens references; Q7 label NOT_EVALUABLE',
              all(str(q7[k]['lens_label']).startswith('NOT_EVALUABLE') for k in ('ownership', 'information', 'output'))
              and q7['ownership']['same_verdict'] is None and q7['label'] == 'NOT_EVALUABLE')
        V = R.run(A, D4, {'lens_references_qualified': True}, C)
        check('Q7 lens information NOT_EVALUABLE (C.1) with qualified lens references; ownership same verdict -> Q7 CONDITIONAL',
              V['Q7_lens']['information']['lens_label'] == 'NOT_EVALUABLE (C.1)' and V['Q7_lens']['ownership']['same_verdict'] is True
              and V['Q7_lens']['ownership']['transfer'] == 'same' and V['Q7_lens']['label'] == 'CONDITIONAL')
        check('labels from the allowed set on every hypothesis and answer (all stages but E)', labels_ok(V) == [])
        (R.root / 'STOP_E').write_text('operator equivalence gate failed')
        V = R.run(A, D, None, None, syn_E({'S:full': ent('PASS', {'all': 'PASS'}, [])}, oracle_contract_pass=['orc1a']))
        check('stop E with a stale stageE.json: the stale file feeds nothing (Q6 oracle_contract_pass None)',
              V['Q6_factorization']['oracle_contract_pass'] is None and V['completion'].startswith('NOT_EVALUABLE'))
        V = R.run(A, D)
        check('stop E -> H_FAC / H_OPT / Q5 / Q8 NOT_EVALUABLE, completion NOT_EVALUABLE',
              V['H_FAC']['label'] == 'NOT_EVALUABLE' and V['H_OPT']['label'] == 'NOT_EVALUABLE' and 'E' in V['stops']
              and V['Q5_improvement']['label'] == 'NOT_EVALUABLE' and V['Q8_minimum_change']['label'] == 'NOT_EVALUABLE'
              and V['completion'].startswith('NOT_EVALUABLE') and V['stop_table_applied']['E_stop'] is True)
    finally:
        R.close()


def lens_A(c3=0.0, gate_ok=True):
    """stageA with the controlled re-entry views LZ_VTL / LZ_P_VTL (through_focal) and their F4c share gates."""
    A = base_A()
    for fv in ('LZ_VTL', 'LZ_P_VTL'):
        A['fixture_views'][fv] = {'identity_ok': True, 'rois': {'through_focal': {rn: {'addr_c3_over_HIGH': [c3, 0.0]}
                                                                                for rn in ('R0', 'R1', 'R1x', 'R1n', 'RdtT', 'RdtA')}}}
    A['lens_gates'] = {'F4c_share_LZ_VTL': {'share': 0.84, 'se': 0.001, 'min': 0.01, 'ok': gate_ok},
                       'F4c_share_LZ_P_VTL': {'share': 0.90, 'se': 0.001, 'min': 0.10, 'ok': True}, 'all_ok': True}
    return A


def test_f4c():
    R = Root()
    try:
        V = R.run(lens_A(), None, {'lens_references_qualified': True})
        H = V['H_OWN']
        check('R1_suitable_repeated_F4c ADEQUATE on the kept F4c views (through_focal), named in the H_OWN why and Q1 by_path',
              H['per_rule']['R1_suitable_repeated_F4c'] == 'ADEQUATE' and 'repeated (F4c controlled re-entry) runs: R1 ADEQUATE' in H['why']
              and V['Q1_ownership']['by_path']['repeated runs (F4c controlled re-entry)']['R1_three_state'] == 'ADEQUATE'
              and len(H['repeated_F4c']['rows']) == 2)
        V = R.run(lens_A(), None, None)
        H = V['H_OWN']
        check('R1_suitable_repeated_F4c NOT_EVALUABLE when the VTL views are dropped (Stage B drop rule kept), reason named',
              H['per_rule']['R1_suitable_repeated_F4c'] == 'NOT_EVALUABLE' and 'no kept F4c view' in H['why'] and 'LZ_VTL' in H['why'])
        V = R.run(lens_A(c3=0.003), None, {'lens_references_qualified': True})
        check('R1_suitable_repeated_F4c INADEQUATE -> H_OWN SUPPORTED (the VTL rows are smooth rows)',
              V['H_OWN']['per_rule']['R1_suitable_repeated_F4c'] == 'INADEQUATE' and V['H_OWN']['label'] == 'SUPPORTED')
        A = lens_A(); A['fixture_views']['LZ_VTL']['rois'] = {}
        V = R.run(A, None, {'lens_references_qualified': True})
        check('R1_suitable_repeated_F4c over the remaining F4c view when through_focal is skipped on one',
              V['H_OWN']['per_rule']['R1_suitable_repeated_F4c'] == 'ADEQUATE' and len(V['H_OWN']['repeated_F4c']['rows']) == 1
              and 'skipped' in V['H_OWN']['repeated_F4c']['per_fv']['LZ_VTL'])
    finally:
        R.close()


def syn_E(status, **extra):
    """A synthetic stageE.json with the ladder status and the keys verdicts_d01b reads."""
    E = {'status': status, 'labels': AE.LABEL, 'H_FAC': 'INCONCLUSIVE', 'H_FAC_why': 'synthetic', 'H_FAC_rule': AE.H_FAC_RULE,
         'H_OPT': 'INCONCLUSIVE', 'H_OPT_why': 'synthetic', 'H_OPT_rule': AE.H_OPT_RULE, 'H_OPT_per_arm': {}, 'completion': 'confound: synthetic',
         'output_contract': 'WL119A C2 output', 'tol': {'all': 0.05, 'room': 0.05, 'glass': 0.10},
         'reproduction': {'regions': {'all': {'ok': True}}, 'ok': True},
         'opaque_preservation': {'regions': {'all': {'pass_rule_ok': True}, 'room': {'pass_rule_ok': True}}, 'ok': True}}
    E.update(extra)
    return E


def test_q8_and_consequences():
    R = Root()
    try:
        A = base_A()
        C = {'decisions': {'C1_qualified_coarse': True, 'S2_encoding': 'spr_m16', 'S2_cell_uniform_encoding': 'spr_m16',
                           'S2_information_encoding': 'spr_m16', 'H_SRC': 'NOT_SUPPORTED', 'H_EXC': 'SUPPORTED'},
             'C5_ladder': {'sph': {'coarse_m1': {'n_in': 2048}, 'spr_m16': {'n_in': 524288}}},
             'C10_linearity': {'op_sph_coarse_in_coarse_m1': {'min_entry': 0.0, 'negative_mass': -0.0, 'nnz': 10},
                               'op_sph_coarse_in_spr_m16': {'min_entry': 0.0, 'negative_mass': -0.0, 'nnz': 10}}}
        cls3 = lambda c: {'all': c, 'room': c, 'glass': c}
        st_open = {'S:full': ent('INCONCLUSIVE', cls3('UNDECIDED'), ['all'], last=80000), 'S:exc1a': ent('FAIL_capacity', cls3('FAIL_capacity'), ['all']),
                   'S:x1a': ent('FAIL_capacity', cls3('FAIL_capacity'), ['all']),
                   'S:fine1a': ent('INCONCLUSIVE', cls3('UNDECIDED'), ['all'], last=80000)}
        D = {'contract_ok': True, 'H_OUT': 'INCONCLUSIVE', 'validation': {}}
        V = R.run(A, D, None, C, syn_E(st_open))
        q8 = V['Q8_minimum_change']
        check("Q8: encoding not listed without a passing Stage E arm ('not demonstrated', the Stage C cell-uniform selection descriptive)",
              q8['source_encoding'].startswith('not demonstrated') and 'spr_m16' in q8['source_encoding'] and '524288' in q8['source_encoding']
              and q8['source_encoding_detail']['encoding_in_minimum_change'] is None and q8['label'] == 'INCONCLUSIVE')
        st_fine = {'S:full': ent('FAIL_capacity', cls3('FAIL_capacity'), ['all']), 'S:exc1a': ent('FAIL_capacity', cls3('FAIL_capacity'), ['all']),
                   'S:x1a': ent('FAIL_capacity', cls3('FAIL_capacity'), ['all']), 'S:fine1a': ent('PASS', cls3('PASS'), ['all'])}
        V = R.run(A, dict(D, validation={'coarse_m1': {'verdict': 'ADEQUATE'}}), None, C, syn_E(st_fine))
        q8 = V['Q8_minimum_change']
        check('Q8 SUPPORTED: fine1a the smallest passing arm (earlier arms FAIL), encoding spr_m16 listed, coarse_m1 validated ADEQUATE',
              q8['label'] == 'SUPPORTED' and q8['source_encoding'].startswith('spr_m16') and q8['factorization_input_contract'].startswith(
                  'smallest passing arm: fine1a') and q8['passing_arm_necessary'] is True)
        V = R.run(A, dict(D, validation={'spr_m4': {'verdict': 'ADEQUATE'}}), None, C, syn_E(st_fine))
        check("Q8 INCONCLUSIVE when another candidate than coarse_m1 is validated (E' NOT_RUN)", V['Q8_minimum_change']['label'] == 'INCONCLUSIVE')
        st_exc = dict(st_fine, **{'S:exc1a': ent('PASS', cls3('PASS'), ['all'])})
        V = R.run(A, dict(D, validation={'coarse_m1': {'verdict': 'ADEQUATE'}}), None, C, syn_E(st_exc))
        check('Q8: an existing-encoding arm (exc1a) passing first -> no source-encoding change',
              V['Q8_minimum_change']['source_encoding'].startswith('existing source encoding') and V['Q8_minimum_change']['label'] == 'SUPPORTED')
        C10bad = json.loads(json.dumps(C)); C10bad['C10_linearity']['op_sph_coarse_in_spr_m16'] = {'min_entry': -0.01, 'negative_mass': 0.5, 'nnz': 10}
        V = R.run(A, dict(D, validation={'coarse_m1': {'verdict': 'ADEQUATE'}}), None, C10bad, syn_E(st_fine))
        q8 = V['Q8_minimum_change']
        check('C.10 operator check failed on fine1a: Q8 neither lists it nor counts it as FAIL (INCONCLUSIVE, blocking recorded), '
              'stop_table_applied C10_operator_check_fail',
              'fine1a' in q8['excluded_arms'] and not q8['source_encoding'].startswith('spr_m16') and q8['label'] == 'INCONCLUSIVE'
              and q8['excluded_arms_blocking'] == ['fine1a'] and q8['factorization_input_contract'].startswith('no listable passing arm')
              and V['stop_table_applied']['C10_operator_check_fail'] is True and V['C10_operator_checks']['failed_arms'] == ['fine1a'])
        V = R.run(A, dict(D, validation={'coarse_m1': {'verdict': 'ADEQUATE'}}), None, C10bad,
                  syn_E(st_fine, completion='primarily contracts: fine1a passes where S0 FAIL_capacity (deployable arm)',
                        completion_inputs={'contract_arm': 'fine1a'}))
        check('C.10: a completion whose contract arm failed the operator check carries the flag',
              'fine1a: operator linearity check failed (C.10)' in V['completion'])
        V = R.run(A, dict(D, H_OUT='SUPPORTED'), None, C, syn_E(st_open))
        check('Q8 NOT_SUPPORTED when every Stage D candidate is INADEQUATE (H_OUT SUPPORTED)', V['Q8_minimum_change']['label'] == 'NOT_SUPPORTED')
        # WL119A integrity: SCALE 1 -> the failing WL119A fixture-view is dropped; SCALE 16 -> NOT_EVALUABLE, nothing dropped
        Ai = base_A()
        Ai['fixture_views']['S_V0']['wl119a_integrity'] = {'per_bucket_max_roi_rel': 0.012, 'pix_frac_within': 0.046, 'ok': False}
        Ai['fixture_views']['S_V1'] = json.loads(json.dumps(Ai['fixture_views']['S_V0']))
        Ai['fixture_views']['S_V1']['wl119a_integrity'] = {'per_bucket_max_roi_rel': 0.0, 'pix_frac_within': 1.0, 'ok': True}
        V = R.run(Ai, scale=1)
        check('WL119A integrity failed at SCALE 1: S_V0 dropped from H_OWN (reason recorded), S_V1 kept, stop_table_applied True',
              'WL119A integrity failed' in V['H_OWN']['dropped_fixture_views'].get('S_V0', '') and 'S_V1' not in V['H_OWN']['dropped_fixture_views']
              and V['stop_table_applied']['wl119a_integrity_fail'] is True and V['wl119a_integrity']['dropped'] == ['S_V0'])
        V = R.run(Ai, scale=16)
        check('WL119A integrity at SCALE 16: NOT_EVALUABLE (development), nothing dropped',
              'S_V0' not in V['H_OWN']['dropped_fixture_views'] and V['wl119a_integrity']['state'].startswith('NOT_EVALUABLE')
              and V['stop_table_applied']['wl119a_integrity_fail'] is None)
        # Stage E reproduction / opaque-control failures: labels unchanged, flagged on H_FAC, H_OPT, Q5 and the completion; Q6 shows them
        rep_bad = {'regions': {'all': {'ok': False}, 'room': {'ok': True}, 'glass': {'ok': False}}, 'ok': False}
        E = syn_E(st_open, reproduction=rep_bad, H_FAC='INCONCLUSIVE', H_OPT='INCONCLUSIVE')
        V = R.run(A, D, None, C, E, scale=1)
        fl = 'WL119A S0 not reproduced'
        check("reproduction failure at SCALE 1: H_FAC / H_OPT / Q5 / completion flagged 'WL119A S0 not reproduced', labels unchanged",
              any(f.startswith(fl) for f in V['H_FAC']['flags']) and any(f.startswith(fl) for f in V['H_OPT']['flags'])
              and fl in V['completion'] and any(f.startswith(fl) for f in V['Q5_improvement']['flags'])
              and V['H_FAC']['label'] == 'INCONCLUSIVE' and V['H_OPT']['label'] == 'INCONCLUSIVE'
              and V['Q6_factorization']['controls']['reproduction']['state'] == 'FAIL' and V['stop_table_applied']['E_reproduction_fail'] is True)
        V = R.run(A, D, None, C, E, scale=16)
        check('reproduction at SCALE 16: flagged as not comparable (development), not as a failure',
              'not comparable at the development scale' in V['completion'] and V['stop_table_applied']['E_reproduction_fail'] is None)
        E = syn_E(st_open, opaque_preservation={'regions': {'all': {'pass_rule_ok': False}, 'room': {'pass_rule_ok': True}}, 'ok': False})
        V = R.run(A, D, None, C, E, scale=1)
        check("opaque-control failure: flag 'opaque control not preserved' (Q6 controls, stop_table_applied)",
              any(f.startswith('opaque control not preserved') for f in V['H_FAC']['flags']) and 'opaque control not preserved' in V['completion']
              and V['Q6_factorization']['controls']['opaque_preservation']['state'] == 'FAIL'
              and V['stop_table_applied']['E_opaque_preservation_fail'] is True)
        check('labels from the allowed set on every hypothesis and answer (all stages)', labels_ok(V) == [])
    finally:
        R.close()


def test_lens_info():
    """Q7 information: the sphere's H_SRC rule on the lens, incl. the collision clause of NOT_SUPPORTED (stageC C4_collisions.lens)."""
    base = {'decisions': {'C1_qualified_coarse': True, 'H_SRC': 'NOT_SUPPORTED'}, 'rules': {'tol_info': 0.10},
            'C3_floor_lens': {'floor_at_1536': {'unconstrained': {'bin': 0.03, 'bin_ci95': [0.02, 0.04]}}}}
    col = lambda clause, v16=False: {'lens': {'any_verified': {'numerical': False, 's_conv_noise': False, 's16_precision': v16},
                                              'not_supported_collision_clause': clause,
                                              'states': {'s16_precision': 'candidates not measured' if not clause else 'candidates measured, none verified'}}}
    check('lens information NOT_SUPPORTED (floor upper <= 0.10, collision clause holds)',
          VD.lens_info_label(dict(base, C4_collisions=col(True)))['label'] == 'NOT_SUPPORTED')
    check("lens information INCONCLUSIVE when a level's candidates were not measured (clause open), no collision verified",
          VD.lens_info_label(dict(base, C4_collisions=col(False)))['label'] == 'INCONCLUSIVE')
    check('lens information INCONCLUSIVE without collide_lens.json (clause open)', VD.lens_info_label(base)['label'] == 'INCONCLUSIVE')
    hi = dict(base, C3_floor_lens={'floor_at_1536': {'unconstrained': {'bin': 0.2, 'bin_ci95': [0.15, 0.25]}}})
    check('lens information SUPPORTED (s16 collision verified, floor lower > 0.10)',
          VD.lens_info_label(dict(hi, C4_collisions=col(False, v16=True)))['label'] == 'SUPPORTED')


def test_frame_clamping_signed():
    """Q4 frame clamping on the signed d = e[A_coarse_m1] - e[Aloc_m1] (a worse local frame, d < 0, is never material)."""
    jk = {'se_kind': 'launch_jackknife', 'n_eff': 12.0}
    check('frame clamping: d = +0.05 (SE 0.007) material', VD.mat_label(dict(jk, eps=0.05, se=0.007))['label'] == 'material')
    check('frame clamping: d = -0.05 (SE 0.007) immaterial (worse local frame never material)',
          VD.mat_label(dict(jk, eps=-0.05, se=0.007))['label'] == 'immaterial')
    check('frame clamping: d = +0.02 (SE 0.007) unresolved', VD.mat_label(dict(jk, eps=0.02, se=0.007))['label'] == 'unresolved')


def test_h_src_any_level():
    """H_SRC SUPPORTED from a collision verified at any eps level; the band / no-LP states leave NOT_SUPPORTED open."""
    import analyzeC_b as AC
    levels = list(AC.IF.COLLIDE_EPS_LEVELS)
    fl_hi = {'bin': 0.2, 'bin_ci95': [0.15, 0.25]}
    fl_lo = {'bin': 0.03, 'bin_ci95': [0.02, 0.04]}
    def col(states, verified=()):
        return {'states': dict(states), 'levels': {en: {'n_LP_ok': 5} for en in levels},
                'any_verified': {en: en in verified for en in levels}, 'eps_levels': {'numerical': 1e-6, 's_conv_noise': 0.02, 's16_precision': 0.12}}
    st_none = {en: AC.STATE_NONE for en in levels}
    lab, why, inp = AC.h_src_decision(True, fl_hi, col(dict(st_none, s_conv_noise=AC.STATE_VERIFIED), ('s_conv_noise',)), 0.10)
    check('H_SRC SUPPORTED from a collision verified at s_conv_noise (any level) with floor lower > 0.10',
          lab == 'SUPPORTED' and inp['verified_levels'] == ['s_conv_noise'] and inp['eps_levels_le_eps16'] is True)
    lab, why, inp = AC.h_src_decision(True, fl_lo, col(st_none), 0.10)
    check('H_SRC NOT_SUPPORTED: floor upper <= 0.10 and no LP result reaches materiality at any level',
          lab == 'NOT_SUPPORTED' and 'no collision verified at any eps level' in why)
    lab, why, inp = AC.h_src_decision(True, fl_lo, col(dict(st_none, s16_precision=AC.STATE_BAND)), 0.10)
    check('H_SRC INCONCLUSIVE when a level has only in-band candidates (clause open)', lab == 'INCONCLUSIVE')
    lab, why, inp = AC.h_src_decision(True, fl_lo, col(dict(st_none, numerical=AC.STATE_NO_LP)), 0.10)
    check('H_SRC INCONCLUSIVE when a level has no solved LP (clause open; n_LP_ok in the why)', lab == 'INCONCLUSIVE' and 'n_LP_ok' in why)


if __name__ == '__main__':
    test_three_state(); test_h_opt_unit(); test_ladder(); test_hfac_completion(); test_q5_unit(); test_verdicts(); test_f4c()
    test_q8_and_consequences(); test_lens_info(); test_frame_clamping_signed(); test_h_src_any_level()
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)
