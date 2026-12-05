"""WL119B (D01B) Stage E analysis: the adaptive fit ladder and the Stage E verdicts (CPU).
  python analyzeE_b.py ROOT ladder    -> ROOT/E/ladder_state.json, ROOT/E/ladder_next.json (fits of the next ladder step; empty = done)
  python analyzeE_b.py ROOT final     -> ROOT/E/stageE.json
Frozen rules: protocol/d01b.json stage_E. The rule texts are the *_RULE constants of this module (RULE_TEXTS); stageE.json 'rules_text'
carries them verbatim. Both modes derive the ladder state from the fit files (ladder_status); final() records whether an earlier
ladder_state.json agrees with it (ladder_state_consistent) and whether every arm is final (ladder_complete).

Development scale (E-16): ROOT/SCALE (written by chain_b.sh on the first start) maps a nominal rung to the step count of the fit tag as
plan_b.py does (max(200, steps // SCALE); SCALE 1 = the frozen budgets). The environment variable D01B_LADDER_SCALE is read only when
ROOT/SCALE is missing, and a set D01B_LADDER_SCALE that differs from ROOT/SCALE is refused (exit status 1), so that a manual re-analysis
reads the tags the chain wrote and never re-plans another scale's fits.

Ladder (LADDER_RULE): rungs 20k / 40k / 80k steps for seeds 1 and 2, each budget its own cosine schedule; every arm runs 20k and 40k.
A region (all, room, glass) is classified at a rung from that rung and the previous one by the first rule that holds, in this order:
  PASS                 if max_s e_s^HO <= tol (WL119A pass rule);
  FAIL_capacity        else if both seeds converged on the TRAINING error (r_s^TR = e_s^TR(rung) / e_s^TR(previous rung) >= 0.90) and
                       min_s e_s^TR r_s^TR >= tol + delta, delta = max(0.005, 2 |e_1^TR - e_2^TR|);
  FAIL_generalization  else if training passes (max_s e_s^TR <= tol) and min_s e_s^HO r_s^HO >= tol + delta^HO,
                       delta^HO = max(0.005, 2 |e_1^HO - e_2^HO|);
  UNDECIDED            else, named 'not converged (training ratio < 0.90 on a seed)' when some seed's r_s^TR < 0.90, else 'near threshold
                       (converged within delta)' (both seeds converged, the FAIL margin not reached).
Continuation (E-02): an arm runs its next rung whenever any region is UNDECIDED at its last rung and that rung is below the 80k cap, whatever
the other regions' classes; every region is classified again at the new last rung (a FAIL at 40k is not sticky). Arm status from the
last-rung region classes: PASS iff every region PASSes; FAIL_capacity iff a region is FAIL_capacity; else FAIL_generalization iff a region
is; else INCONCLUSIVE at the 80k cap (UNDECIDED below it: still running). An arm is final when it runs no further rung; the conditional
triggers and every verdict read final arms' last-rung classes only.
tol (held-out and training alike): all, room <= max(0.05, O + 0.02) with O the per-light-state O control's held-out error at its last
complete rung (max over seeds); glass <= 0.10. The O control's own ladder status is informational (PASS by construction); the opaque
regression check is opaque_preservation.
Conditional arms (TRIGGER_RULE): x1a iff Stage C E_triggers.x1a; fine1a iff E_triggers.fine1a and the selection is confirmed on chain set 2;
orc1a (oracle arms) iff C.1 (coarse) qualified; orcF iff orc1a is final and FAIL_capacity in the glass region; orcXs iff orcF is final and
PASSes and the C.7 deployable single-flight rung is <= 0.07; orcFG (+ O fullG) iff orcF is final and fails; excg / orcg iff the locality
necessity holds and orc1a is final and FAIL_capacity. Every conditional arm that does not run records why, with the gating value
(conditional_why_not). Depth: orc1a (<= 3 rungs) -> orcF (<= 3) -> orcFG / O fullG / orcXs (<= 3) = at most 9 ladder steps (chain cap 12).
Attribution (ATTRIBUTION_RULE): paired held-out differences at the common rung min(last_a, last_b), for adjacent ladder arms (attribution) and
for S0 -> orc1a / each deployable arm (Q5_contrasts, Q5_RULE); 'substantial' requires 'attributed'; every row carries both arms' class at
the common rung, converged_pair and attributed_converged, and the training-light differences (descriptive).
H_OPT (H_OPT_RULE): decided on the arms that carry WL119A's observed failure, S:full and S:exc (when S:exc fails at 20k), over the regions
failing at 20k; every other arm gets the same per-arm label descriptively (H_OPT_other_arms).
H_FAC (H_FAC_RULE, synthesis #2b; every Stage E fit is at the WL119A coarse / 64-bin output, E' NOT_RUN): an orcFG / orcF / orc1a PASS ->
NOT_SUPPORTED iff Stage D validated coarse_m1 ADEQUATE, else INCONCLUSIVE; the extension arm (orcFG, else orcF) FAIL_capacity -> CONDITIONAL;
orc1a FAIL_capacity outside the glass region -> INCONCLUSIVE (glass's last-rung class named); orc1a glass FAIL_capacity without the
extension arms -> INCONCLUSIVE; FAIL_generalization -> INCONCLUSIVE (coverage limit); otherwise INCONCLUSIVE naming the undecided regions;
no oracle arm -> NOT_EVALUABLE. The why ends with the output-contract clause unless coarse_m1 was validated ADEQUATE.
Completion (COMPLETION_RULE, v2 section 10): adequate arms = orcFG, fine1a, x1a, exc1a. 'primarily contracts' iff S0 FAILs, an adequate arm
PASSes and paired(full -> arm) is attributed in a region where S0 fails; elif H_FAC SUPPORTED / CONDITIONAL -> 'factorization limitation
remains (<H_FAC why>)'; elif S0 INCONCLUSIVE -> 'confound: S0 undecided at the 80k cap (<regions: reason>); H_OPT <label>; <orc1a status>'
(+ the first passing arm); elif S0 PASS -> 'S0 passes ...'; else 'confound: <H_FAC why>'; unless 'primarily contracts', the output-contract
clause '; output contract unresolved (H_OUT <label>, no validated ADEQUATE candidate, E' NOT_RUN)' ends it when coarse_m1 is not validated
ADEQUATE (when another candidate was validated ADEQUATE, the clause names it instead of 'no validated ADEQUATE candidate'). orc1a / orcF
passes are reported separately (oracle_contract_pass: the oracle input contract at the WL119A output).
G trigger: a deployable arm (full, exc1a, x1a, fine1a) PASSes or H_FAC is SUPPORTED / CONDITIONAL.
Ecam (descriptive, verdict-free): class-2 fit vs camera debiased with camera seed 0 x seed 1; oracle floor = oracle table r0 on seed 0 x
r1 on seed 1; eps with the block-bootstrap SE; HIGH energy ratios as the mean of the two seeds."""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import stats_b as SB  # noqa: E402

RUNGS = (20000, 40000, 80000)
SEEDS = (1, 2)
REGIONS = ('all', 'room', 'glass')
REPORT_REGIONS = ('all', 'room', 'glass', 'floor_caustic', 'room_nocaustic', 'glass_floorbins')
# classified region whose class a report region carries (report-only regions: their parent region)
CLASS_REGION = {'all': 'all', 'room': 'room', 'glass': 'glass', 'floor_caustic': 'room', 'room_nocaustic': 'room', 'glass_floorbins': 'glass'}
CONV = 0.90
RULES = {'conv_ratio': CONV, 'delta_min': 0.005, 'glass_tol': 0.10, 'room_floor': 0.05, 'room_margin': 0.02,
         'attr_min': 0.01, 'substantial_min': 0.02, 'substantial_frac': 0.25, 'repro_min': 0.005, 'orcXs_single_flight_max': 0.07}
DECIDED = ('PASS', 'FAIL_capacity', 'FAIL_generalization')
FAILS = ('FAIL_capacity', 'FAIL_generalization')
NOT_CONVERGED = 'not converged (training ratio < 0.90 on a seed)'
NEAR_THRESHOLD = 'near threshold (converged within delta)'
CORE = [('S', 'full'), ('S', 'exc1a'), ('S', 'exc'), ('O', 'full')]
ORACLE_CORE = [('S', 'orc1a')]
LADDER_ORDER = ['full', 'exc1a', 'x1a', 'fine1a', 'orc1a', 'orcF', 'orcXs', 'orcFG']       # one contract changed at a time
LABEL = {'full': 'E0 (S0, WL119A full)', 'exc1a': 'E1a (Bq[g] = EXC(s16))', 'x1a': 'E1a_X (Bq[g] = X(s16), W_s)',
         'fine1a': 'E2e (Bq[g] = X(s_dep) at the Stage C encoding)', 'orc1a': 'E3e (Bq[g] = F1_exact, oracle)',
         'orcF': 'E3x (E3e + exact NEE-scope glass single flight, oracle)', 'orcXs': "E3g' (E3e + single flight X.E1[g]/W_E1)",
         'orcFG': 'E3xG (E3x + global pool u + c.E1; oracle inputs, information control)', 'exc': 'S1 (WL119A EXC variant)',
         'excg': 'S1g (EXC-family diagnostic)', 'orcg': 'S3g (EXC-family diagnostic)', 'fullG': 'OG (O + global pool)'}
DEPLOYABLE = {'full', 'exc1a', 'x1a', 'fine1a'}
ADEQUATE_ARMS = ('orcFG', 'fine1a', 'x1a', 'exc1a')          # completion: S4G and the deployable contract-change arms
H_OPT_SUBJECTS = ('full', 'exc')                              # the arms that carry WL119A's observed failure (S0, S1)
Q5_ARMS = (('orc1a', 'oracle'), ('exc1a', 'deployable'), ('x1a', 'deployable'), ('fine1a', 'deployable'))     # full -> arm

LADDER_RULE = (
    "rungs 20k / 40k / 80k steps (each budget its own cosine schedule), seeds 1 and 2; every arm runs 20k and 40k. A region (all, room, glass) "
    "is classified at a rung from that rung and the previous one by the first rule that holds, in this order: PASS if max_s e_s^HO <= tol "
    "(WL119A pass rule); else FAIL_capacity if both seeds converged on the training error (r_s^TR = e_s^TR(rung) / e_s^TR(previous rung) >= "
    "0.90) and min_s e_s^TR r_s^TR >= tol + delta, delta = max(0.005, 2 |e_1^TR - e_2^TR|); else FAIL_generalization if training passes "
    "(max_s e_s^TR <= tol) and min_s e_s^HO r_s^HO >= tol + delta^HO, delta^HO = max(0.005, 2 |e_1^HO - e_2^HO|); else UNDECIDED, named "
    "'not converged (training ratio < 0.90 on a seed)' when some seed's r_s^TR < 0.90, else 'near threshold (converged within delta)'. "
    "Continuation: an arm runs its next rung whenever any region is UNDECIDED at its last rung and that rung is below "
    "the 80k cap, whatever the other regions' classes; every region is classified again at the new last rung (a FAIL at 40k is not sticky). Arm "
    "status from the last-rung region classes: PASS iff every region PASSes; FAIL_capacity iff a region is FAIL_capacity; else "
    "FAIL_generalization iff a region is; else INCONCLUSIVE at the 80k cap (UNDECIDED below it: still running). An arm is final when it runs no "
    "further rung; the conditional triggers and every verdict read final arms' last-rung classes only. tol (held-out and training alike): all, "
    "room max(0.05, O + 0.02) with O the per-light-state O control's held-out error at its last complete rung (max over seeds); glass 0.10. The "
    "O control's own ladder status is informational (PASS by construction); the opaque regression check is opaque_preservation.")
TRIGGER_RULE = (
    "x1a iff Stage C E_triggers.x1a (C.1 qualified, the EXC(s16) reproduction holds and the measure / realisation main effect >= 0.02); fine1a "
    "iff Stage C E_triggers.fine1a and the selection is confirmed on chain set 2 (C5_ladder selection confirmed_on_set2); oracle arms (orc1a) "
    "iff C.1 (coarse) qualified; orcF iff orc1a is final and FAIL_capacity in the glass region at its last rung; orcXs iff orcF is final and "
    "PASSes (while orc1a fails) and the C.7 deployable single-flight rung (C7_f2 rungs state_E1 bin_pooled_heldout) is <= 0.07 (the reason is "
    "recorded when this gate blocks it); orcFG (+ O fullG) iff orcF is final and FAIL_capacity or FAIL_generalization; excg / orcg (EXC-family "
    "diagnostics) iff Stage C's locality necessity holds and orc1a is final and FAIL_capacity. Every conditional arm that does not run records "
    "why, with the gating value (conditional_why_not). Trigger depth: orc1a (<= 3 rungs) -> orcF (<= 3) -> orcFG / O fullG / orcXs (<= 3), at "
    "most 9 ladder steps (chain cap 12).")
ATTRIBUTION_RULE = (
    "paired difference Delta = e(a) - e(b) per report region (all, room, glass, floor_caustic, room_nocaustic, glass_floorbins) with both arms "
    "at the common rung min(last_a, last_b) (the ladder runs every rung up to an arm's last one): pooled from the seed-mean per-light num / den, "
    "bootstrap-over-lights 95 % CI; attributed iff Delta >= max(0.01, 2 x seed spread) and the CI lower bound > 0; substantial iff attributed "
    "and Delta >= substantial_threshold = max(0.02, 0.25 e(a)) (size_substantial: the size criterion alone; ci_upper_below_substantial: CI "
    "upper bound < substantial_threshold). Each row carries both arms' class at the common rung (class_a, class_b; report-only regions take "
    "their parent region's class: floor_caustic, room_nocaustic -> room, glass_floorbins -> glass), converged_pair (both arms decided, i.e. "
    "PASS / FAIL_capacity / FAIL_generalization, at that rung, or the rung is the 80k cap) and attributed_converged = attributed and "
    "converged_pair ('attributed' stays the statistic); the training-light differences (same estimator on lights 0-127) are descriptive (row "
    "'train'). Rows: adjacent ladder arms that both ran (attribution) and S0 -> orc1a / deployable arms (Q5_contrasts).")
H_OPT_RULE = (
    "decided on the arms that carry WL119A's observed failure: S:full (S0) and S:exc (S1) when it fails at 20k. Per arm, over the regions (all, "
    "room, glass) failing the WL119A pass rule at 20k (max_s e_s^HO(20k) > tol), in this order: an arm without a classified rung (ladder "
    "pending) -> INCONCLUSIVE; no such region -> not informative ('NOT_EVALUABLE (passes at 20k: not informative)'); arm not final -> "
    "INCONCLUSIVE; every such region PASSes at the arm's last rung -> SUPPORTED; else such a region FAIL_capacity at the last rung (converged) "
    "-> NOT_SUPPORTED; else INCONCLUSIVE (incl. undecided at the 80k cap, FAIL_generalization). Overall: INCONCLUSIVE whenever S:full's ladder "
    "status is INCONCLUSIVE / UNDECIDED / pending / missing (or the arm is not final) or its per-arm label is INCONCLUSIVE; otherwise over "
    "the decided subject arms (per-arm SUPPORTED / NOT_SUPPORTED): SUPPORTED iff all SUPPORTED, "
    "NOT_SUPPORTED iff all NOT_SUPPORTED, CONDITIONAL naming the arms when they split; no decided subject arm -> INCONCLUSIVE, or NOT_EVALUABLE "
    "when no subject arm fails at 20k (the observed failure is absent at the WL119A budget). Every other arm gets the same per-arm label "
    "descriptively (H_OPT_other_arms); it never decides H_OPT.")
H_FAC_RULE = (
    "asymmetric (synthesis #2b); every Stage E fit is at the WL119A coarse / 64-bin output (E' NOT_RUN: owner decision); statuses and classes "
    "are the final arms' last-rung ones; best = the first of orcFG, orcF that ran: an orcFG / orcF / orc1a PASS -> NOT SUPPORTED iff Stage D "
    "validated coarse_m1 ADEQUATE (stageD validation), else INCONCLUSIVE (oracle-contract pass at the WL119A coarse / 64-bin output, not "
    "validated ADEQUATE by Stage D); best FAIL_capacity -> CONDITIONAL (factorization limitation at an output coarser than adequate; SUPPORTED "
    "would need E'); orc1a FAIL_capacity outside the glass region (glass not FAIL_capacity at its last rung: no extension ladder) -> "
    "INCONCLUSIVE, naming glass's last-rung class (within the binned-F1 gather: R2o first-event gather floor, binning + state-ray quadrature, "
    "reported in stageC / single-flight and global-input contracts unchanged); orc1a FAIL_capacity in glass without the extension arms -> "
    "INCONCLUSIVE (extension ladder not run); FAIL_generalization -> INCONCLUSIVE (coverage limit); otherwise INCONCLUSIVE, naming the subject "
    "arm's status and its undecided regions ('not converged (training ratio < 0.90 on a seed)' / 'near threshold (converged within delta)', at "
    "the cap 'undecided at the 80k cap (...)'); no oracle arm -> NOT_EVALUABLE. Unless Stage D validated coarse_m1 ADEQUATE, the why ends with "
    "'; output contract unresolved (H_OUT <label>, no validated ADEQUATE candidate, E' NOT_RUN)' (when another candidate was validated "
    "ADEQUATE, 'Stage E output coarse_m1 not validated ADEQUATE (validated ADEQUATE: <names>)' replaces 'no validated ADEQUATE candidate'); "
    "H_OUT <label> is stageD.json H_OUT (NOT_EVALUABLE when its contract failed, NOT_RUN without stageD.json).")
COMPLETION_RULE = (
    "adequate arms = orcFG, fine1a, x1a, exc1a with final status PASS (not orc1a / orcF / exc). 'primarily contracts: <arm> passes where S0 "
    "<status>' iff S0 is FAIL_capacity or FAIL_generalization, an adequate arm passes and paired(full -> arm) is attributed in at least one region "
    "where S0's last-rung region class is a FAIL (' (deployable arm)' for exc1a / x1a / fine1a; ' (oracle inputs F1_exact / F2o: diagnostic, "
    "not deployable)' for orcFG); elif H_FAC SUPPORTED / CONDITIONAL -> 'factorization limitation remains (<H_FAC why>)'; elif S0 INCONCLUSIVE "
    "-> 'confound: S0 undecided at the 80k cap (<regions: reason>); H_OPT <label>; <orc1a status at its last rung with its non-passing "
    "regions>' (+ '; <arm> passes' for the first passing adequate, oracle or EXC-family arm); elif S0 PASS -> 'S0 passes at the WL119A output "
    "under the per-light state'; else 'confound: <H_FAC why>'. Unless the completion is 'primarily contracts', it ends with the output-contract "
    "clause of H_FAC_RULE whenever Stage D did not validate coarse_m1 ADEQUATE (never twice). Undecided regions are named 'not converged "
    "(training ratio < 0.90 on a seed)' or 'near threshold (converged within delta)'. orc1a / orcF passes are reported separately "
    "(oracle_contract_pass: the oracle input contract at the WL119A output).")
Q5_RULE = (
    "inputs only (verdicts_d01b.py applies the frozen Q5 rule): per report region, paired(full -> orc1a) (primary contrast: adequate source "
    "information, oracle input) and paired(full -> a) for each deployable arm a in exc1a, x1a, fine1a that ran, both arms at the common rung, "
    "with the ATTRIBUTION_RULE row fields (Delta = e(full) - e(arm), 95 % CI, attributed, substantial = attributed and size, "
    "substantial_threshold, ci_upper_below_substantial, class_a = S0's class and class_b = the arm's class at the common rung, converged_pair, "
    "attributed_converged, training-light deltas) and S0's class at its own last rung (s0_class_last_rung; the parent region's class for "
    "report-only regions, class_from_parent_region True); a contrast without a classified rung of S0 or of the arm carries evaluable False and "
    "the reason (ran False when the arm did not run).")
RULE_TEXTS = {'ladder': LADDER_RULE, 'triggers': TRIGGER_RULE, 'attribution': ATTRIBUTION_RULE, 'H_OPT': H_OPT_RULE, 'H_FAC': H_FAC_RULE,
              'completion': COMPLETION_RULE, 'Q5_contrasts': Q5_RULE,
              'scale': ('development scale from ROOT/SCALE (fallback D01B_LADDER_SCALE when ROOT/SCALE is missing; a differing '
                        'D01B_LADDER_SCALE is refused); a nominal rung maps to max(200, steps // SCALE) steps, SCALE 1 = the frozen budgets')}


def tag(sset, arm, seed, steps):
    return f'{sset}_{arm.replace("@", "-")}_s{seed}_k{steps // 1000}'


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x):
    """Number for a why text (4 significant digits); anything else as str()."""
    return f'{x:.4g}' if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else str(x)


def ladder_scale(root):
    """Development scale of the fit steps (E-16): ROOT/SCALE when it exists (chain_b.sh writes it on the first start), else the environment
    variable D01B_LADDER_SCALE, else 1. A set D01B_LADDER_SCALE that differs from ROOT/SCALE, or a value that is not a positive integer, is
    refused (SystemExit: exit status 1), so a manual re-analysis never reads, or re-plans, the fit tags of another scale."""
    env = (os.environ.get('D01B_LADDER_SCALE') or '').strip()
    if env and (not env.isdigit() or int(env) < 1):
        raise SystemExit(f'analyzeE_b: D01B_LADDER_SCALE {env!r} is not a positive integer')
    p = Path(root) / 'SCALE'
    if p.exists():
        txt = p.read_text().strip()
        if not txt.isdigit() or int(txt) < 1:
            raise SystemExit(f'analyzeE_b: {p} holds {txt!r}, not a positive integer scale')
        if env and int(env) != int(txt):
            raise SystemExit(f'analyzeE_b: D01B_LADDER_SCALE={env} differs from {p} = {txt}: refused (unset it or use the recorded scale)')
        return int(txt)
    return int(env) if env else 1


def scale_steps(steps, scale=1):
    """Step count of a nominal rung at the development scale (as plan_b.py: max(200, steps // scale)); scale 1 = the nominal steps."""
    return steps if scale == 1 else max(200, steps // scale)


class Fits:
    """Fit results ROOT/E/fit_<tag>.json addressed by nominal rung (the development scale of ladder_scale(ROOT) maps a rung to the tag's step
    count). cache=True keeps every read (missing files included) for the object's lifetime: use it only while no fit file is written, i.e.
    within one ladder() / final() call."""

    def __init__(self, root, cache=False):
        self.root = Path(root)
        self.scale = ladder_scale(self.root)
        self._cache = {} if cache else None

    def get(self, sset, arm, seed, steps):
        p = self.root / 'E' / f'fit_{tag(sset, arm, seed, scale_steps(steps, self.scale))}.json'
        if self._cache is None:
            return jload(p)
        if p not in self._cache:
            self._cache[p] = jload(p)
        return self._cache[p]

    def err(self, f, split, region):
        return f[split][region]['rel_rms_debiased'] if f and region in f[split] else None


def tolerances(F):
    """tol per region from the O control (held-out, last available rung, max over seeds)."""
    o = None
    for st in reversed(RUNGS):
        fs = [F.get('O', 'full', s, st) for s in SEEDS]
        if all(fs):
            o = {r: max(F.err(f, 'heldout', r) for f in fs) for r in ('all', 'room')}
            break
    if o is None:
        return None
    return {'all': max(RULES['room_floor'], o['all'] + RULES['room_margin']), 'room': max(RULES['room_floor'], o['room'] + RULES['room_margin']),
            'glass': RULES['glass_tol'], 'O_heldout': o}


def region_class(F, sset, arm, rung, prev, tol, r):
    """Class of region r of an arm at `rung` against the previous rung `prev`, both seeds (LADDER_RULE). None when tol, a fit or the region
    is missing. An UNDECIDED row carries 'undecided_reason': NEAR_THRESHOLD when both seeds converged on the training error (the FAIL margin
    not reached), else NOT_CONVERGED."""
    if tol is None or prev is None or r not in tol:
        return None
    fl = [F.get(sset, arm, s, rung) for s in SEEDS]; fp = [F.get(sset, arm, s, prev) for s in SEEDS]
    if not (all(fl) and all(fp)) or any(F.err(f, 'heldout', r) is None for f in fl + fp):
        return None
    t = tol[r]
    eHO = [F.err(f, 'heldout', r) for f in fl]; eTR = [F.err(f, 'train', r) for f in fl]
    pHO = [F.err(f, 'heldout', r) for f in fp]; pTR = [F.err(f, 'train', r) for f in fp]
    rTR = [eTR[i] / max(pTR[i], 1e-12) for i in range(2)]; rHO = [eHO[i] / max(pHO[i], 1e-12) for i in range(2)]
    dTR = max(RULES['delta_min'], 2 * abs(eTR[0] - eTR[1])); dHO = max(RULES['delta_min'], 2 * abs(eHO[0] - eHO[1]))
    conv = all(x >= CONV for x in rTR)
    if max(eHO) <= t:
        c = 'PASS'
    elif conv and min(eTR[i] * rTR[i] for i in range(2)) >= t + dTR:
        c = 'FAIL_capacity'
    elif max(eTR) <= t and min(eHO[i] * rHO[i] for i in range(2)) >= t + dHO:
        c = 'FAIL_generalization'
    else:
        c = 'UNDECIDED'
    row = {'class': c, 'tol': t, 'heldout': eHO, 'train': eTR, 'ratio_train': rTR, 'ratio_heldout': rHO, 'converged_train': conv,
           'delta_train': dTR, 'delta_heldout': dHO}
    if c == 'UNDECIDED':
        row['undecided_reason'] = NEAR_THRESHOLD if conv else NOT_CONVERGED
    return row


def at_20k(F, sset, arm, tol):
    """The arm at the WL119A budget (20k): held-out errors per region (available seeds) and the regions failing the WL119A pass rule there
    (max over seeds > tol). Empty when tol or every 20k fit is missing."""
    if tol is None:
        return {}
    fs = [F.get(sset, arm, s, RUNGS[0]) for s in SEEDS]
    ho, fail = {}, []
    for r in REGIONS:
        e = [x for x in (F.err(f, 'heldout', r) for f in fs if f) if x is not None]
        if not e:
            continue
        ho[r] = e
        if max(e) > tol[r]:
            fail.append(r)
    return {'heldout_20k': ho, 'regions_failing_at_20k': fail, 'pass_at_20k': not fail} if ho else {}


def classify(F, sset, arm, tol):
    """Ladder status of an arm (LADDER_RULE): the complete rungs, per-region classes at the last complete rung, the arm status from them,
    next_rung (the next rung whenever a region is UNDECIDED below the 80k cap, whatever the other classes), final (no further rung), at_cap,
    undecided_regions, and the 20k view for H_OPT (heldout_20k, regions_failing_at_20k, pass_at_20k)."""
    have = [st for st in RUNGS if all(F.get(sset, arm, s, st) for s in SEEDS)]
    out = {'rungs_complete': have}
    out.update(at_20k(F, sset, arm, tol))
    if len(have) < 2 or tol is None:
        out.update({'status': 'pending', 'next_rung': RUNGS[len(have)] if len(have) < 2 else None, 'final': False})
        return out
    last, prev = have[-1], have[-2]
    regions = {}
    for r in REGIONS:
        row = region_class(F, sset, arm, last, prev, tol, r)
        if row is not None:
            regions[r] = row
    cl = [v['class'] for v in regions.values()]
    if cl and all(c == 'PASS' for c in cl):
        st = 'PASS'
    elif 'FAIL_capacity' in cl:
        st = 'FAIL_capacity'
    elif 'FAIL_generalization' in cl:
        st = 'FAIL_generalization'
    else:
        st = 'INCONCLUSIVE' if last == RUNGS[-1] else 'UNDECIDED'
    undecided = [r for r, v in regions.items() if v['class'] == 'UNDECIDED']
    cont = bool((undecided or not cl) and last != RUNGS[-1])
    nxt = RUNGS[RUNGS.index(last) + 1] if cont else None
    out.update({'status': st, 'last_rung': last, 'regions': regions, 'next_rung': nxt, 'final': nxt is None, 'at_cap': last == RUNGS[-1],
                'undecided_regions': undecided})
    return out


def is_final(entry):
    """True iff the arm has a classified last rung and runs no further rung."""
    return bool(entry) and entry.get('status') not in (None, 'pending') and entry.get('next_rung') is None


def final_status(entry):
    """The arm's status when it is final, else None (a running arm triggers and decides nothing)."""
    return entry.get('status') if is_final(entry) else None


def final_class(entry, r):
    """Class of region r at a final arm's last rung (None while the arm is still running or the region is missing)."""
    return (((entry.get('regions') or {}).get(r) or {}).get('class')) if is_final(entry) else None


def decided_status(entry):
    """Status used by the verdicts: the status of a final arm; 'UNDECIDED' while the arm still runs; 'pending' before its first classified
    rung; None when the arm did not run."""
    if not entry:
        return None
    st = entry.get('status')
    if st in (None, 'pending'):
        return 'pending'
    return st if entry.get('next_rung') is None else 'UNDECIDED'


def undecided_reason(v):
    """Reason of an UNDECIDED region row: NEAR_THRESHOLD (both seeds converged on the training error) or NOT_CONVERGED."""
    return v.get('undecided_reason') or (NEAR_THRESHOLD if v.get('converged_train') else NOT_CONVERGED)


def region_desc(entry, r):
    """Class of region r at the arm's last rung in words: PASS / FAIL_* as is; UNDECIDED as its reason, at the cap 'undecided at the 80k cap
    (<reason>)'."""
    v = (entry.get('regions') or {}).get(r)
    if not v:
        return 'not classified'
    if v['class'] != 'UNDECIDED':
        return v['class']
    return f'undecided at the 80k cap ({undecided_reason(v)})' if entry.get('last_rung') == RUNGS[-1] else undecided_reason(v)


def grouped(entry, regions, desc=None):
    """'r1, r2: <description>; r3: <description>' with the regions of equal description grouped (REGIONS order)."""
    d = {}
    for r in regions:
        d.setdefault((desc or region_desc)(entry, r), []).append(r)
    return '; '.join(f'{", ".join(rs)}: {x}' for x, rs in d.items())


def status_phrase(entry):
    """'<status> at <rung>k (<non-passing regions: description>)', plus ', still running (next rung <rung>k)' while the arm is not final."""
    st = entry.get('status')
    if st in (None, 'pending'):
        return 'pending (no classified rung)'
    regs = entry.get('regions') or {}
    open_ = [r for r in REGIONS if r in regs and regs[r]['class'] != 'PASS']
    txt = f'{st} at {entry["last_rung"] // 1000}k' + (f' ({grouped(entry, open_)})' if open_ else '')
    if not is_final(entry):
        txt += f', still running (next rung {entry["next_rung"] // 1000}k)'
    return txt


def arm_phrase(arm, entry):
    """'<arm> <status_phrase>' ('<arm> not run' without a ladder entry)."""
    return f'{arm} {status_phrase(entry)}' if entry else f'{arm} not run'


def undecided_reasons(entry):
    """The undecided regions of an arm grouped by reason ('not converged ...' / 'near threshold ...')."""
    regs = entry.get('regions') or {}
    und = [r for r in REGIONS if r in regs and regs[r]['class'] == 'UNDECIDED']
    return grouped(entry, und, lambda e, r: undecided_reason(e['regions'][r])) if und else 'no undecided region'


def active_arms(root, F, tol, status):
    """Active arms (TRIGGER_RULE) given the current ladder status -> (arms, why, why_not). why: why each conditional arm runs (plus
    'fine1a_blocked' / 'orcXs_blocked' when a gate blocks a triggered arm); why_not: for every conditional arm that does not run, the
    reason with its gating value. The triggers read final arms' last-rung classes only (a running arm triggers nothing yet)."""
    C = jload(Path(root) / 'C' / 'stageC.json') or {}
    dec = C.get('decisions') or {}
    trig = dec.get('E_triggers') or {}
    tw = trig.get('why') or {}
    arms = list(CORE)
    why, why_not = {}, {}
    oracle = bool(trig.get('oracle_arms'))
    q1 = dec.get('C1_qualified_coarse')
    if oracle:
        arms += ORACLE_CORE
    else:
        why_not['orc1a'] = f'oracle arms need C.1 (coarse) qualified: E_triggers.oracle_arms = {trig.get("oracle_arms")} (C1_qualified_coarse = {q1})'
    me = trig.get('measure_or_realisation_main_effect')
    if trig.get('x1a'):
        arms.append(('S', 'x1a')); why['x1a'] = f'Stage C measure / realisation main effect {fmt(me)} >= 0.02'
    else:
        why_not['x1a'] = (f'Stage C E_triggers.x1a = {trig.get("x1a")}: measure / realisation main effect = {fmt(me)} (trigger >= 0.02), '
                          f'EXC(s16) reproduction = {dec.get("exc_reproduces_wl119a")}, C1_qualified_coarse = {q1}'
                          + (f' ({tw["x1a"]})' if tw.get('x1a') else ''))
    enc = dec.get('S2_encoding')
    conf = ((C.get('C5_ladder') or {}).get('selection') or {}).get('confirmed_on_set2')
    if trig.get('fine1a'):
        if conf is True:
            arms.append(('S', 'fine1a')); why['fine1a'] = f'Stage C deployable encoding {enc} (confirmed on chain set 2)'
        else:
            why['fine1a_blocked'] = f'Stage C deployable encoding {enc} not confirmed on chain set 2 (confirmed_on_set2 = {conf})'
            why_not['fine1a'] = why['fine1a_blocked']
    else:
        why_not['fine1a'] = (f'Stage C E_triggers.fine1a = {trig.get("fine1a")}: deployable encoding S2_encoding = {enc}, confirmed_on_set2 = '
                             f'{conf}, C1_qualified_coarse = {q1}' + (f' ({tw["fine1a"]})' if tw.get('fine1a') else ''))
    e3e = status.get('S:orc1a') or {}
    o_txt = arm_phrase('orc1a', e3e) if oracle else 'orc1a not run (oracle arms need C.1 (coarse) qualified)'
    if oracle and final_class(e3e, 'glass') == 'FAIL_capacity':
        arms.append(('S', 'orcF')); why['orcF'] = f'E3e FAIL_capacity in the glass region at its last rung ({e3e["last_rung"] // 1000}k)'
        e3x = status.get('S:orcF') or {}
        e3x_st = final_status(e3x)
        if e3x_st == 'PASS':
            c7 = (((C.get('C7_f2') or {}).get('rungs') or {}).get('state_E1') or {}).get('bin_pooled_heldout')
            lim = RULES['orcXs_single_flight_max']
            if c7 is not None and np.isfinite(c7) and c7 <= lim:
                arms.append(('S', 'orcXs'))
                why['orcXs'] = f'E3x PASS while E3e fails; C.7 deployable single flight (state_E1, bin pooled held-out) {c7:.4f} <= {lim}'
            else:
                why['orcXs_blocked'] = (f'E3x PASS while E3e fails, but the C.7 deployable single-flight rung (state_E1, bin pooled held-out) = {c7} '
                                        f'is missing or > {lim} (not well below 0.10)')
                why_not['orcXs'] = why['orcXs_blocked']
            why_not['orcFG'] = why_not['fullG'] = f'{arm_phrase("orcF", e3x)}: orcFG / O fullG need a final orcF failure'
        elif e3x_st in FAILS:
            arms += [('S', 'orcFG'), ('O', 'fullG')]; why['orcFG'] = f'E3x still fails ({e3x_st} at its last rung {e3x["last_rung"] // 1000}k)'
            why_not['orcXs'] = f'{arm_phrase("orcF", e3x)}: orcXs needs a final orcF PASS'
        else:
            x_txt = arm_phrase('orcF', e3x) if e3x else 'orcF not classified yet'
            why_not['orcXs'] = f'{x_txt}: orcXs needs a final orcF PASS'
            why_not['orcFG'] = why_not['fullG'] = f'{x_txt}: orcFG / O fullG need a final orcF failure'
    else:
        if not oracle:
            why_not['orcF'] = o_txt
        elif not is_final(e3e):
            why_not['orcF'] = f'{o_txt}: the trigger reads the final last-rung glass class of orc1a'
        else:
            why_not['orcF'] = (f'orc1a glass {region_desc(e3e, "glass")} at its last rung ({e3e["last_rung"] // 1000}k): orcF needs FAIL_capacity '
                               'in the glass region')
        why_not['orcXs'] = 'orcF not run (orcXs needs a final orcF PASS)'
        why_not['orcFG'] = why_not['fullG'] = 'orcF not run (orcFG / O fullG need a final orcF failure)'
    loc = dec.get('locality_necessity')
    if oracle and loc and final_status(e3e) == 'FAIL_capacity':
        arms += [('S', 'excg'), ('S', 'orcg')]
        why['excg/orcg'] = f'locality necessity and E3e FAIL_capacity at its last rung ({e3e["last_rung"] // 1000}k)'
    else:
        why_not['excg'] = why_not['orcg'] = (f'locality_necessity = {loc}; {o_txt}: excg / orcg need the locality necessity and a final orc1a '
                                             'FAIL_capacity')
    return arms, why, why_not


def ladder_status(root, F):
    """Fixed point of the active arms and their ladder status -> (tol, arms, why, why_not, status). The conditional arms depend on the final
    status of the arms that trigger them; the chain orc1a -> orcF -> orcFG / fullG / orcXs is at most three deep, so four passes reach the
    fixed point (orc1a's status does not depend on the arms list, only on its fits and tol)."""
    status = {}
    tol = arms = why = why_not = None
    for _ in range(4):
        tol = tolerances(F)
        arms, why, why_not = active_arms(root, F, tol, status)
        status = {f'{s}:{a}': classify(F, s, a, tol) for s, a in arms}
    return tol, arms, why, why_not, status


def final_tags(F, arms, status):
    """Fit tags of the last rung of every S arm (both seeds), for the camera check (Ecam)."""
    return [tag(s, a, seed, scale_steps(status[f'{s}:{a}']['last_rung'], F.scale)) for s, a in arms
            if s == 'S' and status[f'{s}:{a}'].get('last_rung') for seed in SEEDS]


def ladder(root):
    root = Path(root); F = Fits(root, cache=True)
    tol, arms, why, why_not, status = ladder_status(root, F)
    nxt = []
    for s, a in arms:
        rung = status[f'{s}:{a}'].get('next_rung')
        if rung is None:
            continue
        for seed in SEEDS:
            if not F.get(s, a, seed, rung):
                nxt.append({'set': s, 'arm': a, 'seed': seed, 'steps': rung})
    # the reproduction fit (WL119A group-0 state, seed 1, 20k)
    if not F.get('S', 'full@g0', 1, 20000):
        nxt.append({'set': 'S', 'arm': 'full@g0', 'seed': 1, 'steps': 20000})
    st = {'tol': tol, 'scale': F.scale, 'arms': [f'{s}:{a}' for s, a in arms], 'why': why, 'why_not': why_not, 'status': status,
          'final_tags': final_tags(F, arms, status)}
    (root / 'E').mkdir(exist_ok=True)
    (root / 'E' / 'ladder_state.json').write_text(json.dumps(st, indent=1, default=float))
    nwhy = f'{len(nxt)} fits: ' + ', '.join(sorted({f'{f["set"]}:{f["arm"]}@{f["steps"] // 1000}k' for f in nxt}))
    (root / 'E' / 'ladder_next.json').write_text(json.dumps({'fits': nxt, 'why': nwhy}, indent=1))
    print(json.dumps({'next': len(nxt), 'status': {k: v['status'] for k, v in status.items()}}), flush=True)


def _diff(F, sset, a, b, rung, region, split):
    """Paired difference e(a) - e(b) on one split ('heldout': lights 128-159; 'train': lights 0-127) at one rung: pooled from the seed-mean
    per-light num / den with a bootstrap-over-lights CI (stats_b.paired_diff_lights), per-seed differences, seed spread and the seed-mean
    errors e_a, e_b. None when a fit or the region is missing."""
    da, db = [], []
    for s in SEEDS:
        fa, fb = F.get(sset, a, s, rung), F.get(sset, b, s, rung)
        if not (fa and fb) or region not in fa.get(split, {}) or region not in fb.get(split, {}):
            return None
        da.append(fa[split][region]); db.append(fb[split][region])
    nA = np.mean([np.asarray(x['num']) for x in da], 0); dA = np.mean([np.asarray(x['den']) for x in da], 0)
    nB = np.mean([np.asarray(x['num']) for x in db], 0); dB = np.mean([np.asarray(x['den']) for x in db], 0)
    res = SB.paired_diff_lights(nA, dA, nB, dB)
    per_seed = [da[i]['rel_rms_debiased'] - db[i]['rel_rms_debiased'] for i in range(len(SEEDS))]
    res.update({'per_seed': per_seed, 'seed_spread': abs(per_seed[0] - per_seed[1]),
                'e_a': float(np.mean([x['rel_rms_debiased'] for x in da])), 'e_b': float(np.mean([x['rel_rms_debiased'] for x in db]))})
    return res


def class_at(F, sset, arm, rung, tol, region):
    """Class of a classified region (all / room / glass) of an arm at `rung` (against the rung before it in RUNGS); None at 20k or when a fit
    is missing."""
    i = RUNGS.index(rung) if rung in RUNGS else 0
    if i == 0 or region is None:
        return None
    row = region_class(F, sset, arm, rung, RUNGS[i - 1], tol, region)
    return row['class'] if row else None


def paired(F, sset, a, b, rung_a, rung_b, region, tol=None):
    """ATTRIBUTION_RULE row: paired held-out difference Delta = e(a) - e(b) over the same lights (seed-averaged per-light num / den),
    bootstrap-over-lights CI, per-seed differences for the seed spread. Both arms are evaluated at the common rung min(rung_a, rung_b) (the
    ladder runs every rung up to an arm's last one), so that the difference carries no optimisation-budget change. attributed iff Delta >=
    max(0.01, 2 x seed spread) and the CI lower bound > 0; substantial iff attributed and Delta >= substantial_threshold = max(0.02, 0.25 e_a)
    (size_substantial: the size criterion alone). With tol: class_a / class_b (both arms' class at the common rung; report-only regions take
    the class of CLASS_REGION), converged_pair (both decided at that rung, or the rung is the 80k cap) and attributed_converged = attributed
    and converged_pair. 'train': the same difference on the training lights (descriptive). None when a held-out fit or the region is
    missing."""
    rung = min(rung_a, rung_b)
    res = _diff(F, sset, a, b, rung, region, 'heldout')
    if res is None:
        return None
    thr = max(RULES['substantial_min'], RULES['substantial_frac'] * res['e_a'])
    att = bool(res['delta'] >= max(RULES['attr_min'], 2 * res['seed_spread']) and res['ci95'][0] > 0)
    size = bool(res['delta'] >= thr)
    res.update({'rung': rung, 'attributed': att, 'size_substantial': size, 'substantial': bool(att and size), 'substantial_threshold': thr,
                'ci_upper_below_substantial': bool(res['ci95'][1] < thr)})
    tr = _diff(F, sset, a, b, rung, region, 'train')
    res['train'] = None if tr is None else {k: tr[k] for k in ('delta', 'ci95', 'se', 'per_seed', 'e_a', 'e_b')}
    if tol is not None:
        cr = CLASS_REGION.get(region)
        ca, cb = class_at(F, sset, a, rung, tol, cr), class_at(F, sset, b, rung, tol, cr)
        conv = bool(rung == RUNGS[-1] or (ca in DECIDED and cb in DECIDED))
        res.update({'class_region': cr, 'class_a': ca, 'class_b': cb, 'converged_pair': conv, 'attributed_converged': bool(att and conv)})
    return res


def q90_heldout_all(fs):
    """90th percentile over the held-out lights of the per-light error sqrt(num / den) of region 'all': from the seed-mean per-light num / den
    (both seeds, as paired()) and per seed -> (value, [seed 1, seed 2])."""
    def q(num, den):
        return float(np.quantile(np.sqrt(np.maximum(num, 0) / np.maximum(den, 1e-300)), 0.9))
    nums = [np.asarray(f['heldout']['all']['num'], np.float64) for f in fs]
    dens = [np.asarray(f['heldout']['all']['den'], np.float64) for f in fs]
    return q(np.mean(nums, 0), np.mean(dens, 0)), [q(n, d) for n, d in zip(nums, dens)]


def h_opt_arm(entry):
    """Per-arm H_OPT label (H_OPT_RULE) over the regions failing at 20k -> dict(label, why, informative, status, final, last_rung,
    regions_failing_at_20k, last_rung_classes)."""
    if not entry or entry.get('status') in (None, 'pending'):
        return {'label': 'INCONCLUSIVE', 'why': 'ladder pending (no classified rung)', 'informative': None, 'status': (entry or {}).get('status'),
                'final': False, 'last_rung': None, 'regions_failing_at_20k': (entry or {}).get('regions_failing_at_20k'), 'last_rung_classes': {}}
    regs = entry.get('regions') or {}
    fail20 = list(entry.get('regions_failing_at_20k') or [])
    row = {'status': entry['status'], 'final': is_final(entry), 'last_rung': entry.get('last_rung'), 'regions_failing_at_20k': fail20,
           'last_rung_classes': {r: v.get('class') for r, v in regs.items()}, 'informative': bool(fail20)}
    last = f'{entry["last_rung"] // 1000}k'
    cls = {r: (regs.get(r) or {}).get('class') for r in fail20}
    if not fail20:
        row.update(label='NOT_EVALUABLE (passes at 20k: not informative)', why='passes the WL119A pass rule at 20k in every region')
    elif not is_final(entry):
        row.update(label='INCONCLUSIVE', why=f'ladder not final ({status_phrase(entry)})')
    elif all(c == 'PASS' for c in cls.values()):
        row.update(label='SUPPORTED', why=f'{", ".join(fail20)} fail at 20k and PASS at the last rung ({last})')
    elif any(c == 'FAIL_capacity' for c in cls.values()):
        fc = [r for r in fail20 if cls[r] == 'FAIL_capacity']
        row.update(label='NOT_SUPPORTED', why=f'{", ".join(fc)} fail at 20k and are FAIL_capacity at the last rung ({last}, both seeds converged)')
    else:
        rest = [r for r in fail20 if cls[r] != 'PASS']
        row.update(label='INCONCLUSIVE', why=f'failing at 20k, at the last rung ({last}): {grouped(entry, rest)}')
    return row


def h_opt(status):
    """H_OPT (H_OPT_RULE) -> dict(label, why, per_arm (S:full, S:exc labels), other_arms (labels), detail (every arm's row), inputs)."""
    rows = {k: h_opt_arm(v) for k, v in status.items()}
    full = status.get('S:full') or {}
    subj = [f'S:{a}' for a in H_OPT_SUBJECTS if f'S:{a}' in rows and (a == 'full' or rows[f'S:{a}'].get('regions_failing_at_20k'))]
    for k, r in rows.items():
        if k not in ('S:full', 'S:exc'):
            r['role'] = 'descriptive (never decides H_OPT)'
        elif r.get('informative') is False:
            r['role'] = 'reported (passes at 20k: not informative)'
        else:
            r['role'] = 'subject' if k in subj else 'reported (no 20k classification)'
    lab = {k: rows[k]['label'] for k in subj}
    decided = {k: v for k, v in lab.items() if v in ('SUPPORTED', 'NOT_SUPPORTED')}
    detail = '; '.join(f'{k} {rows[k]["label"]} ({rows[k]["why"]})' for k in ('S:full', 'S:exc') if k in rows)
    fst = full.get('status')
    if fst in (None, 'pending', 'UNDECIDED', 'INCONCLUSIVE') or not is_final(full) or lab.get('S:full') == 'INCONCLUSIVE':
        label = 'INCONCLUSIVE'
        why = (f'S0 (S:full) {fst or "not run"}{"" if is_final(full) else " (not final)"}: H_OPT stays INCONCLUSIVE while the S0 question is '
               f'open; {detail}')
    elif not decided:
        if not any(rows[k].get('regions_failing_at_20k') for k in subj):
            label = 'NOT_EVALUABLE'
            why = f'neither S:full nor S:exc fails the WL119A pass rule at 20k (the observed failure is absent at the WL119A budget); {detail}'
        else:
            label = 'INCONCLUSIVE'
            why = f'no subject arm decided; {detail}'
    elif all(v == 'SUPPORTED' for v in decided.values()):
        label, why = 'SUPPORTED', detail
    elif all(v == 'NOT_SUPPORTED' for v in decided.values()):
        label, why = 'NOT_SUPPORTED', detail
    else:
        sup = [k for k, v in decided.items() if v == 'SUPPORTED']; nsup = [k for k, v in decided.items() if v == 'NOT_SUPPORTED']
        label, why = 'CONDITIONAL', f'split: SUPPORTED on {", ".join(sup)}, NOT_SUPPORTED on {", ".join(nsup)}; {detail}'
    return {'label': label, 'why': why, 'per_arm': {k: rows[k]['label'] for k in ('S:full', 'S:exc') if k in rows},
            'other_arms': {k: r['label'] for k, r in rows.items() if k not in ('S:full', 'S:exc')}, 'detail': rows,
            'inputs': {'subject_arms': subj, 'decided': decided, 'supported_arms': [k for k, v in decided.items() if v == 'SUPPORTED'],
                       'not_supported_arms': [k for k, v in decided.items() if v == 'NOT_SUPPORTED'], 'S0_status': fst, 'S0_final': is_final(full)}}


def output_contract(root):
    """Stage D's verdict on the Stage E output (coarse_m1): H_OUT label (stageD.json H_OUT; NOT_EVALUABLE when its contract failed, NOT_RUN
    without stageD.json), the coarse_m1 validation verdict, out_ok (= ADEQUATE), the validated-ADEQUATE candidates and the output-contract
    clause appended to the H_FAC why and the completion when out_ok is False ('' when it is True)."""
    Dj = jload(Path(root) / 'D' / 'stageD.json')
    h_out = 'NOT_RUN' if Dj is None else (Dj.get('H_OUT') if Dj.get('contract_ok') else 'NOT_EVALUABLE')
    val = (Dj or {}).get('validation') or {}
    d_verdict = (val.get('coarse_m1') or {}).get('verdict')
    out_ok = d_verdict == 'ADEQUATE'
    adequate = sorted(k for k, v in val.items() if (v or {}).get('verdict') == 'ADEQUATE')
    if out_ok:
        clause = ''
    elif adequate:
        clause = (f"output contract unresolved (H_OUT {h_out}, Stage E output coarse_m1 not validated ADEQUATE (validated ADEQUATE: "
                  f"{', '.join(adequate)}), E' NOT_RUN)")
    else:
        clause = f"output contract unresolved (H_OUT {h_out}, no validated ADEQUATE candidate, E' NOT_RUN)"
    return {'H_OUT': h_out, 'coarse_m1_validation': d_verdict, 'out_ok': out_ok, 'validated_adequate': adequate, 'clause': clause}


def q5_contrasts(F, status, tol, why_not):
    """Q5 inputs (Q5_RULE): per report region, paired(full -> orc1a) and paired(full -> a) for every deployable arm a (exc1a, x1a, fine1a)
    that ran, at the common rung, with S0's last-rung class per row; arms that did not run carry ran False and the reason."""
    e0 = status.get('S:full') or {}
    s0cls = {r: v.get('class') for r, v in (e0.get('regions') or {}).items()}
    out = {'rule': Q5_RULE, 'baseline': 'full', 'primary': 'full->orc1a', 'regions': list(REPORT_REGIONS), 'class_region': CLASS_REGION,
           'S0': {'status': e0.get('status'), 'final': is_final(e0), 'last_rung': e0.get('last_rung'), 'region_class_last_rung': s0cls,
                  'regions_not_passing_last_rung': [r for r in REGIONS if r in s0cls and s0cls[r] != 'PASS']},
           'contrasts': {}}
    for arm, kind in Q5_ARMS:
        key = f'full->{arm}'
        ea = status.get(f'S:{arm}') or {}
        if not (e0.get('last_rung') and ea.get('last_rung')):
            reason = ('S0 has no classified rung' if not e0.get('last_rung') else
                      why_not.get(arm) or (f'{arm} has no classified rung' if ea else f'{arm} not run'))
            out['contrasts'][key] = {'kind': kind, 'ran': bool(ea), 'evaluable': False, 'why': reason}
            continue
        rows = {}
        for r in REPORT_REGIONS:
            row = paired(F, 'S', 'full', arm, e0['last_rung'], ea['last_rung'], r, tol)
            if row is not None:
                row['s0_class_last_rung'] = s0cls.get(CLASS_REGION[r])
                row['class_from_parent_region'] = r not in REGIONS
            rows[r] = row
        out['contrasts'][key] = {'kind': kind, 'ran': True, 'evaluable': True, 'arm_status': ea.get('status'), 'arm_final': is_final(ea),
                                 'arm_last_rung': ea['last_rung'], 'rung': min(e0['last_rung'], ea['last_rung']), 'regions': rows}
    return out


def final(root):
    root = Path(root); F = Fits(root, cache=True)
    tol, arms, why, why_not, status = ladder_status(root, F)
    arms_run = [f'{s}:{a}' for s, a in arms]
    stf = jload(root / 'E' / 'ladder_state.json')
    consistent = None if stf is None else bool(
        stf.get('arms') == arms_run and {k: (v.get('status'), v.get('next_rung')) for k, v in (stf.get('status') or {}).items()}
        == {k: (v.get('status'), v.get('next_rung')) for k, v in status.items()})
    out = {'rules': RULES, 'rules_text': RULE_TEXTS, 'scale': F.scale, 'tol': tol, 'labels': LABEL, 'status': status, 'arms_run': arms_run,
           'conditional_why': why, 'conditional_why_not': why_not, 'ladder_complete': all(is_final(v) for v in status.values()),
           'ladder_state_consistent': consistent,
           'output_contract': 'every Stage E result is at the WL119A C2 output (ECRO coarse 8 x 4 glass patches x 64 bins)'}
    # reproduction of WL119A (group-0 state)
    rep = F.get('S', 'full@g0', 1, 20000)
    wl = [jload(root / 'wl119a' / 'C2F' / f'fit_S_full_s{s}.json') for s in SEEDS]
    if rep and all(wl):
        rr = {}
        for r in REGIONS:
            e = rep['heldout'][r]['rel_rms_debiased']; w1 = wl[0]['heldout'][r]['rel_rms_debiased']; w2 = wl[1]['heldout'][r]['rel_rms_debiased']
            lim = max(RULES['repro_min'], 2 * abs(w1 - w2))
            rr[r] = {'wl119b': e, 'wl119a_s1': w1, 'limit': lim, 'ok': bool(abs(e - w1) <= lim)}
        out['reproduction'] = {'regions': rr, 'ok': all(v['ok'] for v in rr.values())}
    # opaque preservation (regression test of the shared fit code): the per-light-state O control meets the WL119A pass rule
    # (held-out all and room <= 0.05, both seeds, last rung) and stays within max(0.005, 2 x WL119A seed spread) of WL119A's O
    so = status.get('O:full', {})
    if so.get('last_rung'):
        fo = [F.get('O', 'full', sd, so['last_rung']) for sd in SEEDS]
        wo = [jload(root / 'wl119a' / 'C2F' / f'fit_O_full_s{sd}.json') for sd in SEEDS]
        pres = {}
        for r in ('all', 'room'):
            e = [f['heldout'][r]['rel_rms_debiased'] for f in fo]
            row = {'wl119b': e, 'pass_rule_ok': bool(max(e) <= 0.05)}
            if all(wo):
                w = [x['heldout'][r]['rel_rms_debiased'] for x in wo]
                lim = max(RULES['repro_min'], 2 * abs(w[0] - w[1]))
                row.update({'wl119a': w, 'limit': lim, 'close_to_wl119a': bool(abs(np.mean(e) - np.mean(w)) <= lim)})
            pres[r] = row
        out['opaque_preservation'] = {'regions': pres, 'ok': all(v['pass_rule_ok'] for v in pres.values()),
                                      'note': 'per-light state vs WL119A group-0 state: closeness descriptive, the pass rule decides'}
    # per-arm region table at the last rung (both seeds), incl. the WL119B report regions; q90 from the seed-mean per-light num / den
    tab = {}
    for key, s in status.items():
        sset, arm = key.split(':')
        if not s.get('last_rung'):
            continue
        fs = [F.get(sset, arm, sd, s['last_rung']) for sd in SEEDS]
        tab[key] = {r: {'heldout': [f['heldout'][r]['rel_rms_debiased'] if r in f['heldout'] else None for f in fs],
                        'train': [f['train'][r]['rel_rms_debiased'] if r in f['train'] else None for f in fs]} for r in REPORT_REGIONS}
        q, qs = q90_heldout_all(fs)
        tab[key]['q90_heldout_all'] = q; tab[key]['q90_heldout_all_per_seed'] = qs
        tab[key]['fit_s'] = [f['fit_s'] for f in fs]; tab[key]['n_params'] = fs[0].get('n_params')
        tab[key]['gpu_mem_peak_mib'] = [f.get('gpu_mem_peak_mib') for f in fs]
    out['table'] = tab
    out['table_note'] = ('last rung, both seeds; q90_heldout_all from the seed-mean per-light num / den (both seeds, as the paired differences), '
                         'q90_heldout_all_per_seed per seed')
    # attribution along the primary ladder (adjacent arms that both ran; both at the common rung min(last_a, last_b))
    ran = [a for a in LADDER_ORDER if f'S:{a}' in status and status[f'S:{a}'].get('last_rung')]
    attr = {}
    for i in range(len(ran) - 1):
        a, b = ran[i], ran[i + 1]
        attr[f'{a}->{b}'] = {r: paired(F, 'S', a, b, status[f'S:{a}']['last_rung'], status[f'S:{b}']['last_rung'], r, tol) for r in REPORT_REGIONS}
    out['attribution'] = attr
    # Q5 inputs: S0 -> orc1a (adequate source information, oracle) and S0 -> each deployable arm that ran, per report region
    out['Q5_contrasts'] = q5_contrasts(F, status, tol, why_not)
    # H_OPT (H_OPT_RULE): S:full and S:exc (when it fails at 20k) decide; the other arms are reported descriptively
    ho = h_opt(status)
    out['H_OPT'] = ho['label']; out['H_OPT_why'] = ho['why']; out['H_OPT_rule'] = H_OPT_RULE
    out['H_OPT_per_arm'] = ho['per_arm']; out['H_OPT_other_arms'] = ho['other_arms']; out['H_OPT_detail'] = ho['detail']
    out['H_OPT_inputs'] = ho['inputs']
    # H_FAC (H_FAC_RULE, synthesis #2b; every fit is at the WL119A coarse / 64-bin output, E' NOT_RUN -> at most CONDITIONAL): 'no
    # factorization limitation' only from an oracle-contract pass at an output that Stage D validated ADEQUATE (coarse_m1)
    s = lambda a: decided_status(status.get(f'S:{a}'))
    ran_ = lambda a: s(a) not in (None, 'pending')
    oc = output_contract(root)
    out_ok = oc['out_ok']
    best = next((a for a in ('orcFG', 'orcF') if ran_(a)), None)                 # the extension ladder (E3xG, E3x)
    subj = best or ('orc1a' if ran_('orc1a') else None)
    e3e = status.get('S:orc1a') or {}
    e3e_glass = final_class(e3e, 'glass')
    e3e_glass_cap = e3e_glass == 'FAIL_capacity'
    opass = [a for a in ('orcFG', 'orcF', 'orc1a') if s(a) == 'PASS']
    if subj is None:
        h_fac = 'NOT_EVALUABLE'
        why = ('no oracle-contract arm (C.1 not qualified)' if 'S:orc1a' not in status else 'orc1a has no classified rung (ladder incomplete)')
    elif opass:
        subj = opass[0]
        if out_ok:
            h_fac, why = 'NOT_SUPPORTED', (f'an oracle-contract arm passes ({opass[0]}) at the WL119A coarse / 64-bin output, which Stage D validated '
                                           'ADEQUATE (coarse_m1)')
        else:
            h_fac, why = 'INCONCLUSIVE', (f'oracle-contract pass ({opass[0]}) at the WL119A coarse / 64-bin output, not validated ADEQUATE by '
                                          'Stage D')
    elif best and s(best) == 'FAIL_capacity':
        h_fac, why = 'CONDITIONAL', (f'{best} FAIL_capacity (both seeds converged): factorization limitation at an output coarser than adequate; '
                                     "SUPPORTED would need E' (NOT_RUN)")
    elif best is None and s('orc1a') == 'FAIL_capacity' and not e3e_glass_cap:
        fc = [r for r in REGIONS if final_class(e3e, r) == 'FAIL_capacity']
        h_fac, why = 'INCONCLUSIVE', (f'E3e FAIL_capacity outside the glass region ({", ".join(fc)} at {e3e["last_rung"] // 1000}k; glass '
                                      f'{region_desc(e3e, "glass")}): within the binned-F1 gather (R2o first-event gather floor, binning + state-ray '
                                      'quadrature, reported in stageC) / single-flight and global-input contracts unchanged; the extension ladder '
                                      'is triggered only by a glass FAIL_capacity')
    elif best is None and e3e_glass_cap:
        h_fac, why = 'INCONCLUSIVE', 'E3e FAIL_capacity in the glass region: extension ladder not run'
    elif s(subj) == 'FAIL_generalization':
        h_fac, why = 'INCONCLUSIVE', f'{subj} FAIL_generalization: coverage limit of the 128 training lights, not a capacity limit'
    else:
        h_fac, why = 'INCONCLUSIVE', arm_phrase(subj, status.get(f'S:{subj}'))
    if oc['clause']:
        why = f'{why}; {oc["clause"]}'
    out['H_FAC'] = h_fac; out['H_FAC_why'] = why; out['H_FAC_rule'] = H_FAC_RULE
    out['H_FAC_inputs'] = {'subject_arm': subj, 'extension_arm': best, 'oracle_passes': opass, 'orc1a_glass_FAIL_capacity': e3e_glass_cap,
                           'orc1a_glass_class_last_rung': e3e_glass, 'stageD_coarse_m1_validation': oc['coarse_m1_validation'],
                           'output_validated_adequate': out_ok, 'H_OUT': oc['H_OUT'], 'stageD_validated_adequate': oc['validated_adequate'],
                           'output_contract_clause': oc['clause']}
    # oracle input contract at the WL119A output (reported separately; not an adequate-contract arm for the completion)
    out['oracle_contract_pass'] = [a for a in ('orc1a', 'orcF') if s(a) == 'PASS']
    out['oracle_contract_pass_note'] = 'oracle input contract at the WL119A output (orc1a / orcF passes; reported separately from the completion)'
    # completion (COMPLETION_RULE, v2 section 10): an adequate-contract arm passes where S0 FAILs, with the S0 -> arm change attributed in a
    # failing region; every other outcome names its open confounds
    s0 = s('full')
    e0 = status.get('S:full') or {}
    adequate = [a for a in ADEQUATE_ARMS if s(a) == 'PASS']
    comp_attr = {}
    contract_arm = None
    if adequate and s0 in FAILS:
        s0_fail = [r for r, v in (e0.get('regions') or {}).items() if v.get('class') in FAILS]
        for a in adequate:
            comp_attr[a] = {r: paired(F, 'S', 'full', a, e0['last_rung'], status[f'S:{a}']['last_rung'], r, tol) for r in s0_fail}
        contract_arm = next((a for a in adequate if any((comp_attr[a][r] or {}).get('attributed') for r in s0_fail)), None)
    orc_txt = arm_phrase('orc1a', e3e) if e3e else f'orc1a not run ({why_not.get("orc1a", "oracle arms not triggered")})'
    if contract_arm:
        comp = (f'primarily contracts: {contract_arm} passes where S0 {s0}' + (' (deployable arm)' if contract_arm in DEPLOYABLE else
                ' (oracle inputs F1_exact / F2o: diagnostic, not deployable)' if contract_arm == 'orcFG' else ''))
    elif h_fac in ('SUPPORTED', 'CONDITIONAL'):
        comp = 'factorization limitation remains (' + why + ')'
    elif s0 == 'INCONCLUSIVE':
        anyp = adequate + [a for a in ('orc1a', 'orcF', 'orcXs', 'exc', 'excg', 'orcg') if s(a) == 'PASS']
        comp = (f'confound: S0 undecided at the 80k cap ({undecided_reasons(e0)}); H_OPT {ho["label"]}; {orc_txt}'
                + (f'; {anyp[0]} passes' if anyp else ''))
    elif s0 == 'PASS':
        comp = 'S0 passes at the WL119A output under the per-light state'
    else:
        comp = f'confound: {why}'
    if not contract_arm and oc['clause'] and oc['clause'] not in comp:
        comp = f'{comp}; {oc["clause"]}'
    out['completion'] = comp
    out['completion_rule'] = COMPLETION_RULE
    out['completion_inputs'] = {'S0_status': s0, 'adequate_arms_passing': adequate, 'paired_full_to_arm': comp_attr, 'contract_arm': contract_arm,
                                'H_OPT': ho['label'], 'orc1a': orc_txt, 'output_contract_clause': oc['clause'], 'H_OUT': oc['H_OUT']}
    out['G_triggered'] = bool(any(s(a) == 'PASS' for a in DEPLOYABLE) or h_fac in ('SUPPORTED', 'CONDITIONAL'))
    # descriptive camera check (Ecam): class-2 glass-surface reads and the caustic zoom, fitted table vs the WL119A oracle table
    out['camera_check'] = camera_check(root, final_tags(F, arms, status))
    out['summary'] = {'H_FAC': h_fac, 'H_OPT': ho['label'], 'completion': comp, 'status': {k: v.get('status') for k, v in status.items()},
                      'reproduction_ok': out.get('reproduction', {}).get('ok'), 'opaque_preservation_ok': out.get('opaque_preservation', {}).get('ok'),
                      'G_triggered': out['G_triggered'], 'oracle_contract_pass': out['oracle_contract_pass'], 'output_validated_adequate': out_ok,
                      'ladder_complete': out['ladder_complete'], 'scale': F.scale}
    tmp = root / 'E' / 'stageE.json.tmp'; tmp.write_text(json.dumps(out, indent=1, default=float)); os.replace(tmp, root / 'E' / 'stageE.json')
    print(json.dumps(out['summary'], default=float), flush=True)


def camera_check(root, tags):
    """Descriptive camera check (verdict-free). Ecam files hold, per camera seed k (0, 1), the readouts of [fitted table, WL119A oracle
    r0, oracle r1] split by the x2 class (rd [H, W, 3 tables, 2 classes, 3]). Class-2 fit vs camera: SB.debiased(fit2_s0, h2_s0, fit2_s1,
    h2_s1) (the fitted table is deterministic; the independent camera seeds remove the camera noise); oracle floor: oracle r0 read on
    seed 0 x oracle r1 read on seed 1 (table and camera noise removed). HIGH energy ratios (both x2 classes; oracle replica k on seed k):
    mean of the two seeds."""
    import common_d01 as C
    import stageD_b as SD
    out = {}
    for tg in tags:
        rows = {}
        for li in (128, 129, 130, 131):
            for view, roi in (('V0', 'receiver'), ('ZC', 'floor_caustic')):
                fns = [root / 'E' / f'ecam_{tg}_l{li}_{view}_s{k}.npz' for k in (0, 1)]
                if not all(fn.exists() for fn in fns):
                    continue
                zs = [np.load(fn) for fn in fns]
                R = C.rois(zs[0]['cls'], zs[0]['P'], SD.c2_cfg(root, li))
                m = R.get(roi)
                if m is None or m.sum() < 64:
                    continue
                keep = [int(x) for x in zs[0]['dec_keep']]
                b2 = keep.index(2 + 6 * 6 + 3 + 1)
                h2 = [z['dec'][..., b2, :].astype(np.float64) for z in zs]                          # camera class-2 R1 HIGH, seed k
                fit2 = [z['rd'][..., 0, 1, :].astype(np.float64) for z in zs]                       # fitted table, class-2 reads, seed k
                orc2 = [zs[k]['rd'][..., 1 + k, 1, :].astype(np.float64) for k in (0, 1)]           # oracle replica k on seed k
                hi = [z['dec'][..., keep.index(10), :].astype(np.float64) + z['dec'][..., keep.index(13), :].astype(np.float64) for z in zs]
                fitall = [z['rd'][..., 0, :, :].sum(2).astype(np.float64) for z in zs]
                orcall = [zs[k]['rd'][..., 1 + k, :, :].sum(2).astype(np.float64) for k in (0, 1)]
                ef = SB.debiased(fit2[0], h2[0], fit2[1], h2[1], m)
                eo = SB.debiased(orc2[0], h2[0], orc2[1], h2[1], m)
                en_f = [float(SB.lum(fitall[k])[m].sum() / max(SB.lum(hi[k])[m].sum(), 1e-300)) for k in (0, 1)]
                en_o = [float(SB.lum(orcall[k])[m].sum() / max(SB.lum(hi[k])[m].sum(), 1e-300)) for k in (0, 1)]
                rows[f'l{li}_{view}'] = {'class2_fit_vs_camera': ef.get('signed_sq'), 'class2_oracle_vs_camera': eo.get('signed_sq'),
                                         'class2_fit_vs_camera_debiased': ef, 'class2_oracle_floor_debiased': eo,
                                         'HIGH_energy_fit': float(np.mean(en_f)), 'HIGH_energy_oracle': float(np.mean(en_o)),
                                         'HIGH_energy_fit_per_seed': en_f, 'HIGH_energy_oracle_per_seed': en_o}
        out[tg] = rows
    return {'note': ('descriptive, verdict-free: class-2 fit vs camera debiased with camera seed 0 x seed 1; oracle floor = oracle table r0 on '
                     'seed 0 x r1 on seed 1; *_debiased hold eps, the block-bootstrap SE, signed_sq, blocks and n_eff (class2_*_vs_camera = '
                     'signed_sq); HIGH energy ratios are the mean of the two seeds'), 'per_tag': out}


if __name__ == '__main__':
    {'ladder': ladder, 'final': final}[sys.argv[2]](sys.argv[1])
