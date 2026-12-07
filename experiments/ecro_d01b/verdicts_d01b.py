"""WL119B (D01B) frozen verdict mapping (protocol/d01b.json verdict_mapping): reads the stage files and writes ROOT/verdicts.json.
  python verdicts_d01b.py ROOT
Labels: SUPPORTED / CONDITIONAL / NOT_SUPPORTED / INCONCLUSIVE / NOT_EVALUABLE / NOT_RUN on every hypothesis, every answer Q1-Q9 and every
failure category. A missing stage file -> NOT_RUN; a stage stopped by the stop table (ROOT/STOP_<stage>) -> NOT_EVALUABLE. Every label
carries its rule and the statistics it was read from. The rule texts are the module constants below (VERDICT_MAPPING); make_protocol_b.py
copies them verbatim into the protocol, so the frozen text and this code cannot drift. Summary of the mapping:
  per ROI     stats_b.three_state (RULE_PER_ROI): ADEQUATE iff value <= tol and SE <= tol / 3 (Stage D and the null readout: SE <=
              0.015); INADEQUATE iff value - 2 SE > tol; else PRECISION_LIMITED (never a negative verdict); a missing value ->
              NOT_EVALUABLE; the n_eff >= 20 support gate applies only to block-bootstrap SEs (stats_b.support_gate, pre-freeze
              decision D1): a launch-jackknife SE is valid irrespective of n_eff, which is reported.
  H_OWN (Q1)  RULE_H_OWN: class-3 share of HIGH per applicable ROI (tol 0.001) on the kept fixture-views (drops: Q or references not
              qualified, WL119A integrity failed at SCALE 1, lens FVs without qualified lens references or with a failed lens gate);
              SUPPORTED / CONDITIONAL / NOT_SUPPORTED / INCONCLUSIVE as frozen, the null criterion from the Stage D null readout; the
              CONDITIONAL why names the null-criterion state and identity_ok; per_rule R1_suitable_repeated_F4c = the R1 three-state
              over the kept F4c controlled re-entry views (LZ_VTL / LZ_P_VTL through_focal with a passing F4c gate), NOT_EVALUABLE
              when none is kept; named in the H_OWN why and in Q1 (by_path).
  Q2          RULE_Q2: can physically null interfaces preserve the ownership semantics: SUPPORTED via R1 when its null invariance holds,
              else from the R1n interface audit (R1n invariant by definition; diagnostic, not adopted).
  Q3          RULE_Q3: = H_SRC with its scope (H_SRC_SCOPE: dictionary / s_conv span, not E1-type fields); H_EXC beside it.
  Q4          RULE_Q4: = H_OUT (with stageD H_OUT_why); attribution per gated sphere ROI incl. the R1 event-2 readout contract and the
              Monte Carlo table / camera noise rows; held-out replication descriptive; attribution label from the allowed set.
  Q5          RULE_Q5: primary full -> orc1a and a deployable label from stageE Q5_contrasts over the regions where S0 does not PASS.
  Q6          RULE_Q6: = H_FAC; H_OPT with why / rule (stageE); the Stage E controls (reproduction, opaque preservation) and flags.
  Q7          RULE_Q7: per mechanism the lens label with the sphere's rule (information: the H_SRC rule incl. the collision clause);
              transfer per mechanism and a Q7 label.
  Q8          RULE_Q8: the minimum demonstrated change (input contract, output, source encoding; an encoding is listed only when its
              Stage E arm passes) and its label.
  Q9          RULE_Q9: NOT_SUPPORTED (decision NOT_ADMITTED, predeclared from Stage 0).
  Failure categories: RULE_FAILURE_CATEGORIES (labels from the allowed set; the earlier wording kept as 'observation').
  Consequences (CONSEQUENCES): WL119A integrity -> drop at SCALE 1; Stage E reproduction / opaque preservation -> flags on H_FAC,
  H_OPT, Q5 and the completion (labels unchanged); C.10 operator check -> x1a / fine1a flagged and not listed by Q8. STOP_TABLE keys
  equal the protocol's; stop_table_applied has exactly those keys."""
import hashlib, json, math, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stats_b as SB  # noqa: E402

LABELS = ('SUPPORTED', 'CONDITIONAL', 'NOT_SUPPORTED', 'INCONCLUSIVE', 'NOT_EVALUABLE', 'NOT_RUN')
DECIDED_LABELS = ('SUPPORTED', 'CONDITIONAL', 'NOT_SUPPORTED')
ADDR_MAX = 0.001
SMOOTH_DIEL_FV = ['S_V0', 'S_V1', 'S_moved_V0', 'S105_V0', 'LZ_V0', 'LZ_VCL', 'LZ_VTL', 'LZ_P_VTL', 'LZ_moved_V0', 'S_VCS', 'S_VCC',
                  'L_V0', 'LZ_P_V0', 'LZ_P_VCL', 'LZ_moved_VCL']
ROUGH_FV = ['R_V0', 'R_V1', 'R001_V0']
LENS_FV = [f for f in SMOOTH_DIEL_FV if f.startswith('LZ')]
SPHERE_FV = ['S_V0', 'S_V1', 'S_VCS', 'S_VCC']                  # sphere side of the Q7 ownership comparison
F4C_FV = {'LZ_VTL': 'F4c_share_LZ_VTL', 'LZ_P_VTL': 'F4c_share_LZ_P_VTL'}   # controlled re-entry views -> their stageA lens_gates F4c gate
F4C_ROI = 'through_focal'
NULL_FV = ('M_V0', 'N_V0')                                  # WL119A fixture-views that feed the null invariance (Q2)
NULL_TOL_FLOOR = 0.05
NULL_SE_MAX = 0.015                                         # Stage D precision condition (the null readout is a Stage D measurement)
ATTR_MATERIAL = 0.02
SPH_GATED = [('S_V0', 'receiver_minus_caustic'), ('S_VCS', 'floor_caustic'), ('S_VCC', 'ceiling')]   # = analyzeD_b.SPH_GATED
COND_VIEW = {'S_V0': 'S_V0_cond', 'S_VCS': 'S_VCS_cond', 'S_VCC': 'S_VCC_cond'}                   # = analyzeD_b.COND_VIEW
CLASS2_SHARE_MIN = 0.01                                                                           # = analyzeD_b.CLASS2_SHARE_MIN
INFO_TOL = 0.10                                                                                    # = analyzeC_b.RULES['tol_info']
DEPLOYABLE = ['full', 'exc1a', 'x1a', 'fine1a']                                                    # = analyzeE_b.DEPLOYABLE
LADDER_ORDER = ['full', 'exc1a', 'x1a', 'fine1a', 'orc1a', 'orcF', 'orcXs', 'orcFG']               # = analyzeE_b.LADDER_ORDER
E_FAILS = ('FAIL_capacity', 'FAIL_generalization')
REPORT_REGIONS = ('all', 'room', 'glass', 'floor_caustic', 'room_nocaustic', 'glass_floorbins')    # = analyzeE_b.REPORT_REGIONS
CLASS_REGION = {'all': 'all', 'room': 'room', 'glass': 'glass', 'floor_caustic': 'room', 'room_nocaustic': 'room',
                'glass_floorbins': 'glass'}                                                        # = analyzeE_b.CLASS_REGION
Q5_PRIMARY = 'full->orc1a'
Q5_ROW_KEYS = ('rung', 'delta', 'ci95', 'se', 'substantial_threshold', 'attributed', 'size_substantial', 'substantial',
               'ci_upper_below_substantial', 'class_a', 'class_b', 'converged_pair', 'attributed_converged', 'seed_spread', 'e_a', 'e_b', 'train')
OPERATOR_OF = {'x1a': 'op_sph_coarse_in_coarse_m1', 'fine1a': 'op_sph_coarse_in_{enc}'}   # chain-set operator X each arm applies (fit_b)
EXISTING_ENCODING_ARMS = ('full', 'exc1a', 'x1a')           # arms whose input is S0's existing coarse source (fine1a: X(s_dep))
COARSE_N_IN = 2048                                          # n_in of the coarse_m1 encoding (32 object cells x 64 bins) = S0's state
LINEARITY_FLAG = 'operator linearity check failed'

# ------------------------------------------------------------------------------------------------ frozen rule texts (protocol)
RULE_PER_ROI = (
    'stats_b.three_state everywhere: ADEQUATE iff value <= tol and SE <= tol / 3 (Stage D rows and the null readout: SE <= 0.015, the '
    'WL119A analyzeC_d01 verdict); INADEQUATE iff value - 2 SE > tol; else PRECISION_LIMITED (never a negative verdict); a missing value '
    '-> NOT_EVALUABLE; support gate: n_eff < 20 -> NOT_EVALUABLE only where the SE is the masked-pixel block bootstrap (or of unknown '
    'kind), see support_gate; NOT_RUN for skipped stages; NOT_EVALUABLE for a stage stopped by the stop table')
RULE_SUPPORT_GATE = (
    'pre-freeze decision D1 (stats_b.support_gate): the n_eff >= 20 support gate applies to block-bootstrap SEs only, whose validity '
    'rests on block independence; a launch-jackknife SE (se_kind launch_jackknife*, >= 2 launches per seed on >= 20 blocks entirely '
    'inside the ROI) is valid irrespective of n_eff, which is then reported descriptively (n_eff_gate_applied False); applied to every '
    'Stage D three-state verdict (candidate rows, the validation, the held-out replication), the null readout, the Q4 terms and '
    'contract-type checks (labels), and the frame-clamping term (launch-jackknife only if both of its rows are); the Stage D '
    'interpretability gate contract_ok (v_pt contract, table semantics) applies no n_eff condition')
H_SRC_SCOPE = (
    'within the C2 / dictionary point-light span: the s_conv input cells of 2048-light point dictionaries (direct-light first-event '
    'fields), ridge-linear decoders fitted on dictionary lights 0-1535 and evaluated on 1536-2047 (C.3 floor) and collisions among '
    'mixtures of <= 8 + 8 dictionary lights (C.4); information sufficiency for E1-type (room-reflected) incident fields is not '
    'established (C.3 family_transfer_E1_fields: decoder transfer error and the E1 energy share in input cells the dictionary never lit)')
RULE_NULL = (
    "per ROI of the Stage D null readout (M@V0) the three-state of component and complete_vs_P under R1 and R1n at tol = stageE tol 'all' "
    '(= max(0.05, O + 0.02)), 0.05 when Stage E is unavailable, with the Stage D precision condition SE <= 0.015 and the support gate '
    '(n_eff from the readout). Per evaluable ROI and readout kind: MET iff R1 INADEQUATE and R1n ADEQUATE; decided not met iff R1 '
    'ADEQUATE or R1n INADEQUATE. The criterion is met iff some ROI is MET; NOT_MET iff no ROI is MET and every evaluable ROI is decided; '
    'otherwise (R1 PRECISION_LIMITED with R1n not INADEQUATE, or R1 INADEQUATE with R1n PRECISION_LIMITED) INCONCLUSIVE; a NOT_EVALUABLE '
    'ROI never decides it; a missing readout or no evaluable ROI -> INCONCLUSIVE (never passing)')
RULE_H_OWN = (
    'class-3 share of HIGH per applicable ROI (stageA [value, launch-jackknife SE], tol 0.001; ROIs skipped by Stage A (rois_skipped: < '
    '64 pixels, the class-map criterion, P = Q = 0) take no part; an undefined share (no HIGH radiance: NaN) is NOT_EVALUABLE and, like '
    "any ROI that is not ADEQUATE, keeps 'every smooth ROI ADEQUATE' from holding). "
    'Smooth-dielectric fixture-views: S_V0, S_V1, S_moved_V0, S105_V0, L_V0, S_VCS, S_VCC, LZ_V0, LZ_VCL, LZ_VTL, LZ_P_V0, LZ_P_VCL, '
    'LZ_P_VTL, LZ_moved_V0, LZ_moved_VCL; rough: R_V0, R_V1, R001_V0. A fixture-view is dropped (reason recorded) when its Q_qualified '
    'or references_qualified is False, when its WL119A integrity check fails at SCALE 1 (consequences.wl119a_integrity), and, for a '
    'lens fixture-view, when the Stage B lens references are not qualified or a lens gate fails. SUPPORTED iff some smooth ROI is '
    'INADEQUATE under R1, or the null criterion is met; CONDITIONAL iff every smooth ROI is ADEQUATE under R1 and the rough runs are '
    "INADEQUATE under R1 and under R1x ('rough: no consistent rule'), or a rough ROI is INADEQUATE under R1 while ADEQUATE under R1x (the "
    'why names the null-criterion state and identity_ok); NOT SUPPORTED iff every smooth ROI is ADEQUATE under R1, identity_ok holds on '
    'those fixture-views, no rough ROI is INADEQUATE under R1 (those cases are CONDITIONAL, or INCONCLUSIVE while R1x is undecided) and '
    'the null criterion is evaluable and not met; else INCONCLUSIVE. Repeated dielectric runs (per_rule R1_suitable_repeated_F4c): the '
    'R1 class-3 three-state aggregated (INADEQUATE if one ROI is, ADEQUATE iff all are, NOT_EVALUABLE if none is evaluable, else '
    'PRECISION_LIMITED) over the through_focal ROI of the kept controlled re-entry fixture-views LZ_VTL / LZ_P_VTL whose F4c share gate '
    '(stageA lens_gates F4c_share_<fixture-view>) passes; NOT_EVALUABLE when none is kept (the VTL fixture-views keep the Stage B drop '
    'rule); it is named in the H_OWN why and in Q1 (by_path: smooth single runs, rough runs, repeated runs). Null criterion: ' + RULE_NULL)
RULE_Q2 = (
    "the brief's question 'can physically null interfaces preserve appropriate ownership semantics': SUPPORTED iff the existing rule R1 "
    'preserves them (the Stage A null invariance holds under R1 for M and LZ_M: rule_invariant); otherwise the diagnostic rule R1n (the '
    'index-matched null object is transparent to the counting: ownership invariant by definition) decides through its interface audit '
    '(the evaluation semantics: every evaluable null-readout ROI and kind, component and complete_vs_P, ADEQUATE under R1n with N\'s '
    'tables at the null tolerance): ADEQUATE -> SUPPORTED (via R1n), INADEQUATE -> NOT SUPPORTED, PRECISION_LIMITED -> INCONCLUSIVE, '
    'not evaluable -> NOT_EVALUABLE. Both parts are reported: R1_preserves_null_semantics (SUPPORTED; NOT SUPPORTED iff the invariance '
    'fails on a ROI; NOT_EVALUABLE if missing) and R1n_interface_audit (ADEQUATE / INADEQUATE / PRECISION_LIMITED / NOT_EVALUABLE with '
    'its not-evaluable ROIs); a SUPPORTED reached via R1n is a diagnostic finding, not an adoption of R1n. The LZ_M null invariance is '
    'Stage A-qualified and does not depend on the Stage B lens qualification. A WL119A integrity failure of M_V0 / N_V0 at SCALE 1 flags '
    'Q2. IOR continuity descriptive')
RULE_Q3 = (
    'label = H_SRC (stage_C.decisions_text.H_SRC): does the existing source encoding lose necessary information independently of the '
    'EXC approximation; H_EXC reported beside it; H_SRC carries its scope: ' + H_SRC_SCOPE)
RULE_Q4 = (
    'label = H_OUT (stage_D.H_OUT; why = stageD H_OUT_why). Attribution per gated sphere ROI (S_V0 receiver minus caustic, S_VCS floor '
    'caustic, S_VCC ceiling; class-2 share >= 0.01) from the Stage D base and conditional views: spatial e[S_*] (vs pt), angular '
    'e[A_*_m1], interaction[*], frame-clamping d = e[A_coarse_m1] - e[Aloc_m1] (signed d, SEs combined in quadrature; a worse local '
    'frame, d < 0, is never material; |d| reported as abs_difference, descriptive); a term is '
    "'material' iff eps - 2 SE > 0.02, 'immaterial' iff eps + 2 SE <= 0.02 (eps = the signed d for the frame-clamping term), else "
    "'unresolved', NOT_EVALUABLE when it fails the support "
    'gate. Contract-type terms, each with its eps-based term label (descriptive): table semantics (the gated ROI\'s checks: '
    "table_semantics_ok True -> 'immaterial', False -> 'material'; NOT_EVALUABLE when no check is recorded or evaluable, or a check "
    "fails the support gate) and the R1 event-2 readout contract (the gated ROI's v_pt contract: ok True -> 'immaterial', False -> "
    "'material'; NOT_EVALUABLE when missing or failing the support gate). Monte Carlo table and camera noise row: the SE and its "
    'components se_camera / se_table of the decisive rows (the candidate rows e[SA_*] of the base and conditional views) and of the '
    "table-semantics checks (WL119A table replicas); 'material' iff 2 SE > 0.02 on a decisive row that passes the support gate (the "
    "noise can move a decisive error by a material amount), else 'immaterial'; NOT_EVALUABLE without such a row. Interface state (lobe "
    'split of the coarse candidate, zneg_frac) and class-1 spatial terms e1[S1_*] descriptive. Attribution label: SUPPORTED iff a term '
    '(spatial, angular, interaction, frame-clamping, table semantics, readout contract) is material on a gated ROI (an attributed cause, '
    'listed in material_terms); NOT SUPPORTED iff every such term on every gated ROI is immaterial and no gated ROI is missing; '
    'NOT_EVALUABLE without a gated ROI with terms; else INCONCLUSIVE. Held-out replication: stageD heldout_attribution (descriptive). '
    'NOT_EVALUABLE when Stage D is not interpretable (contract_ok False); NOT_RUN without stageD.json')
RULE_Q5 = (
    "can adequate source information substantially improve the existing factorization's fit: from stageE Q5_contrasts (paired held-out "
    'differences Delta = e(S0) - e(arm), both arms at their common rung, with the stage_E attribution fields). Primary label, full -> '
    'orc1a (adequate source information, oracle input), over the report regions where S0 does not PASS at its last rung (a report-only '
    'region takes its parent region\'s class: floor_caustic, room_nocaustic -> room; glass_floorbins -> glass): SUPPORTED iff the contrast '
    "is attributed AND substantial in such a region ('substantial' requires 'attributed'); NOT SUPPORTED iff in every such region the "
    'CI upper bound of Delta is below the substantial threshold max(0.02, 0.25 e(S0)); else INCONCLUSIVE (also while S0 is not final); '
    'NOT_EVALUABLE if orc1a did not run (C.1 not qualified) or has no classified rung, or S0 PASSes in every region (no failing fit to '
    'improve). Deployable label: the same rule over the deployable arms that ran (exc1a, x1a, fine1a): SUPPORTED iff one of them is '
    'attributed and substantial in a region where S0 does not PASS; NOT SUPPORTED iff every deployable arm that ran meets the NOT '
    'SUPPORTED clause; NOT_EVALUABLE without an evaluable deployable arm; else INCONCLUSIVE; the best region evidence (largest Delta '
    'where S0 does not PASS) is reported. Per region and arm: Delta, CI, threshold, attributed, substantial, converged_pair, '
    "attributed_converged, both arms' classes at the common rung, the training-light Delta (descriptive); the camera readout error of "
    'the fitted tables (stageE camera_check: class-2 fit vs camera and the oracle floor) descriptive. Flags (labels unchanged): '
    "x1a / fine1a rows (their deployable contrasts and the descriptive ladder steps that involve them) 'operator linearity check "
    "failed' (consequences.C10_operator_check); both labels carry the Stage E control flags "
    '(consequences). NOT_RUN without stageE.json; NOT_EVALUABLE when Stage E stopped')
RULE_Q6 = (
    'label = H_FAC (stage_E.H_FAC, why with the output-contract clause); H_OPT (stage_E.H_OPT, decided on S:full and S:exc) with its why '
    'and rule; controls: the WL119A S0 reproduction and the opaque-control preservation (stage_E reproduction / opaque_preservation) '
    'with their states and flags (consequences); the oracle input contract (orc1a / orcF passes) reported separately')
RULE_Q7 = (
    "per mechanism the lens label computed with the sphere's rule: ownership = three-state class-3 under R1 on the kept lens / sphere "
    'fixture-views (SUPPORTED iff a ROI is INADEQUATE, NOT SUPPORTED iff all ADEQUATE with exact identities, else INCONCLUSIVE; '
    'NOT_EVALUABLE without a kept fixture-view); information = the H_SRC rule on the ridge_lens floor (1536 lights, unconstrained, '
    'bin-level 95 % CI vs 0.10) and the lens collisions: SUPPORTED iff a lens collision verifies at any eps level (numerical, '
    "s_conv_noise, s16_precision; each level at its own verification threshold eps + fmin; every level's eps <= eps16, so a verified "
    'pair is indistinguishable within the qualified precision; the comparison is recorded as eps_levels_le_s16_precision) and the '
    'floor lower bound > 0.10; NOT SUPPORTED iff the floor upper bound <= 0.10 and the lens collision clause holds (stageC '
    'C4_collisions.lens.not_supported_collision_clause: at every eps level the lens state (stage_C.decisions_text.'
    "collision_level_states) is one of the clause states 'no LP result reaches materiality' or 'candidates measured, none verified'; "
    "any other state ('only in-band candidates (LP excess below the verification bound)', 'no LP result solved', 'candidates not "
    "measured' or 'verified') leaves it open, as does a missing collide_lens.json); else INCONCLUSIVE; NOT_EVALUABLE without C.1 or "
    'the floor; output: '
    'descriptive (the sphere decides H_OUT); factorization: NOT_RUN (Stage G); same_verdict = label equality when both labels are '
    "evaluable (else None). Transfer per mechanism: 'same' iff both labels are decided (SUPPORTED / CONDITIONAL / NOT SUPPORTED) and "
    "equal, 'different' iff both decided and unequal, 'undecided' iff both evaluable but not both decided, else 'not evaluable'. Q7 "
    "label over the rule-labelled mechanisms (ownership, information): NOT SUPPORTED iff one is 'different'; SUPPORTED iff both are "
    "'same'; CONDITIONAL iff one is 'same' and none 'different'; NOT_EVALUABLE iff neither is evaluable; else INCONCLUSIVE; NOT_RUN "
    'without stageA.json and stageC.json. Lens references not qualified -> every lens row NOT_EVALUABLE (stop table)')
RULE_Q8 = (
    'the minimum demonstrated architecture change (design v2 section 10: each change shown necessary and sufficient by the frozen rules). '
    'Input contract: the smallest Stage E arm in the ladder order full, exc1a, x1a, fine1a, orc1a, orcF, orcXs, orcFG whose final status '
    'is PASS and that is not excluded by its C.10 operator check (an x1a / fine1a whose check failed is excluded: Q8 neither lists it '
    'nor counts it as a FAIL, whatever its status), shown necessary iff every earlier arm that ran is final and FAILs (FAIL_capacity / '
    "FAIL_generalization) and none of them is excluded; 'no tested change suffices at the WL119A output' only when every arm that ran "
    "FAILs and none is excluded, else 'no tested arm passes' ('no listable passing arm' when an excluded arm passes) with the open "
    'statuses and the excluded arms. Output representation: the Stage D candidates validated '
    'ADEQUATE. Source encoding (an encoding is listed only when its Stage E arm passes as the smallest passing arm): full / exc1a / x1a '
    "(S0's existing coarse source; x1a through the chain-set operator X with W_s) -> 'existing source encoding: no source-encoding "
    "change'; fine1a -> the Stage C deployable encoding S2_encoding (X(s_dep)); otherwise 'not demonstrated', with the Stage C "
    'cell-uniform selection reported descriptively (S2_cell_uniform_encoding, its n_in vs the coarse 2048, H_SRC / H_EXC labels, the '
    "H_SRC scope, the x1a / fine1a statuses); 'NOT_EVALUABLE (C.1)' without C.1 (stop table). Label: SUPPORTED iff the input contract is "
    'a deployable arm (full, exc1a, x1a, fine1a) shown necessary and Stage D validated coarse_m1 (the output every Stage E fit uses) '
    'ADEQUATE; NOT SUPPORTED iff no tested change suffices: every Stage D candidate is INADEQUATE on a gated ROI (H_OUT SUPPORTED) or '
    'every ladder arm that ran is final and FAILs with none excluded; NOT_EVALUABLE when Stage E stopped; NOT_RUN without stageE.json; '
    'else INCONCLUSIVE (an undecided arm, an excluded arm before the input contract or, without one, among the arms that ran (reason '
    "recorded: excluded_arms_blocking), an oracle-only pass, an output not validated, or a validated output other than coarse_m1: E' "
    'NOT_RUN)')
RULE_Q9 = (
    'predeclared from existing WL119A data (Stage 0): learned feasibility is not admissible -> label NOT_SUPPORTED, decision '
    'NOT_ADMITTED, Stage F NOT_RUN (Ss0 cannot reach the WL119A pass rule: one more doubling of the held-out error stays above the '
    'limits; no SPR ladder is run)')
RULE_FAILURE_CATEGORIES = (
    'one label per brief category from its observables (the earlier wording kept as observation): incorrect or missing physical '
    'transport: SUPPORTED iff a fixture-view is not Q_qualified (listed), else NOT SUPPORTED (B vs Bcov not re-run for the new '
    'fixture-views: WL119A scope); unaddressable HIGH: the R1 class-3 three-state over the kept dielectric fixture-views (INADEQUATE -> '
    'SUPPORTED, ADEQUATE -> NOT SUPPORTED, PRECISION_LIMITED -> INCONCLUSIVE, NOT_EVALUABLE -> NOT_EVALUABLE; R1_class3_max = the '
    'descriptive stageA address_class3_max of R1 over every fixture-view); missing interface or medium information: NOT_EVALUABLE '
    '(descriptive observables only, no frozen decision rule: lobe-split error of the coarse candidate, class-3 shares, R1n - R1 shift '
    'of the LOW and class-3 shares on the null objects); inappropriate LOW / HIGH ownership: per rule observed iff the Stage A null '
    'invariance (M or LZ_M vs N) fails or the rule is economically disfavoured vs R1 (LOW burden) -> SUPPORTED iff observed for a rule '
    '(listed), else NOT SUPPORTED, NOT_EVALUABLE without null-invariance and LOW-burden results; source or output representation '
    'capacity: from H_SRC, H_EXC and H_OUT: SUPPORTED iff one is SUPPORTED or CONDITIONAL; else NOT SUPPORTED iff all three are NOT '
    'SUPPORTED; else NOT_RUN iff all three are NOT_RUN; else INCONCLUSIVE iff one is INCONCLUSIVE; else NOT_EVALUABLE')
RULE_COMPLETION = (
    "stage_E.completion (analyzeE_b.final, COMPLETION_RULE) verbatim, followed by '; flags: <the Stage E control flags, and '<arm>: "
    "operator linearity check failed (C.10)' when the completion's contract arm (stageE completion_inputs.contract_arm) failed its C.10 "
    "operator check>' when a control "
    'flag is raised (consequences); NOT_EVALUABLE (with the stop text) when Stage E stopped; NOT_RUN without stageE.json')
CONSEQUENCES = {
    'wl119a_integrity': (
        'WL119A integrity (stage_A rules_text.wl119a_integrity) of the re-rendered WL119A fixture-views S_V0, S_V1, S_moved_V0, L_V0, '
        'R_V0, R_V1, M_V0, N_V0: at SCALE 1 a failing fixture-view is dropped from the ownership labels (H_OWN / Q1, the Q7 ownership '
        'row, the unaddressable-HIGH category; reason recorded) and the report makes no transitive WL119A claim for it (B coverage, '
        'identity); a failing M_V0 / N_V0 (null-invariance inputs) flags Q2 and the inappropriate-ownership category; at SCALE > 1 (development: re-renders at 1 / SCALE of the WL119A budget cannot '
        'reproduce it) the check is NOT_EVALUABLE and nothing is dropped; surfaced as verdicts.json wl119a_integrity'),
    'E_reproduction': (
        "Stage E reproduction (S full@g0, WL119A group-0 state, seed 1, 20k vs WL119A fit_S_full_s1: per region all / room / glass |e - "
        "e_WL119A| <= max(0.005, 2 x WL119A seed spread)): a failure at SCALE 1 flags H_FAC, H_OPT, Q5 and the completion 'WL119A S0 not "
        "reproduced' (labels unchanged; Q6 controls show it); at SCALE > 1 the flag reads 'not comparable at the development scale'; a "
        "missing reproduction flags 'not evaluated'"),
    'E_opaque_preservation': (
        "opaque control (O held-out all and room <= 0.05 for both seeds at its last rung; closeness to WL119A's O descriptive): a failure "
        "flags H_FAC, H_OPT, Q5 and the completion 'opaque control not preserved' (tol derives from O; labels unchanged; Q6 controls show "
        "it); a missing check flags 'not evaluated'"),
    'C10_operator_check': (
        'C.10 operator check of the arms that apply a chain-set operator X: x1a (op_sph_coarse_in_coarse_m1) and fine1a '
        '(op_sph_coarse_in_<S2 encoding>): nonnegativity (C10_linearity negative_mass = 0 and min_entry >= 0); linearity holds by '
        "construction for a stored sparse matrix (zero input and superposition exact); a failure marks the arm's Q5 / Q8 rows 'operator "
        "linearity check failed' (labels unchanged), Q8 neither lists the arm nor counts it as a FAIL, and a completion whose contract "
        "arm is such an arm carries the flag; the physical superposition of F1 (C.10 light pair) is "
        'reported with C10_operator_checks (descriptive)')}
STOP_TABLE = {
    'C1_qualification_fail': ('Stage C ladder, S2 selection, the x1a / fine1a triggers and the chain-set oracle arms NOT_EVALUABLE / not '
                              'run; Q8 source encoding NOT_EVALUABLE (C.1); Q7 lens information NOT_EVALUABLE (the H_SRC rule)'),
    'lens_reference_unqualified': ('lens physical-signal items NOT_EVALUABLE: every Q7 lens row (ownership, information, output) and Stage '
                                   'G; lens fixture-views dropped from H_OWN; the LZ_M null invariance (Stage A-qualified) and the LZ_V0 '
                                   'v_pt contract (a probe-vs-camera self-consistency test) do not depend on the Stage B lens '
                                   'qualification and stay in use'),
    'lens_gates_fail': 'every lens fixture-view dropped from H_OWN and from the Q7 ownership row (the lens ownership evidence NOT_EVALUABLE)',
    'D_contract_fail': ('H_OUT and the Q4 attribution NOT_EVALUABLE (v_pt contract or table-semantics check; stageD contract_fail_reason '
                        'names the failing component); STOP_D'),
    'E_stop': ('Stage E stopped (operator equivalence gate failed, or the ladder step cap reached without termination): H_FAC, H_OPT, Q5, '
               'Q6 and Q8 NOT_EVALUABLE, the completion NOT_EVALUABLE'),
    'wl119a_integrity_fail': 'consequences.wl119a_integrity (SCALE 1: the failing WL119A fixture-views dropped from the ownership labels)',
    'E_reproduction_fail': "consequences.E_reproduction (flag 'WL119A S0 not reproduced' on H_FAC, H_OPT, Q5 and the completion)",
    'E_opaque_preservation_fail': "consequences.E_opaque_preservation (flag 'opaque control not preserved' on H_FAC, H_OPT, Q5 and the completion)",
    'C10_operator_check_fail': "consequences.C10_operator_check (x1a / fine1a rows 'operator linearity check failed'; Q8 cannot list them)"}
VERDICT_MAPPING = {'per_roi_rule': RULE_PER_ROI, 'support_gate': RULE_SUPPORT_GATE, 'H_OWN': RULE_H_OWN, 'Q2': RULE_Q2, 'Q3': RULE_Q3,
                   'Q4': RULE_Q4, 'Q5': RULE_Q5, 'Q6': RULE_Q6, 'Q7': RULE_Q7, 'Q8': RULE_Q8, 'Q9': RULE_Q9,
                   'failure_categories': RULE_FAILURE_CATEGORIES, 'completion': RULE_COMPLETION, 'consequences': CONSEQUENCES,
                   'stop_table': STOP_TABLE, 'labels': list(LABELS)}


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def stopped(root, stage):
    f = Path(root) / f'STOP_{stage}'
    return f.read_text().strip() if f.exists() else None


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def nanf(x):
    return float(x) if fin(x) else float('nan')


def fmt(x, nd=4):
    """A number for a why text (an int as is, a float with nd significant digits); anything else as str()."""
    if isinstance(x, int) and not isinstance(x, bool):
        return str(x)
    return f'{x:.{nd}g}' if fin(x) else str(x)


def evaluable(label):
    return isinstance(label, str) and not label.startswith(('NOT_EVALUABLE', 'NOT_RUN'))


def same_verdict(a, b):
    return bool(a == b) if evaluable(a) and evaluable(b) else None


def agg(states):
    """Aggregate per-ROI three-states: INADEQUATE if one is, ADEQUATE iff all are, NOT_EVALUABLE if none is evaluable, else
    PRECISION_LIMITED."""
    if not states or all(s == 'NOT_EVALUABLE' for s in states):
        return 'NOT_EVALUABLE'
    if 'INADEQUATE' in states:
        return 'INADEQUATE'
    if all(s == 'ADEQUATE' for s in states):
        return 'ADEQUATE'
    return 'PRECISION_LIMITED'


def gate(x):
    """The n_eff a three-state verdict of row x is gated on (stats_b.support_gate, pre-freeze decision D1): x's n_eff when its SE is the
    masked-pixel block bootstrap (or of unknown kind), None for a launch-jackknife SE with >= 2 launches per seed on >= MIN_FULL_BLOCKS
    full blocks (n_eff then descriptive)."""
    return SB.support_gate(x.get('n_eff'), x.get('se_kind'), x.get('blocks'), x.get('n_launch'))


def gated_out(x):
    """True iff row x fails the support gate (a block-bootstrap row with n_eff < stats_b.N_EFF_MIN)."""
    g = gate(x)
    return fin(g) and g < SB.N_EFF_MIN


def dev_scale(root):
    """Development scale of ROOT (ROOT/SCALE, written by chain_b.sh on the first start; 1 = the frozen budgets). A missing or unreadable
    file counts as 1, so the primary consequences (the stricter reading) apply."""
    try:
        s = int((Path(root) / 'SCALE').read_text().strip())
    except (OSError, ValueError):
        return 1
    return s if s >= 1 else 1


def addr_max(A, fvs, rule, rois=None):
    """Descriptive point maximum of the class-3 share of HIGH over the FVs (no drops); NaN-safe (undefined shares are skipped)."""
    vals = []
    for fv in fvs:
        r = (A.get('fixture_views') or {}).get(fv)
        if not r:
            continue
        for nm, x in (r.get('rois') or {}).items():
            if rois and nm not in rois:
                continue
            v = ((x.get(rule) or {}).get('addr_c3_over_HIGH') or [None])[0]
            if fin(v):
                vals.append(v)
    return max(vals) if vals else None


def fv_qualified(A):
    """fv -> (Q_qualified, references_qualified) from the stageA.json summary (else from the per-ROI flags, as analyzeA_b's summary)."""
    sm = (A or {}).get('summary') or {}
    out = {}
    for fv, r in ((A or {}).get('fixture_views') or {}).items():
        rois = (r or {}).get('rois') or {}
        q = (sm.get('Q_qualified') or {}).get(fv)
        if q is None:
            q = all(x.get('Q_qualified', True) for x in rois.values())
        ref = (sm.get('references_qualified') or {}).get(fv)
        if ref is None:
            ref = all(x.get('ref_qualified', True) for x in rois.values())
        out[fv] = (bool(q), bool(ref))
    return out


def integrity_state(A, scale):
    """WL119A integrity of the re-rendered WL119A fixture-views (stageA fixture_views[fv]['wl119a_integrity']) and its consequence
    (CONSEQUENCES['wl119a_integrity']): at SCALE 1 a failing fixture-view is dropped (dropped_fvs); at SCALE > 1 NOT_EVALUABLE, no drop."""
    applies = scale == 1
    if A is None:
        return {'state': 'NOT_RUN', 'scale': scale, 'consequence_applies': applies, 'per_fv': {}, 'failed': [], 'dropped': [],
                'rule': CONSEQUENCES['wl119a_integrity']}
    fvm = A.get('fixture_views') or {}
    per = {fv: r['wl119a_integrity'] for fv, r in fvm.items() if (r or {}).get('wl119a_integrity') is not None}
    failed = sorted(fv for fv, x in per.items() if x.get('ok') is False)
    if not per:
        state = 'NOT_EVALUABLE (no WL119A integrity record in stageA.json)'
    elif not applies:
        state = f'NOT_EVALUABLE (development scale SCALE {scale}: re-renders at 1 / SCALE of the WL119A budget cannot reproduce it)'
    else:
        state = 'FAIL' if failed else 'PASS'
    return {'state': state, 'scale': scale, 'consequence_applies': applies, 'ok_all': (A.get('summary') or {}).get('wl119a_integrity_ok_all'),
            'per_fv': per, 'failed': failed, 'dropped': failed if applies else [], 'rule': CONSEQUENCES['wl119a_integrity']}


def dropped_fvs(A, B, integ=None):
    """FVs excluded from the ownership labels -> reason: Q or references not qualified; WL119A integrity failed at SCALE 1 (integ:
    integrity_state); lens FVs also when the Stage B lens references are not qualified or a lens gate fails."""
    if A is None:
        return {}
    lens_refs = bool((B or {}).get('lens_references_qualified'))
    gates = bool((A.get('lens_gates') or {}).get('all_ok'))
    bad_int = set((integ or {}).get('dropped') or [])
    per_int = (integ or {}).get('per_fv') or {}
    out = {}
    for fv, (q, ref) in fv_qualified(A).items():
        why = []
        if not q:
            why.append('Q_qualified False')
        if not ref:
            why.append('references_qualified False')
        if fv in bad_int:
            x = per_int.get(fv) or {}
            why.append(f'WL119A integrity failed (SCALE 1: per_bucket_max_roi_rel {fmt(x.get("per_bucket_max_roi_rel"))}, pix_frac_within '
                       f'{fmt(x.get("pix_frac_within"))})')
        if fv.startswith('LZ'):
            if not lens_refs:
                why.append('lens references not qualified (stageB)' if B else 'lens references not qualified (stageB.json missing)')
            if not gates:
                why.append('lens gates failed (stageA lens_gates)')
        if why:
            out[fv] = '; '.join(why)
    return out


def c3_rows(A, fvs, rule, drops):
    """Per ROI three-state of the class-3 share of HIGH under `rule` (stageA [value, se], tol ADDR_MAX) on the kept FVs (an undefined
    share -> NOT_EVALUABLE)."""
    rows = []
    for fv in fvs:
        r = (A.get('fixture_views') or {}).get(fv)
        if not r or fv in drops:
            continue
        for nm, x in (r.get('rois') or {}).items():
            v = (x.get(rule) or {}).get('addr_c3_over_HIGH')
            val, se = (v[0], v[1]) if v else (None, None)
            rows.append({'fv': fv, 'roi': nm, 'value': val, 'se': se, 'state': SB.three_state(val if fin(val) else None, nanf(se), ADDR_MAX)})
    return rows


def null_tol(E):
    """Null readout tolerance max(0.05, O + 0.02) with O the per-light-state O control's held-out error (= stageE tol 'all', which is
    already max(0.05, O + 0.02)); 0.05 when Stage E is unavailable."""
    t = ((E or {}).get('tol') or {}).get('all')
    if fin(t):
        return max(NULL_TOL_FLOOR, t), 'stageE tol all = max(0.05, O + 0.02)'
    return NULL_TOL_FLOOR, 'stageE tol unavailable: 0.05'


def null_part(D, E):
    """Null criterion of H_OWN from the Stage D null readout (M@V0: R1 with M's tables vs R1n with N's tables): per ROI and readout kind
    the three-state under R1 and under R1n (Stage D precision condition SE <= 0.015, support gate); MET iff an evaluable ROI is
    INADEQUATE under R1 while ADEQUATE under R1n; NOT_MET iff the readout exists, some ROI is evaluable and on every evaluable ROI the
    criterion is DECIDED not met (R1 ADEQUATE, or R1n INADEQUATE); otherwise (some evaluable ROI undecided: R1 PRECISION_LIMITED while
    R1n is not INADEQUATE, or R1 INADEQUATE while R1n is PRECISION_LIMITED) INCONCLUSIVE: a precision limit never passes."""
    tol, src = null_tol(E)
    nr = (D or {}).get('null_readout') or {}
    out = {'tol': tol, 'tol_source': src, 'per_roi': {}, 'met_on': [], 'evaluable': [], 'not_evaluable': [], 'rule': RULE_NULL}
    if not (nr.get('R1') and nr.get('R1n')):
        out.update({'state': 'INCONCLUSIVE', 'why': 'null readout missing (Stage D not run or stopped, or no null_s*.npz): never passing'})
        return out
    for roi in sorted(set(nr['R1']) | set(nr['R1n'])):
        for kind in ('component', 'complete_vs_P'):
            row = {}
            for rule in ('R1', 'R1n'):
                x = (nr[rule].get(roi) or {}).get(kind)
                row[rule] = (SB.three_state(x.get('eps') if fin(x.get('eps')) else None, nanf(x.get('se')), tol, gate(x), se_max=NULL_SE_MAX)
                             if x else 'NOT_EVALUABLE')
                row[f'{rule}_eps'] = x.get('eps') if x else None
                row[f'{rule}_se'] = x.get('se') if x else None
                row[f'{rule}_n_eff'] = x.get('n_eff') if x else None
                row[f'{rule}_se_kind'] = x.get('se_kind') if x else None
                row[f'{rule}_n_eff_gate_applied'] = (gate(x) is not None) if x else None
            row['evaluable'] = row['R1'] != 'NOT_EVALUABLE' and row['R1n'] != 'NOT_EVALUABLE'
            out['per_roi'].setdefault(roi, {})[kind] = row
            key = f'{roi}:{kind}'
            if not row['evaluable']:
                out['not_evaluable'].append(key)
                continue
            out['evaluable'].append(key)
            if row['R1'] == 'INADEQUATE' and row['R1n'] == 'ADEQUATE':
                out['met_on'].append(key)
            elif not (row['R1'] == 'ADEQUATE' or row['R1n'] == 'INADEQUATE'):
                out.setdefault('undecided_on', []).append(key)
    if out['met_on']:
        out['state'], out['why'] = 'MET', 'R1 INADEQUATE while R1n ADEQUATE on ' + ', '.join(out['met_on'])
    elif out['evaluable'] and not out.get('undecided_on'):
        out['state'], out['why'] = 'NOT_MET', f'decided not met on every evaluable ROI ({len(out["evaluable"])} evaluable: R1 ADEQUATE or R1n INADEQUATE)'
    elif out['evaluable']:
        out['state'], out['why'] = 'INCONCLUSIVE', ('undecided (R1 PRECISION_LIMITED with R1n not INADEQUATE, or R1 INADEQUATE with R1n '
                                                    'PRECISION_LIMITED) on ' + ', '.join(out['undecided_on']) + ': a precision limit never passes')
    else:
        out['state'], out['why'] = 'INCONCLUSIVE', 'no evaluable null-readout ROI (support gate or missing values): never passing'
    return out


def repeated_f4c(A, drops):
    """R1_suitable_repeated_F4c (V5): the R1 class-3 three-state over the through_focal ROI of the kept controlled re-entry fixture-views
    (F4C_FV) whose F4c share gate passes; NOT_EVALUABLE when none is kept. The VTL fixture-views keep the frozen drop rule (Stage B lens
    references, lens gates, Q / references, integrity)."""
    gates = A.get('lens_gates') or {}
    fvm = A.get('fixture_views') or {}
    rows, per = [], {}
    for fv, gk in F4C_FV.items():
        g = gates.get(gk) or {}
        if fv not in fvm:
            per[fv] = 'fixture-view missing'
        elif fv in drops:
            per[fv] = f'dropped ({drops[fv]})'
        elif not g.get('ok'):
            per[fv] = f'F4c share gate {gk} not passed (share {fmt(g.get("share"))}, min {fmt(g.get("min"))})'
        else:
            r = [x for x in c3_rows(A, [fv], 'R1', drops) if x['roi'] == F4C_ROI]
            if not r:
                per[fv] = f'{F4C_ROI} ROI absent or skipped by Stage A'
            else:
                rows += r
                per[fv] = f'kept (F4c share {fmt(g.get("share"))} >= {fmt(g.get("min"))}): R1 class-3 {r[0]["state"]}'
    state = agg([r['state'] for r in rows]) if rows else 'NOT_EVALUABLE'
    if rows:
        text = f'repeated (F4c controlled re-entry) runs: R1 {state} on ' + ', '.join(f'{r["fv"]}:{r["roi"]}' for r in rows)
    else:
        text = 'repeated (F4c controlled re-entry) runs: R1 NOT_EVALUABLE (no kept F4c view: ' + '; '.join(f'{k} {v}' for k, v in per.items()) + ')'
    return {'state': state, 'rows': rows, 'per_fv': per, 'text': text,
            'identity_ok': {fv: (fvm.get(fv) or {}).get('identity_ok') for fv in sorted({r['fv'] for r in rows})}}


def h_own(A, D, drops, null):
    if A is None:
        return {'label': 'NOT_RUN', 'rule': RULE_H_OWN}
    fvm = A.get('fixture_views') or {}
    sm1 = c3_rows(A, SMOOTH_DIEL_FV, 'R1', drops); sm0 = c3_rows(A, SMOOTH_DIEL_FV, 'R0', drops)
    ro1 = c3_rows(A, ROUGH_FV, 'R1', drops); ro1x = c3_rows(A, ROUGH_FV, 'R1x', drops); ro0 = c3_rows(A, ROUGH_FV, 'R0', drops)
    key = lambda r: f"{r['fv']}:{r['roi']}"
    smooth_inad = [key(r) for r in sm1 if r['state'] == 'INADEQUATE']
    smooth_ad = bool(sm1) and all(r['state'] == 'ADEQUATE' for r in sm1)
    smooth_ne = [key(r) for r in sm1 if r['state'] == 'NOT_EVALUABLE']
    rough_r1_inad = [key(r) for r in ro1 if r['state'] == 'INADEQUATE']
    rx = {key(r): r['state'] for r in ro1x}
    rough_cond = [k for k in rough_r1_inad if rx.get(k) == 'ADEQUATE']
    rough_none = bool(rough_r1_inad) and 'INADEQUATE' in rx.values()          # rough INADEQUATE under both R1 and R1x
    kept_smooth = sorted({r['fv'] for r in sm1})
    ident = bool(kept_smooth) and all(fvm[f].get('identity_ok') is True for f in kept_smooth)
    f4c = repeated_f4c(A, drops)
    cond_note = f'; null criterion {null["state"]}; identity_ok {ident}'
    if not sm1:
        lab, why = 'NOT_EVALUABLE', 'no smooth-dielectric fixture-view kept (all dropped or missing)'
    elif smooth_inad or null['state'] == 'MET':
        lab = 'SUPPORTED'
        why = '; '.join(([f'R1 address-inconsistent (class-3 share INADEQUATE) on {", ".join(smooth_inad)}'] if smooth_inad else []) +
                        ([f'null criterion met: {null["why"]}'] if null['state'] == 'MET' else []))
    elif smooth_ad and rough_none:
        lab, why = 'CONDITIONAL', ('rough: no consistent rule (rough ROIs INADEQUATE under R1 and under R1x); every smooth ROI ADEQUATE '
                                   'under R1 (single runs)' + cond_note)
    elif smooth_ad and rough_cond:
        lab, why = 'CONDITIONAL', (f'rough runs address-inconsistent under R1 and consistent under R1x ({", ".join(rough_cond)}); smooth '
                                   'ADEQUATE under R1 (single runs)' + cond_note)
    elif smooth_ad and ident and not rough_r1_inad and null['state'] == 'NOT_MET':
        lab, why = 'NOT_SUPPORTED', 'every kept smooth-dielectric ROI ADEQUATE under R1, identities exact, null criterion evaluable and not met'
    else:
        lab = 'INCONCLUSIVE'
        why = '; '.join(w for w, c in ((f'smooth R1 three-state {agg([r["state"] for r in sm1])}', not smooth_ad),
                                       (f'smooth ROI(s) NOT_EVALUABLE (undefined class-3 share): {", ".join(smooth_ne)}', bool(smooth_ne)),
                                       ('accounting identity not exact on a kept smooth FV', smooth_ad and not ident),
                                       ('rough R1 INADEQUATE while R1x undecided', smooth_ad and bool(rough_r1_inad)),
                                       (f'null criterion {null["state"]}: {null["why"]}', null['state'] != 'NOT_MET')) if c)
    why = f'{why}; {f4c["text"]}'
    nr = (D or {}).get('null_readout') or {}

    def worst(rule):            # descriptive point maximum (the decision uses the three-state null criterion)
        v = [x['complete_vs_P']['eps'] for x in (nr.get(rule) or {}).values() if (x or {}).get('complete_vs_P') and fin(x['complete_vs_P'].get('eps'))]
        return max(v) if v else None
    nim = ((A.get('null_invariance') or {}).get('M_vs_N_V0') or {}).get('rule_invariant') or {}
    audit = (A.get('null_interface_audit') or {}).get('M') or {}
    iface = bool(audit and ((audit.get('s_room_rel_l1') or 0) > 0.01 or (audit.get('null_object_table_rows') or 0) > 0))
    facts = {'R0_class3_max_smooth': addr_max(A, SMOOTH_DIEL_FV, 'R0'), 'R1_class3_max_smooth': addr_max(A, SMOOTH_DIEL_FV, 'R1'),
             'R1_class3_max_rough': addr_max(A, ROUGH_FV, 'R1'), 'R1x_class3_max_rough': addr_max(A, ROUGH_FV, 'R1x'),
             'R1_null_invariant': nim.get('R1'), 'R1n_null_invariant': nim.get('R1n'), 'ecro_interface_changes_on_null_object': iface,
             'null_readout_worst_complete_R1': worst('R1'), 'null_readout_worst_complete_R1n': worst('R1n'),
             'smooth_R1_three_state': agg([r['state'] for r in sm1]), 'smooth_R1_inadequate': smooth_inad,
             'smooth_R1_not_evaluable': smooth_ne,
             'rough_R1_three_state': agg([r['state'] for r in ro1]), 'rough_R1x_three_state': agg([r['state'] for r in ro1x]),
             'rough_R1_inadequate': rough_r1_inad, 'rough_R1_inadequate_R1x_adequate': rough_cond,
             'kept_smooth_fixture_views': kept_smooth, 'identity_ok_kept_smooth': ident, 'null_criterion': null['state'],
             'repeated_F4c_three_state': f4c['state'],
             'note': 'the *_max values are descriptive point maxima over all listed FVs; the label uses the per-ROI three-state on the kept FVs'}
    return {'label': lab, 'why': why, 'rule': RULE_H_OWN, 'facts': facts,
            'per_rule': {'R0_unsuitable': any(r['state'] == 'INADEQUATE' for r in sm0 + ro0),
                         'R1_suitable_smooth': bool(smooth_ad and ident),
                         'R1_suitable_repeated_F4c': f4c['state'],
                         'R1_unsuitable_rough': bool(rough_r1_inad),
                         'R1x_address_consistent_rough': bool(ro1x) and all(r['state'] == 'ADEQUATE' for r in ro1x)},
            'repeated_F4c': f4c,
            'null_criterion': null,
            'dropped_fixture_views': {f: w for f, w in drops.items() if f in SMOOTH_DIEL_FV + ROUGH_FV},
            'missing_fixture_views': [f for f in SMOOTH_DIEL_FV + ROUGH_FV if f not in fvm],
            'per_roi': {'smooth_R1': sm1, 'smooth_R0': sm0, 'rough_R1': ro1, 'rough_R1x': ro1x},
            'low_burden_economically_disfavoured': econ(A)}


def q1_by_path(H):
    """Q1 per path type (brief: smooth, rough and repeated dielectric paths) from the H_OWN row."""
    pr = H.get('per_rule') or {}
    f = H.get('facts') or {}
    return {'smooth single runs': {'R1_three_state': f.get('smooth_R1_three_state'), 'R1_suitable': pr.get('R1_suitable_smooth')},
            'rough runs': {'R1_three_state': f.get('rough_R1_three_state'), 'R1x_three_state': f.get('rough_R1x_three_state'),
                           'R1_unsuitable': pr.get('R1_unsuitable_rough'), 'R1x_address_consistent': pr.get('R1x_address_consistent_rough')},
            'repeated runs (F4c controlled re-entry)': {'R1_three_state': pr.get('R1_suitable_repeated_F4c'),
                                                        'detail': (H.get('repeated_F4c') or {}).get('text')}}


def econ(A):
    out = []
    for fv, rois in (A.get('low_burden') or {}).items():
        for roi, spps in rois.items():
            row = spps.get('spp16') or {}
            for rn, v in row.items():
                if v.get('economically_disfavoured'):
                    out.append(f'{fv}:{roi}:{rn}')
    return sorted(out)


def r1n_audit(null):
    """R1n interface audit: ADEQUATE iff every evaluable null-readout ROI (component and complete_vs_P) is ADEQUATE under R1n."""
    if not null['per_roi']:
        return 'NOT_EVALUABLE'
    return agg([k['R1n'] for r in null['per_roi'].values() for k in r.values() if k['R1n'] != 'NOT_EVALUABLE'])


def q2(A, D, null, integ):
    """Q2 (RULE_Q2): can physically null interfaces preserve the ownership semantics (R1, else R1n via its interface audit)."""
    if A is None:
        return {'label': 'NOT_RUN', 'rule': RULE_Q2}
    ni = A.get('null_invariance') or {}
    m = ((ni.get('M_vs_N_V0') or {}).get('rule_invariant') or {}).get('R1')
    lz = ((ni.get('LZ_M_vs_N_V0') or {}).get('rule_invariant') or {}).get('R1')
    if m is False or lz is False:
        r1 = 'NOT_SUPPORTED'
    elif m is True and lz is True:
        r1 = 'SUPPORTED'
    else:
        r1 = 'NOT_EVALUABLE'
    aud = r1n_audit(null)
    ne = sorted(f'{roi}:{kind}' for roi, r in null['per_roi'].items() for kind, k in r.items() if k['R1n'] == 'NOT_EVALUABLE')
    r1n = {'ADEQUATE': 'SUPPORTED', 'INADEQUATE': 'NOT_SUPPORTED', 'PRECISION_LIMITED': 'INCONCLUSIVE'}.get(aud, 'NOT_EVALUABLE')
    if r1 == 'SUPPORTED':
        lab, via = 'SUPPORTED', 'R1'
        why = 'the existing rule R1 preserves the null semantics (Stage A null invariance holds for M and LZ_M)'
    else:
        lab, via = r1n, 'R1n (diagnostic counting rule; not adopted)'
        why = (f'R1 {r1} (null invariance: M {m}, LZ_M {lz}); R1n (null object transparent to the counting: ownership invariant by '
               f'definition) interface audit {aud}' + (f' (not evaluable: {", ".join(ne)})' if ne else '')
               + ('' if null['per_roi'] else ' (null readout missing)'))
    flags = [f'WL119A integrity failed on {fv} (null-invariance input; SCALE 1)' for fv in NULL_FV if fv in ((integ or {}).get('dropped') or [])]
    return {'label': lab, 'why': why, 'via': via, 'rule': RULE_Q2, 'R1_preserves_null_semantics': r1, 'R1n_preserves_null_semantics': r1n,
            'M_null_R1': m, 'R1n_by_definition': True, 'lens_null_R1': lz,
            'lens_null_R1_note': 'Stage A-qualified (LZ_M vs N); independent of the Stage B lens qualification (stop table)',
            'interface_audit': A.get('null_interface_audit'), 'null_readout': (D or {}).get('null_readout'),
            'R1n_interface_audit': {'label': aud, 'tol': null['tol'], 'tol_source': null['tol_source'], 'not_evaluable': ne,
                                    'per_roi': {roi: {kind: k['R1n'] for kind, k in r.items()} for roi, r in null['per_roi'].items()}},
            'note': 'a SUPPORTED reached via R1n is a diagnostic finding, not an adoption of R1n (brief: no automatic adoption of a partition)',
            'ior_continuity': 'descriptive (stageA.json ior_continuity_V0)', 'flags': flags}


def mat_label(x):
    """'material' iff eps - 2 SE > 0.02, 'immaterial' iff eps + 2 SE <= 0.02, else 'unresolved'; NOT_EVALUABLE when the row fails the
    support gate (a block-bootstrap SE with n_eff < 20; a launch-jackknife SE is valid irrespective of n_eff)."""
    if not x:
        return {'label': 'NOT_EVALUABLE', 'why': 'term missing'}
    eps, se, ne = x.get('eps'), x.get('se'), x.get('n_eff')
    row = {'eps': eps, 'se': se, 'n_eff': ne, 'se_kind': x.get('se_kind'), 'n_eff_gate_applied': gate(x) is not None}
    if gated_out(x):
        return dict(row, label='NOT_EVALUABLE', why=f'support gate: n_eff {fmt(ne)} < {SB.N_EFF_MIN} with a block-bootstrap SE')
    if not (fin(eps) and fin(se)):
        return dict(row, label='unresolved')
    lab = 'material' if eps - 2 * se > ATTR_MATERIAL else ('immaterial' if eps + 2 * se <= ATTR_MATERIAL else 'unresolved')
    return dict(row, label=lab)


def table_semantics_ok(D, view):
    """table_semantics_ok of a sphere view as analyzeD_b records it (views[view]['table_semantics_ok'], the same value in the top-level
    per-view map D['table_semantics']); None when the view reads no table or the check is not evaluable."""
    x = ((((D or {}).get('views') or {}).get(view)) or {}).get('table_semantics_ok')
    if isinstance(x, bool):
        return x
    x = ((D or {}).get('table_semantics') or {}).get(view)
    return x if isinstance(x, bool) else None


def check_term(rows, ok, what):
    """Contract-type Q4 term (table semantics, R1 event-2 readout contract): ok True -> 'immaterial', False -> 'material'; NOT_EVALUABLE
    when no check row is recorded, the check is not evaluable (ok None) or a check row fails the support gate (V11 / D15). Every row
    carries its decision fields, SE components and its eps-based term label (mat_label, descriptive)."""
    rows = {k: v for k, v in (rows or {}).items() if isinstance(v, dict)}
    det = {k: {'ok': v.get('ok'), 'signed_sq': v.get('signed_sq'), 'signed_sq_se': v.get('signed_sq_se'), 'signed_sq_bound': v.get('signed_sq_bound'),
               'energy_ratio': v.get('energy_ratio'), 'energy_se': v.get('energy_se'), 'eps': v.get('eps'), 'se': v.get('se'),
               'se_camera': v.get('se_camera'), 'se_table': v.get('se_table'), 'se_kind': v.get('se_kind'), 'n_eff': v.get('n_eff'),
               'support_gate_passed': not gated_out(v), 'eps_label': mat_label(v)['label']} for k, v in rows.items()}
    if not rows:
        lab, why = 'NOT_EVALUABLE', f'no {what} recorded'
    elif any(not d['support_gate_passed'] for d in det.values()):
        lab, why = 'NOT_EVALUABLE', (f'{what}: support gate failed on ' + ', '.join(k for k, d in det.items() if not d['support_gate_passed'])
                                     + f' (block-bootstrap SE with n_eff < {SB.N_EFF_MIN})')
    elif ok is True:
        lab, why = 'immaterial', f'{what} passes'
    elif ok is False:
        lab, why = 'material', f'{what} fails'
    else:
        lab, why = 'NOT_EVALUABLE', f'{what} not evaluable (no finite signed_sq / SE)'
    return {'label': lab, 'why': why, 'ok': ok, 'checks': det}


def decisive_rows(views, view):
    """The candidate rows e[SA_*] of a gated sphere ROI (the rows that decide H_OUT and the selection) on the base view and on its
    conditional view: stageD views[*]['q4_inputs']['candidates'] when recorded, else the e[SA_*] rows of the ROI."""
    roi = dict(SPH_GATED)[view]
    out = {}
    for v in (view, COND_VIEW[view]):
        vb = views.get(v) or {}
        qi = (vb.get('q4_inputs') or {}).get('candidates')
        src = qi if qi is not None else {k: x for k, x in (((vb.get('rois') or {}).get(roi)) or {}).items()
                                         if k.startswith('e[SA_') and isinstance(x, dict)}
        for k, x in (src or {}).items():
            if isinstance(x, dict):
                out[f'{v}:{k}'] = x
    return out


def noise_term(rows, ts_checks):
    """'Monte Carlo table and camera noise' row of a gated ROI (D14 / V12): per decisive row its SE and the components se_camera (launch
    jackknife: camera and probe Monte Carlo noise) and se_table (table replicas; None for probe-based rows), and the same for the
    table-semantics checks (WL119A table replicas). 'material' iff 2 SE > 0.02 on a decisive row that passes the support gate, else
    'immaterial'; NOT_EVALUABLE without such a row."""
    def parts(x):
        se, st = x.get('se'), x.get('se_table')
        return {'eps': x.get('eps'), 'se': se, 'se_camera': x.get('se_camera'), 'se_table': st, 'se_bootstrap': x.get('se_bootstrap'),
                'se_kind': x.get('se_kind'), 'n_eff': x.get('n_eff'), 'support_gate_passed': not gated_out(x),
                'table_share_of_variance': (st ** 2 / se ** 2) if fin(st) and fin(se) and se > 0 else None}
    dec = {k: parts(x) for k, x in rows.items()}
    tab = {k: parts(x) for k, x in (ts_checks or {}).items() if isinstance(x, dict)}
    use = {k: v for k, v in dec.items() if fin(v['se']) and v['support_gate_passed']}
    if not use:
        lab, why = 'NOT_EVALUABLE', 'no decisive row with a finite SE that passes the support gate'
    else:
        worst = max(use, key=lambda k: use[k]['se'])
        lab = 'material' if 2 * use[worst]['se'] > ATTR_MATERIAL else 'immaterial'
        why = f'largest decisive SE: {worst} 2 x {fmt(use[worst]["se"])} {">" if lab == "material" else "<="} {ATTR_MATERIAL}'
    return {'label': lab, 'why': why, 'decisive_rows': dec, 'table_semantics_checks': tab}


def heldout_replication(D):
    """Held-out replication of the table attribution (stageD heldout_attribution; descriptive, selection-independent)."""
    ho = (D or {}).get('heldout_attribution')
    if not ho or ho.get('state') in (None, 'NOT_RUN'):
        return {'state': 'NOT_RUN', 'descriptive': True}
    pick = lambda x: {k: x.get(k) for k in ('eps', 'se', 'se_camera', 'se_table', 'se_kind', 'n_eff', 'verdict')} if x else None
    pickd = lambda x: {k: x.get(k) for k in ('delta', 'se', 'ci95', 'se_kind', 'se_camera', 'se_table')} if x else None
    per = {}
    for view, b in (ho.get('per_view') or {}).items():
        p = b.get('pooled') or {}
        per[view] = {'roi': b.get('roi'), 'lights_used': b.get('lights_used'), 'lights_missing': b.get('lights_missing'),
                     'lights_skipped': b.get('lights_skipped'), 'coarse': pick(p.get('coarse')), 'spr': pick(p.get('spr')),
                     'coarse_minus_spr': pickd(p.get('coarse_minus_spr'))}
    return {'state': ho.get('state'), 'descriptive': True, 'rule': ho.get('rule'), 'tables': ho.get('tables'), 'per_view': per}


def q4_attribution(D):
    """Q4 attribution (RULE_Q4) per gated sphere ROI, with the attribution label."""
    if D is None:
        return {'label': 'NOT_RUN', 'rule': RULE_Q4}
    if not D.get('contract_ok'):
        return {'label': 'NOT_EVALUABLE', 'rule': RULE_Q4,
                'why': f'Stage D not interpretable (contract_ok False: {D.get("contract_fail_reason") or "v_pt contract or table semantics failed"})'}
    views = D.get('views') or {}
    cmin = (D.get('rules') or {}).get('class2_share_min', CLASS2_SHARE_MIN)
    rows = {}
    for view, roi in SPH_GATED:
        vb = ((views.get(view) or {}).get('rois') or {}).get(roi)
        if vb is None:
            rows[f'{view}:{roi}'] = {'label': 'NOT_EVALUABLE', 'why': 'view / ROI missing'}
            continue
        share = vb.get('class2_share_of_HIGH')
        if share is not None and share < cmin:
            rows[f'{view}:{roi}'] = {'gated': False, 'class2_share': share}
            continue
        cv = ((views.get(COND_VIEW[view]) or {}).get('rois') or {}).get(roi) or {}
        terms, desc = {}, {}
        for src in (vb, cv):
            for k, x in src.items():
                if not isinstance(x, dict) or 'eps' not in x:
                    continue
                if k.startswith('e[S_'):
                    terms[f'spatial {k}'] = mat_label(x)
                elif k.startswith('e[A_') and k.endswith('_m1]'):
                    terms[f'angular {k}'] = mat_label(x)
                elif k.startswith('interaction['):
                    terms[f'interaction {k}'] = mat_label(x)
                elif k.startswith('e1[S1_'):
                    desc[f'class-1 spatial {k}'] = {'eps': x.get('eps'), 'se': x.get('se'), 'n_eff': x.get('n_eff')}
        a, al = vb.get('e[A_coarse_m1]'), vb.get('e[Aloc_m1]')
        if a and al and fin(a.get('eps')) and fin(al.get('eps')):
            d = a['eps'] - al['eps']
            jk = all(str(v.get('se_kind') or '').startswith('launch_jackknife') for v in (a, al))
            nes = [n for n in (a.get('n_eff'), al.get('n_eff')) if fin(n)]
            bls = [b for b in (a.get('blocks'), al.get('blocks')) if fin(b)]
            nls = [min(v['n_launch']) for v in (a, al) if v.get('n_launch')]
            fc = mat_label({'eps': d, 'se': math.hypot(nanf(a.get('se')), nanf(al.get('se'))), 'n_eff': min(nes) if nes else float('nan'),
                            'se_kind': 'launch_jackknife' if jk else 'block_bootstrap', 'blocks': min(bls) if bls else None,
                            'n_launch': min(nls) if nls else None})
            terms['frame_clamping e[A_coarse_m1] - e[Aloc_m1]'] = dict(fc, signed=d, abs_difference=abs(d))   # signed: d < 0 never material
        else:
            terms['frame_clamping e[A_coarse_m1] - e[Aloc_m1]'] = {'label': 'NOT_EVALUABLE', 'why': 'term missing'}
        ts = vb.get('table_semantics') or {}
        terms['table_semantics'] = dict(check_term(ts.get('checks'), table_semantics_ok(D, view), 'table-semantics check'),
                                        table_semantics_ok=table_semantics_ok(D, view))
        vpt = vb.get('v_pt_contract')
        terms['readout_contract'] = dict(check_term({'v_pt': vpt} if vpt else None, (vpt or {}).get('ok'), 'R1 event-2 readout (v_pt) contract'),
                                         what='v_pt (exact point and direction) vs the camera R1 class-2 HIGH on the same reads')
        lobe = {k: v for k, v in vb.items() if k.startswith('lobe_error_coarse[')}
        desc['interface_state (lobe split of the coarse candidate, zneg_frac)'] = {'lobe_error_coarse': lobe,
                                                                                    'zneg_frac': (views.get(view) or {}).get('zneg_frac')}
        rows[f'{view}:{roi}'] = {'gated': True, 'class2_share': share, 'terms': terms,
                                 'noise': noise_term(decisive_rows(views, view), ts.get('checks')), 'descriptive': desc}
    gated = {k: r for k, r in rows.items() if r.get('gated') and r.get('terms')}
    missing = [k for k, r in rows.items() if r.get('label') == 'NOT_EVALUABLE']
    material = {k: sorted(t for t, v in r['terms'].items() if v.get('label') == 'material') for k, r in gated.items()}
    material = {k: v for k, v in material.items() if v}
    if not gated:
        lab, why = 'NOT_EVALUABLE', 'no gated sphere ROI with attribution terms'
    elif material:
        lab, why = 'SUPPORTED', 'material: ' + '; '.join(f'{k}: {", ".join(v)}' for k, v in material.items())
    elif not missing and all(v.get('label') == 'immaterial' for r in gated.values() for v in r['terms'].values()):
        lab, why = 'NOT_SUPPORTED', 'every attribution term immaterial on every gated ROI'
    else:
        lab, why = 'INCONCLUSIVE', ('no material term; unresolved / not evaluable: ' + '; '.join(
            f'{k}: {", ".join(t for t, v in r["terms"].items() if v.get("label") != "immaterial")}' for k, r in gated.items()
            if any(v.get('label') != 'immaterial' for v in r['terms'].values())) + (f'; missing: {", ".join(missing)}' if missing else ''))
    return {'label': lab, 'why': why, 'rule': RULE_Q4, 'material_terms': material, 'rois': rows}


def own_label(A, drops, fvs):
    """Ownership label with the H_OWN smooth rule on a set of FVs: SUPPORTED iff a ROI is INADEQUATE under R1, NOT_SUPPORTED iff every
    ROI is ADEQUATE under R1 with exact identities, else INCONCLUSIVE (NOT_EVALUABLE without a kept FV)."""
    rows = c3_rows(A, fvs, 'R1', drops)
    fvm = A.get('fixture_views') or {}
    st = [r['state'] for r in rows]
    if not rows:
        return 'NOT_EVALUABLE', rows
    if 'INADEQUATE' in st:
        return 'SUPPORTED', rows
    if all(s == 'ADEQUATE' for s in st) and all(fvm[f].get('identity_ok') is True for f in {r['fv'] for r in rows}):
        return 'NOT_SUPPORTED', rows
    return 'INCONCLUSIVE', rows


def lens_info_label(C):
    """The sphere's H_SRC rule applied to the lens (RULE_Q7 information): ridge_lens floor (1536 lights, unconstrained) bin-level 95 %
    CI vs 0.10 and the lens collisions (SUPPORTED needs a collision verified at any eps level, each at its own threshold eps + fmin;
    the collision clause of NOT_SUPPORTED from stageC C4_collisions.lens.not_supported_collision_clause)."""
    dec = C.get('decisions') or {}
    tol = (C.get('rules') or {}).get('tol_info', INFO_TOL)
    fl = (((C.get('C3_floor_lens') or {}).get('floor_at_1536') or {}).get('unconstrained')) or {}
    col = (C.get('C4_collisions') or {}).get('lens')
    av = (col or {}).get('any_verified') or {}
    ver16 = bool(av.get('s16_precision')); ver_any = bool(any(av.values()))
    clause = bool((col or {}).get('not_supported_collision_clause'))
    ci = fl.get('bin_ci95')
    el = (col or {}).get('eps_levels') or {}
    e16 = el.get('s16_precision')
    le16 = bool(all(float(v) <= float(e16) + 1e-12 for v in el.values())) if (e16 is not None and el) else None
    out = {'floor_bin_ci95': ci, 'verified_collision_s16': ver16, 'verified_collision_any': ver_any, 'collision_clause': clause,
           'verified_levels': [en for en in el if av.get(en)], 'eps_levels_le_s16_precision': le16,
           'collision_states': (col or {}).get('states'), 'collide_file_present': col is not None}
    if not dec.get('C1_qualified_coarse'):
        return dict(out, label='NOT_EVALUABLE (C.1)')
    if not ci:
        return dict(out, label='NOT_EVALUABLE')
    if ver_any and ci[0] > tol:
        return dict(out, label='SUPPORTED')
    if ci[1] <= tol and clause:
        return dict(out, label='NOT_SUPPORTED')
    return dict(out, label='INCONCLUSIVE')


def transfer(lens, sphere):
    """Transfer of one mechanism (RULE_Q7): 'same' / 'different' iff both labels are decided (SUPPORTED / CONDITIONAL / NOT_SUPPORTED),
    'undecided' iff both evaluable but not both decided, else 'not evaluable'."""
    if not (evaluable(lens) and evaluable(sphere)):
        return 'not evaluable'
    if lens in DECIDED_LABELS and sphere in DECIDED_LABELS:
        return 'same' if lens == sphere else 'different'
    return 'undecided'


def q7(A, B, C, D, E, drops):
    """Lens vs sphere, per mechanism (lens label computed with the sphere's rule), transfer and the Q7 label (RULE_Q7)."""
    out = {'rule': RULE_Q7}
    lens_ok = bool((B or {}).get('lens_references_qualified'))
    ne = 'NOT_EVALUABLE (lens references not qualified)'
    tr = {'ownership': 'not evaluable', 'information': 'not evaluable'}
    if A:
        ll, lrows = own_label(A, drops, LENS_FV)
        sl, _ = own_label(A, drops, SPHERE_FV)
        if not lens_ok:
            ll = ne
        lens = addr_max(A, LENS_FV, 'R1'); sph = addr_max(A, SPHERE_FV, 'R1')
        tr['ownership'] = transfer(ll, sl)
        out['ownership'] = {'lens_R1_class3_max': lens, 'sphere_R1_class3_max': sph, 'lens_label': ll, 'sphere_label': sl,
                            'same_verdict': same_verdict(ll, sl), 'transfer': tr['ownership'],
                            'lens_gates_ok': (A.get('lens_gates') or {}).get('all_ok'),
                            'lens_rois_three_state': agg([r['state'] for r in lrows])}
    if not lens_ok:
        out['note'] = 'lens references not qualified: lens physical-signal items NOT_EVALUABLE'
    if C:
        li = lens_info_label(C)
        il = li['label'] if lens_ok else ne
        sphere_src = (C.get('decisions') or {}).get('H_SRC', 'NOT_RUN')
        tr['information'] = transfer(il, sphere_src)
        out['information'] = {'lens_ladder_selection': (C.get('C5_ladder') or {}).get('lens_selection'),
                              'lens_collisions': ((C.get('C4_collisions') or {}).get('lens') or {}).get('any_verified'),
                              'lens_floor': (C.get('C3_floor_lens') or {}).get('floor_at_1536'),
                              'lens_label': il, 'sphere_label': sphere_src, 'same_verdict': same_verdict(il, sphere_src),
                              'transfer': tr['information'], 'lens_floor_bin_ci95': li['floor_bin_ci95'],
                              'lens_verified_collision_s16': li['verified_collision_s16'], 'lens_verified_collision_any': li['verified_collision_any'],
                              'lens_collision_clause': li['collision_clause'], 'lens_collision_states': li['collision_states'],
                              'lens_verified_levels': li.get('verified_levels'),
                              'lens_eps_levels_le_s16_precision': li.get('eps_levels_le_s16_precision')}
    if D:
        out['output'] = {'lens_views': {k: v for k, v in (D.get('views') or {}).items() if k.startswith('LZ')}, 'note': 'descriptive (sphere decides H_OUT)',
                         'lens_label': 'descriptive' if lens_ok else ne, 'same_verdict': None, 'transfer': 'not compared (descriptive)'}
    out['factorization'] = 'NOT_RUN (Stage G: owner decision)' if (E and E.get('G_triggered')) else 'NOT_RUN (Stage G not triggered)'
    st = list(tr.values())
    if not A and not C:
        lab = 'NOT_RUN'
    elif all(s == 'not evaluable' for s in st):
        lab = 'NOT_EVALUABLE'
    elif 'different' in st:
        lab = 'NOT_SUPPORTED'
    elif all(s == 'same' for s in st):
        lab = 'SUPPORTED'
    elif 'same' in st:
        lab = 'CONDITIONAL'
    else:
        lab = 'INCONCLUSIVE'
    out.update(label=lab, transfer=tr, why='; '.join(f'{k}: {v}' for k, v in tr.items()))
    return out


def arm_entry(E, arm):
    return ((E or {}).get('status') or {}).get(f'S:{arm}')


def arm_status(E, arm):
    """Stage E status used by the verdicts (analyzeE_b.decided_status): a final arm's status; 'UNDECIDED' while it still runs; 'pending'
    before its first classified rung; None when the arm did not run."""
    e = arm_entry(E, arm)
    if not e:
        return None
    st = e.get('status')
    if st in (None, 'pending'):
        return 'pending'
    return st if e.get('next_rung') is None else 'UNDECIDED'


def c10_state(C):
    """C.10 operator check of x1a / fine1a (CONSEQUENCES['C10_operator_check']): nonnegativity of the chain-set operator each applies."""
    if C is None:
        return {'state': 'NOT_RUN', 'per_arm': {}, 'failed_arms': [], 'rule': CONSEQUENCES['C10_operator_check']}
    lin = C.get('C10_linearity') or {}
    dec = C.get('decisions') or {}
    sel = ((C.get('C5_ladder') or {}).get('selection')) or {}
    enc = dec.get('S2_encoding') or (f'{sel["level_name"]}_m{sel["m"]}' if sel.get('level_name') and sel.get('m') else None)
    per = {}
    for arm, pat in OPERATOR_OF.items():
        key = pat.format(enc=enc) if (enc or '{enc}' not in pat) else None
        e = lin.get(key) if key else None
        if e is None:
            per[arm] = {'operator': key, 'checked': False, 'ok': None, 'failed': [],
                        'why': 'operator not in stageC C10_linearity' if key else 'no Stage C encoding for fine1a'}
            continue
        nm, mn = e.get('negative_mass'), e.get('min_entry')
        failed = []
        if (fin(nm) and nm > 0) or (fin(mn) and mn < 0):
            failed.append(f'nonnegativity: {key} negative mass {fmt(nm)}, min entry {fmt(mn)}')
        per[arm] = {'operator': key, 'checked': True, 'ok': not failed, 'failed': failed, 'negative_mass': nm, 'min_entry': mn,
                    'nnz': e.get('nnz'), 'linearity': 'by construction (stored sparse matrix: zero input and superposition exact)'}
    fa = sorted(a for a, v in per.items() if v['ok'] is False)
    state = 'FAIL' if fa else ('PASS' if any(v['checked'] for v in per.values()) else 'NOT_EVALUABLE')
    return {'state': state, 'per_arm': per, 'failed_arms': fa, 'physical_superposition': lin.get('physical_superposition'),
            'EXC': lin.get('EXC'), 'rule': CONSEQUENCES['C10_operator_check']}


def reproduction_state(E, scale):
    """WL119A S0 reproduction (stageE reproduction) and its flag (CONSEQUENCES['E_reproduction'])."""
    if E is None:
        return {'state': 'NOT_RUN', 'flag': None}
    rep = E.get('reproduction')
    if not rep:
        return {'state': 'NOT_EVALUABLE', 'flag': 'WL119A S0 reproduction not evaluated (reproduction fit or WL119A fit files missing)'}
    bad = [r for r, v in (rep.get('regions') or {}).items() if v.get('ok') is False]
    if rep.get('ok'):
        return {'state': 'PASS', 'flag': None, 'reproduction': rep}
    if scale != 1:
        return {'state': f'NOT_EVALUABLE (development scale SCALE {scale})', 'reproduction': rep,
                'flag': f'WL119A S0 reproduction not comparable at the development scale (SCALE {scale}; not evidence)'}
    return {'state': 'FAIL', 'reproduction': rep, 'flag': f'WL119A S0 not reproduced (stageE reproduction failed in: {", ".join(bad) or "?"})'}


def opaque_state(E):
    """Opaque-control preservation (stageE opaque_preservation) and its flag (CONSEQUENCES['E_opaque_preservation'])."""
    if E is None:
        return {'state': 'NOT_RUN', 'flag': None}
    op = E.get('opaque_preservation')
    if not op:
        return {'state': 'NOT_EVALUABLE', 'flag': 'opaque control preservation not evaluated (O control fits missing)'}
    if op.get('ok'):
        return {'state': 'PASS', 'flag': None, 'opaque_preservation': op}
    bad = [r for r, v in (op.get('regions') or {}).items() if v.get('pass_rule_ok') is False]
    return {'state': 'FAIL', 'opaque_preservation': op,
            'flag': f'opaque control not preserved (O fails the WL119A pass rule at its last rung in: {", ".join(bad) or "?"}; tol derives from O)'}


def q5_contrast(c, s0, class_region, order, flags):
    """Q5 rule (RULE_Q5) on one contrast full -> arm of stageE Q5_contrasts: label, why, the per-region rows (S0's last-rung class and
    whether the region counts: S0 does not PASS there) and the best region evidence."""
    if not c or not c.get('evaluable'):
        return {'label': 'NOT_EVALUABLE', 'why': (c or {}).get('why') or 'contrast missing from stageE Q5_contrasts', 'ran': (c or {}).get('ran'),
                'flags': list(flags)}
    s0cls = s0.get('region_class_last_rung') or {}
    regs = c.get('regions') or {}
    names = [r for r in order if r in regs] + [r for r in regs if r not in order]
    rows, open_ = {}, []
    for r in names:
        x = regs.get(r)
        cls = s0cls.get(class_region.get(r, r))
        if cls != 'PASS':
            open_.append(r)
        rows[r] = dict({k: x.get(k) for k in Q5_ROW_KEYS} if x else {'missing': True}, s0_class_last_rung=cls, S0_not_PASS=cls != 'PASS')
    have = [r for r in open_ if regs.get(r) and fin(regs[r].get('delta'))]
    best = max(have, key=lambda r: regs[r]['delta']) if have else None
    out = {'ran': True, 'arm_status': c.get('arm_status'), 'arm_final': c.get('arm_final'), 'rung': c.get('rung'), 'regions': rows,
           'regions_S0_not_PASS': open_, 'best_region': best, 'flags': list(flags)}
    desc = lambda r: (f'{r} Delta {fmt(regs[r].get("delta"))} CI [{", ".join(fmt(v) for v in (regs[r].get("ci95") or []))}] thr '
                      f'{fmt(regs[r].get("substantial_threshold"))} (attributed {regs[r].get("attributed")}, substantial {regs[r].get("substantial")}, '
                      f'converged_pair {regs[r].get("converged_pair")})') if regs.get(r) else f'{r} missing'
    if s0.get('final') is False:
        return dict(out, label='INCONCLUSIVE', why=f'S0 ladder not final (status {s0.get("status")})')
    if not open_:
        return dict(out, label='NOT_EVALUABLE', why='S0 PASSes in every region at its last rung: no failing fit to improve')
    sup = [r for r in open_ if regs.get(r) and regs[r].get('attributed') and regs[r].get('substantial')]
    if sup:
        return dict(out, label='SUPPORTED', deciding_regions=sup,
                    why='attributed and substantial where S0 does not PASS: ' + '; '.join(desc(r) for r in sup))
    if all(regs.get(r) and regs[r].get('ci_upper_below_substantial') is True for r in open_):
        return dict(out, label='NOT_SUPPORTED', deciding_regions=open_,
                    why='CI upper bound below the substantial threshold in every region where S0 does not PASS: ' + '; '.join(desc(r) for r in open_))
    return dict(out, label='INCONCLUSIVE', deciding_regions=open_,
                why='neither attributed and substantial nor below the threshold everywhere where S0 does not PASS: ' + '; '.join(desc(r) for r in open_))


def q5(E, e_stop, flags, c10):
    """Q5 (RULE_Q5): the primary label full -> orc1a and the deployable label from stageE Q5_contrasts; the adjacent ladder steps
    (stageE attribution) descriptive."""
    out = {'rule': RULE_Q5, 'deployable': list(DEPLOYABLE), 'oracle': ['orc1a', 'orcF', 'orcXs', 'orcFG'],
           'diagnostic_exc_family': ['exc', 'excg', 'orcg'], 'flags': list(flags)}
    if e_stop:
        return dict(out, label='NOT_EVALUABLE', why=f'Stage E stopped ({e_stop})', deployable_label='NOT_EVALUABLE')
    if E is None:
        return dict(out, label='NOT_RUN', deployable_label='NOT_RUN')
    bad = set(c10.get('failed_arms') or [])
    steps = {}
    for k, v in (E.get('attribution') or {}).items():
        a = (v or {}).get('all') or {}
        steps[k] = {'delta_all': a.get('delta'), 'ci95': a.get('ci95'), 'attributed': a.get('attributed'), 'substantial': a.get('substantial'),
                    'by_region': {r: {q: (x or {}).get(q) for q in ('delta', 'ci95', 'attributed', 'substantial', 'converged_pair')}
                                  for r, x in (v or {}).items()},
                    'flags': [LINEARITY_FLAG] if any(x in bad for x in k.split('->')) else []}
    out['steps'] = steps
    cam = {}
    for tg, rows in (((E.get('camera_check') or {}).get('per_tag')) or {}).items():
        cam[tg] = {k: {'fit_vs_camera_eps': ((r or {}).get('class2_fit_vs_camera_debiased') or {}).get('eps'),
                       'oracle_floor_eps': ((r or {}).get('class2_oracle_floor_debiased') or {}).get('eps'),
                       'HIGH_energy_fit': (r or {}).get('HIGH_energy_fit')} for k, r in (rows or {}).items()}
    out['camera_readout'] = {'descriptive': True, 'source': 'stageE camera_check (Ecam: class-2 fit vs camera, oracle floor)', 'per_tag': cam}
    Q = E.get('Q5_contrasts')
    if not Q:
        return dict(out, label='NOT_EVALUABLE', deployable_label='NOT_EVALUABLE',
                    why='stageE.json has no Q5_contrasts (written by an analyzeE_b without the Q5 inputs)')
    s0 = Q.get('S0') or {}
    cr = Q.get('class_region') or CLASS_REGION
    order = list(Q.get('regions') or REPORT_REGIONS)
    con = Q.get('contrasts') or {}
    prim = q5_contrast(con.get(Q5_PRIMARY), s0, cr, order, flags)
    bad = set(c10.get('failed_arms') or [])
    dep = {}
    for key, c in con.items():
        if (c or {}).get('kind') != 'deployable':
            continue
        arm = key.split('->', 1)[-1]
        dep[key] = q5_contrast(c, s0, cr, order, list(flags) + ([LINEARITY_FLAG] if arm in bad else []))
    ran = {k: v for k, v in dep.items() if v.get('ran')}
    ev = {k: v for k, v in ran.items() if v['label'] != 'NOT_EVALUABLE'}
    if any(v['label'] == 'SUPPORTED' for v in ran.values()):
        dl = 'SUPPORTED'
    elif ev and len(ev) == len(ran) and all(v['label'] == 'NOT_SUPPORTED' for v in ev.values()):
        dl = 'NOT_SUPPORTED'
    elif not ev:
        dl = 'NOT_EVALUABLE'
    else:
        dl = 'INCONCLUSIVE'
    cand = [(k, v['best_region'], v['regions'][v['best_region']]) for k, v in ran.items() if v.get('best_region')]
    best = max(cand, key=lambda t: t[2].get('delta')) if cand else None
    dwhy = '; '.join(f'{k} {v["label"]}' + (f' ({v["why"]})' if v.get('why') else '') for k, v in dep.items())
    return dict(out, label=prim['label'], why=prim.get('why'), primary=dict(prim, contrast=Q5_PRIMARY), deployable_label=dl,
                deployable_why=dwhy or 'no deployable contrast', deployable_arms=dep,
                deployable_best_region=({'contrast': best[0], 'region': best[1], 'row': best[2]} if best else None),
                S0=s0, regions=order)


def q8(C, D, E, c10, e_stop):
    """Q8 (RULE_Q8): the minimum demonstrated change (input contract, output representation, source encoding) and its label."""
    out = {'rule': RULE_Q8}
    excl = {a: f'{LINEARITY_FLAG} (' + '; '.join(v['failed']) + ')' for a, v in (c10.get('per_arm') or {}).items() if v.get('ok') is False}
    st = lambda a: arm_status(E, a)
    first, necessary, ran = None, None, []
    if E:
        ran = [a for a in LADDER_ORDER if st(a) is not None]
        first = next((a for a in ran if st(a) == 'PASS' and a not in excl), None)
        before = ran[:ran.index(first)] if first else ran
        necessary = bool(first) and all(st(a) in E_FAILS and a not in excl for a in before)
        all_fail = bool(ran) and all(st(a) in E_FAILS and a not in excl for a in ran)
        blocking = [a for a in (before if first else ran) if a in excl]
        if first:
            out['factorization_input_contract'] = f'smallest passing arm: {first} ({(E.get("labels") or {}).get(first)})'
        elif all_fail:
            out['factorization_input_contract'] = 'no tested change suffices at the WL119A output (every arm that ran FAILs, none excluded)'
        elif not ran:
            out['factorization_input_contract'] = 'no tested arm passes at the WL119A output (no ladder arm in stageE status)'
        else:
            lead = ('no listable passing arm at the WL119A output' if any(st(a) == 'PASS' for a in excl if a in ran)
                    else 'no tested arm passes at the WL119A output')
            opn = [f'{a} {st(a)}' for a in ran if st(a) not in E_FAILS and a not in excl]
            parts = (['open: ' + ', '.join(opn)] if opn else []) + (
                ['excluded (C.10): ' + ', '.join(a for a in ran if a in excl)] if any(a in excl for a in ran) else [])
            out['factorization_input_contract'] = lead + ' (' + '; '.join(parts) + ')'
        out['passing_arm_deployable'] = bool(first in DEPLOYABLE) if first else None
        out['passing_arm_necessary'] = necessary
        out['earlier_arms'] = {a: st(a) for a in before}
        out['excluded_arms'] = excl
        out['excluded_arms_blocking'] = blocking
    val = []
    if D:
        val = [k for k, v in (D.get('validation') or {}).items() if (v or {}).get('verdict') == 'ADEQUATE']
        out['output_representation'] = f'validated ADEQUATE: {", ".join(val)}' if val else 'no tested candidate validated ADEQUATE'
        out['output_validated_adequate'] = val
    if C:
        dec = C.get('decisions') or {}
        lad = (C.get('C5_ladder') or {}).get('sph') or {}
        cu = dec.get('S2_cell_uniform_encoding', dec.get('S2_information_encoding'))
        enc = dec.get('S2_encoding')
        n_in = lambda e: (lad.get(e) or {}).get('n_in') if e else None
        desc = {'cell_uniform_selection': cu, 'cell_uniform_n_in': n_in(cu), 'coarse_n_in': n_in('coarse_m1') or COARSE_N_IN,
                'deployable_encoding': enc, 'deployable_n_in': n_in(enc), 'H_SRC': dec.get('H_SRC'), 'H_EXC': dec.get('H_EXC'),
                'H_SRC_scope': H_SRC_SCOPE, 'x1a_status': st('x1a'), 'fine1a_status': st('fine1a'),
                'note': ('the cell-uniform selection is an excursion-operator (H_EXC-type) quantity: the smallest encoding whose converged-source '
                         'cell-uniform chain predictor passes the S2 tolerances, not a source-information statement')}
        if not dec.get('C1_qualified_coarse'):
            src, listed, arm = 'NOT_EVALUABLE (C.1)', None, None
        elif first in EXISTING_ENCODING_ARMS:
            src, listed, arm = (f'existing source encoding (ECRO coarse_m1, as S0): no source-encoding change ({first} PASS, the smallest passing '
                                'arm)', 'coarse_m1 (existing)', first)
        elif first == 'fine1a' and enc:
            src, listed, arm = f'{enc} (Stage C deployable encoding X(s_dep); fine1a PASS, the smallest passing arm)', enc, 'fine1a'
        else:
            why = [f'smallest passing arm: {first or "none"}' if E else 'Stage E not run']
            for a in ('x1a', 'fine1a'):
                why.append(f'{a} {"excluded: " + excl[a] if a in excl else (st(a) or "not run")}')
            src = (f'not demonstrated ({"; ".join(why)}); Stage C cell-uniform selection {cu} (n_in {fmt(n_in(cu))} vs {fmt(desc["coarse_n_in"])}), '
                   f'H_SRC {dec.get("H_SRC")}, H_EXC {dec.get("H_EXC")} (descriptive)')
            listed, arm = None, None
        out['source_encoding'] = src
        out['source_encoding_detail'] = dict(desc, encoding_in_minimum_change=listed, arm=arm)
    h_out = ('NOT_RUN' if D is None else (D.get('H_OUT') if D.get('contract_ok') else 'NOT_EVALUABLE'))
    coarse_ok = ((((D or {}).get('validation') or {}).get('coarse_m1')) or {}).get('verdict') == 'ADEQUATE'
    if e_stop:
        lab, why = 'NOT_EVALUABLE', f'Stage E stopped ({e_stop})'
    elif E is None:
        lab, why = 'NOT_RUN', 'stageE.json missing'
    elif first in DEPLOYABLE and necessary and coarse_ok:
        lab = 'SUPPORTED'
        why = (('no input-contract change (S0 passes at the WL119A output)' if first == 'full' else
                f'input contract {first} (necessary: every earlier arm that ran FAILs)')
               + ', output coarse_m1 validated ADEQUATE by Stage D' + (f'; source encoding: {out["source_encoding"]}' if out.get('source_encoding') else ''))
    elif h_out == 'SUPPORTED' or (ran and all(st(a) in E_FAILS and a not in excl for a in ran)):
        lab = 'NOT_SUPPORTED'
        why = '; '.join(w for w, c in (('every Stage D candidate INADEQUATE on a gated ROI (H_OUT SUPPORTED)', h_out == 'SUPPORTED'),
                                       ('every ladder arm that ran FAILs, none excluded (C.10)',
                                        bool(ran) and all(st(a) in E_FAILS and a not in excl for a in ran))) if c)
    else:
        open_ = []
        if not first:
            open_.append('no passing input contract')
        elif first not in DEPLOYABLE:
            open_.append(f'only an oracle input contract passes ({first}: not deployable)')
        elif not necessary:
            nf = [f'{a} {s}' for a, s in (out.get('earlier_arms') or {}).items() if s not in E_FAILS]
            if nf:
                open_.append(f'{first} passes but an earlier arm is not decided FAIL (' + ', '.join(nf) + ')')
        if out.get('excluded_arms_blocking'):
            open_.append('excluded by the C.10 operator check (neither listed nor counted as FAIL): ' + ', '.join(out['excluded_arms_blocking']))
        if not coarse_ok:
            open_.append(f'coarse_m1 not validated ADEQUATE by Stage D (H_OUT {h_out}' + (f'; validated: {", ".join(val)}' if val else '') + ')')
        lab, why = 'INCONCLUSIVE', '; '.join(open_) or 'open'
    out.update(label=lab, why=why, H_OUT=h_out, coarse_m1_validated_adequate=coarse_ok)
    return out


def failure_categories(A, D, V, drops):
    """One label per brief category from its observables (RULE_FAILURE_CATEGORIES; synthesis #4); the earlier wording is 'observation'."""
    if A is None:
        nr = {'label': 'NOT_RUN'}
        out = {k: dict(nr) for k in ('incorrect_or_missing_transport', 'unaddressable_HIGH', 'interface_medium_information', 'inappropriate_ownership')}
    else:
        out = {}
        bad = sorted(fv for fv, (q, _) in fv_qualified(A).items() if not q)
        out['incorrect_or_missing_transport'] = {'label': 'SUPPORTED' if bad else 'NOT_SUPPORTED',
                                                 'observation': 'not observed' if not bad else 'observed: ' + ', '.join(bad), 'Q_not_qualified': bad,
                                                 'observable': 'Q vs P per FV / ROI (stageA.json Q_qualified); B vs Bcov not re-run for the new '
                                                               'fixture-views (WL119A scope)', 'B_coverage_scope': A.get('scope')}
        rows = c3_rows(A, SMOOTH_DIEL_FV + ROUGH_FV, 'R1', drops)
        st = agg([r['state'] for r in rows])
        lab = {'INADEQUATE': 'SUPPORTED', 'ADEQUATE': 'NOT_SUPPORTED', 'PRECISION_LIMITED': 'INCONCLUSIVE'}.get(st, 'NOT_EVALUABLE')
        out['unaddressable_HIGH'] = {'label': lab,
                                     'observation': {'INADEQUATE': 'observed', 'ADEQUATE': 'not observed'}.get(st, st),
                                     'R1_three_state': st, 'inadequate': [f"{r['fv']}:{r['roi']}" for r in rows if r['state'] == 'INADEQUATE'],
                                     'R1_class3_max': (A.get('address_class3_max') or {}).get('R1'),
                                     'R1_class3_max_note': 'descriptive point maximum of stageA address_class3_max over every fixture-view (no drops)',
                                     'observable': 'R1 class-3 share of HIGH per ROI (three-state, tol 0.001) on the kept dielectric fixture-views'}
        lobe = {}
        for view, roi in SPH_GATED:
            r = ((((D or {}).get('views') or {}).get(view) or {}).get('rois') or {}).get(roi) or {}
            lobe[f'{view}:{roi}'] = {k[len('lobe_error_coarse['):-1]: v for k, v in r.items() if k.startswith('lobe_error_coarse[')}
        shift = {}
        for fv, r in (A.get('fixture_views') or {}).items():
            if not fv.startswith(('M_', 'LZ_M_')):
                continue
            for nm, x in (r.get('rois') or {}).items():
                a, b = x.get('R1') or {}, x.get('R1n') or {}
                d = {}
                for q in ('LOW', 'addr_c3_over_HIGH'):
                    if a.get(q) and b.get(q) and fin(a[q][0]) and fin(b[q][0]):
                        d[f'{q}_R1n_minus_R1'] = b[q][0] - a[q][0]
                shift.setdefault(fv, {})[nm] = d
        out['interface_medium_information'] = {'label': 'NOT_EVALUABLE', 'observation': 'descriptive',
                                               'why': 'descriptive observables only: no frozen decision rule maps them to a label',
                                               'lobe_error_coarse': lobe, 'class3_share_max': A.get('address_class3_max'), 'R1n_shift': shift,
                                               'observable': 'lobe-split error (Stage D, coarse candidate), class-3 share of HIGH, address change '
                                                             'under R1n (index-matched null objects)'}
        ni = A.get('null_invariance') or {}
        el = econ(A)
        rules = sorted({rn for v in ni.values() for rn in ((v or {}).get('rule_invariant') or {})} | {e.rsplit(':', 1)[1] for e in el})
        per = {}
        for rn in rules:
            nf = [k for k, v in ni.items() if ((v or {}).get('rule_invariant') or {}).get(rn) is False]
            ec = [e for e in el if e.rsplit(':', 1)[1] == rn]
            per[rn] = {'null_invariance_fails': nf, 'economically_disfavoured': ec, 'observed': bool(nf or ec)}
        obs = [rn for rn, v in per.items() if v['observed']]
        lab = ('SUPPORTED' if obs else ('NOT_SUPPORTED' if (ni or A.get('low_burden')) else 'NOT_EVALUABLE'))
        iflags = [f'WL119A integrity failed on {fv} (null-invariance input; SCALE 1)' for fv in NULL_FV
                  if 'WL119A integrity' in str((drops or {}).get(fv) or '')]
        out['inappropriate_ownership'] = {'label': lab, 'observation': 'observed: ' + ', '.join(obs) if obs else 'not observed', 'per_rule': per,
                                          'flags': iflags,
                                          'observable': 'per rule: Stage A null invariance (M, LZ_M vs N) fails, or the rule is economically '
                                                        'disfavoured vs R1 (LOW burden); IOR continuity descriptive'}
    src = {h: V[h]['label'] for h in ('H_SRC', 'H_EXC', 'H_OUT')}
    vals = list(src.values())
    if any(v in ('SUPPORTED', 'CONDITIONAL') for v in vals):
        lab = 'SUPPORTED'
    elif all(v == 'NOT_SUPPORTED' for v in vals):
        lab = 'NOT_SUPPORTED'
    elif all(v == 'NOT_RUN' for v in vals):
        lab = 'NOT_RUN'
    elif 'INCONCLUSIVE' in vals:
        lab = 'INCONCLUSIVE'
    else:
        lab = 'NOT_EVALUABLE'
    out['source_output_capacity'] = dict(src, label=lab, observation=', '.join(f'{h} {v}' for h, v in src.items()),
                                         observable='Stage C (H_SRC, H_EXC) and Stage D (H_OUT)')
    return out


def sha_check(root):
    f = Path(root) / 'wl119a_sha256.txt'
    if not f.exists():
        return None
    base = (Path(root) / 'wl119a').resolve()
    bad = 0; n = 0
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        h, p = line.split(None, 1)
        q = base / p.strip()
        n += 1
        if not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest() != h:
            bad += 1
    return {'files': n, 'changed_or_missing': bad, 'ok': bool(bad == 0 and n > 0)}


def with_flags(why, flags):
    """A why text with the Stage E control flags appended ('[flags: ...]'; the flags alone when there is no why)."""
    if not flags:
        return why
    return f'{why + " " if why else ""}[flags: {"; ".join(flags)}]'


def main(root):
    root = Path(root)
    A = jload(root / 'A' / 'stageA.json'); B = jload(root / 'B' / 'stageB.json'); C = jload(root / 'C' / 'stageC.json')
    D = jload(root / 'D' / 'stageD.json'); E = jload(root / 'E' / 'stageE.json'); S0 = jload(root / 'stage0.json')
    stops = {s: stopped(root, s) for s in ('C', 'D', 'E', 'G')}
    if stops.get('E'):
        E = None                      # final() never runs when Stage E stops: a stageE.json present then is stale and is not used
    scale = dev_scale(root)
    V = {'protocol': 'd01b', 'scale': scale, 'stops': {k: v for k, v in stops.items() if v}}
    integ = integrity_state(A, scale)
    drops = dropped_fvs(A, B, integ)
    null = null_part(D, E)
    V['H_OWN'] = h_own(A, D, drops, null)
    cd = (C or {}).get('decisions', {})
    tr = ((C or {}).get('C3_floor') or {}).get('family_transfer_E1_fields') or {}
    u = tr.get('unconstrained') or {}
    scope = {'text': H_SRC_SCOPE, 'E1_transfer_bin': u.get('bin'), 'E1_transfer_bin_ci95': u.get('bin_ci95'),
             'E1_energy_share_in_never_lit_inputs': tr.get('E1_energy_share_in_inputs_never_lit_by_dictionary')}
    V['H_SRC'] = {'label': cd.get('H_SRC', 'NOT_RUN'), 'rule': 'protocol stage_C.decisions_text.H_SRC', 'why': cd.get('H_SRC_why'),
                  'scope': scope, 'collision_states': (cd.get('H_SRC_inputs') or {}).get('collision_states')}
    V['H_EXC'] = {'label': cd.get('H_EXC', 'NOT_RUN'), 'rule': 'protocol stage_C.decisions_text.H_EXC', 'why': cd.get('H_EXC_why')}
    if D is None:
        V['H_OUT'] = {'label': 'NOT_RUN', 'rule': 'protocol stage_D.H_OUT'}
    else:
        hw = D.get('H_OUT_why') or {}
        sel = D.get('selection') or {}
        V['H_OUT'] = {'label': D.get('H_OUT') if D.get('contract_ok') else 'NOT_EVALUABLE', 'rule': 'protocol stage_D.H_OUT',
                      'why': hw.get('text') or (None if D.get('contract_ok') else f'Stage D not interpretable: {D.get("contract_fail_reason")}'),
                      'why_detail': ({k: hw.get(k) for k in ('inadequate', 'not_evaluable', 'precision_limited', 'candidates_not_inadequate',
                                                             'selection_blocked_by', 'selection_blocked_by_not_evaluable')} if hw else None),
                      'selected': (sel.get('candidate') or {}).get('name'), 'tried': sel.get('tried'), 'last_validated': sel.get('last_validated'),
                      'validation': D.get('validation'), 'contract_fail_reason': D.get('contract_fail_reason')}
    repro, opq = reproduction_state(E, scale), opaque_state(E)
    eflags = [f for f in (repro.get('flag'), opq.get('flag')) if f]
    if stops.get('E'):
        V['H_FAC'] = {'label': 'NOT_EVALUABLE', 'why': f'Stage E stopped ({stops["E"]})', 'rule': 'protocol stage_E.H_FAC'}
        V['H_OPT'] = {'label': 'NOT_EVALUABLE', 'why': f'Stage E stopped ({stops["E"]})', 'rule': 'protocol stage_E.H_OPT'}
    elif E is None:
        V['H_FAC'] = {'label': 'NOT_RUN', 'rule': 'protocol stage_E.H_FAC'}; V['H_OPT'] = {'label': 'NOT_RUN', 'rule': 'protocol stage_E.H_OPT'}
    else:
        V['H_FAC'] = {'label': E.get('H_FAC', 'NOT_RUN'), 'why': with_flags(E.get('H_FAC_why'), eflags),
                      'rule': E.get('H_FAC_rule') or 'protocol stage_E.H_FAC', 'output_contract': E.get('output_contract'),
                      'inputs': E.get('H_FAC_inputs'), 'flags': eflags}
        V['H_OPT'] = {'label': E.get('H_OPT', 'NOT_RUN'), 'why': with_flags(E.get('H_OPT_why'), eflags),
                      'rule': E.get('H_OPT_rule') or 'protocol stage_E.H_OPT', 'per_arm': E.get('H_OPT_per_arm'),
                      'other_arms': E.get('H_OPT_other_arms'), 'inputs': E.get('H_OPT_inputs'), 'flags': eflags}
    V['Q1_ownership'] = dict(V['H_OWN'], by_path=q1_by_path(V['H_OWN']))
    V['Q2_null'] = q2(A, D, null, integ)
    V['Q3_source_vs_excursion'] = {'label': V['H_SRC']['label'], 'rule': RULE_Q3, 'H_SRC': V['H_SRC']['label'], 'H_EXC': V['H_EXC']['label'],
                                   'C1_qualified': cd.get('C1_qualified_coarse'), 'H_SRC_why': V['H_SRC'].get('why'),
                                   'H_EXC_why': V['H_EXC'].get('why'), 'H_SRC_scope': scope}
    V['Q4_output'] = dict(V['H_OUT'], rule=RULE_Q4, H_OUT_rule=V['H_OUT'].get('rule'), attribution=q4_attribution(D),
                          heldout_replication=heldout_replication(D))
    c10 = c10_state(C)
    V['Q5_improvement'] = q5(E, stops.get('E'), eflags, c10)
    V['Q6_factorization'] = {'label': V['H_FAC']['label'], 'rule': RULE_Q6, 'H_FAC': V['H_FAC']['label'], 'H_FAC_why': V['H_FAC'].get('why'),
                             'H_OPT': V['H_OPT']['label'], 'H_OPT_why': V['H_OPT'].get('why'), 'H_OPT_per_arm': V['H_OPT'].get('per_arm'),
                             'oracle_contract_pass': (E or {}).get('oracle_contract_pass'),
                             'oracle_contract_pass_note': 'oracle input contract at the WL119A output (reported separately)',
                             'controls': {'reproduction': repro, 'opaque_preservation': opq}, 'flags': eflags}
    V['Q7_lens'] = q7(A, B, C, D, E, drops)
    V['Q8_minimum_change'] = q8(C, D, E, c10, stops.get('E'))
    ss = ((S0 or {}).get('ss0_admission') or {}).get('Ss_pass_reachable_by_one_more_doubling', {})
    V['Q9_stage_F'] = {'label': 'NOT_SUPPORTED', 'decision': 'NOT_ADMITTED', 'stage_F': 'NOT_RUN (predeclared not admitted)', 'rule': RULE_Q9,
                       'stage0_reachability': ss}
    if stops.get('E'):
        V['completion'] = f'NOT_EVALUABLE (Stage E stopped: {stops["E"]})'
    elif E is None:
        V['completion'] = 'NOT_RUN'
    else:
        ca = (E.get('completion_inputs') or {}).get('contract_arm')
        if ca and (((c10.get('per_arm') or {}).get(ca) or {}).get('ok') is False):
            eflags = list(eflags) + [f'{ca}: {LINEARITY_FLAG} (C.10)']
        V['completion'] = E.get('completion', 'NOT_RUN') + (f'; flags: {"; ".join(eflags)}' if eflags else '')
    V['completion_flags'] = eflags
    V['completion_rule'] = RULE_COMPLETION
    V['failure_categories'] = failure_categories(A, D, V, drops)
    V['wl119a_integrity'] = integ
    V['C10_operator_checks'] = c10
    V['stop_table'] = dict(STOP_TABLE)
    fail = lambda s: {'FAIL': True, 'PASS': False}.get(s)
    V['stop_table_applied'] = {'C1_qualification_fail': (not cd.get('C1_qualified_coarse')) if C else None,
                               'lens_reference_unqualified': (not B.get('lens_references_qualified')) if B else None,
                               'lens_gates_fail': (not (A.get('lens_gates') or {}).get('all_ok')) if A else None,
                               'D_contract_fail': (not D.get('contract_ok')) if D else None,
                               'E_stop': bool(stops.get('E')),
                               'wl119a_integrity_fail': fail(integ['state']),
                               'E_reproduction_fail': fail(repro['state']),
                               'E_opaque_preservation_fail': fail(opq['state']),
                               'C10_operator_check_fail': fail(c10['state'])}
    V['stop_details'] = {'D_contract_fail_reason': (D or {}).get('contract_fail_reason'), 'E_stop': stops.get('E'),
                         'wl119a_integrity': integ['state'], 'wl119a_integrity_dropped': integ['dropped'],
                         'E_reproduction': repro['state'], 'E_opaque_preservation': opq['state'], 'C10_failed_arms': c10['failed_arms']}
    V['wl119a_inputs_unchanged'] = sha_check(root)
    V['wl119a_verdicts'] = 'retained unchanged; every WL119B number is a new labelled regime'
    tmp = root / 'verdicts.json.tmp'; tmp.write_text(json.dumps(V, indent=1, default=float)); os.replace(tmp, root / 'verdicts.json')
    print(json.dumps({k: (v.get('label') if isinstance(v, dict) and 'label' in v else v) for k, v in V.items()
                      if k in ('H_OWN', 'H_SRC', 'H_EXC', 'H_OUT', 'H_FAC', 'H_OPT', 'completion')}, default=float), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
