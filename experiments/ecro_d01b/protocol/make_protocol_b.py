"""Generate experiments/ecro_d01b/protocol/d01b.json from the code constants (run on LabServer69 in the repo_dev tree, where torch /
mitsuba import). The protocol's numeric rules and, wherever a module holds them, its rule texts are read from the modules that apply
them (analyzeA_b.TOL, analyzeC_b.RULES / H_SRC_RULE / VERIFY_RULE / LEVEL_STATES_RULE / R2O_NOTE, infofloor_b.CANDIDATE_RULE /
SUPPORT_RULE, analyzeD_b.RULES_D, analyzeE_b.RULE_TEXTS, verdicts_d01b.VERDICT_MAPPING incl. STOP_TABLE and CONSEQUENCES), so the
frozen text and the code agree."""
import json, os, sys, hashlib, time
from pathlib import Path

HERE = Path(sys.argv[1]).resolve()          # experiments/ecro_d01b
OUT = Path(sys.argv[2])
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
os.environ.setdefault('D01_VARIANT', 'cuda_ad_rgb')
import common_d01 as C
import common_b as CB
import lens_b as LB
import plan_b as PB
import stats_b as ST
import analyzeA_b as AA
import analyzeB_b as AB
import analyzeC_b as AC
import analyzeD_b as AD
import analyzeE_b as AE
import srcan_b as SA
import f2_b as F2
import infofloor_b as IF
import stageD_b as SD
import fit_b as FB
import verdicts_d01b as VD

code_files = sorted(p for p in HERE.glob('*.py')) + sorted(HERE.glob('*.sh'))
P = {
 'batch': {'id': 'WL119B', 'research_id': 'D01B', 'class': 'suffix batch of WL119 (XDT) / WL119A (D01): dependent evidence-gap follow-up under preserved architectural contracts',
           'title': 'Dielectric Transport Contract and Information Sufficiency', 'lineage': 'XDT (WL119) -> D01 (WL119A) -> WL119B',
           'completion_question': "Is ECRO's current dielectric limitation primarily caused by its transport information and ownership contracts, or does an intrinsic factorization limitation remain after those contracts are adequate?",
           'hypotheses': ['H_OWN', 'H_SRC', 'H_EXC', 'H_OUT', 'H_FAC', 'H_OPT'], 'labels': list(VD.LABELS)},
 'identifiers': {'protocol': 'd01b', 'experiment_dir': 'experiments/ecro_d01b', 'worklog': 'docs/worklogs/119B_WORKLOG_DIELECTRIC_TRANSPORT_CONTRACT_AND_INFORMATION_SUFFICIENCY.md',
                 'evaluation': 'evaluation/119B/'},
 'branch': {'name': 'ecro_dielectric', 'worktree': '.claude/worktrees/d01', 'main_untouched': True, 'no_merge': True, 'no_push_unless_asked': True},
 'execution': {'machine': 'LabServer69 (RTX 3090 24 GB, 16 cores); owner instruction: use server 69', 'run_root': '~/rest_d01b/primary',
               'wl119a_root': 'ROOT/wl119a -> ~/rest_d01/primary (read-only; sha256 list recorded at chain start, verified by verdicts_d01b.py)',
               'chain': 'experiments/ecro_d01b/chain_b.sh ROOT (one detached, resumable chain; job outputs atomic and skipped when present)',
               'runner': 'jobs_b.py (N concurrent processes, one retry)', 'markers': 'ALLDONE / FAILED / STOP_<stage>',
               'scale': 'ROOT/SCALE (written on the first start; 1 = the frozen budgets; development roots only use SCALE > 1, never evidence)',
               'software': 'mitsuba 3.5.1 cuda_ad_rgb, drjit 0.4.6, torch 2.3.1, numpy 1.26.4, scipy 1.14.1'},
 'invariants': {
     'wl119a_verdicts': 'retained unchanged; every WL119B number is a new labelled regime (view, ROI, class, budget, state, rule); no WL119B result replaces a WL119A verdict for the same estimand; no existing gate relaxed',
     'architecture_contract': 'Architecture.md: K owns entry-to-first-exit transport (transmission, internal reflection); C owns free space; object identity must not merge air transport into K. Used as framing, not as a rule deciding outcomes.',
     'do_nots': ['no explicit path tracing replaces learned HIGH', 'no shift of transport into LOW to pass', 'oracle inputs (F1_exact, F2o, R2o) are diagnostic, never deployable',
                 'EXC-family arms diagnostic unless the locality necessity holds and E3e fails', 'rank fixed; output resolution changes only in Stage D candidates',
                 'no exhaustive oracle construction', 'no tuning on held-out lights', 'no adoption of R1 / R1x / R1n / Rdt or a successor partition', 'main untouched; no merge',
                 'no interference with other workloads', 'a representation-class change or a substantial new training commitment -> owner decision (E\', G marker)']},
 'seeds': {'wl119a_reproductions': 'WL119A fixture-views re-rendered with the WL119A dec seeds (integrity)', 'wl119b_base': 1191000000,
           'dictionary_rng': {'sphere': 1190601, 'lens': 1190602}, 'lens_c2_rng': 1190603, 'srcan': SA.SEED, 'f2': F2.SEED,
           'stage_D': ('stageD_b.seed_of: 1191000000 + base(kind) x 1e6 + (key % 997) x 1000 + replica / camera seed index; kinds table 41, '
                       'gtable 42, probe 43 (probe views, dval, ecam), null 44, probe_rng 45, hoattr 46 (the held-out replication camera passes, key '
                       '2 li + view index: independent of every dval / ecam pass); candidate tables (gtablecfg) keyed by gtablecfg_key(li, level, '
                       'm) = 100 + 9 (li - 128) + 3 i_level + i_m (levels 1, 4, 8; m 1, 4, 16), unique for the held-out lights 128-159 (asserted at '
                       'import; pre-freeze correction D10)')},
 'statistics': {'scalar': 'RGB sum per pixel', 'roi_se': 'launch-level jackknife (per-launch ROI sums; 32-spp launches); references: pass jackknife (4 passes new FVs; 2 halves WL119A)',
                'block_se': ('block metrics (every Stage D contrast, candidate verdict, the selection margin, validation, the held-out replication, the '
                             'v_pt contract, the table-semantics check and the null readout; the Stage A lens gates): delete-one-launch jackknife over the '
                             'launches of both seeds on the per-launch 8 x 8 block sums of the blocks entirely inside the ROI (64 pixels), seed-0 x seed-1 '
                             'products (a contrast e = a - b - c + d as X = a - b - c + 2d against H = d), plus the table-replica variance where actual '
                             'tables are read (from the r0 - r1 readout difference on the same launches; the other seed\'s term at the replica mean); SE '
                             'components se_camera (launch jackknife) and se_table (table replicas; None without actual tables) are recorded; n_eff from '
                             'the same blocks; the masked-pixel block bootstrap is reported as se_bootstrap and is the primary SE only below 20 full blocks '
                             'or with < 2 launches on a seed (the Stage A lens gates also without per-launch blocks of the rule or with unequal launch '
                             'counts of the two renders; se_kind names it); a difference of two comparisons on the same camera launches (held-out coarse '
                             '- SPR) uses the paired launch jackknife plus both table-replica variances'),
                'block_metric': 'WL119A debiased block metric eps = sqrt(max(sum w (x1-h1)(x2-h2), 0) / sum w h1 h2)', 'n_eff_min': ST.N_EFF_MIN,
                'min_full_blocks': ST.MIN_FULL_BLOCKS,
                'three_state': VD.RULE_PER_ROI,
                'support_gate': VD.RULE_SUPPORT_GATE,
                'field_metrics': 'pooled over lights (sum numerators / sum denominators), bootstrap-over-lights 95 % CI, per-light q10 / q50 / q90',
                'debiasing': 'every Monte-Carlo predictor of Stage C computed twice with independent random numbers where it enters a debiased metric (sets A / B, measure replicas A / B)'},
 'stage_0': {'what': 'Re-analysis of existing WL119A data before the freeze (no new evidence): class-2 error by ROI, caustic-row share, Ss0 admission reachability, group-0 state mismatch',
             'file': 'protocol/stage0.json', 'sha256': hashlib.sha256((HERE / 'protocol' / 'stage0.json').read_bytes()).hexdigest()},
 'stage_A': {'rules': AA.TOL, 'rules_text': {
                 'identity': 'per rule, family partition and family x rule: max pixel |sum - total| / image mean <= 1e-5',
                 'wl119a_integrity': ('per WL119A bucket |delta| <= 1e-4 x ROI total and >= 99.9 % of pixels within 1e-5 of their total (the WL119A '
                                      'fixture-views re-rendered with the WL119A dec seeds); consequence (verdict_mapping consequences.wl119a_integrity): '
                                      'at SCALE 1 a failing fixture-view is dropped from the ownership labels and its transitive WL119A claims are not '
                                      'made; at SCALE > 1 NOT_EVALUABLE (development)'),
                 'roi_applicability': ('ROIs with < 64 pixels skipped; class-map criterion: an ROI taken from another fixture\'s class map (ROI_SOURCE; '
                                       'N\'s LZ: ROIs) is intersected with the pixels that are not occluder / plate / miss (cls != -1) in the '
                                       'fixture-view\'s own class map; < 64 such pixels -> skipped (no signal in this fixture); counts before / after '
                                       'recorded (npix_roi_source, npix); an ROI whose path-reference mean and Q mean are both exactly 0 is skipped; '
                                       'skipped ROIs (rois_skipped, with reasons) take no part in Q_qualified / references_qualified, the address '
                                       'rows or any other per-ROI row of fv_metrics (a LOW-burden row of such an ROI has no_signal True, None '
                                       'statistics and no economic flag); ROI means normalised by the visible pixel count (sums over the ROI-source pixels, identical for Q and the '
                                       'references)'),
                 'Q_vs_P': '|Q - P| <= 0.01 P + 3 sqrt(SE_Q^2 + SE_P^2)', 'path_vs_ptracer': '|T - P| <= 0.03 P + 2 sigma',
                 'reference_qualified': ('path noise <= 1 % and (path / ptracer agree, or Q agrees where the ptracer is structurally NA (ROIs '
                                         'object / through_focal / through_annulus of a smooth-dielectric fixture: object kind diel, match or diel105) '
                                         'or not run)'),
                 'address': ('class-3 share of HIGH <= 0.001 per rule and ROI; undefined (NaN -> NOT_EVALUABLE) when the ROI has no HIGH '
                             'radiance'),
                 'null_invariance': '|delta LOW share| <= max(0.003, 2 SE) per rule and ROI; total |rel| <= 0.005 + 2 SE',
                 'lens_gates': ('through-lens HIGH change LZ vs LZ_M >= 0.03 with SE <= 1/3; edit response LZ -> LZ_moved >= 0.03 with SE <= 1/3 (SE: '
                                'launch jackknife over the R1 HIGH REACH e3 + UNREACH e3 per-launch block sums of the four renders fa / fb x s0 / s1, '
                                'full ROI blocks; block bootstrap reported as se_bootstrap, primary below 20 full blocks, without per-launch blocks of '
                                'the rule, with unequal launch counts of fa and fb or with < 2 launches per seed); F4c share of the VTL through-lens '
                                'ROI >= 0.10 (LZ_P), >= 0.01 (LZ), relative SE <= 0.10; a failing gate makes the lens ownership evidence '
                                'NOT_EVALUABLE: every lens fixture-view is dropped from H_OWN and from the Q7 ownership row (stop table '
                                'lens_gates_fail)'),
                 'low_burden': ('deploy 1/4/16 spp x 16 replicas: ROI-mean LOW relative std (None when the ROI LOW mean is 0), 8x8 block-median '
                                'relative std on the blocks entirely inside the ROI whose LOW mean over all replicas is positive (zero-signal blocks '
                                'excluded; blocks_informative recorded), replica-bootstrap CIs (one replica draw per bootstrap iteration shared by all '
                                'rules: paired ratio CI), heavy-tail index, rays per sample; economically disfavoured iff the 16-spp block-median rel '
                                'std on the blocks informative for both the rule and R1 > 1.5 x R1 with the ratio CI excluding 1.5; ratio and flag '
                                'None when no such block exists or R1 median is 0 / undefined')},
             'rules_counted': list(AA.RULES), 'families': list(AA.FAMS), 'fixture_views': {'wl119a_V0': PB.WL_V0, 'wl119a_V1': PB.WL_V1, 'new': PB.NEW_FV, 'ptracer': PB.PTRACER_FV, 'deploy': PB.DEPLOY_FV}},
 'stage_B': {'rules': AB.TOL, 'fixtures': PB.PHOTON_FIX, 'lens': {'R_curv': LB.R_CURV, 'R_ap': LB.R_AP, 'edge': LB.EDGE, 'centre': LB.LENS_C, 'moved': LB.LENS_C_MOVED, 'ior': 1.5,
             'mesh': [LB.MESH_RINGS, LB.MESH_SEG, LB.MESH_RIM_BANDS], 'plate': [LB.PLATE_R_IN, LB.PLATE_R_OUT],
             'mesh_rule': ('mesh version 2: per cap MESH_RINGS vertex rings uniform in the polar angle theta (radial facets ~2.2 mm, the pole fan as '
                           'fine as the rest; version 1 rings were uniform in 1 - cos theta with a 21 mm pole fan) x MESH_SEG segments + MESH_RIM_BANDS '
                           'rim bands; max facet tilt against the analytic normals <= 0.3 deg on the caps (asserted in lens_b.selftest), ~0.47 deg on '
                           'the rim (half the azimuthal step); the equal-area patch layout is unchanged; the mesh version is part of the PLY file name '
                           '(no cached version-1 PLY is reused); PLYs are written to a per-process temporary name and renamed atomically')},
             'cameras': {k: CB.CAMERAS[k] for k in ('VCS', 'VCL', 'VTL', 'VCC')},
             'camera_check': ('camera check at VCL (LZ, LZ_M, LZ_moved; LZ decides the qualification): per 8 x 8 block of floor pixels entirely '
                              'inside the 1 x 1 m photon window, the camera\'s RdtA event-1 radiance (REACH + UNREACH) vs (albedo / pi) x the photon '
                              'irradiance at the pixels\' floor points (bilinear in the 5 mm cells); per-block SEs: the camera from its own launches, '
                              'the photon prediction from var = c_p x mean, c_p = mean over the blocks with a positive prediction of the per-block '
                              'replica variance (ddof 1) / replica-mean prediction (median, chi-square-corrected median and pooled ratio reported); a '
                              'block exceeds iff (|cam - pred| - 0.02 pred) / hypot(se_cam, se_pred) > 3; ok iff >= 20 blocks, |pooled relative '
                              'difference| <= 0.02 + 2 SE (launch jackknife + replica spread) and the exceedances <= the binomial 95 % quantile at 1 % '
                              'of the blocks'),
             'secondary_illumination': ('descriptive: R1 HIGH share and radiance (ROI mean, launch jackknife) on walls / ceiling at V0 for LZ, LZ_O '
                                        'and N on the same pixels (the LZ pose ROIs; N via its LZ: rows), with LZ - N, LZ_O - N, LZ - LZ_O (SEs in '
                                        'quadrature)'),
             'qualification': ('lens references qualified iff the Mitsuba photon maps agree with the independent analytic trace (LZ and LZ_moved, '
                               'every metric) and the N window power with the analytic no-lens field, and the LZ camera check at VCL passes; else '
                               'the lens physical-signal items are NOT_EVALUABLE (stop table lens_reference_unqualified)')},
 'stage_C': {'rules': AC.RULES, 'C1_rule': SA.C1_RULE, 'C1_null_sims': SA.C1_NULL_SIMS,
             'C1_q90_rule': ('the per-light q90 criterion passes iff q90 <= 0.05 or q90 <= q90_null + 0.02, where q90_null is the expected per-light '
                             'q90 of the same statistic for pure noise (zero bias by construction): independent Gaussian noises per (light, slot) at '
                             'the variances of the replica differences (chain sets 0 / 1: (FA - FB)^2 / 2; WL119A probe replicas: (fa - fb)^2 / 2), mean '
                             'over C1_NULL_SIMS = 20 simulations; q90, q90_null and the simulations are recorded; these single-difference variance '
                             'estimates inflate q90_null (by up to 3^(1/4) for Gaussian noise), and q90_null is not used when q90 <= 0.05'),
             'samples': {f'{k[0]}_L{k[1]}': v for k, v in SA.SAMPLES.items()}, 'nsets': SA.NSETS, 'ladder': SA.LADDER, 'ladder_conditional': SA.LADDER_COND,
             'selection': SA.SEL, 'n_dict_ladder': SA.N_DICT_LADDER, 'f2': {'M_chain': F2.M_CHAIN, 'M_gdir': F2.M_GDIR, 'NL_NEE': F2.NL_NEE, 'lights': 'C2 128-159 + fixture light'},
             'decisions_text': {
                 'H_SRC': AC.H_SRC_RULE + '; scope (carried by verdicts H_SRC / Q3): ' + VD.H_SRC_SCOPE,
                 'H_EXC': ('SUPPORTED iff the C.3 floor upper bound <= 0.10 while the cell-uniform predictor (chain, s_conv, W_s) lower bound > 0.10; '
                           'CONDITIONAL iff execution + measure + estimation explain >= 50 % of the EXC(s16) squared error, share = 1 - '
                           '(bin[chain|sconvA|ws] / bin[exc1|s16r0|om])^2 (pooled bin errors, the telescoping end point of the three steps; the '
                           'sequential step norms are reported descriptively only); NOT SUPPORTED iff the floor lower bound > 0.10 or the cell-uniform '
                           'predictor upper bound <= 0.10; else INCONCLUSIVE; NOT_EVALUABLE if the EXC(s16) reproduction fails or without C.1, the C.3 '
                           'floor or the cell-uniform corner'),
                 'exc_reproduction': ("the EXC(s16, Omega_frame) corner reproduces WL119A's per-light medians (bin q50 0.523 within 0.03, patch q50 "
                                      '0.206 within 0.03, flux median 1.075 within 0.01); otherwise H_EXC NOT_EVALUABLE and the x1a trigger False (reason '
                                      'recorded); the flux median divides by the chain F1_exact rather than WL119A\'s probe F1, so its distance from '
                                      '1.075 also carries the per-light difference between the two F1 estimates (C.1 measures their agreement)'),
                 'collision_eps_levels': ('eps levels: numerical 1e-6, the s_conv replica noise, and the s16-recipe precision eps16 = the spread of '
                                          'the s16 recipe over its realisations (mean over the 160 C2 lights of the S-weighted mean relative |s16_r - '
                                          's_conv mean| over r1..r3; fallback, labelled: one realisation); each LP is solved at eps_LP = eps / 2 (eps and '
                                          'eps_LP recorded) with the absolute slack eps_abs = 1e-4 x the dictionary S mean, and verified at the full eps '
                                          'with eps_abs granted'),
                 'collision_candidates': IF.CANDIDATE_RULE,
                 'collision_support': IF.SUPPORT_RULE,
                 'collision_verified': AC.VERIFY_RULE,
                 'collision_level_states': AC.LEVEL_STATES_RULE,
                 'S2_selection': ('on training lights 0-127 + dictionary only: pooled bin <= 0.10 with CI upper <= 0.10 + SE, patch <= 0.05, |flux - 1| '
                                  '<= 0.05, q90 <= 0.15, smallest input state; ties among passing encodings of the smallest n_in by lower error '
                                  '(cell-uniform encoding S2_cell_uniform_encoding, alias S2_information_encoding: conv_select bin pooled; deployable: '
                                  'max(dep1, dep2) bin pooled), then spatial before angular (-level), then k; base before conditional (conditional '
                                  'encodings only if no base encoding passes); both s_dep realisations; confirmed on the chain-set-2 halves '
                                  '(confirmed_on_set2); None without C.1. The cell-uniform encoding is an excursion-operator (H_EXC-type) quantity: '
                                  'the smallest encoding whose converged-source cell-uniform chain predictor passes, not a source-information '
                                  'statement (H_SRC rests on the C.3 floor and the collisions)'),
                 'locality_necessity': 'per-patch linear decoder floor (held-out dictionary) bin-level lower 95 % bound > 0.10',
                 'E_triggers': ('x1a iff C.1 (coarse) is qualified, the EXC(s16) reproduction holds and the measure or realisation main effect >= '
                                '0.02; fine1a iff C.1 (coarse) is qualified, a deployable encoding is selected and the selection is confirmed on chain '
                                'set 2 (confirmed_on_set2); oracle arms iff C.1 qualified'),
                 'C7_f2_rungs': ('C.7: the per-exit rungs (F2_exact, room_patch) carry 0 for exits that see light l first (light-hit mask); the '
                                 'bin-averaged rungs (bin_s, bin_E1, state_E1, state_frame) multiply by tau only (their bin averages already carry the '
                                 "light's directions as zero; masking again would count them twice); exc1 unchanged"),
                 'R2o_gather_floor': AC.R2O_NOTE + '; descriptive (named by H_FAC)',
                 'R2o_binning_floor': 'alias of R2o_gather_floor (its earlier name; the same stageC object)'}},
 'stage_D': {'tol': AD.TOL, 'class2_share_min': AD.CLASS2_SHARE_MIN, 'contract': AD.CONTRACT, 'candidates': AD.CANDS, 'candidates_conditional': AD.CANDS_COND,
             'gated_sphere_rois': AD.SPH_GATED, 'views': list(SD.VIEWS), 'rules_code': getattr(AD, 'RULES_D', None),
             'selection': ('ADEQUATE (three-state, SE <= 0.015, support gate) on every gated sphere ROI with eps + 1 SE <= 0.05; candidate order and '
                           'the next-candidate order by (state_size, max gated eps (inf if not evaluable), -level): the smallest state, then the lower '
                           'error, then spatial before angular'),
             'conditional_candidates': ('the conditional views and candidates (candidates_conditional) run only if no base candidate is ADEQUATE with '
                                        "margin on every gated ROI and contract_ok holds (need_conditional_views); a conditional candidate is scored "
                                        "against its conditional view's own pt (reference_view, reference_v_pt_contract recorded, descriptive); "
                                        "'every candidate' in H_OUT then means base + conditional"),
             'precision': ('every contrast, candidate verdict, the selection margin, validation and the held-out replication: launch jackknife '
                           '(statistics.block_se) on the blocks entirely inside the ROI; masked-pixel block bootstrap as se_bootstrap, primary only '
                           'below 20 full blocks or with < 2 launches on a seed; ADEQUATE needs SE <= 0.015 (WL119A analyzeC_d01); support gate '
                           '(statistics.support_gate): n_eff < 20 -> NOT_EVALUABLE only for a block-bootstrap SE (n_eff_gate_applied recorded)'),
             'contract_rule': ('v_pt contract per contract ROI (S_V0 receiver minus caustic, S_VCS floor caustic, S_VCC ceiling, LZ_V0 receiver): '
                               '|signed_sq| <= max(2.73 SE, 0.01^2) and |energy ratio - 1| <= 0.005 + 2.73 SE (2.73 = Bonferroni for 8 tests at 5 % '
                               'familywise; 0.01^2 materiality floor); per-ROI values recorded; any failure -> Stage D NOT_EVALUABLE; a contract ROI '
                               'that is missing (view not run, ROI absent or < 64 px, no v_pt) is recorded in contract_missing: a missing sphere '
                               'contract ROI (S_V0, S_VCS, S_VCC) fails the v_pt contract, a missing LZ_V0 receiver is recorded only; '
                               'contract_fail_reason names every failing component (v_pt contract ROI and test, missing sphere contract ROI, '
                               'table-semantics view and level; the STOP_D message); the v_pt contract is an estimator self-consistency check (probe '
                               'vs the camera on the same reads) and applies whatever the Stage B lens qualification; the conditional views\' v_pt '
                               'contracts are recorded, not part of contract_ok'),
             'table_semantics': ('per sphere view (gated ROI): v_SA[coarse, 1] vs the WL119A coarse table and v_SA[spr, 1] vs the SPR table read on the '
                                 'same paths (class-2 reads, table replica k on seed k): debiased |signed_sq| <= max(2.73 SE, 0.01^2) (SE: launch '
                                 'jackknife + table-replica variance); table_semantics_ok False on a sphere view -> contract_ok False (Stage D '
                                 'NOT_EVALUABLE); a missing or unevaluable check is recorded in table_semantics_missing and does not fail the '
                                 'contract; probe rejection budget 8 rounds x 8 tries = 64 candidate draws, exhaustion rates reported'),
             'probes': ('common random numbers across probe types: every class-2 variant (pt, S_*, A_*, Aloc, SA_*) and every class-1 variant '
                        '(pt1, S1_*) with K = 4 samples on shared lanes; S_VCS also records the class-1 room reads (SPH_C2 + ROOM_C1); the '
                        'conditional views probe pt, S_f8, A_coarse_m16 and the conditional candidates SA_f8_m1 / SA_f8_m4 / SA_coarse_m16 / '
                        'SA_spr_m16 only (SPH_C2_COND), so conditional attribution is limited to e[S_f8] and the candidate errors (no conditional '
                        'interaction term can be formed); the Q4 inputs per gated ROI (v_pt contract, SE components se_camera / se_table of the '
                        'candidate rows and of the table-semantics checks) are recorded as views[view].q4_inputs'),
             'null_readout': ('M@V0: R1 with M\'s coarse tables vs R1n with N\'s coarse tables, component (vs the own camera HIGH) and complete transport '
                              '(rule LOW + readout vs the WL119A path reference: half h0 on the seed-0 side, half h1 on the seed-1 side)'),
             'validation': ('held-out lights 128-131: candidate tables (2 replicas) read on V0 (receiver minus caustic) and the per-light caustic zoom '
                            '(common_b.zoom_camera); pooled three-state per view (SE <= 0.015, support gate; SE: launch jackknife over the table '
                            'readouts and the camera HIGH of both seeds + the table-replica variance from the r0 - r1 readout difference on the same '
                            'launches); a planned light whose dval files are missing makes that view NOT_EVALUABLE, a light whose ROI is absent or < '
                            '64 px is skipped (lights_used / lights_missing / lights_skipped recorded); a candidate validates ADEQUATE iff both '
                            'views are ADEQUATE, INADEQUATE iff one is INADEQUATE, else INCONCLUSIVE; INADEQUATE -> the next candidate ADEQUATE '
                            'with margin, once; when the attempts end without an ADEQUATE candidate, selection.candidate is None and '
                            'selection.last_validated names the last validated candidate (tried: every attempt)'),
             'heldout_attribution': AD.RULES_D['heldout_attribution'],
             'H_OUT': ('SUPPORTED iff every candidate (base + conditional when they ran) is INADEQUATE on >= 1 gated ROI; NOT SUPPORTED iff a '
                       'validated candidate is ADEQUATE; INCONCLUSIVE otherwise; NOT_EVALUABLE iff contract_ok is False (v_pt contract or '
                       'table-semantics check); H_OUT_why (descriptive) records the per-candidate gated-ROI states, the INADEQUATE / NOT_EVALUABLE / '
                       'PRECISION_LIMITED ROIs and the selection blockers')},
 'stage_E': {'rules': AE.RULES, 'rungs': AE.RUNGS, 'seeds': AE.SEEDS, 'regions': AE.REGIONS, 'report_regions': AE.REPORT_REGIONS, 'arms': AE.LABEL,
             'core': AE.CORE + AE.ORACLE_CORE, 'ladder_order': AE.LADDER_ORDER, 'deployable': sorted(AE.DEPLOYABLE),
             'recipe': 'WL119A C2: FreeFactors rank 16 / 24, Adam lr 1e-2 warmup 200 cosine to 1e-4 per budget, batch 32 of lights 0-127, held-out 128-159; per-light state',
             'equivalence_gate': ('sparse operator == WL119A dense apply_factors (full, exc; group-0 state) within 1e-5 x max |B|; fail -> E stops; the '
                                  'ladder needs at most 9 steps, so reaching the chain cap of 12 ladder steps stops E as well (ladder did not '
                                  'terminate); a Stage E stop makes H_FAC, H_OPT, Q5, Q6, Q8 and the completion NOT_EVALUABLE (stop table E_stop)'),
             'ladder_rules': AE.LADDER_RULE,
             'scale': AE.RULE_TEXTS['scale'],
             'reproduction': ('S full@g0 (the WL119A group-0 state), seed 1, 20k steps vs WL119A fit_S_full_s1: per region (all, room, glass) |e - '
                              'e_WL119A| <= max(0.005, 2 x the WL119A seed spread |e_s1 - e_s2|); consequence: verdict_mapping '
                              'consequences.E_reproduction'),
             'opaque_preservation': ("the per-light-state O control meets the WL119A pass rule (held-out all and room <= 0.05 for both seeds at its "
                                     "last rung); closeness to WL119A's O within max(0.005, 2 x the WL119A seed spread) descriptive; consequence: "
                                     'verdict_mapping consequences.E_opaque_preservation'),
             'H_FAC': AE.H_FAC_RULE,
             'completion': AE.COMPLETION_RULE,
             'attribution': AE.ATTRIBUTION_RULE,
             'Q5_contrasts': AE.Q5_RULE,
             'conditional_triggers': AE.TRIGGER_RULE,
             'camera_check': ('descriptive, verdict-free (held-out lights 128-131, V0 + caustic zoom, camera seeds 0 and 1): class-2 fit vs camera '
                              'debiased with seed 0 x seed 1; oracle floor = oracle table r0 on seed 0 x oracle r1 on seed 1; HIGH energy ratios as the '
                              'mean of the two seeds'),
             'H_OPT': AE.H_OPT_RULE,
             'E_prime': 'NOT_RUN: a different output angular resolution of the factorization is a representation change (owner decision)'},
 'stage_F': {'decision': 'NOT_ADMITTED (predeclared from existing WL119A data, Stage 0): Ss0 held-out all 0.225 / 0.215 with doubling ratio 0.93 -> one more doubling >= 0.20 vs limit 0.051; admission would require Os and Ss (SPR, no excursion operator) to PASS the WL119A rules'},
 'stage_G': {'decision': 'conditional on a decisive sphere result (a deployable arm PASS or H_FAC CONDITIONAL / SUPPORTED); new lens C2 data and lens-layout fits are a substantial new training commitment -> the chain records STOP_G (owner decision); otherwise NOT_RUN; Q7 from A-D'},
 'verdict_mapping': dict({'code': 'experiments/ecro_d01b/verdicts_d01b.py'}, **VD.VERDICT_MAPPING),
 'budgets_all': PB.B,
 'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
}
OUT.write_text(json.dumps(P, indent=1, default=lambda o: list(o) if isinstance(o, (tuple, set)) else str(o)))
print('written', OUT, len(json.dumps(P)))
