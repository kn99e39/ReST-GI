# WL119B pre-freeze fix round 2 (from the devchain2 review) — decisions and file ownership

Source of every finding (evidence, reviewer fix, verifier fix assessment): `review_dev2.json` in this scratchpad
(list of stages; `review.findings[*]` and `verify.results[*]`, matched by `id`). Minor-finding digest: `review_dev2_minors.md`.
Code: `c:/Projects/ReST-GI/.claude/worktrees/d01/experiments/ecro_d01b/` (imports `../ecro_d01/`). Protocol generator:
`make_protocol_b.py` in this scratchpad (frozen rule texts; must agree with the code).

General rules for every group
- Edit ONLY the files your group owns (below). Other groups edit other files in parallel.
- Keep every existing output key that other code reads; when renaming, keep the old key as an alias.
- Docstrings / rule texts in the edited module must describe the new behaviour exactly.
- No change to sample budgets, seeds of existing jobs, estimators or thresholds unless this spec says so.
- Python files: LF line endings, lines <= 160 characters where practical, no new dependencies.
- Run `python -m py_compile` on every edited file. Do not run anything on LabServer69.
- Report: files changed, each change mapped to its finding id, anything you could not do and why.

## G6 — Stage A / B analysis (owner of analyzeA_b.py, analyzeB_b.py)
1. AB1 / V4 (major): zero-signal ROIs. In `analyzeA_b.fv_metrics`, an ROI that has no signal in this fixture must not make
   `references_qualified` False. Use the class-map criterion: for a fixture whose ROIs come from another fixture (`ROI_SOURCE`, e.g.
   LZ_P uses LZ's masks), intersect each ROI with the pixels that are not occluder/plate in the fixture's own masks (cls != -1); record
   the pixel counts before / after in the ROI row; an ROI that becomes empty (or < the existing minimum pixel count) is skipped with
   `R['rois_skipped'][roi] = reason`. Additionally guard: an ROI whose path-reference mean and Q mean are both exactly 0 is skipped with
   reason 'P = Q = 0 (no signal in this fixture)'. `summary.references_qualified` uses applicable ROIs only. Check that every consumer
   of `rois` (also verdicts_d01b.py c3_rows / H_OWN, lens gates, through_focal) still finds the ROIs it needs (through_focal must be
   unchanged for LZ / LZ_P: same lens pixels).
2. AB9 (major): Stage B secondary illumination. For N read `rois['LZ:' + roi]` (output key stays `roi`). Also report the R1 HIGH
   radiance (share x Q ROI mean, or the HIGH ROI mean if stored) beside the share for every fixture.
3. AB6 (minor): camera-check photon-variance constant: the median of 3-dof per-block ratios is biased low; divide the median by the
   chi-square(3)/3 median (0.78701) or use the mean; record the method in the output.
4. AB7 (minor): LOW-burden block statistics: exclude zero-signal blocks (both totals 0) from medians / ratios; no division by ~1e-30.
5. AB8 (minor): read the finding; apply the verifier's fix if it is local to analyzeA_b.py, else report.

## G7 — Stage C collisions and decisions (owner of infofloor_b.py, analyzeC_b.py, stageC_b.py)
1. C-02 (major) — DECISION: a collision shows information loss only if the response difference exceeds what an information-preserving
   nonnegative linear map could produce from the allowed encoding difference (for F = T s with T >= 0 and a nonnegative functional g,
   |g.F(a-b)| / (g.F(a+b)/2) <= max_i |s_a,i - s_b,i| / ((s_a,i + s_b,i)/2), plus the absolute slack). Rules:
   - LP candidate iff status 0 and |functional_rel_diff (pruned LP)| >= eps_LP + fmin(kind) (eps_LP = the LP level = eps / 2;
     fmin = functional_min 0.10 for 'cell', patch_exitance_min 0.05 for 'patch').
   - Verified iff (i) the existing encoding test (every active cell within eps x lvl + ea + s_sig x se_s), and
     (ii) |rel| - sig x se_rel >= eps + fmin(kind) (eps = the verification level of that eps level; sig = 3).
   - Record with every LP result and every verification: eps_LP, eps, fmin, the propagation bound used, the margin.
2. C-01 (major): verification subset = ALL LP candidates (rule above) of an eps level, ranked by margin (|rel_LP| - eps_LP - fmin) /
   fmin, capped at 4 per eps level for 'sph' and 2 for 'lens'; write them to `res['top_<eps>']` (same key, plan_b.py measures every
   entry of that list — plan_b.py is edited by the coordinator, not by you). Record per eps level: n_LP_ok, n_candidates, n_measured
   (= min(n_candidates, cap)), cap_truncated, and a state: 'no LP result reaches materiality' / 'candidates measured, none verified' /
   'verified'. Dense-LP results far above the bound that the pruned LP drops (C-04) are recorded as such (count + max).
3. H_SRC decision (analyzeC_b.py): SUPPORTED iff a collision verifies at 's16_precision' and the C.3 floor CI lower bound > tol (as
   now); NOT_SUPPORTED iff the floor CI upper bound <= tol and, at every eps level, the state is 'no LP result reaches materiality' or
   'candidates measured, none verified' (a cap-truncated level counts as measured: the top candidates by margin did not verify; record
   the truncation); else INCONCLUSIVE. Record the per-level states in decisions (`H_SRC_inputs`). Also keep `verified_collision_*`.
4. C-05 (minor): enforce the support cap (<= 8 lights per side, centres >= 0.4 m apart) after the union re-solve, or mark violating
   results status 'support_cap_violated' (not candidates).
5. C-10 (minor): rename the misleading keys (information_sufficient_encoding / S2_information_encoding -> cell_uniform_sufficient_encoding
   / S2_cell_uniform_encoding) and keep the old keys as aliases.
6. C-08 (minor): R2o 'binning floor' docstring / note: the state-ray quadrature does not cancel for peaked radiance; describe it as the
   first-event gather floor (binning + quadrature), keep both keys.
7. C-14 (minor): the legacy job_srcan / job_collide in stageC_b.py must not write the live output names: make them raise a clear error
   ('superseded by srcan_b.py / infofloor_b.py') or remove them from the dispatcher; check nothing calls them (plan_b.py, chain_b.sh).
8. C-06 / C-12 / C-13 (minor): no code change; add one sentence each to the relevant docstring (the q90 null uses single-difference
   variances and is not used when q90 <= 0.05; the nonneg floor's noise term is the unconstrained decoders'; the EXC reproduction margin).

## G8 — Stage D (owner of analyzeD_b.py, stageD_b.py, stats_b.py)
1. D1 / V6 (major) — DECISION (statistical validity): the n_eff >= 20 support gate applies to block-bootstrap SEs only (their validity
   rests on block independence). A launch-jackknife SE (>= 2 launches per seed, >= MIN_FULL full blocks) does not depend on n_eff,
   which is then reported. Reference implementation: `patch_neff.py` in this scratchpad (stats_b.support_gate; analyzeD verdict).
   Apply the stats_b.py and analyzeD_b.py parts (NOT the verdicts_d01b.py part: G10 owns that file). Update the docstrings
   (stats_b conventions, analyzeD header lines 15-17, RULES_D texts).
2. D3 (major) — DECISION: implement a selection-independent, descriptive held-out replication of the table attribution
   (synthesis #8(g)): held-out C2 configurations l128 and l129 (c2_cfg), views V0 and ZC (view_cam), camera seeds k = 0, 1, budget
   B['dval_spp'] (512): new job `stageD_b.py ROOT hoattr LI VIEW K SPP` -> `D/hoattr_l{li}_{view}_s{k}.npz`, a readout pass
   (readout_pass) reading four tables on the same paths: WL119A coarse (C2_S lt file, 'f'[li % 8], level 1) replicas r0 / r1 and WL119A
   SPR (C2s_S lt file, 'f'[li % 8], level 4) replicas r0 / r1 (the tables include the room rows; check the row layout against
   c2_oracle / job_gtablecfg / the tracer's table spec and the cfg_C2s_S_l<li>.json layout). New seed kind 'hoattr' (base 46) so these
   camera passes are independent of the dval passes. Store the same arrays as job_dval (launch blocks, readouts by class, masks).
   In analyzeD_b.py add `heldout_attribution(root)`: per view (V0: receiver_minus_caustic, ZC: floor_caustic, as validate()), per light
   and pooled over the two lights, the debiased metric (table replica k on seed k, launch jackknife + table-replica variance with the
   replica-mean terms exactly as validate) of coarse vs camera class-2 HIGH and of SPR vs camera class-2 HIGH, their three-state labels
   (descriptive) and the coarse - SPR difference; call it from main() in BOTH modes (select and validate) and store
   `out['heldout_attribution']` (missing files -> {'state': 'NOT_RUN'}). Factor the shared per-light metric code out of validate() so
   both use one helper. The coordinator adds the plan stage and the chain line.
3. D4 (minor): H_OUT records `H_OUT_why` (which candidates are INADEQUATE where; which gated ROIs are NOT_EVALUABLE / PRECISION_LIMITED
   and for which candidates); rule unchanged.
4. D6 (minor): contract ROIs that are missing are recorded (`contract_missing`) and make contract_ok False only if a sphere gated
   view's contract ROI is missing; validate() records skipped lights / ROIs with reasons.
5. D10 (minor): gtablecfg seed collision: use seed_of('gtable', zlib.crc32(f'{li}|{level}|{m}'.encode()), rep) (no collisions);
   document. (The probe pilot did not use gtablecfg seeds of the primary candidates except l128 L4 m4; that is fine.)
6. D11 (minor): after the validation attempts end without an ADEQUATE candidate, selection.candidate = None, with
   selection.last_validated = the last tried name; summary 'selected' = None in that case; keep 'tried'.
7. D12 (minor): the STOP_D message (written by chain_b.sh from stageD.json) — add `contract_fail_reason` to stageD.json naming the
   failing component(s) (v_pt contract ROI(s) / table semantics view(s)); the coordinator updates the chain message.
8. D14 (minor): add to the Q4-relevant view block outputs what verdicts needs for the readout-contract and noise rows: per gated ROI
   the v_pt contract result and the SE components (se_camera, se_table) of the decisive candidate rows (they exist in jk output; make
   sure they are carried into the per-candidate rows).
9. D2 / V7: no code change (a pilot at non-primary seeds measures S_VCS / S_VCC / LZ_V0 evaluability).

## G9 — Stage E (owner of analyzeE_b.py; fit_b.py only if strictly needed)
1. E-02 (major) — continuation: an arm proceeds to the next rung whenever any region is UNDECIDED and its last rung < 80k, whatever the
   other regions' classes; every region is classified at the arm's last rung (a FAIL at 40k is not sticky); arm status from the
   last-rung region classes (PASS iff all PASS; FAIL_capacity iff a region is FAIL_capacity; else FAIL_generalization iff a region is;
   else INCONCLUSIVE at the cap / UNDECIDED below it). Triggers (orcF, orcFG / fullG, excg / orcg, orcXs) read the last-rung region
   classes. Keep the 12-step chain cap in mind (max depth stays <= 9).
2. E-01 / V1 (major) — H_OPT on the arms that carry WL119A's observed failure: S:full, and S:exc when it fails at 20k. Per arm, over
   the regions failing at 20k: SUPPORTED iff every such region PASSes at a later rung; NOT_SUPPORTED iff a failing region is
   FAIL_capacity at the last rung (converged); INCONCLUSIVE otherwise (incl. undecided at the cap); arm passing at 20k -> not
   informative (reported). Overall: INCONCLUSIVE whenever S:full is INCONCLUSIVE / UNDECIDED / pending; SUPPORTED iff the decided arms
   are all SUPPORTED; NOT_SUPPORTED iff all NOT_SUPPORTED; split -> CONDITIONAL naming the arms. Report the other arms' per-arm labels
   descriptively (`H_OPT_other_arms`). Write `H_OPT_why` and `H_OPT_rule`.
3. E-03 (minor, PLAUSIBLE): attribution rows carry both arms' region class at the common rung and `converged_pair` (both decided at
   that rung, or both at the 80k cap); 'attributed' stays the statistic, add `attributed_converged` = attributed and converged_pair.
4. V2 (major): completion and H_FAC why list every open confound: when the completion is not 'primarily contracts' and the output is
   not validated ADEQUATE (out_ok False), append "; output contract unresolved (H_OUT <label from D/stageD.json>, no validated ADEQUATE
   candidate, E' NOT_RUN)"; in the S0-INCONCLUSIVE branch also name orc1a's status; replace the word 'optimization-limited' for
   undecided regions by 'not converged (training ratio < 0.90 on a seed)' or 'near threshold (converged within delta)' as applicable;
   at the cap use 'undecided at the 80k cap (...)'. H_OPT is referenced by its label, not as '(H_OPT)'.
5. V3 / E-13 (major): provide the Q5 inputs: per region in REPORT_REGIONS, paired(full -> orc1a) and paired(full -> a) for each
   deployable arm a that ran (full, exc1a, x1a, fine1a), at the common rung, with converged_pair; also the training-error deltas
   (descriptive). Store as `out['Q5_contrasts']`. 'substantial' must require 'attributed' everywhere it is reported.
6. E-14 (minor): record why each conditional arm did not run (trigger value); compute q90 over both seeds (or report both).
7. E-16 (minor): read the development scale from ROOT/SCALE (fallback: env D01B_LADDER_SCALE), not only from the environment.
8. Keep `H_FAC` rules (synthesis #2b) as they are, except reading last-rung region classes (E-02).

## G10 — verdicts, tests, protocol (owner of verdicts_d01b.py, test_verdicts_b.py, scratchpad make_protocol_b.py) — runs after G6-G9
1. D1: use stats_b.support_gate in null_part and mat_label (patch_neff.py verdicts part).
2. V3 (major) Q5 — frozen rule from the G9 `Q5_contrasts`: primary contrast full -> orc1a (adequate source information, oracle):
   SUPPORTED iff attributed AND substantial in a region where S0 does not PASS at its last rung; NOT_SUPPORTED iff in every region where
   S0 does not PASS the CI upper bound of the improvement is below the substantial threshold; else INCONCLUSIVE (NOT_EVALUABLE if orc1a
   did not run / C.1 not qualified). A separate deployable label with the same rule over the deployable arms (best region evidence).
   Report per region, with converged_pair; 'substantial' requires 'attributed'.
3. V5 (major): add per_rule 'R1_suitable_repeated_F4c': R1 class-3 three-state over the kept ROIs whose F4c share passes its gate
   (through_focal of LZ_VTL / LZ_P_VTL); NOT_EVALUABLE when none is kept. Name it in the H_OWN why and in Q1. Do NOT decouple the
   VTL rows from Stage B (keep the protocol's drop rule).
4. V8 (major): Q8 lists a source encoding as part of the minimum change only if its Stage E arm (fine1a / x1a) PASSes; otherwise
   'not demonstrated' with the Stage C cell-uniform selection reported descriptively (encoding, n_in vs 2048, H_SRC / H_EXC labels).
5. V9 / AB3 (major): consequences, surfaced in verdicts.json and stop_table_applied: WL119A integrity fail on a WL119A fixture-view ->
   that view is dropped from H_OWN (reason recorded); Stage E reproduction fail -> H_FAC, H_OPT and the completion carry
   'WL119A S0 not reproduced' (labels unchanged but flagged; Q6 shows it); C.10 linearity / nonnegativity fail -> the x1a / fine1a rows
   carry 'operator linearity check failed' and Q8 cannot list them. Also surface opaque_preservation.
6. V11 / D15 (minor): Q4 table semantics label 'immaterial' only on an evaluable ROI (support gate consistent with D1).
7. V12 / D14 (minor): Q4 rows for 'R1 event-2 readout contract' (v_pt contract per gated ROI) and 'Monte Carlo table and camera noise'
   (se_camera / se_table of the decisive rows), plus 'held-out replication' (G8 heldout_attribution, descriptive).
8. V13 / V14 / V15 / V16 / V17 (minor): labels from the allowed set (SUPPORTED / CONDITIONAL / NOT_SUPPORTED / INCONCLUSIVE /
   NOT_EVALUABLE / NOT_RUN) on every answer; stop-table keys equal between protocol and code; lens stop-table consequence fully
   applied; Q2 answers 'can null interfaces preserve null semantics' (R1n by definition + R1 audit); H_OWN CONDITIONAL names the null
   criterion state and identity_ok; H_SRC carries its scope (dictionary-family / s_conv encodings; not E1-type fields).
9. E-01: H_OPT row with why / rule from stageE (G9 keys).
10. Protocol texts (make_protocol_b.py): update every rule text changed by G6-G10 (H_OWN incl. F4c label and null criterion, Q2, Q4,
    Q5 (new row), Q8, H_SRC / collision rules (C-01/C-02), H_OPT, E ladder continuation, completion, stop table, support gate,
    held-out replication, consequences of integrity / reproduction / linearity). Read the G6-G9 code to get the exact rules.
11. Tests (test_verdicts_b.py): add cases for H_OPT (S0 INCONCLUSIVE + exc FAIL_capacity -> INCONCLUSIVE; S0 FAIL at 20k then PASS ->
    SUPPORTED; split -> CONDITIONAL), Q5 (SUPPORTED / NOT_SUPPORTED / INCONCLUSIVE), R1_suitable_repeated_F4c, Q8 encoding rule,
    integrity / reproduction consequences, support_gate. All tests must pass (`python test_verdicts_b.py`).
