# WL120 pre-freeze adversarial review, second (4 lenses on the amended code; 16 of 32 refuted or confirmed by a refuter, the rest checked by hand) (2026-12-06)

Read-only reviewers and refuters; no measurement was made. Line numbers refer to the reviewed snapshot. Dispositions: prefreeze_notes_120.md. Refuter reasons abridged to 1,800 characters; an empty reason means no refuter ran (usage limit).

## 0 [rules/high] CONFIRMED: Lens transfer can only come out NOT_EVALUABLE (or NOT_SUPPORTED through an O failure), so Phase 1 can never be demonstrated
- file/line: experiments/ecro_oc120/verdicts120.py 311-313, 421-426 (wiring: analyze120.py 391-395, 474)
- problem: The pre-freeze amendment made the lens decision set mechanical: lens_rois = every class-2-material ROI of LZ_V0 and LZ_VCL. final() sets `_ref_ok` only for rows whose pt120_vs_cam SE is the launch jackknife (the k2 filter at analyze120.py:391-392). Every material ROI with fewer than 20 full 8x8 blocks falls back to the block bootstrap and keeps `_ref_ok = None`. lens_transfer returns NOT_EVALUABLE when any lens ROI has `ref_ok is not True` (line 421).

WL119B Stage D measured the identical fixture, camera, resolution and ROI function (evaluation/119B/stageD_output_representation_contrasts_candidates_selection_validation.json):
- LZ_V0 annulus: 401 px, 0 full blocks, class-2 share of HIGH 0.430.
- LZ_V0 floor_near: 1,391 px, 5 full blocks, share 0.154.
Both are material and both use the bootstrap.

Accepting their reference would not help. The annulus has only 9 masked blocks, so n_eff <= 9 < 20, and the D1 support gate makes every arm there NOT_EVALUABLE (WL119B: n_eff 5.8 and 17.1). Condition (i) `all_adq(rows, ks, ocq_S<l*>)` can then never hold, which gives INCONCLUSIVE at best. The NOT_SUPPORTED branch 'external-field sufficiency (lens)' is also unreachable, because it sits after the NOT_EVALUABLE return.

phase1 requires lens in {SUPPORTED, CONDITIONAL}. test_lens_transfer uses only fully qualified ROIs, so the tests do not show this.
- scenario: Primary run with ideal evidence: Stage B passes, O passes everywhere, ocq_S1 is ADEQUATE on every LZ_VCL ROI and on the large LZ_V0 ROIs. lens_rois returns 11 ROIs, including LZ_V0:annulus and LZ_V0:floor_near with `_ref_ok` None. lens_transfer then returns NOT_EVALUABLE, and phase1 gives demonstrated = False with blocker 'unresolved physical evidence (lens)', whatever the measurements show. I reproduced this with the snapshot's verdicts120.lens_transfer on rows carrying the WL119B lens ROI shares and `_ref_ok` as final() sets it. Brief question 6 (sphere and lens) cannot be answered either way through the external-field path.
- fix: Make the mechanical lens set the material ROIs that are evaluable with the launch-jackknife SE (>= 20 full blocks and >= 2 launches per seed). This is the same condition final() already applies to the O scan and to `_ref_ok`. State it in the lens_rois / lens_transfer docstrings, which become the frozen text, and add a unit test with a material bootstrap-only ROI.
- reason: I traced the code end to end in the snapshot and in ecro_d01b, and the claim holds.

1. **Which rows get a reference flag.** In analyze120.final(), lines 391-395 give `_ref_ok` a True/False value only to material rows whose `pt120_vs_cam` se_kind starts with 'launch_jackknife'. Every other row gets None.

2. **When the SE is the launch jackknife.** analyzeD_b.metric() (lines 290-298) uses the jackknife only with at least 20 full 8x8 blocks (MIN_FULL) and at least 2 launches per seed. Otherwise it falls back to 'block_bootstrap (fallback: < 20 full blocks)'.

3. **Full-block counts do not depend on the run.** Masks come from tracer_d01.masks(), which takes the first hit at pixel centres with no sampling. WL120's LZ_V0 is the same fixture 'LZ', camera 'V0', RES 256 and ROI function (common_b.rois) as WL119B. So the counts are identical to WL119B's, which I read from evaluation/119B/stageD_output_representation_contrasts_candidates_selection_validation.json:
   - LZ_V0 annulus: 401 px, 0 full blocks, 9 masked blocks, class-2 share 0.430.
   - LZ_V0 floor_near: 1,391 px, 5 full blocks, 30 masked blocks, share 0.154.

   WL120's share denominator is the R1 HIGH address classes 1-3, which cannot be larger than WL119B's HIGH. Both ROIs therefore stay at or above these shares, far over 0.01.

4. **The lens set includes them.** Both ROIs are material and have at least 64 px, so view_rows creates their rows. LZ_V0 runs in the primary D2 plan. verdicts120.lens_rois (lines 311-313) includes both ROIs, while their `_ref_ok` is None.

5. **What lens_transfer then returns.**
   - It returns NSUP at line 420 if O fails on a jackknife lens ROI.
   - Otherwise line 421 returns NEVL, because `any(ref_ok(...) is not True)` is always true.
   - The 'external-field sufficiency (lens)' NSUP b ...
- corrected_fix: Restrict the lens decision set to material ROIs that the launch jackknife can evaluate. This is the condition final() already applies to the O scan and to `_ref_ok`.

Code change in lens_rois:

    sorted(k for k in rows if k[0] in views and material(rows, k) and str((rows[k].get('pt120_vs_cam') or {}).get('se_kind', '')).startswith('launch_jackknife'))

Equivalently, require at least 20 full blocks and at least 2 launches per seed.

1. In lens_transfer, record the excluded material bootstrap-only ROIs in `why` as descriptive. Today these are LZ_V0 annulus and floor_near.
2. Optionally, run the INADEQUATE (external-field) check on the qualified ROIs before the NOT_EVALUABLE return. Then an unqualified ROI cannot hide a measured failure.
3. Change the frozen text to match: the lens_rois and lens_transfer docstrings, and the plan's 'Lens transfer (Q6)' line.
4. Add unit tests:
   - A material ROI with bootstrap SE (`_ref_ok` None, every arm NOT_EVALUABLE) must not block SUPPORTED or CONDITIONAL.
   - ocq_S<l*> INADEQUATE on a qualified lens ROI must give NOT_SUPPORTED even when such a bootstrap-only ROI is present.

LZ_VCL annulus (340 full blocks, share 0.43) still covers the same physical shadow annulus, so the region stays in the decision.

## 1 [rules/medium] CONFIRMED: Phase 1 names blocker categories that the evidence does not support (cost, optical, unresolved)
- file/line: experiments/ecro_oc120/verdicts120.py 449-472 (phase1); 281-283 (h_eff); 119 (label_optical); 179-180 (h_map_practical)
- problem: phase1 maps every NOT_SUPPORTED or CONDITIONAL label to CATEGORY[k]. Only H_REUSE and lens get a measured cause. Four cases are misnamed:
(a) h_eff returns CONDITIONAL ('no adequate practical configuration; the practical floor-caustic frontier dominates G') or NOT_SUPPORTED ('no adequate practical configuration and no dominance') without evaluating any cost bound. phase1 names both 'computational cost'. This happens whenever input sufficiency is INCONCLUSIVE, which does not stop the chain.
(b) label_optical returns CONDITIONAL for H_MAP INCONCLUSIVE or NOT_EVALUABLE, so an unresolved H_MAP is also reported as a measured 'optical representation' blocker.
(c) h_map_practical returns NOT_EVALUABLE whenever there is no decisive map, including after a measured H_MAP NOT_SUPPORTED. That adds 'unresolved physical evidence (H_MAP_practical)', which no further evidence could resolve.
(d) A STOP_B caused only by a reference contract (pt120_vs_pt or pt120_vs_cam on a gated ROI) gives optical NOT_SUPPORTED with blocker 'optical representation', although O itself was not shown to fail.
The brief's completion condition asks for exactly this attribution.
- scenario: Simulated with the snapshot code. The ocq_S1/S2/S4/S8 gated states are (A,I,A), (A,P,A), (A,P,P), (A,A,P). input_sufficiency returns INCONCLUSIVE. h_eff returns NOT_SUPPORTED ('no adequate practical configuration and no dominance'). phase1 blockers are ['computational cost', 'unresolved physical evidence (input)', ...]. With H_MAP INCONCLUSIVE as well, the blockers add 'optical representation' and 'unresolved physical evidence (H_MAP_practical)'. Development chain 3 had this pattern (input INCONCLUSIVE, H_EFF CONDITIONAL).
- fix: Name 'computational cost' only for h_eff's 'adequate but a cost bound fails'. Pass a cause for the other h_eff exits through why, as is already done for H_REUSE and lens: the input label's category, or unresolved evidence. Name derived labels (optical from H_MAP, H_MAP_practical without a decisive map) by the label they derive from. Name a reference-only Stage B failure as unresolved evidence.
- reason: I read the code end to end and ran the snapshot's pure rule functions in memory (python -I -B, nothing written). The claim describes the code correctly.

Mechanism. analyze120.final:485 passes phase1 only H_REUSE_causes, lens_cause and l_star. For any other failing label that is NOT_SUPPORTED or CONDITIONAL, phase1 adds CATEGORY[k] (verdicts120.py:461-472). package120.py:96 then prints the blockers verbatim as the Phase 1 answer, without any 'why'.

(a) H_EFF. The exits at verdicts120.py:281-283 are reached only when no practical configuration is ADEQUATE on every gated ROI. No cost bound is evaluated there, yet phase1 names 'computational cost'.
- Reachability: storage_table (analyze120.py:235-236) always puts ocq_S1..S8 in storage. So input SUPPORTED or CONDITIONAL always yields a candidate, and input NOT_SUPPORTED gives STOP_INPUT and NOT_RUN. These exits are therefore reached exactly when input is INCONCLUSIVE and no map x S<l> arm is adequate. The claim's "whenever input is INCONCLUSIVE" slightly overstates this by leaving out the map arms.
- Simulation: ocq_S1/S2/S4/S8 = (A,I,A), (A,P,A), (A,P,P), (A,A,P) gives input INCONCLUSIVE. H_EFF is then NOT_SUPPORTED (no dominance) or CONDITIONAL (dominance). In both cases the blockers are ['computational cost', 'unresolved physical evidence (H_COMPOSE)', 'unresolved physical evidence (input)', 'unresolved physical evidence (output)'].
- In the dominance exit the measured storage-matched comparison favours the candidate, so naming cost as the blocker contradicts the evidence.
- Development chain 3 fits this pattern. The notes (lines 25 and 32-33) record every arm NOT_EVALUABLE on S_V0 receiver_minus_caustic, input INCONCLUSIVE and H_EFF CONDITIONAL, so its H_EFF could only have come from the dominance exit.
- The first rev ...
- corrected_fix: 1. In verdicts120.h_eff, record why['cause'] for each exit:
   - 'computational cost' only on the 'adequate but a cost bound fails' exit (line 280).
   - On the two exits without an adequate configuration (lines 281-283): 'external-field sufficiency (practical field)' if every practical arm is INADEQUATE on some gated ROI; otherwise 'unresolved physical evidence (H_EFF)'.
   - In analyze120.final:485, pass 'H_EFF_cause': he_why.get('cause').
   - In phase1, add `elif k == 'H_EFF' and why.get('H_EFF_cause'): blockers.add(why['H_EFF_cause'])`.
2. In phase1, name a derived label by the label it derives from:
   - optical CONDITIONAL while H_MAP is INCONCLUSIVE or NOT_EVALUABLE gives 'unresolved physical evidence (H_MAP)', not 'optical representation'.
   - H_MAP_practical while H_MAP is NOT_SUPPORTED adds no blocker of its own, because H_MAP already names 'optical representation'. Record it as not applicable.
3. On STOP_B (analyze120.py:479-481), set optical NOT_SUPPORTED only if bg['contract_tests'] is False or some bg['per_roi'][...]['ocq_x'] is False.
   - If only pt120_vs_pt or pt120_vs_cam is False or None, set optical NOT_EVALUABLE, so the blocker is 'unresolved physical evidence (optical)'.
   - Align the label_optical docstring and design §7 with this.
4. Add a test_phase1 case for each exit, then regenerate the protocol text, since make_protocol120 copies the rule docstrings.

## 2 [rules/low] UNCERTAIN: label_optical CONDITIONAL says 'only exact traversal is adequate' but never checks that it is
- file/line: experiments/ecro_oc120/verdicts120.py 111-119
- problem: The docstring (frozen text) says 'otherwise SUPPORTED iff H_MAP is SUPPORTED ..., else CONDITIONAL (only exact traversal is adequate)'. The code returns CONDITIONAL for any non-SUPPORTED H_MAP, including NOT_EVALUABLE, INCONCLUSIVE and NOT_SUPPORTED, once the Stage B gate and the O-contract scan pass. No rule checks that ocq_x is ADEQUATE on the gated ROIs. The O contract is a bias test whose tolerance grows with the SE (|signed_sq| <= max(z SE, 1e-4)), so a noisy O passes it while it is PRECISION_LIMITED.
- scenario: ocq_x on S_VCC ceiling has eps 0.054 with SE 0.02 (development chain 3: 0.054 +- 0.045). It is PRECISION_LIMITED, and its contract passes. H_MAP is INCONCLUSIVE. The optical label becomes CONDITIONAL, which per the protocol means the exact correspondence is adequate, although that was not shown.
- fix: Require all_adq(rows, GATED, 'ocq_x') for CONDITIONAL. Otherwise return INCONCLUSIVE, or NOT_EVALUABLE when H_MAP is NOT_EVALUABLE, as the docstring states.
- reason: 
- corrected_fix: 

## 3 [rules/low] CONFIRMED: The frozen text says the O and reference contracts cover every material ROI; final() drops all bootstrap-SE rows
- file/line: experiments/ecro_oc120/analyze120.py 391-395, 411-412 (texts: verdicts120.py 81-85, 102-108, 253-256; make_protocol120.py 120, 131-132)
- problem: o_contract_scan's docstring says 'every material (view, ROI) with evaluable statistics'. The protocol 'statistics' text says 'pt120 vs the camera's class-2 HIGH on every material ROI', and 'controls' says O 'satisfies its contract on every material ROI'. final() passes only rows with a launch-jackknife SE, so material ROIs with fewer than 20 full blocks are silently left out. On the WL119B ROI data these are:
- S_V0 floor_caustic (share 0.864)
- S105_V0 floor_caustic (0.810; S105_V0 is the only view of the IOR 1.05 near-critical control)
- S_moved_V0 floor_caustic (0.738)
- LZ_V0 annulus (0.430)
- LZ_V0 floor_near (0.154)
This filter appears nowhere in the rule docstrings. In the same way, h_eff's CONDITIONAL-by-dominance depends on frontier['dominates']. Its definition (every G has a practical configuration of storage <= its own with a paired CI lower bound > 0 on the S_VCS floor caustic) exists only in final(), not in any frozen rule text.
- scenario: O carries a bias in the S105 caustic, a near-critical TIR geometry. That row uses the bootstrap and is never scanned, so optical can be SUPPORTED while the frozen protocol states that O met its contract on every material ROI.
- fix: Put the launch-jackknife restriction into the o_contract_scan / ref_ok / lens_rois docstrings and into the protocol statistics and controls text, or move the filter into verdicts120. List the excluded material ROIs in analysis.json. Define frontier dominance in h_eff's docstring.
- reason: I traced the code end to end and the claim holds. It is a low-severity text/code mismatch, but its lens consequence is worse than the claim says.

1) The filter is in the code.
- analyze120.py:391-392 builds the reference-contract family k2 only from rows whose pt120_vs_cam se_kind starts with 'launch_jackknife'. Line 395 sets _ref_ok=None for every other row.
- analyze120.py:411-412 passes only rows whose ocq_x se_kind starts with 'launch_jackknife' to o_contract_scan.
- analyzeD_b.metric (lines 290-298) falls back to se_kind 'block_bootstrap (fallback: < 20 full blocks)' whenever a ROI has fewer than 20 full 8x8 blocks.

2) The five ROIs are real and hit the fallback.
- WL119B results/ecro_d01b/primary/D/stageD.json gives full blocks / class-2 share of:
  - S_V0 floor_caustic: 0 / 0.864
  - S105_V0 floor_caustic: 0 / 0.810
  - S_moved_V0 floor_caustic: 1 / 0.738
  - LZ_V0 annulus: 0 / 0.430
  - LZ_V0 floor_near: 5 / 0.154
- All five are bootstrap rows there.
- WL120 uses the same fixtures (jobs120.cfg_of: CB.FIX unchanged), the same cameras, RES 256 and 16 launches per seed. The ROI masks are therefore identical, so these rows are material and have finite bootstrap statistics, yet they are excluded.

3) The frozen text does not state the filter.
- verdicts120 o_contract_scan (102-108) says 'every material (view, ROI) with evaluable statistics'. Its own code defines 'evaluable' as contract(row, 1.0) not None, and a bootstrap row passes that test.
- ref_ok (81-85) does not mention the filter.
- make_protocol120 'statistics' (line 120) and 'controls' (131-132) say 'every material ROI'.
- Only prefreeze_notes disposition 8/20/23 mentions 'launch-jackknife SE', and only for O. Disposition 19/22/48 says the reference contract covers 'every material ROI'.
- 'Dominates' is co ...
- corrected_fix: 1) Move the eligibility test into verdicts120 as one named, frozen predicate:
   - Definition: material, finite contract statistics, and se_kind starting with 'launch_jackknife' (that is, >= 20 full blocks and >= 2 launches per seed).
   - Where to use it: o_contract_scan, and the reference-contract family that final() currently builds at analyze120:391-395.
   - Where to state it: the o_contract_scan and ref_ok docstrings, and the protocol 'statistics' and 'controls' text.

2) In analysis.json, list every material (view, ROI) excluded by this predicate, with its se_kind and blocks_full.

3) Write the frontier definition into h_eff's docstring: on the S_VCS floor caustic, for every G arm there is a practical arm (ocq_S<l> or <map>_S<l>) with storage <= storage(G) and a paired-CI lower bound of e[G] - e[arm] > 0.

4) Make the lens rule consistent with the predicate before the freeze. As coded, lens_rois includes LZ_V0 annulus (0 full blocks) and floor_near (5). These can never be reference-qualified, and the n_eff gate makes their arm states NOT_EVALUABLE. lens_transfer therefore returns NOT_EVALUABLE (or NOT_SUPPORTED) whatever the data. Pick one and record it in the frozen lens_rois / lens_transfer text:
   - apply the same eligibility predicate in lens_rois; or
   - state explicitly that the lens label is capped at NOT_EVALUABLE / NOT_SUPPORTED, so Phase 1 cannot be demonstrated.

## 4 [rules/low] CONFIRMED: STOP_MAP stops nothing: maps remain candidates in H_EFF, H_REUSE, lens and STOP_ORACLE
- file/line: experiments/ecro_oc120/analyze120.py 305-306, 456-476 (text: make_protocol120.py 149-150; chain120.sh)
- problem: The protocol says 'STOP_MAP: ... the compressed maps stop as candidates; the chain continues with the exact-traversal configuration'. Only gate1 writes the marker; no code reads it. After STOP_MAP:
- D2 still runs the maps.
- final() still counts map practical configurations (kind 'map', e.g. m1_coarse_m1_S1) in H_EFF and in STOP_ORACLE's adequate list.
- H_REUSE rests only on map pairs (REUSE_MAPS_* vs rb_*).
- lens (ii) still uses the lens maps.
- scenario: GATE1 gives H_MAP NOT_SUPPORTED and writes STOP_MAP. final() can still report H_REUSE SUPPORTED, or H_EFF SUPPORTED through 'm1_coarse_m1_S1', for candidates the frozen stop rule declared stopped. Phase 1 still fails on H_MAP, but the scoped labels contradict the stop.
- fix: Either implement the stop in final(): drop map arms from H_EFF, STOP_ORACLE and lens (ii), and make H_REUSE NOT_RUN or exact-only when STOP_MAP holds. Or reword STOP_MAP in the protocol as a label marker only.
- reason: The claim is correct, and the severity is low. I traced the snapshot code end to end.

**Nothing consumes STOP_MAP.**
- analyze120.gate1 adds STOP_MAP to `stops` (lines 305-306) and writes the marker file (315-320).
- `chain_stop` (line 309) only ever holds STOP_B or STOP_INPUT, so `GATE1.json['stop']` never carries STOP_MAP.
- No file reads the STOP_MAP marker. A grep finds it only in analyze120 (docstring, write, remove), a chain120 comment, the make_protocol120 text and the plan.
- In final(), `stop = g1.get('stop')` (478) drives the only label overrides (479-484), and those cover STOP_B and STOP_INPUT only. `g1['stops']` is just copied into the output list (488).
- chain120.sh:102 finishes early only on STOP_B or STOP_INPUT. D2 (plan120 D2) then runs every non-gated view, and job_cpass still builds the map arms from `VIEWS` mapsel 'full' / 'reuse' (jobs120:139-148).

**The map arms still drive the scoped labels after STOP_MAP.**
- **H_EFF:** h_eff (verdicts120:261-269) treats every `m0_`/`m1_` + `_S` key in storage as kind 'map'. storage_table (analyze120:237-238) adds `<map>_S<l>` for every map. final() also puts map arms in the frontier `prac` list (431-432).
- **STOP_ORACLE:** it is derived from `he_why['adequate_practical']` (487-490), which includes map arms.
- **H_REUSE:** its decisive input is reuse_pairs, built only from the MAPS_REBUILT maps against their `rb_` copies (456-471), plus T7/T11.
- **lens:** lens_transfer (ii) uses LENS_MAPS (474; verdicts120:427-431).

**Concrete trigger.** I ran the frozen pure rules with `python -B` on a synthetic input:
- Input: every small map is dominated on the floor caustic by a grid of smaller or equal storage, so h_map returns NOT_SUPPORTED and gate1 writes STOP_MAP. Input sufficiency is CONDITIONAL with l* = 2, so the ...
- corrected_fix: Decide before the freeze. Both options change frozen text: the rule docstrings are copied into protocol/oc120.json.

**(a) Implement the stop in analyze120.final**, when 'STOP_MAP' is in g1['stops']:
- Drop the kind-'map' keys (m0_/m1_ with '_S') from the storage passed to VD.h_eff and from the frontier 'prac' list. STOP_ORACLE, which is derived from he_why, then counts only exact configurations.
- Evaluate lens_transfer with the LENS_MAPS keys removed from storage, so (ii) cannot hold and the lens label is at most CONDITIONAL. Alternatively, record (ii) as NOT_RUN in lens_why.
- Set L['H_REUSE'] = NOT_RUN (STOP_REUSE is then not derived) and keep the map reuse pairs as descriptive output only.
- Optionally drop the map arms from the D2 camera passes.
- Add a unit test: H_MAP NOT_SUPPORTED with a map-only adequate practical arm leaves H_EFF and STOP_ORACLE unaffected by that arm.

**(b) Reword STOP_MAP as a label marker only**, in make_protocol120 'stops', plan §7, the chain120.sh header and the analyze120 docstring. Example wording: "H_MAP NOT_SUPPORTED; the chain continues; map arms remain evaluated in H_EFF, STOP_ORACLE, H_REUSE and lens (ii) under their own rules." Record the change in the pre-freeze notes as the disposition of 13/26.

## 5 [rules/low] CONFIRMED: h_map: the NOT_SUPPORTED 'iff' (and the STOP_MAP trigger text) can hold while the code returns CONDITIONAL
- file/line: experiments/ecro_oc120/verdicts120.py 123-170 (decision at 161-168)
- problem: The docstring gives CONDITIONAL '... or some map is ADEQUATE on every gated ROI only above S_G_MAX', and NOT_SUPPORTED 'iff every map with storage <= S_G_MAX is dominated'. Both conditions can be true at once. The code checks best_con first, so one adequate large map (m1_spr_m4 73.4 MB, m1_f8_m4 293.6 MB) turns full dominance of every map within S_G_MAX into CONDITIONAL. STOP_MAP is then not written, although the STOP_MAP text ('every map within S_G_MAX dominated by a grid of equal or smaller storage') describes that state. The frozen text does not state the precedence.
- scenario: Snapshot h_map, with m0_coarse_m1, m1_coarse_m1 and m1_coarse_m4 each dominated by SA_coarse_m1 / SA_coarse_m4, and m1_spr_m4 ADEQUATE on all gated ROIs: the result is CONDITIONAL with decisive map m1_spr_m4, and no STOP_MAP. Development values (m1_spr_m4 0.041, m1_f8_m4 0.025 on the floor caustic) make this case realistic.
- fix: State the precedence (CONDITIONAL over NOT_SUPPORTED) in the h_map docstring and in the STOP_MAP text, or change the code to match the stated 'iff'.
- reason: The claim reads the code and the frozen text correctly. Severity is low: only reporting changes, and the triggering state is implausible given the values already known.

**What the text says.** The h_map docstring (verdicts120.py:124-132) is frozen verbatim through make_protocol120.py:137, because 'h_map' is in RULE_FUNCS (line 15). Its two "iff" conditions can both hold:
- CONDITIONAL (lines 128-129): "... or some map is ADEQUATE on every gated ROI only above S_G_MAX".
- NOT_SUPPORTED (lines 130-131): "every map with storage <= S_G_MAX is dominated".
- Only CONDITIONAL is explicitly conditioned on the absence of a SUPPORTED map ("no such map"). Nothing says NOT_SUPPORTED excludes CONDITIONAL.

**What the code does.** The code is a first-match cascade:
- Lines 159-160: `(adq and sc > S_G_MAX)` sets best_con.
- Lines 161-168: best_con is tested before `any_small and dominated_all`.
- analyze120.py:305-306 writes STOP_MAP only when `hm == NSUP`.
- The STOP_MAP text (make_protocol120.py:149) gives "every map within S_G_MAX dominated by a grid of equal or smaller storage" as its condition.
- test_verdicts120.py:89-106 never combines the two conditions, so no test pins the precedence.

**Concrete trigger.** I ran the snapshot's pure h_map with `python -I -B` (nothing written). Storages were the real ones: G = 8·4·lev²·64·m·12 B; m0 maps 112 B and m1 maps 560 B per slot.
- Small maps: m0_coarse_m1 229,376 B, m1_coarse_m1 1,146,880 B, m1_coarse_m4 4,587,520 B. Large map: m1_spr_m4 73,400,320 B. S_G_MAX is 6,291,456 B.
- Each small map was dominated, with CI [-0.10, -0.05], by SA_coarse_m1 / SA_coarse_m4 / SA_coarse_m4 respectively. m1_spr_m4 was ADEQUATE on all three gated ROIs.
- Result: CONDITIONAL, decisive map m1_spr_m4.
- The same input without the adequate large map give ...
- corrected_fix: Fix the wording; the code needs no change.
- verdicts120.h_map docstring: state that the labels are evaluated in order (SUPPORTED, then CONDITIONAL, then NOT_SUPPORTED, then INCONCLUSIVE). For example, write "NOT_SUPPORTED iff neither SUPPORTED nor CONDITIONAL holds and every map with storage <= S_G_MAX is dominated ...".
- In the same docstring, replace "some map is ADEQUATE on every gated ROI only above S_G_MAX" with "some map with storage > S_G_MAX is ADEQUATE on every gated ROI". That is what lines 159-160 implement.
- STOP_MAP text (make_protocol120.py:149) and plan §7: add the same qualifier, e.g. "H_MAP NOT_SUPPORTED at GATE1 (neither SUPPORTED nor CONDITIONAL, and every map within S_G_MAX dominated by a grid of equal or smaller storage)".
- test_verdicts120.py: add a test that pins the overlap. Use the m0_coarse_m1, m1_coarse_m1 and m1_coarse_m4 dominance diffs plus m1_spr_m4 ADEQUATE on all gated ROIs, and assert CONDITIONAL with decisive map m1_spr_m4.
- If the owner instead wants full dominance to override a large adequate map, test `any_small and dominated_all` before best_con, and state that order in the docstring.

## 6 [rules/low] CONFIRMED: The STOP_INPUT / STOP_B overrides contradict the frozen rules (output and H_COMPOSE NOT_SUPPORTED hidden; stray STOP_REUSE)
- file/line: experiments/ecro_oc120/analyze120.py 479-492
- problem: STOP_INPUT happens exactly when input is NOT_SUPPORTED at GATE1. Then output_sufficiency (the weaker of input and through-lens) and h_compose ('NOT_SUPPORTED iff input sufficiency is NOT_SUPPORTED') both return NOT_SUPPORTED. final() overwrites both with NOT_RUN, so their documented NOT_SUPPORTED branches can never appear in verdicts.json. Under STOP_B, hr is computed before the labels are overridden: if T7 or T11 is among the failed Stage B tests, h_reuse returns NOT_SUPPORTED. STOP_REUSE is then written as a marker and listed in 'stops', while L['H_REUSE'] is NOT_EVALUABLE.
- scenario: Stage B fails T7 (lens rigid-transform plumbing). This is STOP_B, and verdicts.json shows H_REUSE NOT_EVALUABLE but stops ['STOP_B', 'STOP_REUSE'], with a STOP_REUSE file in ROOT. A STOP_INPUT run reports Output and Composition as NOT_RUN although their frozen rules give NOT_SUPPORTED from the existing input evidence.
- fix: Derive STOP_REUSE from L['H_REUSE'] after the overrides. Under STOP_INPUT, keep the rules' own NOT_SUPPORTED for output and H_COMPOSE, or state the override in their docstrings.
- reason: Only the STOP_REUSE half of the claim holds. Severity is low.

**Confirmed: stray STOP_REUSE under STOP_B.**
Trigger path:
1. stageB120.py:409/411/418 puts T7 and T11 into all_pass.
2. If either fails, chain120.sh:89-94 writes STOP_B, runs gate1 (with no camera views) and then finish, which runs final.
3. With no views, final() still runs to the end. Every load returns None, ROOT/DEV exists so regime() passes, and every rule returns a label without raising.
4. analyze120.py:472 computes hr = h_reuse(...). verdicts120.py:352/360-361 sets t_ok False when T7 or T11 fails, so hr = NOT_SUPPORTED.
5. Lines 479-481 then overwrite L['H_REUSE'] with NOT_EVALUABLE.
6. Lines 491-492 still test the pre-override hr, append STOP_REUSE, and lines 493-497 write ROOT/STOP_REUSE.

I ran the frozen verdicts120 functions in memory (python -I -B, nothing written) with rows={} and T7 pass=False. The result is h_reuse = NOT_SUPPORTED, while the reported label is NOT_EVALUABLE and stops = ['STOP_B', 'STOP_REUSE'].

This contradicts the protocol's own definitions:
- make_protocol120.py:155: "STOP_REUSE: final: H_REUSE NOT_SUPPORTED (label marker)".
- Plan section 7: under STOP_B, every hypothesis label is NOT EVALUABLE.

package120.py:40 copies verdicts.json, with its stops, into the reviewer package.

Why the severity is low:
- It is latent: development passed T7 (0.985-0.990 vs 0.95) and T11.
- chain_stops is False and the chain has already ended.
- phase1 is unaffected: STOP_B makes optical NOT_SUPPORTED, so demonstrated is False either way.
- Any other Stage B failure, or STOP_B or STOP_INPUT at GATE1 (T7/T11 pass, no moved views), gives no stray marker.

**Refuted: the STOP_INPUT override of output and H_COMPOSE.**
This half misreads the frozen protocol:
- make_protocol120.py:158 stops.eff ...
- corrected_fix: In analyze120.final, derive the marker from the reported label after the stop overrides. Replace `if hr == VD.NSUP:` at line 491 with `if L['H_REUSE'] == VD.NSUP:`. This stays after lines 479-484, so STOP_B and STOP_INPUT runs never get STOP_REUSE, and the stale ROOT/STOP_REUSE is still removed at lines 493-495. Leave the STOP_INPUT NOT_RUN override as it is. It is declared by the protocol's stops.effect and keeps unmeasured categories out of the phase1 blockers. If wanted, add one sentence to make_protocol120.py stops.effect, or to the output_sufficiency and h_compose docstrings: after STOP_B, every hypothesis label is NOT_EVALUABLE; after STOP_INPUT, output, H_EFF, H_REUSE, H_COMPOSE and lens are NOT_RUN, whatever their rules would return from the GATE1 evidence.

## 7 [rules/low] CONFIRMED: H_REUSE can be SUPPORTED with no lens reuse pair
- file/line: experiments/ecro_oc120/verdicts120.py 353-366 (wiring: analyze120.py 456-471)
- problem: SUPPORTED needs only 'at least one pair' in total. Pairs are built only on ROIs with `_ref_ok is True`, and a view whose rb_ arm is missing is skipped silently (`continue`, analyze120.py:463-464). If LZ_moved_VCL contributes no pair, because all its references fail qualification or the rb_ arms are absent, H_REUSE is SUPPORTED from S_moved_V0 alone. The label still covers rigid edits of both objects.
- scenario: pt120 vs the camera fails the familywise contract on the LZ_moved_VCL ROIs, for example from a pose-specific reference problem. That leaves no lens pairs, while the sphere pairs have CI upper bounds <= 0.01, so H_REUSE is SUPPORTED although lens translation reuse was never compared.
- fix: Require at least one evaluable pair per object (S_moved_V0 and LZ_moved_VCL), otherwise return NOT_EVALUABLE. Record missing rb_ arms in why instead of skipping them.
- reason: The code does what the claim says. I called `h_reuse` from the snapshot (pure function, run with `python -B`, nothing written) on this input: T7 and T11 pass, every material LZ_moved_VCL ROI has `_ref_ok` False, and only two S_moved_V0 pairs with CI [-0.004, 0.006] and [-0.003, 0.007]. It returned SUPPORTED with causes [].

**Live route: reference qualification.**
- analyze120.py:391-395 sets `_ref_ok` to False when `pt120_vs_cam` fails at the familywise z2. It sets None when the row is not launch-jackknife (fewer than 20 full blocks) or not finite.
- analyze120.py:467 then builds pairs only where `_ref_ok is True`.
- verdicts120.py:353-354 keeps only finite pairs. Lines 362-365 then need only a non-empty pair set with every CI upper bound <= 0.01. There is no per-object requirement.

**Nothing else reacts to an unqualified reference on LZ_moved_VCL:**
- `lens_transfer` checks only `LENS_VIEWS = (LZ_V0, LZ_VCL)` (verdicts120.py:23, 416, 421).
- `b_gate` checks only the gated sphere ROIs.
- `o_contract_scan` tests ocq_x vs pt120, not pt120 vs the camera.
- `phase1` therefore sees H_REUSE SUPPORTED and can report the gate as demonstrated.

**Why the gap matters:**
- T11 is sphere-only (stageB120.py:354-365, `TEST_GROUP` at 377). For the lens, the only state-level test is T7: order-0 plumbing and exact enumeration at >= 95 %. With no LZ_moved_VCL pair, the lens map's reused-vs-rebuilt equivalence has no direct test, yet the label covers it.
- The design doc (plan lines 181-184) states the scene-level rule as "paired CI upper bound <= 0.01 on every material ROI" of S_moved and LZ_moved. The code accepts any non-empty subset of reference-qualified ROIs pooled across both objects.
- `lens_transfer` treats an unqualified lens ROI as NOT_EVALUABLE (verdicts120.py:421), so the t ...
- corrected_fix: In verdicts120.h_reuse, after the NOT_SUPPORTED checks (T7/T11 failure or a CI lower bound > REUSE_MARGIN, both unchanged):
1. For each translated view in ('S_moved_V0', 'LZ_moved_VCL'), require at least one finite pair. Otherwise return NOT_EVALUABLE, consistent with lens_transfer at verdicts120.py:421.
2. Add to why, per view: the material ROIs (`material(rows, k)`) that have no finite pair, and the reason for each (`_ref_ok` False / None, pdiff error).
3. Pass the unfiltered `reuse_pairs`, including error entries, into why. Currently they are dropped at verdicts120.py:353-354 and never saved.
4. Add a unit test: sphere-only pairs, with LZ_moved_VCL ROIs that are material but have unqualified references, must give NOT_EVALUABLE.

Do not tighten the rule to "every material ROI" without the owner's decision. Material ROIs with fewer than 20 full blocks always get `_ref_ok` None (bootstrap SE), so that version could make H_REUSE permanently NOT_EVALUABLE.

The proposed "record missing `rb_` arms" change is harmless but moot: it cannot trigger in a completed chain.

## 8 [analysis/high] CONFIRMED: The lens label can never be SUPPORTED or CONDITIONAL: two small material LZ_V0 ROIs are never reference-qualified or evaluable
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot2/experiments/ecro_oc120/analyze120.py 391-395 (with verdicts120.py:311-313, 421-426; analyzeD_b.py:293-298; stats_b.py:127-140)
- problem: final() admits a row to the class-2 reference family k2 only if its pt120_vs_cam SE kind is 'launch_jackknife', which needs at least 20 full blocks. Every other row gets _ref_ok = None. lens_rois() takes every material ROI of LZ_V0 and LZ_VCL, and lens_transfer() returns NOT_EVALUABLE as soon as any of them has _ref_ok that is not True. LZ_V0 has two material ROIs below 20 full blocks. WL119B Stage D measured them on the same fixture, camera and resolution (evaluation/119B stageD json): annulus 401 px, class-2 share 0.43, 9 masked blocks, block-bootstrap fallback; floor_near 1,391 px, share 0.154, block-bootstrap fallback ('< 20 full blocks'). Both ROIs therefore get _ref_ok = None, so lens = NOT_EVALUABLE. Qualifying the reference alone would not fix it. On these ROIs every arm row also uses the bootstrap with n_eff <= 9 < 20. The support gate then makes the row NOT_EVALUABLE, all_adq() is False, and the label becomes INCONCLUSIVE. The protocol text says the class-2 reference contract covers 'every material ROI'; the code skips the bootstrap rows.
- scenario: I ran the snapshot's verdicts120.lens_transfer on rows carrying the WL119B ROI properties, with ocq_S1 and a lens map ADEQUATE on every large LZ_V0 and LZ_VCL ROI and no O failure. Result: NOT_EVALUABLE. With _ref_ok forced to True on every ROI and the small-ROI arm rows NOT_EVALUABLE: INCONCLUSIVE. The analyzeD_b metric on a 9-block ROI gives se_kind 'block_bootstrap (fallback: < 20 full blocks)', n_eff 7.3, NOT_EVALUABLE, and the row is not in k2. phase1 requires lens in {SUPPORTED, CONDITIONAL}, so 'demonstrated' is False with the blocker 'unresolved physical evidence (lens)' whatever the measurements show. Only NOT_SUPPORTED (an O failure on a lens ROI) can replace NOT_EVALUABLE. test_verdicts120.lens_rows uses only the LZ_V0 receiver and LZ_VCL ROIs, so the unit tests never exercise this.
- fix: Use one predeclared eligibility rule for the lens decision ROIs, the k2 reference family and the O scan: material and launch-jackknife eligible (>= 20 full blocks, >= 2 launches per seed). Record the excluded material ROIs in lens_why. Otherwise, state in the protocol that such ROIs make the lens label NOT_EVALUABLE.
- reason: I traced the code end to end and could not refute the claim. With the frozen fixture, the lens label can only be NOT_EVALUABLE, or NOT_SUPPORTED through an O failure. As a result, Phase 1 can never be 'demonstrated'.

1. **The reference family excludes bootstrap rows.** analyze120.py:391-395 puts a row in k2 only when its pt120_vs_cam se_kind starts with 'launch_jackknife'. Every other row gets `_ref_ok = None`. The NEW_FV loop (400-408) only touches LZ_rot_VCL.

2. **Rows on small ROIs are always bootstrap rows.** analyzeD_b.metric (285-298) uses the launch jackknife only with at least 20 full blocks (MIN_FULL) and at least 2 launches per seed. Otherwise se_kind is 'block_bootstrap (fallback: < 20 full blocks)'. On those rows the support gate applies (stats_b.py:127-140, 149-150): n_eff < 20 gives NOT_EVALUABLE.

3. **The lens decision set has no eligibility filter.** verdicts120.lens_rois (311-313) takes every material ROI of LZ_V0 and LZ_VCL. lens_transfer (418-422) returns NOT_SUPPORTED on an O failure, and otherwise NOT_EVALUABLE if any ROI has `ref_ok` other than True. The INADEQUATE→NOT_SUPPORTED branch at 424 is never reached in that case.

4. **phase1 then fails on lens.** It requires lens in {SUPPORTED, CONDITIONAL} (441-442). NOT_EVALUABLE becomes the blocker 'unresolved physical evidence (lens)' (459-466).

**Concrete input.** WL120's LZ_V0 is fixture LZ, camera V0, RES 256 (views120.py:50, jobs120.py:33). Without rotation, scene_dict120 is just tracer_b.scene_dict (tracer120.py:53-60). The masks are deterministic pixel-centre first hits (tracer_d01.py:580-592), and the ROIs come from the same CB.rois. WL119B Stage D (stageD_b.py:33, 59) used the same fixture, camera and resolution. Its JSON (evaluation/119B/stageD_output_representation_contrasts_candidates_ ...
- corrected_fix: Use one shared eligibility rule, applied before the freeze, for the lens decision ROIs, the k2 reference family and the O scan.

1. **Rule.** A ROI is eligible if it is material and launch-jackknife eligible: at least 20 full 8x8 blocks (ADB.MIN_FULL) and at least 2 launches per seed. Full blocks depend only on geometry (the deterministic mask), so the rule can be declared in advance. A convenient test is that the row's pt120_vs_cam se_kind starts with 'launch_jackknife', or that its blocks_full is at least 20.

2. **lens_rois.** Apply the rule in verdicts120.lens_rois. Return the excluded material ROIs, with their full-block counts, in lens_why. On the WL119B geometry this excludes LZ_V0:annulus (0 full blocks) and LZ_V0:floor_near (5 full blocks). The annulus and floor_near regions are still in the decision through LZ_VCL, where they have 340 and 420 full blocks.

3. **h_reuse.** Use the same rule in h_reuse's lens pair lists (descriptive).

4. **Protocol and design text.** Change make_protocol120 and design §7 to read 'every material, launch-jackknife-eligible ROI'.

5. **Unit test.** Add a test with a material bootstrap ROI (share 0.43, `_ref_ok` None, arm rows NOT_EVALUABLE). Assert that it is excluded and recorded, and that the label can still reach SUPPORTED or CONDITIONAL.

6. **Disclosure.** Record the change in the pre-freeze notes, since the lens ROI choice was already changed after development exposure.

**Alternative.** Keep the current rule, but state explicitly in the protocol that these ROIs make the lens label, and therefore Phase 1, NOT_EVALUABLE by construction.

## 9 [analysis/medium] CONFIRMED: The O-contract scan behind the optical label ignores _ref_ok, so rows with an unqualified pt120 still decide 'optical' and lens NOT_SUPPORTED
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot2/experiments/ecro_oc120/analyze120.py 411-412 (verdicts120.py:102-108, 115-116, 418-420)
- problem: final() computes _ref_ok for every row: pt120 against the camera's class-2 HIGH at a familywise z, plus the Q-vs-P override for LZ_rot_VCL. The O scan (ocq_x vs pt120) is then filtered only by ocq_x's se_kind, never by _ref_ok. The pre-freeze disposition of findings 19/22/48 says 'an unqualified reference makes dependent rows not evaluable', and an O row depends on pt120 by construction. lens_transfer also tests O failures before it tests reference qualification.
- scenario: Several views were never cross-checked against WL119B pt: L_V0 (slab), LZ_P_V0, LZ_M_VCL, S105_V0, LZ_rot_VCL. Suppose a pt120-specific bias on one of them makes pt120_vs_cam fail (_ref_ok False) while ocq_x matches the camera. O then fails at the scan z, so optical = NOT_SUPPORTED with the Phase-1 blocker 'optical representation'. On a lens ROI, lens = NOT_SUPPORTED with cause 'optical representation (lens)'. The failure is in the reference but is attributed to the candidate. In the other direction, a bias shared by pt120 and ocq_x passes O and counts toward optical SUPPORTED on an unqualified reference. LZ_rot_VCL rows whose Q-vs-P failed are scanned the same way.
- fix: Pass only rows with _ref_ok True to o_contract_scan, and record the rows dropped as reference-unqualified. In lens_transfer, check reference qualification before the O-failure branch. Alternatively, document explicitly that the O scan does not depend on the reference.
- reason: Code path (snapshot):
- analyze120.final computes `_ref_ok` at lines 391-408. It is pt120_vs_cam at z_fw(2*|k2|) over material, evaluable, launch-jackknife rows, and LZ_rot_VCL is forced to False when Q-vs-P fails.
- The O scan input at lines 411-412 is filtered only by the se_kind of ocq_x. o_contract_scan (verdicts120:105-108) adds the material and evaluable-statistics checks but never reads `_ref_ok`. label_optical (115-116) returns NOT_SUPPORTED on any O failure.
- The O row depends on pt120 by construction: ref_of('ocq_x') = 'pt120' (analyze120:95-100) and rr['ocq_x'] = row(V, roi, 'ocq_x', 'pt120') (175).
- lens_transfer checks O failures (418-420) before reference qualification (421-422). The amended code applies `_ref_ok` elsewhere as "not evaluable": lens external-field branch, _pairs_judge:294, reuse_pairs analyze120:467. That matches the disposition of findings 19/22/48 ("an unqualified reference makes dependent rows not evaluable", prefreeze_notes:108-109), but the optical paths do not follow it.
- lens_transfer's own docstring says each lens ROI "must be reference-qualified" and "NOT_EVALUABLE iff ... a lens ROI's reference is not qualified" (409, 414). The code breaks that when O also fails.

Concrete input: I ran the frozen rule functions in memory with `python -B -I`, writing nothing, on rows shaped like test_verdicts120.
- All gated rows pass. ('L_V0', 'receiver') is material with `_ref_ok` False, a failing ocq_x (energy 0.90 +- 0.002) and a failing pt120_vs_cam (1.11).
  - The O scan fails at ['L_V0:receiver'] (n 7, z 2.91) and optical is NOT_SUPPORTED.
  - With rows where `_ref_ok` is not True dropped, optical is SUPPORTED.
- On the lens ROI ('LZ_VCL', 'annulus') with `_ref_ok` False:
  - O fails: NOT_SUPPORTED, cause 'optical representation (lens)'.
 ...
- corrected_fix: Pick one before the freeze.

(a) Condition on the reference:
- In analyze120.final, pass to o_contract_scan only rows whose `_ref_ok` is True. Record the material rows that were dropped (`_ref_ok` False or None) in O_contract_scan['reference_unqualified'].
- In verdicts120.lens_transfer, either move the NEVL check (ROI list empty / l* None / ref_ok not True) above the o_fail branch, or count as o_fail only ROIs that are reference-qualified.
- Optionally, name a separate Phase 1 blocker ('reference qualification') when a material O row was dropped for an unqualified reference.
- Add unit tests:
  - O fails with ref False: optical is decided by the other rows.
  - The lens ROI with O failing and ref False gives NOT_EVALUABLE.

(b) Keep the O scan independent of the reference, on purpose:
- State in the o_contract_scan, label_optical and lens_transfer docstrings, and in the protocol 'controls' text, that the O contract is an identity test between two WL120 estimators and is decided regardless of the reference contract.
- Remove the conflicting 'each must be reference-qualified' / 'NOT_EVALUABLE iff ... not qualified' wording for the O branch.
- Report, next to the optical label, every failed O row whose pt120_vs_cam also failed.

Option (b) changes no label but makes the precedence explicit.

## 10 [analysis/low] CONFIRMED: eps_cam and var_ratio use a different block set from eps on block-bootstrap rows
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot2/experiments/ecro_oc120/analyze120.py 103-120, 128-130
- problem: When ADB.metric falls back to the masked-pixel bootstrap (< 20 full blocks), eps is computed over every block with >= 16 ROI pixels, using pixel means weighted by pixel counts. _cam_ratio (sqrt of sum w H1 H2 / sum w T1 T2) and _var_ratio use only the full blocks. eps_cam = eps x rc therefore mixes two block sets. With no full block it is None.
- scenario: Take S_V0 floor_caustic (221 px, 6 masked blocks in WL119B) or LZ_V0 annulus (9 blocks). eps comes from the partial blocks and is multiplied by an H/T energy ratio taken from 0-2 full blocks. Across a caustic gradient that ratio can differ from the eps blocks' ratio by a large factor. The reported E_cam is therefore wrong exactly on the small caustic ROIs. The value is descriptive and fig120/package120 do not consume it.
- fix: Compute rc and the variance ratio on the same blocks and weights the reported eps used (masked blocks for bootstrap rows). Otherwise set eps_cam and var_ratio to None when se_kind is a bootstrap.
- reason: The code reading is correct, but the claim's own examples are the cases where nothing goes wrong. The real trigger is other ROIs.

**Code path, followed end to end**
1. `analyze120.row` (123-131) computes `r = ADB.judge(ADB.metric(lp, ip))`.
2. `analyzeD_b.metric` (285-298) uses `jk_parts` only when there are at least 20 full blocks (`MIN_FULL`) and at least 2 launches per seed. Otherwise it returns `boot_parts(iparts)`.
3. `boot_parts` (258-282) pools `stats_b.blocks(x, m)`. Those are pixel means over the masked pixels of every 8x8 block with at least 16 ROI pixels (`MIN_BLOCK_PIX = 16`), weighted by the pixel count `cs`.
4. `_cam_ratio` (103-111) and `_var_ratio` (114-120) always use `ADB.full_blocks` (blocks with `cs >= 64`).
5. So on a bootstrap row, `eps_cam = eps * rc` (line 129) takes N and the H energy from the masked block set, but the H/T energy ratio from the full blocks only. The result is not sqrt(N / sum w T1 T2) on any single block set.
6. The intended quantity is that identity on one block set. The docstring (lines 17-18) and make_protocol120 `descriptive_estimands.E_cam` both define it as the class-2 error relative to the complete camera image.
7. On launch-jackknife rows both factors use the same full blocks with w = 64, so those rows are consistent.

**The claim's examples**
- WL119B Stage D JSON (`evaluation/119B/stageD_...json`) gives `blocks_full = 0` for:
  - S_V0 floor_caustic (6 masked blocks)
  - LZ_V0 annulus (9 masked blocks)
  - LZ_V0 object
  - S105_V0 floor_caustic
- On these rows `_cam_ratio` returns NaN, so `eps_cam` is None. The value is missing, not wrong.

**Concrete triggering inputs**
- These views exist in `views120.VIEWS`. The ROIs come from the unchanged `common_b.rois` on the same 256 px cameras.
  - **S_moved_V0 floor_caustic:* ...
- corrected_fix: **`eps_cam`:** compute `rc` on the block set that `eps` used.
- In `row()`, when `str(r['se_kind']).startswith('block_bootstrap')`, compute `rc` from the images on the masked-pixel blocks:
  - `hb_k = ADB.SB.blocks(imgsum(V, k, h), m)` and `tb_k = ADB.SB.blocks(cam_img(V, k, P_TOT), m)` for k = 0, 1.
  - Use weights `w = hb_0[1]` (pixel counts of blocks with at least 16 ROI pixels).
  - `rc = sqrt(sum w hb0 hb1 / sum w tb0 tb1)`.
- The probe image and the camera `dec` image are on the same scale; the `pt120_vs_cam` contract compares them directly.
- Keep the existing full-block form for launch-jackknife rows.

**`var_ratio`:** per-launch sums exist only for whole blocks.
- Either report it as None on bootstrap rows,
- or keep it and record the number of full blocks used (for example `var_ratio_blocks`) so that values resting on 1-5 blocks are visible.

## 11 [analysis/low] CONFIRMED: Seed key collision: S_VCS and S_ZC_l129 get identical camera, probe, OCQ and class-1 seeds
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot2/experiments/ecro_oc120/views120.py 64-71 (used at jobs120.py:126, 132, 149, 154)
- problem: seed_of uses crc32(view) % 997 as the per-view key. crc32('S_VCS') % 997 == crc32('S_ZC_l129') % 997 == 634 (I checked all 20 views; this is the only collision). For seed indices 0 and 1, both views therefore run the same seeds for 'cam', 'probe', 'ocq' and 'c1'. regime() only checks that each stored seed follows the formula, so it cannot detect this.
- scenario: The descriptive H_REUSE source pairs treat S_ZC_l129 floor_caustic and S_VCS floor_caustic as independent configurations, but their Monte Carlo noise comes from identical random streams. The cameras and lights differ, so the correlation should be small. Still, the independence the seed scheme implies does not hold for these two views. No decision label is affected.
- fix: Derive the key from the full crc32 or an explicit view index. Assert that (kind, key) is unique over VIEWS in make_protocol120 or regime().
- reason: I traced the code end to end. The collision is real, but its effect is descriptive only, as the claim says.

1. The keys collide. `views120.py:64-71` sets `seed_of = 1201000000 + base*1e6 + (crc32(view) % 997)*1000 + idx`. Computed directly: crc32('S_VCS') = 1811420024 and crc32('S_ZC_l129') = 1943405875, and both are 634 mod 997. This is the only collision among the 20 VIEWS.

2. Both views run the same seed indices. `plan120.py:27` (D1, gated S_VCS) and `plan120.py:32` (D2, S_ZC_l129) both issue `cpass` for k in (0, 1).

3. The seeds are identical for three kinds:
   - camera: 1212634000/1 (`jobs120.py:126`)
   - probe: 1213634000/1 (`jobs120.py:132`)
   - OCQ: 1214634000/1 (`jobs120.py:149`)

   The same holds in the dev regime, because the +80 offset does not depend on the key.

4. The random streams are identical lane for lane. Each `Rng` is a TEA hash of (seed, lane) only (`tracer_d01.py:60-62`). The callers depend only on the seed:
   - camera: `Rng(seed*1000003 + launch, n)` (`tracer_b.py:331`), with RES, chunk and the 512 spp the same in both views
   - probes: `tracer_b.py:705` and `tracer_b.py:731`
   - OCQ: `tracer120.py:202-218`

5. `regime()` (`analyze120.py:272-282`) only checks each stored seed against the formula, so it cannot detect the collision.

Corrections to the claim:
- The class-1 seed is never used for S_ZC_l129. Its class-1 flag is False (`views120.py:49`), and `jobs120.py:153` short-circuits before `seed120('c1', ...)` is called. Only the camera, probe and OCQ streams are shared.
- The practical correlation is expected to be small. The two views have different cameras (VCS versus a per-light ZC zoom), different lights (FIX_LIGHT versus `c2_lights[129]`) and different read sets, so identical uniforms drive different paths.
- The pair is used i ...
- corrected_fix: Make the per-view key unique while keeping it below 1000, so it cannot spill into the kind (base) field. Two options:

- Use an explicit frozen key per view, for example the index in the frozen VIEWS order.
- Use a modulus that has no collisions for the declared views. crc32 % 991, 983 or 1000 are all collision-free for the 20 views, as checked.

The full crc32 must not be used directly in the current layout: key*1000 would then overlap the base*1e6 field and create cross-kind collisions.

Apply the change consistently in four places:
- `seed_of` (`views120.py:69-71`)
- the `regime()` expectation (`analyze120.py:279`)
- the protocol's seed formula text (`make_protocol120.py:111`)
- the jobs120 docstring

Add a module-level or protocol-time assertion that the per-view keys are unique over VIEWS, for example `assert len({key(v) for v in VIEWS}) == len(VIEWS)`.

The class-1 seed needs no change; it is not used for S_ZC_l129. Before the primary run, check that no primary-regime `cp_S_ZC_l129` / `cp_S_VCS` outputs exist under the primary ROOT. `job_cpass` skips existing outputs, so old files would otherwise be kept under the old seeds.

## 12 [analysis/low] CONFIRMED: The result-file globs also match atomic-write temporaries of maps and reference passes
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot2/experiments/ecro_oc120/analyze120.py 226, 329 (writers: corr120.py:276, jobs120.py:186)
- problem: storage_table globs M/map_*.npz and qp_rows globs A/ref_<view>_p*.npy. Before os.replace, CorrMap.save writes '<name>.npz.tmp<pid>.npz' and job_ref writes '<name>.npy.tmp<pid>.npy'; both names match these globs. The chain's TERM handler kills the whole process group, and a restart rewrites the final file under a new pid but leaves the old temporary in place.
- scenario: A kill arrives while the 247.7 MB L72x4_m4 map or a reference pass is being written. If the temporary is truncated, np.load raises BadZipFile or ValueError: gate1 exits non-zero and the chain is FAILED, or final crashes and no analysis.json is written. If a complete stale reference temporary survives, it is counted as a fifth P pass, a duplicate that shrinks SE_P in the LZ_rot_VCL Q-vs-P rule.
- fix: Match exact names with a regex, e.g. '^map_(sph|lens)_.+_o[01](_at_.+)?\.npz$' and '^ref_<view>_p\d+\.npy$', or give temporaries a suffix the globs cannot match.
- reason: I traced the code end to end and the mechanics hold. Severity low is right. The amendment introduced the persistence.

1. **The globs match the temporaries.**
   - CorrMap.save (corr120.py:276) writes '<path>.tmp<pid>.npz'. np.savez does not add another extension.
   - job_ref (jobs120.py:186) writes '<out>.tmp<pid>.npy'.
   - fnmatch and PurePath.match both report True for 'map_lens_L72x4_m4_o1.npz.tmp4242.npz' against 'map_*.npz' (analyze120.py:226), and for 'ref_LZ_rot_VCL_p0.npy.tmp4242.npy' against 'ref_LZ_rot_VCL_p*.npy' (analyze120.py:329).
   - The '_at_' filter at :227 drops only rebuilt-map temporaries. A canonical map's temporary reaches np.load(f) at :229 before the name is split.

2. **Nothing removes a stale temporary.**
   - Grepping the snapshot shows no cleanup in chain120.sh, plan120.py or runner120.py.
   - job_mapbuild and job_ref skip only when the final file exists (jobs120.py:108, :175).
   - The first review's finding 42 records that the names used to be fixed ('<out>.tmp.npz' / '.tmp.npy'). A rerun then overwrote and os.replace'd the same path. With pid names, a rerun or retry publishes under a new pid and leaves the old temporary in place.

3. **What triggers it.**
   - on_term (chain120.sh:29-30) runs `kill -TERM 0`. The runner and its Popen jobs share the setsid process group, and default SIGTERM leaves no cleanup.
   - Other triggers: an OOM SIGKILL or ENOSPC during the save (the runner retries the job once), or a reboot, followed by a restart.

4. **What a truncated temporary does.** In-memory checks with numpy 2.4.6:
   - truncated npz raises BadZipFile; an empty file raises EOFError;
   - truncated npy raises ValueError ('EOF: reading array data/header').
   - A stale map temporary therefore makes storage_table raise inside gate1 (analyze ...
- corrected_fix: Severity low. Any one of these is enough:

- **(a) Skip temporaries in the two globs.** At analyze120.py:226 and :329 skip names containing '.tmp', or match exact names: '^map_(sph|lens)_.+_o[01](_at_.+)?\.npz$' and rf'^ref_{re.escape(view)}_p\d+\.npy$'.
- **(b) Write temporaries under names the globs cannot match.** For example 'M/.tmp<pid>_<name>.npz' and 'A/.tmp<pid>_<name>.npy'. Keep the .npz / .npy ending so numpy adds no extension. Apply this in corr120.py:276, jobs120.py:45 and jobs120.py:186.
- **(c) Remove stale temporaries at chain start.** In chain120.sh, after the flock succeeds, run `find "$ROOT" -name '*.tmp[0-9]*' -delete`. This is safe: children inherit fd 9, so a successful lock means no writer from an earlier chain is still alive.

(a) or (b) also covers the runner's in-chain retry. Under (c), a temporary left by a retried job inside one run survives until the next start and still matches the globs.

## 13 [analysis/low] CONFIRMED: A STOP_REUSE marker is written under STOP_B while H_REUSE is labelled NOT_EVALUABLE
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot2/experiments/ecro_oc120/analyze120.py 472, 479-481, 491-497
- problem: The final stop markers come from hr, which is computed before the STOP_B override, not from L['H_REUSE']. Under STOP_B with T7 or T11 failed, or with contract.json missing (the chain's get() then also yields STOP_B), h_reuse returns NOT_SUPPORTED. STOP_REUSE is then written and listed in verdicts.json 'stops', while labels.H_REUSE is NOT_EVALUABLE.
- scenario: Stage B fails T7, so the chain writes STOP_B, then runs gate1 and final. final writes ROOT/STOP_REUSE (the protocol defines it as 'H_REUSE NOT_SUPPORTED') next to STOP_B. The run's markers and labels contradict each other.
- fix: Derive STOP_REUSE (and STOP_ORACLE) from the final L labels after the stop overrides.
- reason: I traced the STOP_B path from start to finish, and the main scenario in the claim does happen. Severity is low.

1. chain120.sh:89-94. When B/contract.json reports all_pass other than True, the chain writes STOP_B, runs `analyze120.py gate1` (`|| true`) and then `finish`, which runs `analyze120.py final`. Stages M, D1, D2 and E never run.

2. gate1 still finishes with no view data. `_rows_job` returns None for views that are missing (analyze120.py:193-195). `b_gate` fails (verdicts120.py:98). h_map gives NOT_EVALUABLE and input_sufficiency gives INCONCLUSIVE. GATE1.json is written with stop='STOP_B' and stops=['STOP_B'] (analyze120.py:301-314).

3. final also finishes with empty rows. `regime` passes: views={} gives seeds_ok=True, and ROOT/DEV was written at chain120.sh:35, so dev is not None. qp_rows returns None. A missing M/ directory makes the glob empty. h_eff gives NOT_SUPPORTED, lens_transfer gives NOT_EVALUABLE, and h_compose gives INCONCLUSIVE. None of these raise.

4. analyze120.py:472 calls `hr = VD.h_reuse(rows, l_star, contract, {})`. contract.json stores top-level 'T7' and 'T11' dicts with 'pass' (stageB120.py:409-411). So verdicts120.py:352 gives t_ok=False whenever T7 or T11 failed, and lines 360-361 return NOT_SUPPORTED.

5. analyze120.py:479-481 then sets L['H_REUSE'] to NOT_EVALUABLE but leaves `hr` unchanged. Line 491 tests the raw `hr == VD.NSUP`, so STOP_REUSE is added to `stops` and written to ROOT/STOP_REUSE (lines 493-497).

6. verdicts.json then has labels.H_REUSE = NOT_EVALUABLE and stops = ['STOP_B', 'STOP_REUSE']. That contradicts the protocol, which defines STOP_REUSE as "final: H_REUSE NOT_SUPPORTED (label marker)" (make_protocol120.py:155), and the prefreeze rule that labels after STOP_B are NOT_EVALUABLE (prefreeze_notes_120.md item 6).
 ...
- corrected_fix: In analyze120.py final(), base the STOP_REUSE marker on the label after the stop overrides, not on the raw hr. Replace line 491 `if hr == VD.NSUP:` with `if L['H_REUSE'] == VD.NSUP:`. STOP_ORACLE needs no change because `stop is None` already guards it, though it can also be written as `if L['H_EFF'] not in (VD.NEVL, VD.NRUN) and stop is None and not prac_adq` if symmetry is wanted. Under STOP_B, H_REUSE is then NOT_EVALUABLE, so neither the STOP_REUSE marker nor the `stops` entry is written.

## 14 [e1_bench_jobs/medium] CONFIRMED: The frozen protocol describes the m1 map stencil rule that was reverted, not the one the code runs
- file/line: experiments/ecro_oc120/make_protocol120.py 79-80 (vs corr120.py:212-214, 249-256)
- problem: make_protocol120 writes the 'candidate.object_local_state' text into oc120.json: 'm1 (+ first-order derivatives ...; a stencil node enters only where its state is valid and the branch exists)'. The frozen code does not do this. CorrMap.__init__ masks on exit-state validity only: good = okst[+] & okst[-] & okst[0], with no per-branch existence test. Its own docstring agrees: 'state validity only: a branch absent at a node enters with its tau = 0'. The plan (line 228) and prefreeze_notes item 6 say the same: the interim one-sided-difference change was reverted. Only the generated protocol text still describes the reverted variant.
- scenario: After the freeze, oc120.json says that m1 derivatives ignore stencil nodes where a stored branch is absent. The executed maps do difference across those nodes: tau = 0, and the stored ray continues the grazing refraction at a TIR onset. Lens m1 rows carry about 44 % TIR branch throughput, and they feed lens_transfer (ii), H_REUSE and the H_MAP map arms. Anyone reading those rows against the protocol would assume a different map construction from the one that produced the numbers, so the frozen protocol and the frozen code disagree on the candidate definition.
- fix: Replace the clause with the state-validity wording from corr120: a stencil node enters where its exit state is valid; a branch absent at a node enters with tau = 0, its stored ray continuing the grazing refraction at a TIR node. Then regenerate oc120.json before the freeze.
- reason: The claim holds. The amended snapshot contradicts itself on the m1 stencil rule.

1. make_protocol120.py:77-80 writes this into candidate.object_local_state of oc120.json: "m1 (+ first-order derivatives in the four slot coordinates; a stencil node enters only where its state is valid and the branch exists)".

2. corr120.py:249-256 (CorrMap.__init__) has no per-branch test. The mask is `good = okst[1+2d] & okst[2+2d] & okst[0]`. okst is only br['ok'] (line 243), which surface_hit (corr120.py:51) computes as exit-state validity. D is then `(vp[good] - vm[good]) / (2h)` over all nb branches and all 7 values, including tau.

3. corr120's own text says the opposite of the protocol clause. The docstring (lines 213-214) says "state validity only: a branch absent at a node enters with its tau = 0". The comment at 249-251 says "at a TIR node tau = 0 is the physical limit and the stored ray continues the grazing refraction". enumerate_branches (line 60) defines a branch that "does not exist" as tau = 0 (e.g. TIR exit), so "and the branch exists" can only mean nodes with tau = 0 are excluded. The code does not do that.

4. The history shows the clause is a leftover from the reverted interim change:
   - First snapshot (review_snapshot): make_protocol120 had no stencil clause, and the corr120 masking logic was identical to the current one.
   - oc120_dev4.tar and oc120_dev5.tar, read with tar -xO: both carry the new "branch exists" clause together with the reverted, state-validity-only corr120. The dev5 corr120 is byte-identical to snapshot2.
   - prefreeze_notes item 6 and design §9 (line 228) both say the interim one-sided-difference change was reverted.
   So the revert reached the code but not the protocol generator.

5. The trigger is concrete. Take a lens m1 slot (MAPS_FULL / ...
- corrected_fix: In make_protocol120.py:77-80, replace the m1 parenthetical with wording that matches corr120.py:249-256. For example: "m1 (+ first-order derivatives in the four slot coordinates by central differences at step 0.25 slot units; a derivative along a coordinate is zero unless the slot centre and both of its stencil nodes have valid exit states (outer side / observer test); there is no per-branch test: a branch absent at a node (exit TIR, truncated or lost internal ray) enters with tau = 0, and at an exit-TIR node its stored ray continues the grazing refraction; the linearisation error where branch topology changes inside a slot is measured, not repaired)". Then regenerate protocol/oc120.json. The make_protocol120.py entry in code_sha256 changes with the edit, so regenerate after editing and before the freeze commit.

## 15 [e1_bench_jobs/low] UNCERTAIN: The glass-table warm-up uses a different 'per' literal, so the timed build still compiles its kernels
- file/line: experiments/ecro_oc120/bench120.py 208-209 (tracer_b.py:848, 853)
- problem: The warm-up is build_glass_table(1, 1, 16, ...). For the coarse sphere (nslot 2048) this is one chunk with per = 16. The timed call is build_glass_table(1, 1, 4096, ...): two chunks of 2^22 lanes with per = 2048. tracer_b.build_glass_table computes slot = lane // per with a Python int, which Dr.Jit bakes into the generated kernels as a literal. slot stays lazy and is recomputed in the initial ray-intersect kernel and in every scatter kernel of the walk, through slot*4+c in the oc callback. So none of the warm-up's kernels match the timed call's, and code generation and compilation, including the OptiX module of the trace kernel, land inside the timed region. This is the refuter's point in review finding 41 ('a warm-up with a different samples value compiles different kernels'), so the amended fix is incomplete.
- scenario: bench.json glass_table_build_s_per_slot_sample, and the glass_table_build_estimate_s_at_16384 values extrapolated from it, include a one-time first-compile cost. The map build_s values come from warm enumerate kernels. A worklog comparison of G versus OCQ construction cost then carries a measurement artefact against G. The effect is smaller if Dr.Jit's on-disk kernel cache already holds the per = 2048 kernels from a development bench run. The numbers are descriptive only; no rule uses them.
- fix: Warm up with the same per as the timed call. build_glass_table(1, 1, 2048, seed + 6) gives one 2^22-lane chunk with per = 2048; repeating the timed arguments also works. Optionally report the median of two timed calls.
- reason: 
- corrected_fix: 

## 16 [e1_bench_jobs/low] UNCERTAIN: Temp files named with the final extension are picked up by the analysis globs after an interrupted save
- file/line: experiments/ecro_oc120/corr120.py 276 (with analyze120.py:226; also jobs120.py:186 with analyze120.py:329)
- problem: CorrMap.save writes M/map_<obj>_<lay>_o<k>.npz.tmp<pid>.npz and then calls os.replace. analyze120.storage_table globs M/map_*.npz, which matches the temp name, and only skips names that contain '_at_'. job_ref writes A/ref_<view>_p<k>.npy.tmp<pid>.npy, which matches qp_rows' glob ref_<view>_p*.npy. A rerun uses a new pid, so a temp file left by a killed writer is never overwritten or removed.
- scenario: A mapbuild process is killed during np.savez. Examples: an OOM kill, a manual stop, or the chain's on_term doing kill -TERM 0 while a map of up to 248 MB is being saved. On restart, stage M rebuilds the map, but the truncated temp file remains. storage_table then calls np.load on it and gets BadZipFile, so 'analyze120.py ROOT gate1' exits non-zero. The ERR trap writes FAILED, and every later restart fails at GATE1 the same way until someone deletes the file by hand. For references, a stale temp from job_ref is either loaded as an extra pass (a duplicated P pass) or makes final() raise. finish() only logs that failure, then writes ALLDONE without analysis.json or verdicts.json. A temp file that was complete but never renamed is only double-counted (maps: the same key and bytes).
- fix: Write through a file handle to a name that the globs cannot match, for example 'with open(f"{path}.tmp{pid}", "wb") as f: np.savez(f, ...)' and the same with np.save. Or skip names containing '.tmp' in both globs.
- reason: 
- corrected_fix: 

## 17 [e1_bench_jobs/low] CONFIRMED: gpu_exclusive reads True when the nvidia-smi query fails or a process reports non-numeric memory
- file/line: experiments/ecro_oc120/bench120.py 40-56, 226
- problem: _smi returns '' on any error or timeout. gpu_state then sees no apps, so 'others' is empty. Inside the parse loop, a compute app whose used_memory is not numeric (for example '[N/A]') raises ValueError at float(mem). The loop catches the error and drops the whole entry, pid included. gpu_exclusive = not g0['others'] and not g1['others'] is therefore True whenever the query fails or a foreign process reports N/A memory.
- scenario: Another user's GPU job runs during Stage E with its memory reported as N/A, or nvidia-smi is briefly unavailable or times out (10 s limit). bench.json and analysis.json costs then record gpu_exclusive True, and the wall-time labels claim exclusive-GPU timings that were taken under contention. The flag is descriptive; no rule uses it.
- fix: Record any app whose pid parses, with mib None when the memory is non-numeric. Set gpu_exclusive to None (unknown) when either query returned no output.
- reason: The claim reads the code correctly. I checked it in the snapshot (experiments/ecro_oc120/bench120.py). Severity low is right.

**Code path**
- **_smi (lines 40-44).** It returns '' on any exception: TimeoutExpired after 10 s, a missing nvidia-smi, or an OSError. When nvidia-smi exits non-zero, run() does not raise (check=False), so _smi returns the error text instead. That text has no 'pid, mem' shape, so line 51 raises ValueError at the unpack, line 53 catches it, and the line is skipped. The end result is the same: no apps.
- **Non-numeric memory (line 52).** For a line like '4242, [N/A]', int(pid) succeeds but float(mem) raises inside the dict literal before append runs. Lines 53-54 swallow the error, so the foreign pid disappears.
- **The flag (line 226).** gpu_exclusive = not g0['others'] and not g1['others']. It is therefore True whenever both snapshots (line 115 and line 224) miss a foreign process, whether through a failed query or unparsable memory. The documented meaning (docstring lines 1-2) is "whether the GPU was exclusive". The check therefore fails open, which is the opposite of the intent of first-review finding 46 ("refuse or flag the run when the GPU is not exclusive").
- **Propagation.** analyze120.py:427 copies the flag into analysis.json costs. No rule reads it: verdicts120.h_eff uses only costs['ray_ok']. So the error is purely descriptive, as the claim says.

**Qualifications (none of them refute the claim)**
1. The flag reads True only if *both* snapshots miss the foreign process. If either one lists it, the flag is False.
2. On LabServer69 (CentOS, driver 550.54.15, RTX 3090) per-process used_memory is normally numeric. '[N/A]' is mainly what Windows WDDM reports, so that trigger is unlikely there. A 10 s timeout or an NVML failure is rare but p ...
- corrected_fix: Change the following, all in bench120.py except item 5.

1. **_smi.** Return None on any exception or a non-zero returncode, and r.stdout otherwise. This separates a failed query from a successful empty listing.

2. **gpu_state, query result.** If out is None, set ok=False.

3. **gpu_state, parsing.** For each non-empty line, split on ','.
   - If int(parts[0]) fails, append the raw line to 'unparsed'.
   - Otherwise append {'pid': pid, 'mib': float(parts[1]) if it parses else None}.
   - Set ok = (out is not None) and not unparsed.
   - Keep util_mem, using None if that query failed.

4. **Line 226.** Set R['gpu_exclusive'] = None unless g0['ok'] and g1['ok'] are both true. When both are true, set it to (not g0['others'] and not g1['others']). Also store the raw snapshots, which is already done.

5. **Optional, in analyze120.py.** In cost_decomposition (lines 367 and 374), derive the status suffix from costs['gpu_exclusive'] instead of hard-coding 'GPU alone':
   - True → 'GPU alone'
   - False → 'foreign compute process present'
   - None → 'GPU exclusivity unknown'

## 18 [e1_bench_jobs/low] CONFIRMED: Protocol exposure entry for development chain 4 understates what was seen, and the full-budget check is missing
- file/line: experiments/ecro_oc120/make_protocol120.py 40-42 (snapshot protocol/prefreeze_notes_120.md; plan lines 186-187)
- problem: In the reviewed snapshot, DEV_EXPOSURE records chain 4 as 'seen': 'end-to-end execution check of the amended chain', with 'changed_after': 'recorded in the pre-freeze notes'. Chain 4 actually produced GATE1 rows, E1 values on the development lights, bench ray ratios and final labels, including H_REUSE under the label-preservation rule. The plan says the H_REUSE scene-level rule, the canonical-versus-rebuilt map comparison of the MAPS_REBUILT 'rb_' arms, was adopted after that result and is 'disclosed in the pre-freeze notes'. The snapshot's notes have no chain-4 section, and neither the notes nor DEV_EXPOSURE mention the 16-launch full-budget development check. A newer copy of the notes in the scratchpad (outside the snapshot) has a chain-4 section, so the notes may already be partly fixed; DEV_EXPOSURE in the code still needs the change.
- scenario: From the frozen oc120.json alone, a reader cannot tell that the H_REUSE decision rule and its rebuilt-map arms were chosen after development values were seen. The O and reference-contract values of the full-budget check are also absent from the exposure record, contrary to the project's exposure-disclosure discipline.
- fix: Extend DEV_EXPOSURE's chain-4 'seen' field to list the GATE1, E1, bench and label values seen. Add the 16-launch full-budget check as its own entry. State in 'changed_after' that the H_REUSE scene-level rule (MAPS_REBUILT comparison) was adopted after chain 4, and make sure the frozen notes contain the same.
- reason: Checked end to end in review_snapshot2. The live worktree's make_protocol120.py and prefreeze_notes_120.md are byte-identical to the snapshot.

(1) make_protocol120.py:40-42 sets the chain-4 entry to 'seen': 'end-to-end execution check of the amended chain' and 'changed_after': 'recorded in the pre-freeze notes'. Line 163 embeds DEV_EXPOSURE verbatim as oc120.json 'development_exposure'. Nothing else adds to it.

(2) The snapshot's protocol/prefreeze_notes_120.md has 134 lines and no chain-4 section. Chain 4 appears only at lines 133-134, about the stageB120 print crash. Disposition 14 (line 104) still states the superseded label-preservation H_REUSE rule ('every evaluable pair must keep ADEQUATE'). That contradicts the snapshot's verdicts120.h_reuse (lines 318-362), which decides on reused minus rebuilt (rb_ arms from views120.MAPS_REBUILT, line 35; REUSE_MARGIN 0.01) and makes label preservation descriptive.

(3) Plan lines 185-187 (OPTICAL_CORRESPONDENCE_DIELECTRIC_V1.md) say chain 4 showed label changes (a lens map at the rotated pose) and that the rule was changed after that result, 'disclosed in the pre-freeze notes'. The snapshot's notes contain no such disclosure.

(4) No file in the snapshot mentions the 16-launch full-budget check: grep finds no 'full-budget', 'devfull' or '16 launch' in make_protocol120.py, the notes or the plan. The check script is scratchpad/wl120/devfull_check.py; it prints O and reference-contract eps, SE and contract outcome per material ROI from ~/rest_oc120/devfull.

(5) The newer notes copy outside the snapshot (scratchpad/wl120/prefreeze_notes_120.md, lines 135-164) proves what was seen. It lists chain-4 GATE1 values, E1 on the development lights (Cpush_D 0.044 / 0.016, opq8 0.337 / 0.092), bench ray ratios (0.053 / 0.305 / 0.046 / 0 ...
- corrected_fix: Change make_protocol120.py DEV_EXPOSURE, a hashed code file, so do it before the freeze, and regenerate oc120.json.

(a) Chain-4 entry 'seen': list what was actually seen.
- Stage B: all contract tests passed.
- GATE1: S_VCS / S_VCC / S_V0 rows, including ocq_S<l> and the map and G values.
- E1 on development lights 96-127: Cpush_D, opq8 and C8 for the sphere and the lens, and the push timings.
- Bench: ray ratios and map ratios.
- Final labels at 1/8 budget, including optical NOT_SUPPORTED and H_REUSE NOT_SUPPORTED under the label-preservation rule.
- The finding that the 2-launch jackknife SE was unreliable.

(b) Chain-4 entry 'changed_after': name the changes explicitly.
- H_REUSE decision rule changed from label preservation to reused-vs-rebuilt: MAPS_REBUILT rb_ arms (4 maps added to stage M), REUSE_MARGIN 0.01; label preservation made descriptive.
- D1 / D2 concurrency raised from 4 to 6.
- stageB120 final-print fix.

(c) Add a separate entry for the full-budget check.
- run: devfull_check.py.
- regime: development seeds, 512 spp = 16 launches per seed.
- views: S105_V0, L_V0, S_moved_V0.
- seen: O and reference-contract eps / SE / energy per material ROI (all pass), and S_moved_V0 m1_coarse_m4 0.070-0.075.
- changed_after: no rule changed by this check; it informed the H_REUSE decision together with chain 4.

(d) Add an entry for development chain 5 if it runs before the freeze.

(e) Append the chain-4 / full-budget section (now only in scratchpad/wl120/prefreeze_notes_120.md) to protocol/prefreeze_notes_120.md before the freeze, so that plan lines 186-187 and 'changed_after' point to a real disclosure. Disposition 14 is then superseded by that section, append-only.

(f) Optionally, add one sentence to the h_reuse docstring: the decisive rule was adopted after development chain 4 and the full-budget check (see development_exposure). The rule text frozen in oc120.json then carries the timing itself.

## 19 [exec_protocol/high] UNCERTAIN: The lens label is always NOT_EVALUABLE because small LZ_V0 ROIs can never be reference-qualified
- file/line: experiments/ecro_oc120/analyze120.py 391-395, 411-412 (with verdicts120.py:311-313, 421-422, 441-442; make_protocol120.py:120-121, 131-132)
- problem: final() sets `_ref_ok` only for material ROIs whose pt120_vs_cam row has a launch-jackknife SE (the k2 set). Every other material ROI gets `_ref_ok = None`. lens_transfer takes every material ROI of LZ_V0 and LZ_VCL (lens_rois) and returns NOT_EVALUABLE if any of them is not reference-qualified. LZ_V0's annulus and floor_near have 0 and 5 full 8x8 blocks. That count comes from the ROI geometry, not the budget, so these rows always fall back to the block bootstrap (< 20 full blocks) and can never enter k2. Phase 1 requires lens to be SUPPORTED or CONDITIONAL. The protocol text has the same gap: 'statistics' says the reference contract applies 'on every material ROI', and 'controls' says the O contract does too. In code both apply only to launch-jackknife rows. As a result, O is never checked on S_V0:floor_caustic (share 0.86, 0 full blocks) or on LZ_V0:annulus.
- scenario: The WL119B Stage D export uses the same camera, RES, budget and CB.rois (evaluation/119B/stageD_output_representation_contrasts_candidates_selection_validation.json). There, LZ_V0:annulus has 401 px, class-2 share 0.430 and 0 full blocks; LZ_V0:floor_near has 1391 px, share 0.154 and 5 full blocks; both are recorded as se_kind 'block_bootstrap (fallback: < 20 full blocks)'. In the primary run both are material, both get `_ref_ok` None, and lens_transfer returns NOT_EVALUABLE whatever the data (NOT_SUPPORTED only if O fails on another lens ROI). phase1 then always lists 'unresolved physical evidence (lens)', so Phase 1 can never be demonstrated.
- fix: Make the qualification rule and the lens ROI set consistent before the freeze. Either evaluate the pt120_vs_cam contract with the bootstrap SE on bootstrap-SE rows (the class-1 contract already does this), or define lens_rois and O-scan eligibility as launch-jackknife material ROIs. State the eligibility rule in the protocol 'statistics' and 'controls' text, and add a test_verdicts case with a bootstrap-SE material lens ROI.
- reason: 
- corrected_fix: 

## 20 [exec_protocol/medium] UNCERTAIN: The chain accepts evidence seeds at a reduced budget (DEV 0 with SCALE > 1)
- file/line: experiments/ecro_oc120/chain120.sh 13, 20-26, 44 (analyze120.py:272-282, 509)
- problem: DEV defaults to 0, and SCALE is only range-checked (1..64). A run with DEV 0 and SCALE 2-64 therefore consumes the evidence seed streams at a non-frozen budget. regime() checks only ROOT/DEV and the camera seeds. verdicts.json records no SCALE or per-view spp, so such a run produces a verdicts.json with regime.dev=false that looks like evidence; only the fig120 banner and the chain.log START line show the scale.
- scenario: After the freeze, an operator starts a development re-check as `bash chain120.sh ~/rest_oc120/devchk 8`, omitting DEV. The protocol, code and input checks pass. The camera passes use the primary seeds, so the primary's first launches per seed are computed and seen. verdicts.json is labelled as the evidence regime, with labels computed at 64 spp.
- fix: Refuse DEV 0 unless SCALE = 1, or make DEV a required argument. Record SCALE and per-view spp in verdicts.json, and fail regime() when a view's spp differs from the frozen PL.SPP.
- reason: 
- corrected_fix: 

## 21 [exec_protocol/medium] UNCERTAIN: Jobs run outside the chain default to evidence seeds and evaluation lights
- file/line: experiments/ecro_oc120/jobs120.py 34 (e1_120.py:52-53)
- problem: `DEV = os.environ.get('OC120_DEV', '0') == '1'`, and E1 sets DEVRUN and HO the same way. Any job run outside the chain without exporting OC120_DEV=1 (a manual check, smoke or re-run) therefore uses the primary seed streams, and for E1 the evaluation lights 128-159. Seeds are deterministic, so such a run reproduces that job's primary output exactly.
- scenario: Suppose the 16-launch full-budget check was run as `python jobs120.py ROOT cpass S_VCS 0 512` without OC120_DEV=1. It would then have computed the exact primary camera pass for that view and seed before the freeze. Nothing in the snapshot records which regime that check used. Each cp file stores 'dev' and 'seed', so this can be checked.
- fix: Refuse to run when OC120_DEV is unset instead of defaulting to evidence. Check the stored dev and seed fields of the full-budget check's files, and record its regime in the development exposure.
- reason: 
- corrected_fix: 

## 22 [exec_protocol/medium] UNCERTAIN: The development exposure record is incomplete and partly stale
- file/line: experiments/ecro_oc120/make_protocol120.py 19-43 (30, 40-42); protocol/prefreeze_notes_120.md:69-72
- problem: DEV_EXPOSURE has no entry for the 16-launch full-budget check: its views, seed regime, and what was seen (contract outcomes on the checked views). The development chain 4 entry lists only 'end-to-end execution check', yet chain 4 produced GATE1 rows and labels and E1 values on the development lights, and showed that the launch-jackknife SE is unreliable at 2 launches. That entry's changed_after points to the pre-freeze notes, which record only the stageB print fix. Later changes (ray_ratio nested by kind, bench keys moved, concurrency 6) are not listed. The chains 1-3 entry says 'concurrency 4', and notes item 5 says 3->4, but chain120.sh and the protocol 'chain' list run D1 and D2 at 6. Notes item 6 says 'STOP_MAP / STOP_INPUT -> later stages NOT_RUN', which the current code contradicts: STOP_MAP is not a chain stop.
- scenario: A reader of oc120.json cannot tell that full-budget contract values were seen before the freeze, or which code changes followed them. The frozen protocol also misstates the execution concurrency.
- fix: Before generating oc120.json, add entries for chain 4's observed values and for the full-budget check (regime, views, values seen, changes made afterwards). Correct the concurrency and STOP_MAP statements.
- reason: 
- corrected_fix: 

## 23 [exec_protocol/medium] UNCERTAIN: ALLDONE is written even when the final analysis fails, including the seed-regime refusal
- file/line: experiments/ecro_oc120/chain120.sh 82-86 (header 10-11; analyze120.py:385-387)
- problem: finish() swallows a failing `analyze120.py final` (`|| log ...`), then runs fig120 and touches ALLDONE, although the header promises FAILED on any error. The seed-regime check added in the amendments raises SystemExit, so it only produces a log line. final() writes its outputs only at the end, so any older analysis.json or verdicts.json on the ROOT stays in place, and fig120 renders from it (or from the GATE1.json rows).
- scenario: The primary chain is restarted after a D2 failure, and final raises (a regime mismatch, a truncated file, or any exception). The ROOT gets ALLDONE while verdicts.json is stale or missing, and the figures are rebuilt from stale or GATE1-only data. A watcher or packaging step keyed on ALLDONE proceeds.
- fix: Treat a final-analysis failure as FAILED (or write a distinct marker), and delete analysis.json and verdicts.json before re-running final.
- reason: 
- corrected_fix: 

## 24 [exec_protocol/low] UNCERTAIN: The declared effect of STOP_MAP is not implemented
- file/line: experiments/ecro_oc120/make_protocol120.py 149-152 (analyze120.py:431-432, 448, 487-490; verdicts120.py:261-269, 429-431)
- problem: The protocol says that under STOP_MAP the compressed maps stop as candidates and the chain continues with the exact-traversal configuration. In code, STOP_MAP only writes a marker. D2 still evaluates every map, and final() still admits the map x S<l> arms into the H_EFF candidates, the practical frontier, STOP_ORACLE's adequate-practical list and lens criterion (ii). H_REUSE is decided entirely by map pairs.
- scenario: GATE1 writes STOP_MAP. In the final, ocq_S2 misses ADEQUATE on one gated ROI, m1_coarse_m1_S2 is ADEQUATE and ray_ok['map'] is True. H_EFF is then SUPPORTED through a map arm that the protocol says was stopped. The dev values make STOP_MAP unlikely to fire, so the practical impact is low.
- fix: Either exclude map arms from final labels when STOP_MAP is in GATE1's stops, or change the protocol text.
- reason: 
- corrected_fix: 

## 25 [exec_protocol/low] UNCERTAIN: Temp files from atomic writes match the analysis globs
- file/line: experiments/ecro_oc120/analyze120.py 226-232, 329-333 (producers: corr120.py:274-279, jobs120.py:186)
- problem: CorrMap.save writes `M/map_<..>.npz.tmp<pid>.npz`, and job_ref writes `A/ref_<view>_p<k>.npy.tmp<pid>.npy`, before os.replace. storage_table globs `map_*.npz` and parses such a temp file to the same arm name (e.g. 'm1_coarse_m1'). qp_rows globs `ref_<view>_p*.npy` and counts the temp file as a reference pass. A job killed mid-write (on_term's `kill -TERM 0`, or an OOM kill) leaves these files behind, and a restart does not remove them.
- scenario: The chain is stopped while a map is being saved. On restart, stage M rebuilds the map, but GATE1's storage_table calls np.load on the truncated temp zip and raises BadZipFile. The chain then fails at line 100 on every restart until someone deletes the file. A truncated reference temp crashes final, which is then swallowed into ALLDONE. A complete one adds a duplicate pass (the rerun uses the same seed), which shrinks P_se in the Q-vs-P rule.
- fix: Write temp files under a name the globs cannot match (e.g. a leading '.' or a tmp/ subfolder), or tighten the globs (e.g. regex `ref_<view>_p\d+\.npy$`, `map_[^.]*\.npz$`).
- reason: 
- corrected_fix: 

## 26 [exec_protocol/low] UNCERTAIN: The read-only input hashes are not frozen in the protocol
- file/line: experiments/ecro_oc120/make_protocol120.py 1-3, 166-168 (chain120.sh:59-70)
- problem: The make_protocol120 docstring says the protocol carries code and input hashes, but oc120.json carries only the input names. The chain hashes the six inputs at the first start of a ROOT and later checks them only against that ROOT-local record, so their state at freeze time is never compared.
- scenario: A WL119B C/ file (e.g. f1exact_sph_L1.npz) or the WL119A exc.npz is regenerated or replaced on LabServer69 between the freeze and the primary start. The first start records the new hash, and every later check passes.
- fix: Put the sha256 of the six inputs into oc120.json, and compare against them on the DEV 0 path.
- reason: 
- corrected_fix: 

## 27 [exec_protocol/low] UNCERTAIN: Code identity is checked only at chain start, and the protocol file is not tied to the run
- file/line: experiments/ecro_oc120/chain120.sh 38, 44-58
- problem: The DEV 0 hash check runs once, at start. Each job starts a fresh interpreter and re-imports the code hours later, and bash reads chain120.sh incrementally. The sha256 of oc120.json is not logged, and COMMIT is an unverified file, so an oc120.json regenerated on the server would pass the check trivially. The hash scheme itself is consistent: basename keys relative to HERE, imported keys relative to HERE.parent, CRLF normalised on both sides, and the import list covers every module the jobs and analysis load.
- scenario: During the primary run, the ~/rest_oc120/repo tree, which the dev roots also use, is redeployed for a development re-check. D2, E and final then run the new code, and chain.log still shows only the start's 'code sha256 verified'.
- fix: Repeat the hash check in stage() and before finish. Log sha256(protocol/oc120.json) and the git commit. Alternatively, run the primary from an immutable copy of the tree.
- reason: 
- corrected_fix: 

## 28 [exec_protocol/low] UNCERTAIN: D2 runs 6 lens passes at once despite a recorded ~4 GB per lens process
- file/line: experiments/ecro_oc120/chain120.sh 99, 104 (plan120.py:29-31; jobs120.py:141; prefreeze_notes_120.md:69-70)
- problem: The notes record that 3 lens processes used 12 GB, about 4 GB each. D2 sorts all 16 lens camera passes first, so its 6 slots start as 6 lens passes, about 24 GB on a 24 GB RTX 3090. LZ_moved_VCL and LZ_rot_VCL also build a second, canonical scene. The runner retries a failed job only once, at the end of the queue, under the same concurrency. The orchestrator's ~3.4 GB per pass would leave about 3.6 GB of headroom; the recorded 4 GB leaves none.
- scenario: Two lens passes hit OOM at the start of D2, and their retries meet the same contention. The runner exits 1, the chain writes FAILED, and someone has to restart it by hand (the chain resumes; no evidence is corrupted).
- fix: Use a measured safe concurrency for the lens block, or interleave lens and sphere passes. Record the full-budget per-process memory that justifies 6.
- reason: 
- corrected_fix: 

## 29 [exec_protocol/low] UNCERTAIN: The STOP_REUSE marker contradicts the overridden H_REUSE label
- file/line: experiments/ecro_oc120/analyze120.py 479-481, 491-497
- problem: Under STOP_B, L['H_REUSE'] is overridden to NOT_EVALUABLE (under STOP_INPUT, to NOT_RUN). The STOP_REUSE marker and the stops list, however, are derived from the raw hr.
- scenario: Stage B fails on T7 or T11. The chain stops with STOP_B. final writes labels.H_REUSE = NOT_EVALUABLE but also adds STOP_REUSE ('H_REUSE NOT_SUPPORTED') to verdicts.json stops and creates the ROOT/STOP_REUSE marker.
- fix: Derive STOP_REUSE from L['H_REUSE'] rather than from the raw hr.
- reason: 
- corrected_fix: 

## 30 [exec_protocol/low] UNCERTAIN: Chain edge cases: a relative ROOT, refusals without a marker, and an inherited lock fd
- file/line: experiments/ecro_oc120/chain120.sh 13-17, 23, 33, 36, 45/56/68, 71
- problem: (a) A relative ROOT resolves against the invocation directory before `cd "$HERE"` (lock, SCALE/DEV records, marker removal) and against HERE afterwards. The first log after the cd fails, and on_err cannot write FAILED. (b) Refusals after line 33 (missing protocol, code or input mismatch) exit without writing FAILED, although ALLDONE and FAILED were just removed. (c) fd 9 (the flock) is inherited by the background nvidia-smi monitor and by runner120.py.
- scenario: (a) `bash chain120.sh primary 1 0` dies at line 39, and ROOT ends with neither FAILED nor ALLDONE. (b) A watcher polling only the markers waits indefinitely after a refusal. (c) If bash is SIGKILLed, the orphaned monitor keeps the lock, and every restart is refused with 'another chain holds the lock'.
- fix: Resolve ROOT to an absolute path first. Write a REFUSED or FAILED marker on refusal. Start the monitor and the runner with `9>&-`.
- reason: 
- corrected_fix: 

## 31 [exec_protocol/low] UNCERTAIN: package120 cites a hash list nothing produces and does not flag development roots
- file/line: experiments/ecro_oc120/package120.py 49, 60, 100, 104-108
- problem: index.html says the raw results' sha256 list is raw_results_sha256_labserver69.txt, but no chain or analysis step produces that file, and the package silently skips it when it is absent. The package never reads verdicts.json 'regime' or ROOT/SCALE, and labels each copy 'LabServer69 ~/rest_oc120/primary' whatever SRC is. Separately, the package and figure scripts do not fail on the amended keys: neither reads costs['ray_ratio'], and the bench keys fig8 reads exist.
- scenario: If the run root is copied without a hand-made hash list, the reviewer package references a missing file. If a development root is packaged by mistake, index.html shows its labels as scoped verdicts with no development notice; only the figures carry the banner.
- fix: Generate the raw hash list in finish(), or fail the packaging when it is missing. Show regime and SCALE on the page, and refuse development roots unless explicitly forced.
- reason: 
- corrected_fix: 
