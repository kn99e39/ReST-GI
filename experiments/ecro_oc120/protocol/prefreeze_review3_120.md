# WL120 pre-freeze adversarial review, third (2 lenses on the diff after the second review) (2026-12-06)

Read-only reviewers and refuters; no measurement was made. Line numbers refer to the reviewed snapshot. Dispositions: prefreeze_notes_120.md. Refuter reasons abridged to 1,800 characters; an empty reason means no refuter ran (usage limit).

## 0 [rules_analysis/medium] CONFIRMED: Phase 1 names the pre-override H_EFF cause after STOP_B has set H_EFF to NOT_EVALUABLE
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot3/experiments/ecro_oc120/verdicts120.py 517-518 (phase1); analyze120.py 491-493 (STOP_B override) and 499-500 (why passed to phase1)
- problem: phase1 tests `k == 'H_EFF' and why.get('H_EFF_cause')` before the INC/NEVL branch. final() passes `he_why['cause']`, which h_eff computed before the STOP_B override set L['H_EFF'] = NOT_EVALUABLE. This round fixed STOP_ORACLE / STOP_REUSE to use the final labels, but the H_EFF blocker still comes from the pre-override label. That contradicts the phase1 docstring ('unresolved physical evidence (<label>)' for NOT_EVALUABLE) and the STOP_B text ('semantics not established: nothing else is evaluable'). The H_REUSE and lens causes are not affected because their branches come after the NEVL check.
- scenario: GATE1 hits STOP_B after D1. For example, pt120_vs_pt fails on S_VCC ceiling (cause 'reference'), or O fails on a gated ROI. On the D1 rows only ocq_S4 / ocq_S8 are ADEQUATE on every gated ROI (dev chain 4: S_VCC ocq_S2 0.23, S4 0.09, S8 0.018), and there is no bench. Both arms lie above S_G_MAX, so h_eff returns CONDITIONAL with cause 'computational cost'. final() then sets H_EFF to NOT_EVALUABLE, but phase1['blockers'] still contains 'computational cost'. I reproduced this with the frozen functions on synthetic rows; the output was ['computational cost', ..., 'unresolved physical evidence (reference not qualified)'].
- fix: In final(), pass 'H_EFF_cause' only when L['H_EFF'] == he (the label was not overridden). Alternatively, move the H_EFF branch below the NRUN/INC/NEVL handling and keep the 'ray cost not measured' wording only for a non-overridden NEVL. Add a STOP_B case to test_phase1_derived_blockers.
- reason: I traced the code from start to finish and reproduced the defect with the frozen functions.

How the defect is reached:
- chain120.sh:122-125 runs D1, then GATE1. If GATE1 sets STOP_B, the chain calls finish, which runs final().
- In final(), h_eff runs on the D1 rows of S_V0, S_VCS and S_VCC (analyze120.py:460). That is before the STOP_B override at analyze120.py:491-493.
- Stage E has not run, so there is no bench and costs['ray_ok'] is {'exact': None, 'map': None}.
- Suppose the only practical arms ADEQUATE on every gated ROI are at level 4 or 8. The notes show this pattern: S_VCC ceiling ocq_S2 INADEQUATE, S4 0.09, S8 0.018. Their storage is 6,635,520 and 27,869,184 bytes, both above S_G_MAX (6,291,456).
- So stor_ok is empty, cand is not empty, and h_eff returns CONDITIONAL with cause 'computational cost' (verdicts120.py:309-310).
- STOP_B then sets L['H_EFF'] to NOT_EVALUABLE. Even so, analyze120.py:500 passes he_why['cause'] as H_EFF_cause.
- In phase1, the H_EFF branch (verdicts120.py:517-518) comes before the INC/NEVL branch at line 521. It therefore adds 'computational cost'.

Reproduction (python -B, frozen verdicts120, synthetic rows):
- h_eff before the override: CONDITIONAL, cause 'computational cost'.
- With the STOP_B labels, the blockers were ['computational cost', 'unresolved physical evidence (H_COMPOSE)', ..., 'unresolved physical evidence (reference not qualified)'].
- With the semantics cause, 'computational cost' appears next to 'optical representation'.
- A second leak: if every practical arm is INADEQUATE somewhere, the blocker 'external-field sufficiency (no practical configuration adequate)' is added under STOP_B in the same way.

Why this is a defect:
- The STOP_B comment says "semantics not established: nothing else is evaluable".
- The phas ...
- corrected_fix: In analyze120.py final() (line 500), pass the H_EFF cause only when no chain stop overrode the label:
  'H_EFF_cause': he_why.get('cause') if stop is None else None
Under STOP_B, H_EFF (NOT_EVALUABLE) then reaches phase1's INC/NEVL branch and names 'unresolved physical evidence (H_EFF)'. STOP_INPUT already makes H_EFF NOT_RUN. Under STOP_MAP, stop is None and h_eff already excludes the maps, so its cause is kept.

Do not use the alternative condition L['H_EFF'] == he. It fails when h_eff itself returned NOT_EVALUABLE ('ray cost not measured') and STOP_B also sets NOT_EVALUABLE: the labels match, so the cause computed before the override would still pass.

Add a regression test. It should check that phase1 on the STOP_B label set, with optical NOT_EVALUABLE and cause 'reference' (or NOT_SUPPORTED) and H_EFF_cause None, gives no 'computational cost' or 'external-field sufficiency ...' blocker. Alternatively, move the cause selection into a small pure helper in verdicts120 that takes (stop, he_why) and test that helper. Then regenerate code_sha256 in protocol/oc120.json before the freeze.

## 1 [rules_analysis/medium] CONFIRMED: label_optical returns NOT_EVALUABLE on a reference-only gate failure even when O fails on a scanned ROI; the docstring says NOT_SUPPORTED
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot3/experiments/ecro_oc120/verdicts120.py 126-132 (docstring and code); analyze120.py 493 (same in the STOP_B override)
- problem: The frozen docstring has two overlapping 'iff' clauses with no precedence: 'NOT_SUPPORTED iff the Stage B gate fails for semantics ... or O fails its contract on a scanned ROI' and 'NOT_EVALUABLE iff the gate fails only on a reference contract, or no ROI is scanned'. The code returns NEVL for bg cause 'reference' before it looks at oscan, and final()'s STOP_B override does the same (`L['optical'] = NEVL if cause == 'reference' else NSUP`). A measured O failure on a reference-qualified ROI is therefore hidden. This is the opposite of the principle this round adopted for lens_transfer: a measured failure is not hidden by an unqualified reference.
- scenario: STOP_B at GATE1 because pt120_vs_pt fails on S_VCC ceiling; ocq_x and the contract tests pass, so the cause is 'reference'. final() scans the other ROIs of the gated views. S_V0 walls is material, has launch-jackknife support and _ref_ok True, but its ocq_x energy ratio is 0.8. oscan['failed'] == ['S_V0:walls'] and ok is False, yet label_optical returns NOT_EVALUABLE (reproduced). final() also overrides optical to NOT_EVALUABLE, and phase1 names 'unresolved physical evidence (reference not qualified)' instead of 'optical representation'. Dev chain 4 shows O failures on walls ROIs are realistic.
- fix: Check `oscan['ok'] is False` before the reference-cause return, both in label_optical and in final()'s STOP_B override. Otherwise state the intended precedence explicitly in the frozen docstring. Add this overlap case to test_optical_ignores_zero_signal_rois, which currently covers the reference cause only with oscan ok True.
- reason: The claim is correct. I traced it through the code and reproduced it with the pure rule functions (run with python -B, so nothing was written).

**Code:** In verdicts120.py:131-132, `if not bg['pass']: return NEVL if bg.get('cause') == 'reference' else NSUP` returns before the `oscan['ok'] is False -> NSUP` check at 133-134. analyze120.py:493 repeats the same precedence after STOP_B (`L['optical'] = VD.NEVL if bg.get('cause') == 'reference' else VD.NSUP`). Both lines are new in this round: diff_round3.patch shows the old code was `if not bg['pass'] or oscan['ok'] is False: return NSUP` and `L['optical'] = VD.NSUP`. So this round's fix introduced the problem.

**Frozen text:** The label_optical docstring is copied into protocol/oc120.json through RULE_FUNCS. It says "NOT_SUPPORTED iff ... or O fails its contract on a scanned ROI". o_contract_scan only scans reference-qualified rows (`_ref_ok` True), so a scanned failure is always a measured O failure. The docstring's NOT_EVALUABLE clause ("the gate fails only on a reference contract") overlaps with that clause, and the text gives no order between them. The code violates the NOT_SUPPORTED clause. This round stated an order explicitly for H_MAP and lens_transfer. For the lens, the notes adopt the rule that "a measured failure on a qualified ROI is no longer hidden by an unqualified one".

**Reachable on primary data:**
- After a GATE1 STOP_B, chain120.sh:125 calls finish, which runs `analyze120.py final`.
- final() loads every ROI of the D1 views S_V0 / S_VCS / S_VCC; rows_parallel skips the views that were never rendered.
- It sets `_ref_ok` per ROI from pt120_vs_cam (lines 400-405), and line 424 scans O on those rows.
- A walls ROI (common_d01.rois) at 16 launches per seed has jackknife support. Walls ROIs were material  ...
- corrected_fix: verdicts120.label_optical: put the measured failure first:
    if not bg['pass'] and bg.get('cause') != 'reference':
        return NSUP
    if oscan['ok'] is False:            # a measured O failure on a reference-qualified ROI is not hidden by a reference-only gate failure
        return NSUP
    if not bg['pass'] or oscan['ok'] is None:
        return NEVL
    ... (unchanged SUP / CON / INC)
Docstring: state the order explicitly ("Order: NOT_SUPPORTED iff the gate fails for semantics or O fails on a scanned ROI; then NOT_EVALUABLE iff the gate fails only on a reference contract or no ROI is scanned; ..."). The other option is to state NOT_EVALUABLE precedence explicitly in both label_optical and b_gate, if that is the intended rule.
analyze120.final line 493: use `L['optical'] = opt`, since label_optical already handles a failed gate and bg is recomputed from the same GATE1 data. Or write `L['optical'] = VD.NSUP if (bg.get('cause') != 'reference' or oscan['ok'] is False) else VD.NEVL`.
phase1 needs no change: its 'reference not qualified' branch applies only when the label is NOT_EVALUABLE.
test_verdicts120.test_optical_ignores_zero_signal_rois: add `assert V.label_optical({'pass': False, 'cause': 'reference'}, sc2, V.SUP, rows) == V.NSUP`.

## 2 [rules_analysis/low] REFUTED: phase1 skips the optical blocker whenever H_MAP fails, also when optical is INCONCLUSIVE because ocq_x is not ADEQUATE
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot3/experiments/ecro_oc120/verdicts120.py 515-516 (docstring 504-505)
- problem: The docstring says optical names no blocker of its own only 'when its failure comes only from H_MAP'. The code skips optical for every lab in (CON, INC) whenever 'H_MAP' is in fail. But label_optical also returns INC when H_MAP is CON or NSUP and ocq_x is not ADEQUATE on every gated ROI. That failure comes from the exact correspondence, not from H_MAP, and it is never named.
- scenario: H_MAP is CONDITIONAL (e.g. m1_f8_m4 is adequate only above S_G_MAX) and ocq_x is PRECISION_LIMITED on S_VCC ceiling (SE > 0.015). Optical becomes INCONCLUSIVE, but the blockers list only 'optical representation' from H_MAP; 'unresolved physical evidence (optical)' is missing.
- fix: Skip optical only when lab == CON, or when lab == INC and H_MAP is INC / NEVL (the case where optical's INC comes from H_MAP).
- reason: The claim describes the code correctly, but it misreads what the docstring means by "its failure". So this is not a mismatch between docstring and code, and no blocker is lost.

What the code does (checked):
- `verdicts120.py:139-141`: when H_MAP is CONDITIONAL or NOT_SUPPORTED and `ocq_x` is not ADEQUATE on every gated ROI, the optical label is INCONCLUSIVE.
- `phase1:515-516` skips optical whenever it is CONDITIONAL or INCONCLUSIVE and H_MAP failed.
- H_MAP itself names 'optical representation' (`527-528`).
- I ran the snapshot's pure functions in memory (`python -I -B`, nothing written). With H_MAP CONDITIONAL and `ocq_x` PRECISION_LIMITED on S_VCC ceiling, the result is optical INCONCLUSIVE, failing ['optical', 'H_MAP'], blockers ['optical representation']. This matches the claim.

Why this matches the docstring:
- In `phase1`, "failing labels" are labels outside REQUIRED, and optical requires SUPPORTED (line 488).
- Once the Stage B gate and the O scan pass, `label_optical` returns SUPPORTED exactly when H_MAP is SUPPORTED (137-138). It does not look at `ocq_x` there.
- The ADEQUATE state of `ocq_x` is used nowhere else in the rules. Its only use is line 139, where it picks CONDITIONAL over INCONCLUSIVE.
- So optical fails Phase 1 exactly when H_MAP is not SUPPORTED. Its failure "comes only from H_MAP", which is the docstring's exception, and H_MAP names it.
- In the same simulation with `ocq_x` set to ADEQUATE, optical becomes CONDITIONAL. The demonstrated flag, the failing list and the blockers stay the same. For H_MAP NOT_SUPPORTED the outcome is also identical either way.

Adding 'unresolved physical evidence (optical)' would therefore name a blocker that no outcome of the `ocq_x` evidence could remove. That is the misattribution the second review removed: an " ...
- corrected_fix: 

## 3 [rules_analysis/low] CONFIRMED: h_eff's 'external-field sufficiency' cause is unreachable: all_ina runs over storage arms that are never evaluated
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot3/experiments/ecro_oc120/verdicts120.py 311 (practical_arms 271-280)
- problem: practical_arms(storage) lists every map x level that storage_table creates: 13 maps including the 6 lens maps, x 4 levels, plus ocq_S<l>, 56 arms in all. The gated camera passes compute only the INTERACT combinations, 17 practical arms. Arms that were never computed are NOT_EVALUABLE, never INADEQUATE, so `all(any_ina(...))` is always False unless maps_stopped. The unit test uses a one-map HSTOR and does not show this. There is no current effect on the reported results: every evaluated practical arm INADEQUATE implies input NOT_SUPPORTED, which gives STOP_INPUT and H_EFF NOT_RUN. The cause matters only in the STOP_B path of the first finding.
- scenario: With realistic storage keys and every evaluated practical arm INADEQUATE on S_VCS, h_eff gives the cause 'unresolved physical evidence (H_EFF)' (reproduced). The same rows with maps_stopped=True give 'external-field sufficiency (no practical configuration adequate)'.
- fix: Restrict all_ina to practical arms present on the gated rows, e.g. `[a for a, _ in prac if any(a in rows.get(k, {}) for k in GATED)]`. Make the test storage include unevaluated map x level keys.
- reason: The mechanism is real, and I reproduced it with the snapshot's verdicts120 (pure Python, no files written).

How it happens:
- plan120.py:14-15 builds 13 canonical maps (7 sphere, 6 lens). The '_at_' rebuilds are dropped by the regex at analyze120.py:230.
- storage_table (analyze120.py:238-241) therefore adds 13 x 4 '<map>_S<l>' keys plus ocq_S1..8. practical_arms (verdicts120.py:271-280) returns all 56 of them when maps_stopped is False.
- The gated sphere views compute only 17 of these. views120.py:29-30 limits them to coarse_m1, coarse_m4 and m0_coarse_m1 at every level, plus spr_m4 at level 4, and tracer120.py:186 names only those. The lens maps never run on S_V0, S_VCS or S_VCC.
- For the 39 arms that never run, st() returns NOT_EVALUABLE, so any_ina is False. As a result, `all_ina` at verdicts120.py:311 can never be True while the maps are not stopped.

Reproduction: storage with the realistic keys, and rows where all 17 evaluated arms are INADEQUATE on S_VCS:floor_caustic.
- h_eff gives NOT_SUPPORTED with cause 'unresolved physical evidence (H_EFF)'.
- The same rows with maps_stopped=True give 'external-field sufficiency (no practical configuration adequate)'.

This contradicts the intent recorded in the second-review disposition ('otherwise external-field sufficiency or unresolved evidence') and the frozen test test_verdicts120.py:180-181. That test passes only because HSTOR holds a single map arm, and that arm is evaluated. analyze120.py:444 already restricts the frontier to arms in Vc['names']; h_eff does not.

Impact, path by path:
1. No chain stop: line 311 is reached only when no ocq_S<l> is ADEQUATE on every gated ROI. Input is then not NOT_SUPPORTED, so some ocq_S<l> has no INADEQUATE row, and all_ina is False with or without a fix. Gate1 and final states ...
- corrected_fix: Apply three changes together:

1. verdicts120.py:311 — judge only the practical arms that have a row on a gated key, and say so in the docstring ('every evaluated practical configuration'):
`ev = [a for a, _ in prac if any(a in rows.get(k, {}) for k in GATED)]; all_ina = bool(ev) and all(any_ina(rows, GATED, a) for a in ev)`

2. analyze120.py final() — when stop == 'STOP_B' (H_EFF is overridden to NEVL), pass H_EFF_cause=None to VD.phase1. Without this, the fix above turns the STOP_B blocker into 'external-field sufficiency', or 'computational cost' from the CONDITIONAL branch, even though the semantics or the reference are not established. The blocker should then fall back to 'unresolved physical evidence (H_EFF)'.

3. test_verdicts120.py — build HSTOR from all 13 maps x 4 levels plus ocq_S1..8, as storage_table does, and fill rows only for the 17 INTERACT arms. Assert that the cause is 'external-field sufficiency (...)' when all 17 are INADEQUATE on S_VCS, and that phase1 under STOP_B overrides names 'unresolved physical evidence (H_EFF)'.

## 4 [rules_analysis/low] CONFIRMED: Class-1 reference contract (k1) is not restricted to launch-jackknife support, contrary to the frozen statistics text
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot3/experiments/ecro_oc120/analyze120.py 408 (k1); protocol text make_protocol120.py 155-159
- problem: The frozen 'statistics' text puts both reference scans on launch-jackknife support ('contract scans (O, reference) on the material ROIs with launch-jackknife support ... ROIs below it are listed, descriptive: pt120 vs ..., and c1_pt1 vs the camera's class-1 HIGH on the through ROIs'). k2 checks se_kind; k1 does not, and no class-1 exclusion list exists. A through ROI below support would get _ref1_ok from a block-bootstrap contract.
- scenario: A through_focal ROI with fewer than 20 full blocks would get _ref1_ok True or False from the bootstrap row and decide output-sufficiency part (2), instead of being listed and leaving part (2) NOT_EVALUABLE. This is probably moot on the primary data: the earlier review reports hundreds of full blocks for LZ_VTL through_focal. Nothing in the code enforces it.
- fix: Add `VD.jackknife_row(rows[k].get('c1_pt1_vs_cam'))` to the k1 filter and list the excluded through ROIs next to ref_excluded.
- reason: This is a real mismatch between the frozen text and the code. Severity is low: it has no effect on the primary data.

1. **This round's text change.** The round-3 diff (make_protocol120.py hunk @@ -108,18 +140,26 @@) rewrote the 'statistics' text. It now reads (make_protocol120.py:158-161): "contract scans (O, reference) on the material ROIs with launch-jackknife support (>= 20 full blocks, >= 2 launches per seed; ROIs below it are listed, descriptive): pt120 vs the camera's class-2 HIGH, and c1_pt1 vs the camera's class-1 HIGH on the through ROIs". So the support restriction and the listing cover the class-1 reference scan too. The prefreeze notes confirm the intent: "the contract-scan support (launch jackknife) is now stated in the frozen texts".

2. **What the code does.**
   - k2 (analyze120.py:403-404) already had the se_kind 'launch_jackknife' filter in snapshot2, at snapshot2 lines 391-392.
   - k1 (analyze120.py:408) was not touched. It filters only on THROUGH_ROIS membership, class-1 materiality and `VD.contract(row, 1.0) is not None`.
   - The new `ref_excluded` list (line 421) covers class-2 material keys only. Nothing lists class-1 through ROIs that fall below jackknife support.

3. **A bootstrap row passes k1.** `cam_contract_row` calls `judged`, which calls `ADB.metric`. With fewer than 20 full blocks, `metric` returns `boot_parts` with se_kind 'block_bootstrap (fallback: < 20 full blocks)' (analyzeD_b.py:292-298). `boot_parts` (analyzeD_b.py:280-282) gives finite signed_sq, signed_sq_se, energy_ratio and energy_se whenever masked blocks carry signal. `VD.contract` therefore returns a bool, not None, so the row enters k1. `_ref1_ok` is then set from the bootstrap contract at z1.
   - **Concrete input:** `rows[('LZ_VTL','through_focal')] = {'_class1_share_o ...
- corrected_fix: In analyze120.final, replace line 408 with:

    k1 = [k for k in VD.THROUGH_ROIS if k in rows and VD.material(rows, k, 1) and VD.jackknife_row(rows[k].get('c1_pt1_vs_cam'))
          and VD.contract(rows[k].get('c1_pt1_vs_cam'), 1.0) is not None]

Keys left out of k1 keep `_ref1_ok` unset, so `.get` returns None and output part (2) becomes NOT_EVALUABLE, as the frozen text says.

Also list the excluded ROIs next to ref_excluded:

    ref1_excluded = sorted(f'{v}:{r}' for (v, r) in VD.THROUGH_ROIS if (v, r) in rows and VD.material(rows, (v, r), 1)
                           and rows[(v, r)].get('c1_pt1_vs_cam') and not VD.jackknife_row(rows[(v, r)]['c1_pt1_vs_cam']))

Add this to out['reference_contracts'] as 'class1_material_below_jackknife_support (not qualified, descriptive)'.

The alternative is to change the 'statistics' text so it says the class-1 through-ROI contract is not support-restricted. The code fix is simpler and matches the stated intent.

## 5 [rules_analysis/low] CONFIRMED: regime() checks only camera passes; an E1 result from the development regime is accepted in an evidence root
- file/line: C:/Users/dna10/AppData/Local/Temp/claude/s/228173676414/scratchpad/wl120/review_snapshot3/experiments/ecro_oc120/analyze120.py 278-294 (regime), 461-467 (E1 load)
- problem: e1_120 writes 'dev' and 'lights' into C/e1_<obj>.json (e1_120.py:359-362). final() loads them for H_COMPOSE but never compares them with ROOT/DEV. regime()'s seeds_ok, which the package shows as 'seeds checked: True', covers only the cp_*.npz passes. The chain itself exports OC120_DEV consistently, so this needs a job run outside the chain.
- scenario: `OC120_DEV=1 python jobs120.py <evidence root> e1 sph` is run by hand after a failed E1 job. It uses development lights 96-127 and dev streams. final() accepts the file, decides H_COMPOSE on development lights, and the package reports the evidence regime with seeds checked.
- fix: In final(), refuse when `jj.get('dev') != reg['dev']` (or when the lights differ from that regime's range), and record the result in regime.
- reason: I traced the code end to end and every step of the claim holds. Severity is low, as the reviewer says.

1. **e1_120 writes its regime, and nothing reads it.**
   - e1_120.py:53-54: DEVRUN = dev_regime(), and HO is lights 96-127 when DEVRUN is set (128-159 otherwise).
   - jobs120.py:204: the E1 seed is seed120('e1', ...), which adds the +80 development base when OC120_DEV=1.
   - e1_120.py:359-364: the JSON stores 'lights': HO and 'dev': DEVRUN.
   - A grep of the snapshot finds no reader of the E1 'dev' or 'lights' field (analyze120, verdicts120, fig120 and package120 all checked).

2. **final() accepts the file without a check.**
   - analyze120.py:461-467 takes only jj['metrics'], jj['diffs'] and push_seconds.
   - verdicts120.h_compose (lines 424-447) then decides H_COMPOSE from e1[obj]['Cpush_D-opq8|room|<lev>']. In this scenario that value comes from development lights and streams.

3. **regime() covers camera passes only.**
   - regime() (analyze120.py:278-294) loops over views_meta, which comes from the cp_*.npz files through rows_parallel and load.
   - A development cpass would be refused, because its seed has base 91, not 11, which makes seeds_ok False and triggers the SystemExit at line 398-399.
   - A development E1 passes, because no E1 information enters regime().
   - package120.py:68 then prints "evidence regime (DEV 0, SCALE 1, seeds checked: True)".

4. **Concrete trigger.**
   - An E1 job fails twice in the evidence chain, the runner exits 1 and the chain writes FAILED. No C/e1_sph.json exists, because the JSON is written last.
   - The operator reruns the job by hand from a shell that still has `export OC120_DEV=1` from development work: `python jobs120.py ROOT e1 sph`.
   - dev_regime() accepts '1'. Neither jobs120.main nor job_e1 compares it with  ...
- corrected_fix: 1. **Fold E1 into regime(), so the existing refusal at final():398-399 catches it.** In regime(), after the camera loop, add:

```python
for obj in ('sph', 'lens'):
    fj = Path(root) / 'C' / f'e1_{obj}.json'
    if fj.exists():
        jj = json.loads(fj.read_text())
        exp_l = list(range(96, 128)) if dev else list(range(128, 160))
        if jj.get('dev') is not bool(dev) or jj.get('lights') != exp_l:
            bad.append(f'e1_{obj}: dev {jj.get("dev")} lights {jj.get("lights", [None])[:1]}... != regime dev {dev}')
```

   seeds_ok then becomes False and final() refuses, the same way as for a cpass with the wrong regime.

2. **Recommended: stop the error at the job.** B/contract.json, E/bench.json and A/ref_*.npy carry no regime marker, so the analysis cannot check them. In jobs120.main, before dispatching any job, add:

```python
f = root / 'DEV'
if f.exists() and f.read_text().strip() != os.environ['OC120_DEV']:
    raise SystemExit('OC120_DEV differs from ROOT/DEV')
```

   The chain writes ROOT/DEV before any job runs, so jobs started by the chain are unaffected.

## 6 [exec_jobs/medium] REFUTED: H_EFF 'external-field sufficiency' cause can never be assigned on the real storage table (blocker-attribution fix has no effect)
- file/line: experiments/ecro_oc120/verdicts120.py 311 (with practical_arms 271-280; analyze120.py storage_table 228-242)
- problem: all_ina = bool(prac) and all(any_ina(rows, GATED, a) for a, _ in prac) iterates over practical_arms(storage). On the primary data, storage_table adds '<map>_S<l>' for every map in M (13 maps incl. the lens maps) x every level, so prac has 56 arms. Only 17 of them have rows on the gated sphere ROIs: ocq_S1/2/4/8 plus the INTERACT arms m1_coarse_m1_S*, m1_coarse_m4_S*, m0_coarse_m1_S* and m1_spr_m4_S4. A never-evaluated arm has state NOT_EVALUABLE, so any_ina is False for it. As a result all_ina is always False unless STOP_MAP removed the map arms. The unit test passes only because HSTOR holds 5 practical arms, all given rows.
- scenario: I ran h_eff in a simulation with the real key set: every evaluated practical arm was INADEQUATE on a gated ROI and the frontier did not dominate. Result: H_EFF NOT_SUPPORTED with cause 'unresolved physical evidence (H_EFF)'. The same rows with maps_stopped=True give 'external-field sufficiency (no practical configuration adequate)'. So in the plausible primary outcome where no practical configuration is adequate, the Phase-1 blocker list misattributes H_EFF to unresolved evidence.
- fix: Compute all_ina over the practical arms that actually have rows on the gated ROIs, e.g. ev = [a for a, _ in prac if all(a in rows.get(k, {}) for k in GATED)]; all_ina = bool(ev) and all(any_ina(rows, GATED, a) for a in ev). State this in the docstring and add a test with the full storage key set.
- reason: The claim reads the storage table correctly but gets the consequence wrong. storage_table (analyze120.py:236-241) does add <map>_S<l> for all 13 canonical maps. So practical_arms returns 56 arms, of which only 17 are rendered on the gated sphere views (views120.INTERACT; tracer120.py:184-186). Taken alone, all_ina at verdicts120.py:311 is therefore False whenever the maps are not stopped. That never changes a label or a Phase-1 blocker in a reachable run.

1. **Why the claimed scenario stops the chain.** The scenario needs every evaluated practical arm to be INADEQUATE on a gated ROI. Those arms include ocq_S1/2/4/8. They are always in storage (analyze120.py:238-239) and always rendered on S_V0, S_VCS and S_VCC (ocq_reads exact=True). input_sufficiency (verdicts120.py:231) tests exactly those arms on the same GATED keys, so the input label becomes NOT_SUPPORTED. GATE1 and final compute it from the same D1 files. D2 does not re-plan the gated views, and a failed job ends the chain with FAILED. The rows are deterministic (the bootstrap uses default_rng(0)). So GATE1 writes STOP_INPUT, or STOP_B if the B gate failed. The chain then stops (chain120.sh:125) and final() sets H_EFF to NOT_RUN (analyze120.py:494-495). phase1 puts H_EFF under not_run and never reads H_EFF_cause (verdicts120.py:511-512). 'external-field sufficiency' is still named, through the input label: input NOT_SUPPORTED maps to CATEGORY['input'] (test_verdicts120.py:275-276 covers this). The maps_stopped=True variant fails the same way: STOP_INPUT wins over STOP_MAP (analyze120.py:321).

2. **Why runs that continue are already correct.** Line 311 is reached in a run that was not stopped (stop None, with or without STOP_MAP) only when no practical arm is adequate. That rules out input SUPPORTED or CONDITIONA ...
- corrected_fix: 

## 7 [exec_jobs/medium] CONFIRMED: package120 refuses a development root only after copying it into evaluation/120
- file/line: experiments/ecro_oc120/package120.py 52-63 (copies) vs 64-67 (regime check)
- problem: The script copies into E (default evaluation/120) before it checks the regime. Copied first: the protocol files; every decision JSON (verdicts, analysis, GATE1, contract, E1, bench); chain.log, gpu.csv and the raw hash list; and all figures from figs.json. Only then does `if reg.get('dev') is not False ...: raise SystemExit('refused ...')` run. The refusal does not stop the development content from reaching the reviewer folder.
- scenario: An evidence package already exists in evaluation/120. Then `python package120.py <dev root>` is run without OC120_PKG_ALLOW_DEV. It prints 'refused', but it has already overwritten final_scoped_verdicts_and_phase1_gate.json, analysis_*.json, gate1_*.json, the chain log copy and the figures with development content. index.html and manifest.json still carry the evidence hashes, so the folder is silently mixed. A root without verdicts.json (failed final analysis) is refused the same way, after the copies.
- fix: Load SRC/verdicts.json and apply the regime check before E.mkdir and before any copy.
- reason: The claim is correct. In review_snapshot3/experiments/ecro_oc120/package120.py, main() runs these steps in this order, with nothing in between that could stop them:
- line 39: E.mkdir(), which creates evaluation/120 (relative to the repository root, unless OC120_PKG_OUT is set).
- lines 52-56: copy the protocol files from the script's own protocol directory. These are the same frozen files whatever the source root is, so they do no harm.
- lines 57-60: copy every file in `copies` that exists under src: verdicts.json, analysis.json, GATE1.json, B/contract.json, C/e1_*.json, E/bench.json, inputs_sha256.txt, chain.log, gpu.csv and the raw hash list.
- lines 61-63: copy every figure listed in src/figs/figs.json.
- lines 64-67: only now load verdicts.json and raise SystemExit('refused ...') when regime.dev is not False and OC120_PKG_ALLOW_DEV != '1'.
The round-3 diff shows this check was added in round 3 below the existing copies. The fix ("development roots refused unless forced", prefreeze_notes_120.md:216) therefore refuses only the index, PDF and manifest, not the copies.

The trigger is real:
- analyze120.regime() (lines 278-294) stores dev as True, False or None. final() writes it to verdicts.json (line 525). For a development root dev is True, so `True is not False` holds and the run is refused after the copies.
- A root whose final analysis failed has no verdicts.json: chain120.sh:99 removes it before the analysis. Then V = {}, dev is None, and the run is also refused after the copies.

Concrete scenario: evaluation/120 already holds the evidence package, and someone runs `python experiments/ecro_oc120/package120.py <dev root>` without OC120_PKG_ALLOW_DEV.
- These files are overwritten with development content: final_scoped_verdicts_and_phase1_gate.json, analysis_*.j ...
- corrected_fix: In package120.main(), apply the regime check first, before E.mkdir and before any copy. Then delete the old lines 64-69.

def main(src, outcome=None):
    src = Path(src)
    V = load(src / 'verdicts.json') or {}
    reg = V.get('regime') or {}
    if reg.get('dev') is not False and os.environ.get('OC120_PKG_ALLOW_DEV') != '1':
        raise SystemExit(f'refused: {src} is not an evidence root (regime {reg}); set OC120_PKG_ALLOW_DEV=1 for a development package')
    regime_txt = (f"evidence regime (DEV 0, SCALE {reg.get('scale')}, seeds checked: {reg.get('seeds_ok')})" if reg.get('dev') is False
                  else f'DEVELOPMENT ROOT (not evidence): {reg}')
    E.mkdir(parents=True, exist_ok=True)
    copies = {...}   # unchanged; the protocol, decision-file and figure copies follow

Optional: give a forced development package its own OC120_PKG_OUT default, for example evaluation/120_dev. Also refuse when E already contains a manifest.json whose regime differs from the source root's regime, so a development run cannot overwrite an evidence package.

## 8 [exec_jobs/low] CONFIRMED: Phase 1 names the pre-override H_EFF cause when STOP_B forces H_EFF to NOT_EVALUABLE
- file/line: experiments/ecro_oc120/verdicts120.py 517 (with analyze120.py 492 and 499-500)
- problem: Under STOP_B, final() overrides L['H_EFF'] to NOT_EVALUABLE ('semantics not established'). It still passes he_why['cause'], which h_eff computed on the D1 rows. phase1 tests `k == 'H_EFF' and why.get('H_EFF_cause')` before `lab in (INC, NEVL, None)`, so the measured cause is named. The phase1 docstring says NOT_EVALUABLE labels get 'unresolved physical evidence (<label>)'.
- scenario: GATE1 STOP_B (b_gate fails on a gated ROI), and the only practical arm adequate on every gated ROI is ocq_S8 (27.9 MB, above S_G_MAX). h_eff returns CONDITIONAL with cause 'computational cost'. The final labels show H_EFF NOT_EVALUABLE, but the blockers include 'computational cost'. I reproduced this by calling phase1 on the STOP_B label set.
- fix: Pass H_EFF_cause only when the final H_EFF label equals h_eff's own label (no stop override), or clear it in the STOP_B branch.
- reason: The claim holds. I traced it end to end and reproduced it by calling the frozen verdicts120.py with python -B, which writes no files.

Code path:
- analyze120.py:492 sets L['H_EFF']=NOT_EVALUABLE under STOP_B ("semantics not established: nothing else is evaluable").
- analyze120.py:499-500 still passes 'H_EFF_cause': he_why.get('cause'). That cause comes from h_eff run on the pre-override rows (line 459).
- In verdicts120.py phase1, the branch `elif k == 'H_EFF' and why.get('H_EFF_cause')` (lines 517-518) comes before `elif lab in (INC, NEVL, None)` (line 521). So under STOP_B the measured cause is named.
- H_REUSE and lens are handled differently: their cause branches sit after the NOT_EVALUABLE branch, so their pre-override causes do not leak.
- The round-3 diff added this H_EFF_cause pass-through. The same round fixed the same class of defect for the stop markers ("STOP_ORACLE / STOP_REUSE derive from the final labels"). So the fix introduced this leak.

It is reachable on primary data. Stage B passes, D1 runs, and b_gate fails on a gated ROI (ocq_x, pt120_vs_pt or pt120_vs_cam contract). chain120.sh:125 then calls finish, and final() runs on the D1 rows. Those rows include the ocq_S1..S8 and map_S<l> arms (jobs120 passes levels=LEVELS). bench.json is absent because stage E never runs, so ray_ok is {exact: None, map: None}. h_reuse, h_compose and lens_transfer handle the missing data without crashing, so phase1 is reached.

Concrete input:
- Storage with NB=4x16=64: ocq_S1=0, S2=1,327,104, S4=6,635,520, S8=27,869,184 bytes, against S_G_MAX=6,291,456.
- On the gated ROIs, ocq_S1 and S2 are INADEQUATE on S_VCS, ocq_S4 and S8 are ADEQUATE everywhere, and no map or G arm is adequate.
- h_eff returns CONDITIONAL, cause 'computational cost'.
- With the STOP_B labels, phase ...
- corrected_fix: In analyze120.final (line 500), pass the h_eff cause only when no stop override changed the H_EFF label: 'H_EFF_cause': (he_why.get('cause') if L['H_EFF'] == he else None). Under STOP_B, phase1 then falls through to 'unresolved physical evidence (H_EFF)'. STOP_INPUT is already handled by the NOT_RUN branch, and under STOP_MAP or no stop the label is h_eff's own, so the measured cause is kept. Optionally add a test: phase1 with all STOP_B labels set to NOT_EVALUABLE and an H_EFF_cause produced by analyze must not list 'computational cost'.

## 9 [exec_jobs/low] CONFIRMED: A refused second launch writes REFUSED into the live run root
- file/line: experiments/ecro_oc120/chain120.sh 21-27
- problem: refuse() always writes $ROOT/REFUSED, including for refusals that happen while another chain owns ROOT: the SCALE/DEV argument checks at lines 22-25 run before the lock, and line 27 is the flock refusal itself. The running chain removes REFUSED only at its own (re)start.
- scenario: An accidental duplicate `setsid nohup bash chain120.sh ROOT ...` on a running evidence root, for example a retried ssh launch. ROOT/REFUSED appears beside the healthy chain and stays after ALLDONE; it is also included in raw_results_sha256. A watcher that ends on ALLDONE / FAILED / REFUSED stops early or reports a refusal for a healthy run.
- fix: Write the REFUSED marker only after flock succeeded. For pre-lock refusals, log and print without touching ROOT markers (or use a pid-suffixed name).
- reason: The claim matches the code. Severity is low.

Round 3 introduced the defect. In snapshot 2, refuse() only logged and printed. The diff adds `echo "$*" > "$ROOT/REFUSED"` to refuse() at chain120.sh:21, and every refusal goes through that function. That includes:
- the argument checks at 22-25, which run before the lock;
- the lock refusal itself at 27: `flock -n 9 || refuse "another chain holds $ROOT/.lock"`.

The running chain removes REFUSED only once, at its own start (line 36). Nothing else in the chain or in the Python code touches REFUSED. finish() leaves it in place (lines 97-109), and the hash list at 105-106 includes it, because that `find` excludes only gpu.csv, chain.log, jobs.log, .lock, raw_results_sha256* and ./figs/*.

Concrete trigger:
1. Chain A runs `bash chain120.sh ~/rest_oc120/primary 1 0` and has passed line 36.
2. The same command is launched again, for example after an ssh retry. Its SCALE 1 / DEV 0 pass lines 22-25, and the `exec 9>` at line 26 succeeds. `flock -n` then fails, and refuse() writes ROOT/REFUSED.
3. Chain A keeps running. At finish() it hashes ./REFUSED into raw_results_sha256_labserver69.txt, which package120.py copies into the reviewer package. It then touches ALLDONE, so the root ends with both ALLDONE and REFUSED.

The same happens if a launch with a bad argument (for example DEV 2, or SCALE 4 with DEV 0) hits a running root.

This goes beyond what the round-2 finding 30(b) asked for. That finding concerned refusals after line 36, where the markers had just been removed. The fix applied the marker to every refusal, including the lock refusal, which says nothing about the run that owns ROOT.

Qualification on the watcher part of the claim: the session's watch_chain.sh reads chain.log, not the marker files. It exits on the "REFUSE ...
- corrected_fix: Separate refusals by whether this process holds the lock.
(1) Lock failure: add `refuse_dup() { echo "chain120.sh: refused, ROOT left untouched: $*" >&2; exit 1; }` and use `flock -n 9 || refuse_dup "another chain holds $ROOT/.lock"`. It must write neither ROOT/REFUSED nor a line in ROOT/chain.log. If it should be logged, use a separate file (for example ROOT/refused_launches.log) or a wording that the watcher's terminal pattern does not match.
(2) Move the SCALE/DEV argument checks (current lines 22-25) after the successful flock, before the recorded-SCALE/DEV checks at 28-29. A bad launch on an idle root then still gets a REFUSED marker, which is correct there because no other chain owns the root.
(3) Keep refuse() with log + marker only for refusals made while holding the lock. Add `[ -n "$GPUMON" ] && kill $GPUMON 2>/dev/null` inside it so that a mid-run verify_frozen refusal does not orphan the GPU monitor.
Optionally, exclude REFUSED from the raw_results_sha256 find as well.

## 10 [exec_jobs/low] CONFIRMED: refuse() after the GPU logger has started leaves `nvidia-smi -l 5` orphaned
- file/line: experiments/ecro_oc120/chain120.sh 21 (refuse), 85-86 (GPUMON), 89 and 98 (verify_frozen code)
- problem: on_err, on_term and the failed-final-analysis branch all kill $GPUMON, but refuse() does not. verify_frozen code runs before every stage and in finish(), after GPUMON has started, so a mid-run refusal leaves the logger running.
- scenario: DEV 0 run, and the code on the server changes between stages. D2's verify_frozen refuses and the chain exits with REFUSED. `nvidia-smi ... -l 5` keeps appending to ROOT/gpu.csv indefinitely, and a restart adds a second logger writing to the same file. This is the orphaned-logger pitfall from WL119A.
- fix: In refuse(): [ -n "$GPUMON" ] && kill $GPUMON 2>/dev/null before exit 1.
- reason: The claim holds. I checked every line it cites, and the round-3 fix introduced the defect.

- **refuse() never stops the logger.** In review_snapshot3/experiments/ecro_oc120/chain120.sh:21, refuse() does `log; echo > $ROOT/REFUSED; echo >&2; exit 1`. It never touches $GPUMON. Every other exit path does kill it: on_err (line 31), on_term (line 33), the failed final analysis (line 102) and ALLDONE (line 108).
- **Refusal is now reachable after the logger starts.** The logger starts at lines 85-86 (`nvidia-smi ... -l 5 >> $ROOT/gpu.csv 2>&1 9>&- &`). Round 3 then added `verify_frozen code` at the start of stage() (line 89) and finish() (line 98). Both refusal points inside verify_frozen run after that: line 52 (protocol/oc120.json missing) and line 71 (any code or imported-code sha256 mismatch, including a deleted file, which leaves chk empty).
- **This came from round 3.** In review_snapshot2, every refuse() call came before the nvidia-smi line, and stage() and finish() had no refusal. The fix "code re-verified before every stage" (prefreeze_notes_120.md, second review) is what created the path.
- **Nothing else stops the logger.** verify_frozen is called directly in the main shell, not in a subshell, so `exit 1` ends the chain. `exit` does not run the ERR trap, and the script has no EXIT trap, so on_err never runs. A non-interactive bash does not kill background jobs when it exits. I checked both points in Git Bash: `false || refuse` exited 1 without firing the ERR trap, and a background `sleep` was still alive after the script exited.
- **A restart cannot clean it up either.** The orphan was started with `9>&-`, so it does not hold ROOT/.lock and a restart gets the lock. The restart runs in a new setsid process group, so its `kill -TERM 0` does not reach the orphan, and ...
- corrected_fix: In chain120.sh, move `GPUMON=` from line 30 to above the first refuse() call (before line 22). That way an inherited environment value can never be killed. Then make refuse() stop the logger without being able to trip the ERR trap:
refuse() { log "REFUSED: $*"; echo "$*" > "$ROOT/REFUSED"; echo "chain120.sh: refused: $*" >&2; if [ -n "$GPUMON" ]; then kill "$GPUMON" 2>/dev/null || true; fi; exit 1; }
The `|| true` (or the if-form) is needed. A bare `[ -n "$GPUMON" ] && kill $GPUMON 2>/dev/null` fires on_err when the logger has already died, and the run then ends with both FAILED and REFUSED markers.

## 11 [exec_jobs/low] CONFIRMED: gpu_exclusive is still True when the compute-apps query fails
- file/line: experiments/ecro_oc120/bench120.py 50-64, 234
- problem: 'ok' is bool(util), taken from the utilization query only. If the --query-compute-apps call fails or hits the 10 s timeout (_smi returns ''), apps and others are empty while ok is True, so gpu_exclusive = True. In addition, nvidia-smi prints NVML errors on stdout, so a non-numeric util string also sets ok True.
- scenario: nvidia-smi is slow under the bench's own GPU load, so only the apps query times out. bench.json then records gpu_exclusive True although exclusivity was not measured. The 'None when unknown' fix covers only the case where both queries return nothing.
- fix: Set ok only when both queries succeed (returncode 0) and util parses as two numbers.
- reason: The claim reads the code correctly. Severity is low.

Code path (review_snapshot3/experiments/ecro_oc120/bench120.py):
- **_smi, lines 40-44.** It returns '' on any exception, including TimeoutExpired after 10 s. It never checks returncode, so a failing nvidia-smi gives its stdout back.
- **gpu_state, line 64.** It sets 'ok' = bool(util), and util comes only from the utilization query (line 51).
- **Compute-apps parsing, lines 53-58.** Lines whose pid does not parse are dropped with `continue`. A failed or garbled compute-apps query therefore gives apps = [] and others = [], with no failure signal.
- **Line 234.** It returns None only when a utilization snapshot is empty.

**Reproduction.** I executed lines 47-64 verbatim with a stubbed _smi.
- Apps query returns '' (timeout) and util returns '0, 512': ok=True, others=[], gpu_exclusive=True.
- Both queries return 'Failed to initialize NVML: Unknown Error': ok=True, others=[], gpu_exclusive=True.
- Both cases assume a normal g1 snapshot.
- A visible foreign pid correctly gives False.

**Stdout check.** On the local nvidia-smi, an invalid query field prints its error to stdout, prints nothing on stderr, and exits with rc=2. So error text does reach `util` and makes ok True. NVML init errors were not tested locally.

**The fix does not do what it was meant to.** The notes record it as "gpu_exclusive read True on a failed query -> None when unknown". The second review's corrected fix asked for three things: _smi returns None on an exception or non-zero rc, unparsed apps lines set ok False, and ok is tied to the compute-apps query. None of these was implemented. The docstring says 'ok' is False "when the query returned nothing usable (then the exclusivity is unknown)". But 'ok' is computed from the utilization query, which p ...
- corrected_fix: Make the flag depend on the compute-apps query having succeeded, not on the utilization string being non-empty. All changes are in bench120.py.

1. **_smi:** `try: r = subprocess.run([...], capture_output=True, text=True, timeout=10)` / `except Exception: return None` / `return r.stdout if r.returncode == 0 else None`.

2. **gpu_state:**
   - For each non-empty line of `(q or '')`: if `int(parts[0])` fails, append the raw line to `unparsed`. Otherwise record `{'pid', 'mib'}`, with mib None when the memory is non-numeric.
   - Set `ok = (q is not None) and not unparsed`.
   - Set `util_mem = util.strip() if util is not None else None`.
   - Do not derive ok from util, and do not require util to parse as two numbers: it has one line per GPU and can be [N/A].

3. **Line 124:** `(_smi([...]) or '').strip()`. Otherwise the None return from step 1 crashes with AttributeError.

4. **Line 234:** At g1 the bench process holds Dr.Jit and torch CUDA contexts, so a working listing must contain its own pid. Use `ok1 = g1['ok'] and any(a['pid'] == os.getpid() for a in g1['apps'])` and `R['gpu_exclusive'] = (not g0['others'] and not g1['others']) if (g0['ok'] and ok1) else None`.

The flag stays descriptive. No frozen rule changes.

## 12 [exec_jobs/low] CONFIRMED: Frozen 'statistics' text says the class-1 reference scan uses launch-jackknife support; the code does not filter it
- file/line: experiments/ecro_oc120/analyze120.py 408 (k1) vs make_protocol120.py 158-161
- problem: The round-3 protocol text says: 'contract scans (O, reference) on the material ROIs with launch-jackknife support (... ROIs below it are listed, descriptive): pt120 vs the camera's class-2 HIGH, and c1_pt1 vs the camera's class-1 HIGH on the through ROIs'. k2 has the se_kind filter, but k1 has none, and no below-support list exists for class 1.
- scenario: A through_focal ROI with fewer than 20 full blocks: its c1_pt1_vs_cam row falls back to the block bootstrap. The code still sets _ref1_ok from it, so output_sufficiency part (2) can become SUPPORTED or NOT_SUPPORTED. Under the frozen text it should be listed as descriptive, which would make part (2) NOT_EVALUABLE.
- fix: Add the same launch_jackknife se_kind filter to k1 and list the excluded through ROIs, or reword the protocol text before the freeze.
- reason: The claim reads both the code and the text correctly. The mismatch is real, but on the frozen primary geometry it cannot change any result.

Text: in round 3, the 'statistics' entry at make_protocol120.py:158-161 was rewritten. It now reads "contract scans (O, reference) on the material ROIs with launch-jackknife support (>= 20 full blocks, >= 2 launches per seed; ROIs below it are listed, descriptive): pt120 vs the camera's class-2 HIGH, and c1_pt1 vs the camera's class-1 HIGH on the through ROIs". The prefreeze notes say this was deliberate ("the contract-scan support (launch jackknife) is now stated in the frozen texts").

Code: the diff did not touch lines 403-411. k2 (analyze120.py:403-404) filters on se_kind.startswith('launch_jackknife'). k1 (line 408) only checks that the ROI is a through ROI, is class-1 material, and that VD.contract(c1_pt1_vs_cam, 1.0) is not None. A bootstrap-fallback row passes that check. When nb > 0, ADB.metric falls back to boot_parts, which returns finite eps, signed_sq, signed_sq_se, energy_ratio and energy_se, so contract() gives True or False rather than None. Line 411 then sets _ref1_ok from that bootstrap row. The class-1 scan has no below-support list either: ref_excluded (line 421) covers only class-2 pt120_vs_cam rows, and reference_contracts['class1'] only reports _ref1_ok.

Concrete input: rows[('LZ_VTL','through_focal')] and rows[('LZ_P_VTL','through_focal')], each with class-1 share 0.5 and c1_S1 ADEQUATE. Their c1_pt1_vs_cam row has se_kind 'block_bootstrap (fallback: < 20 full blocks)', signed_sq 0, signed_sq_se 1e-3, energy_ratio 1.0 and energy_se 0.002. The code sets _ref1_ok True, and output_sufficiency (verdicts120.py:256-258) evaluates part (2) as SUPPORTED. Under the frozen text this ROI would be descriptive, so part  ...
- corrected_fix: In analyze120.final, line 408, make the class-1 scan use the same support as class 2 and list what it leaves out:

k1 = [k for k in VD.THROUGH_ROIS if k in rows and VD.material(rows, k, 1) and VD.jackknife_row(rows[k].get('c1_pt1_vs_cam')) and VD.contract(rows[k].get('c1_pt1_vs_cam'), 1.0) is not None]
ref1_excluded = sorted(f'{v}:{r}' for (v, r) in VD.THROUGH_ROIS if (v, r) in rows and VD.material(rows, (v, r), 1) and rows[(v, r)].get('c1_pt1_vs_cam') and not VD.jackknife_row(rows[(v, r)]['c1_pt1_vs_cam']))

Then add ref1_excluded to out['reference_contracts'], for example under 'class1_material_below_jackknife_support (not qualified, descriptive)'.

An excluded through ROI keeps _ref1_ok = None. output_sufficiency then gives part (2) NOT_EVALUABLE, as the frozen text and its docstring say. On the primary geometry this changes nothing, because both through ROIs have about 540 full blocks and 16 launches per seed.

The alternative is to reword the 'statistics' text before the freeze so that the launch-jackknife support restriction covers only the O and class-2 scans.

## 13 [exec_jobs/low] REFUTED: make_protocol120 silently records 'missing' input hashes
- file/line: experiments/ecro_oc120/make_protocol120.py 212-213
- problem: inputs_sha256 hashes Path.home()/rest_d01(b)/... and falls back to 'missing' without any error. verify_frozen then compares the server's real hash with 'missing' and refuses the start.
- scenario: The protocol is generated on the local Windows PC, where C:/Users/dna10/rest_d01 and rest_d01b do not exist (I checked). Every input is recorded as 'missing', so every DEV 0 start on LabServer69 fails with 'frozen check failed (inputs)' and the frozen protocol has to be regenerated.
- fix: Raise when an input file is missing (or assert the LabServer69 host) instead of writing 'missing'.
- reason: The claim reads the code correctly. make_protocol120.py:212-213 writes 'missing' without an error, and chain120.sh:61-67/71 refuses a DEV 0 start when a recorded hash differs from the server's. The failure needs one more condition: the frozen protocol has to be generated on a host that lacks ~/rest_d01 and ~/rest_d01b. Neither the code nor the established workflow does that.

(1) The generator is written for LabServer69.
- INPUT_FILES are home-relative paths in the server layout. They are the same paths as chain120.sh:48-49 ($HOME/rest_d01/primary/C/..., $HOME/rest_d01b/primary/C/...).
- main() imports jobs120 -> tracer120 -> corr120 -> tracer_b -> tracer_d01, which runs `import mitsuba`, set_variant cuda_ad_rgb and imports drjit. It also imports e1_120, which imports torch.
- The default local interpreter (C:\Users\dna10\AppData\Local\Programs\Python\Python311) has none of mitsuba, torch or drjit. A plain local run stops with ModuleNotFoundError before it writes anything. It cannot silently produce a protocol full of 'missing'.

(2) The lineage generated its frozen protocol on the server. c:/Projects/ReST-GI/.claude/worktrees/d01/experiments/ecro_d01b/protocol/make_protocol_b.py says in its docstring: "run on LabServer69 in the repo_dev tree, where torch / mitsuba import". d01b.json records created 19:51:35, while the local copy's mtime is 19:55, which fits a copy-back from the server.

(3) On LabServer69 the check passes exactly.
- All six inputs exist there. Development chain 5's chain120.sh (oc120_dev5.tar, lines 61-66) ran sha256sum on the same six files under the ERR trap at start, and the chain went on into Stage B, M and D1.
- The key naming matches: '/'.join(Path(f).parts[-4:]) gives exactly the INPUT_FILES strings.
- Both sides hash the raw bytes with sha256.
 ...
- corrected_fix: 

## 14 [exec_jobs/low] REFUTED: A measured pt120-vs-camera failure on a non-gated material ROI has no label effect
- file/line: experiments/ecro_oc120/verdicts120.py 117-122 (o_contract_scan), 125-141 (label_optical)
- problem: o_contract_scan treats _ref_ok False, a measured failure of pt120 against the camera's own class-2 HIGH at jackknife support, the same as None: the ROI only goes into 'not_scanned'. The optical label can then be SUPPORTED or CONDITIONAL, and the failure appears only in reference_contracts.failed_class2. On the gated ROIs the same failure stops the candidate (STOP_B, optical NOT_EVALUABLE). The behaviour matches the docstrings, but the fix made it asymmetric with b_gate.
- scenario: On the index-matched null view LZ_M_VCL (or on L_V0 ceiling), pt120_vs_cam fails at full budget. O is not scanned there, so the null criterion 'O satisfies its contract on every scanned ROI' passes vacuously and optical can remain SUPPORTED.
- fix: If any material jackknife ROI has _ref_ok False, cap optical at INCONCLUSIVE / NOT_EVALUABLE (or name it as a blocker), or state explicitly in the frozen text that off-gate reference failures are descriptive only.
- reason: The claim describes the code correctly, but what it describes is the frozen, specified and unit-tested behaviour. It is not a defect, and the round-3 fix did not create the asymmetry.

1. **The mechanics are accurate.** verdicts120.py:118 keeps only `ref_ok(rows, k) is True`, so `_ref_ok` False and None both end up in `not_scanned`. label_optical (131-141) can then still return SUPPORTED or CONDITIONAL.

2. **The frozen text says exactly this.**
   - The o_contract_scan docstring (verdicts120.py:114-116) says material ROIs "with an unqualified reference, are listed as not scanned (descriptive)". This docstring is frozen into the protocol through RULE_FUNCS (make_protocol120.py:15).
   - The protocol's statistics text (make_protocol120.py:158-161) says "O only where the reference is qualified".
   - The null-control criterion (make_protocol120.py:171-172) is defined as "on every scanned ROI".
   - The STOP_B text is limited to "on a gated ROI".
   - The claim itself concedes that the code matches the docstrings. Its alternative fix ("state explicitly that off-gate reference failures are descriptive") is already in the frozen text.

3. **The case is pinned by a test.** test_verdicts120.py:73-75 builds `key(ref=False)` on the off-gate ROI S_V0:walls, with an O energy failure. It asserts that the scan is `ok True` and that the ROI is in `not_scanned`. This is the claimed scenario, and the test treats it as intended.

4. **The fix did not introduce the asymmetry.** Before the fix (diff lines 927-929 and 942-946), o_contract_scan ignored `_ref_ok` and label_optical had no reference term at all. So an off-gate reference failure already had no label effect, while a gated one failed b_gate. The fix only stopped judging O against an unqualified reference, which was the second rev ...
- corrected_fix: 
