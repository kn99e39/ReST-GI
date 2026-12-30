# Worklog — Unified ECRO Framework Integration (2026-12-14)

Batch WL132 (regular). The owner's briefs:
- "ReST-GI — WL132 (provisional), Unified ECRO Framework Integration: Native ECRO + H2 Functional Transport + Medium-aware
  Optical Transport";
- "WL132 — Amendment 1, Reconstruction & Denoising Integration Scope Clarification".

Both were pasted on 2026-12-14. The amendment arrived before any protocol freeze. Its requirements are therefore part of the
primary protocol and are not a post-freeze amendment.

This worklog is append-only. The architecture and the candidate inventory are in
`docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md`. The full Stage A audit is in
`docs/plans/wl132_integration/CANDIDATE_INVENTORY_FULL.md`.

## 1. Stage A: integration audit (2026-12-14)

### 1.1 Revision and concurrent-work audit
- `ecro_lr3_adapter` HEAD e6ede631 (WL130A close-out). Working tree clean. Equal to `origin/ecro_lr3_adapter`.
- The WL131 Amendment 1 commit (8a7c89e6) is an ancestor.
- Worktrees present and not touched:
  - `.claude/worktrees/{8dna-baseline, d01 (ecro_dielectric), wl53}`;
  - two codex worktrees.
- No WL132 file, protocol or experiment directory existed before this session.
- LabServer69: the WL131 Amendment 1 primary chain was running (`~/rest_gr131`, stage life_R1 at 16:21 KST), holding
  `/tmp/transgi_admit.lock`. WL132 does not use LabServer69 (§1.3).
- Local RTX 5080: idle at audit time.

### 1.2 Cross-session coordination
Two messages were sent at the session's own initiative, because the brief asks for both sessions to be consulted when they can be
reached. Replies were received from both. They are recorded as facts reported by those sessions, not as approvals.

- **WL131 session** (geometry-driven relations). It reported:
  - It does not own ECRO training. It has no record of an approved objective after WL127A.
  - No BMW27 training is running in that session.
  - B1-QP is `experiments/ecro_gr131/b1qp131.py` `CtxQP`, which overrides only `_lookup`. It is not adopted beyond WL131 and no
    interface plan is authorised.
  - The relation statement is `adapt131.relation_q(...) → hit, hbin, z, t, flags`.
  - It is actively changing `experiments/ecro_gr131/*`, its design doc, and appended hunks of the living documents.
- **H2/Dielectric session**. It reported:
  - WL126D, WL130 and WL130A are closed. Nothing is running. Its packages and raw results are read-only for WL132.
  - Reusable modules versus fixture-only modules: `response130`, `compose130`, `couple130`, `common130`; `camopt130a`,
    `walk130a`, `scene130a`; and the `opt128` core modules.
  - The WL130 C2 checkpoint hashes. Two of the four were re-verified locally: C2_SMOOTH_seed13001 a738031d…,
    C2_ROUGH_seed13001 b8076e21….
  - The 44 WL126D Stage C1 checkpoints. Their hash list was copied to
    `results/int132/provenance/wl126d_stageC1_checkpoint_sha256.txt`.
  - SYN/SYNL senders collapsed to zero.
  - The WL126D receiver is terminal-only.
  - Smooth LearnK equals physical Fresnel to ≤ 1e-4.
  - `learn126d` imports another session's uncommitted `ecro_dft126c` files read-only.

### 1.3 Owner decisions (2026-12-14, in this session)
1. Placement: local RTX 5080 only. BMW27 runs under WSL ext4.
2. LR3 H2 has three parts:
   - a minimal functional head extension of `model86`;
   - a within-patch geometric chart on the B0 patches, as an adapter;
   - new pointwise (x, ω) targets from the qualified probe estimator.
3. Mixed scene: the D01 room, with integrated H2 trained there and the existing WL130 convex dielectrics.

### 1.4 Candidate inventory
- A read-only workflow audited the repository. It ran 8 subsystem readers and 1 critic.
- It covered:
  - native ECRO;
  - BMW27 learnability;
  - H2;
  - optics;
  - camera / path accounting;
  - geometry;
  - reconstruction (Amendment 1);
  - environments.
- It found 128 candidate entries.
- Raw output: `results/int132/stageA/`.
- Generated inventory: `docs/plans/wl132_integration/CANDIDATE_INVENTORY_FULL.md`.
- The binding dispositions are in plan §2.

The audit's main findings that shape the design:
- **Terminology.** The native "Single Flight" (camera event 3) and the Q/P "Global" tail (camera events 4+) both lie inside
  HIGH. LOW (E1 + E2) is never learned. The brief's "Single Flight (LOW)" does not match the code.
- **No EMIT.** The native frame has no EMIT term.
- **Terminal receiver.** The WL126D receiver produces 21 terminal functionals. It has no outgoing state.
- **No mesh chart.** LR3 mesh patches have no continuous chart. The `(a, b)` arguments of `pt114a.patch_point` are sample-space
  coordinates.
- **Double counts in WL130A, confirmed in code:**
  - BOUNCE family R overlaps the native path "exterior reflection then NEE" (`tracer_d01.render_b` keeps reflected
    continuations and does NEE at the room vertex).
  - Rough FIX family R overlaps native NEE at the rough dielectric vertex.
  - The flux shares quoted by the audit were not re-measured.
- **No ownership rule at optical domains.** No rule existed for native relation rays or shadow rays that meet an optical
  domain.
- **XRI checkpoint binding.** Every XRI U/G/T/D checkpoint is sha-bound to CAR1 / CAR2 / VDEN_F_10202. R1 is a native
  scalar-table lookup.
- **E2 cohort tail.** The WL126D E2 cohort's native tail comes from a WL86 SUM checkpoint.
- **Stack split:**
  - XRI: Mitsuba 3.9.1 + triton-windows.
  - Optical / D01 / H2-historical: 3.5.1.
  - LR3: ≥ 3.6.4 locally.
  - BMW27: Linux only.

### 1.5 Architecture (Stage A design)
Recorded in plan §§3–10:
- state contract;
- ECRO-H2 head;
- chart;
- converters;
- loss adapter;
- relation backend boundary;
- the R0 ownership table and the domain-ownership rule;
- reconstruction mapping and R1′;
- stack / process layout;
- arms.

<!-- Later sections are appended below as the batch proceeds. -->

## 2. Protocol freeze and Stage B (2026-12-14 – 12-15)

### 2.1 Freeze
- Development checkpoint 2bb09e8a; **protocol int132_v1 frozen at 67bc609e** (`experiments/ecro_int132/protocol/protocol132.json`,
  LF sha256 of every frozen file in `sources132.json`). Nothing was pushed.
- The phase-1 chain (`chain132.sh`, local RTX 5080) started at 23:22 and ran Stage B. It was stopped during Stage B for the
  relocation in Amendment 2 (§3.1). No training step had run.

### 2.2 Stage B records (regime: frozen code at 67bc609e, local RTX 5080, both stacks)
Step return codes are in `results/int132/primary/steps.tsv`; logs in `results/int132/primary/logs/`.

| Check | Record | Result |
| --- | --- | --- |
| tests132 | `logs/B_tests132.log` | all_pass (T1–T7; exact rectangle masses vs analytic 5.6e-17) |
| B1 (LR3 native parity) | `stageB/lr3_132_selftest_abs.json` F_native_parity | table rel L1 4.0e-8 (≤ 1.3e-7); frames E1 / E2 bitwise, total ≤ 1e-7 at spp 1 and 4 |
| B3 (regress132) | `results/int132/regress/*.json` (head 67bc609e) | 16 of 17 suites PASS; **wl126d_stageD_all REGRESSION** |
| B4 (WL101 scene86 parity) | `stageB/b4/b4_result.json` | pass |
| B5 (XRI group A vs B) | `stageB/xri_groupAB/groupAB_result.json` | RAW / U / G / T bitwise; research D, controls and process isolation pass |
| B6 (WL126D H2 regression) | `regress/wl126d_stageD_all.json` | **REGRESSION**, 129 / 152 checks |
| B7 (WL128 / WL130 / WL130A) | tests128, tests130, opaque130, tests130a | PASS |
| B8 (selftests) | stageB JSONs | d01_132, optical_132, xri_132 (all 44 checks incl. lifecycle L_*), train132 (both stacks) pass; lr3_edit132 rc 1 (see below) |

- **B6 detail.**
  - The E2_T0 views pass.
  - The failing checks are the D4 native, sender-to-exact and one D1_SS table of the E2_T1, N5 and N7 views. Their difference to the stored WL126D tables is 1.5e-8 to 3.6e-7 absolute (stored maxima 0.9–2.2, so about 1e-7 relative).
  - The in-process rerun of these tables is exactly 0. The frozen rule (opaque130.py:258-259: bitwise, or ≤ 4 × max(rerun, 1e-9)) therefore fails them.
  - Post hoc diagnostic (labelled; `results/int132/posthoc/b6_crossprocess/README.md`): E2_T1_fix was run twice more in separate processes. The same 7 tables fail each time. Some differences to the stored table change between processes, for example O_SS_sender_to_exact/1268101 at 1.19e-7, 1.19e-7 and 3.58e-7.
  - Interpretation (not tested further): cross-process float32 nondeterminism upstream of these tables, which the in-process rerun does not capture. This does not change the frozen B6 decision.
- **B3** inherits the B6 failure. The declared inherited failures test117_lr3 T3 / T8 are recorded inside their suite verdicts, as declared.
- **lr3_132 selftest.** The first run returned rc 1 because of a relative `--out` path defect (§3.1). The re-run with an absolute path (`B_lr3_selftest_abs`) returned rc 0.
- **lr3_edit132 selftest rc 1.** Two failures come from the predeclared known check "T0 reference smoke vs Ref65":
  - the channel-mean |z| of DI is about 13;
  - the DI block z SD is 8.2.
  - A third check, the WL129 barycentric excess, is labelled descriptive.
  - Protocol B8 names this Ref65 DI comparison as a known development failure. B8 is not part of the V1 rule. Phase 2 uses same-stack references instead of Ref65 for C0.
- **V2 mapping (protocol specification defect, found 2026-12-15 while writing verdict132).**
  - V2 requires "LR3 sidecar group z SD in [0.9, 1.1] (sidecar_ztest)", but no frozen module emits a key of that name. The pre-freeze development file `results/int132/dev/sidecar_ztest_g000.json` (z std 0.999) is not a frozen-chain record.
  - verdict132 uses the closest frozen measurement: the per-patch (group) z SD of the sidecar vs the independent native field_components reference. Its value is **2.13**. The identical-estimator native null control gives 1.88, and the sidecar vs null KS distance is 0.0017 (critical value 0.0056).
  - Under the literal rule this clause fails.
- **Consequence under the frozen rules.** V1 is NOT_SUPPORTED (B3 / B6 parity failed; no documented intended correction or non-code reason applies), and V2 is NOT_SUPPORTED. The central rule names "any of V1, V2, V3, V10 NOT_SUPPORTED" as NOT_SUPPORTED. The central verdict is therefore fixed at NOT_SUPPORTED before any training result exists. Training and evaluation continue as the protocol requires ("on_failure: recorded; the chain continues").

## 3. Execution amendments

### 3.1 Amendment 2 (47ea0efb, owner-approved 2026-12-15): training on LabServer69
- **Measured reason.** On the real `relation132_lr3.pt`, LR3 training needs a peak of 22,034 MiB allocated for h2 and 12,111 MiB for scalar (LabServer69, torch 2.8.0+cu128). With the frozen `--mem-gb 12`, h2 runs out of memory in `core132.flight`. The pre-freeze estimate of 7.9 GB came from the synthetic selftest geometry, so the frozen placement (5080, 16 GB) was infeasible.
- **Change.** Data generation stays local:
  - Stage B remainder, LR3 sidecars (train 0:128, val 0:16, m 4) and D01 items (`chain132_local2.sh`).
  - `xfer132.sh` writes a sha256 manifest (867 files, 75 GB) and stages the committed code by `git archive` in `~/rest_int132/repo`. It transfers the data and verifies every file with `sha256sum -c` on 69, then starts `chain132_69.sh` detached.
  - LR3 runs have no memory cap; D01 runs keep `--mem-gb 4`. `mem_gb` is not part of the train132 rkey.
  - Evaluation (phase 2) stays local after a sha256-verified copy-back.
  - No hypothesis, metric, threshold, seed, step budget, recipe, data, arm or verdict rule changed.
- **Disclosed execution defects.**
  - lr3_132 `--selftest --out` resolved a relative path against its own directory. The stage-P subprocess record went to `experiments/ecro_int132/results/...`; it was copied with a note, and the selftest was re-run with an absolute path.
  - The first `chain132_local2.sh` launch had a self-matching wait loop. It was killed and relaunched.
  - `lr3_132 --selftest` rewrites `relation132_lr3.pt` with identical content digest but different file bytes. Identity checks use the content digest.

### 3.2 Amendment 3 (e7cdb40a, owner brief 2026-12-15): conditional Balance MIS learnability fallback
- The owner brief is recorded verbatim in `docs/plans/wl132_integration/AMENDMENT3_MIS_FALLBACK_BRIEF.md`; rules are in `experiments/ecro_int132/protocol/amendment3_132.json`. It was frozen before any training step.
- **Trigger.** An eligible original arm ends `STOP_DEAD_1000`.
- **Eligibility.**
  - LR3 is MIS_FALLBACK_INELIGIBLE (delta point lights).
  - D01 is eligible in principle (sphere area lights, opaque-only estimand; its current targets are NEE-only under the original ECRO rules).
  - BMW27 is decided only if Stage F opens.
- **If not triggered:** NOT_TRIGGERED, and no MIS code is written. Primary and amendment verdicts stay separate.

## 4. Evaluation code (15f563c9, committed before evaluation)
- **Modules.** eval132_lr3, c4_dense132, eval132_lr3_edit, eval132_xri, eval132_d01 and stageG132.
  - The stopped multi-agent run drafted them; this session finished them.
  - Each was development-tested on the 5080 with stand-in checkpoints and reduced settings. These dev outputs are not evidence (`results/int132/dev/eval_*`).
  - Fixes during dev tests:
    - absolute-path resolution;
    - content-digest instead of file-sha relation identity;
    - frozen-source checks restricted to code;
    - stageG `ok` keyword clash;
    - the c1 table check uses the B1 tolerance 1.3e-7 (measured 9.1e-8).
- **verdict132.py** applies V1–V17 and the central rule literally from protocol132.json.
  - Where a rule names no label for an observed outcome (V3, V4, V10, V11), the label is INCONCLUSIVE with a note.
  - A missing input gives NOT_TESTED.
  - The Amendment 3 trigger is evaluated separately.
  - Selftest: 17 rule cases and 2 end-to-end checks pass. An end-to-end run on the dev outputs executes every rule.
- **chain132_phase2.sh** (launched detached at 00:47, waiting) runs these steps in order:
  1. waits for the LabServer69 `chain69.status = DONE`;
  2. copies back the training tree with sha256 verification;
  3. renders same-stack references (65,536 spp, seeds 11 / 12: T0 scene = C0, T1 scene, T0 point);
  4. runs the five evaluation modules (D01 with `--e-fine`);
  5. runs the RAW overhead and Stage G under exclusive GPU;
  6. runs verdict132.

## 5. Amendment 4: qualification of B6 and V2 (d22dee7a, 2026-12-15)

The owner's brief asked whether the B6 and V2 failures show integration defects or an unsuitable qualification method. The brief
is recorded in `docs/plans/wl132_integration/AMENDMENT4_QUALIFICATION_BRIEF.md`; the rules are in
`experiments/ecro_int132/protocol/amendment4_132.json`. The original verdicts stay as recorded in §2.2.

### 5.1 What the original checks measured
- **B6.** The frozen rule bounds the difference to the stored WL126D tables by a rerun inside the same process. That rerun reuses
  one encoded input, so it leaves out the variation between processes. In Phase A the historical code also differed from itself
  between processes, on 109 of 124 tables.
- **V2 (corrects the mapping in §2.2).** `sidecar_ztest` is the development check of 2026-12-14
  (`results/int132/dev/sidecar_ztest_g000.json`, SD 0.999). It was never wired into a frozen module. §2.2 mapped the clause to
  `patch_z_sd`, which is a different statistic. In Phase A that statistic was not calibrated to 1 even when both sides were the
  same estimator (null 1.77–2.12). The value 2.13 is therefore weak evidence about the sidecar targets. The frozen decision does not change.

### 5.2 Phase B (prospective, local RTX 5080, done 2026-12-15 16:53)

| Item | Result | Label |
| --- | --- | --- |
| A4-B6 | 121 of 124 tables pass C1 and C2. Three tables fail, all inside the pooled envelope. The historical-against-historical control C0 fails on two tables, and both are among those three. 70 tables are bitwise equal to the historical code under deterministic mode; none differ there. | INCONCLUSIVE |
| A4-V2 | SD of the recovered statistic: sidecar 1.108, native estimator 1.116 (interval 0.9 to 1.1). Paired mean-z difference 0.0015 ± 0.0044. Minimum detectable bias 0.057 %. | INCONCLUSIVE |
| A4-DOWNSTREAM | Both items unresolved. | INCONCLUSIVE |

- B6 is open because its control C0 fails. V2 is open because the native estimator itself falls outside the interval (R2).
- **Execution fix (78b2791a).** Six historical launches first failed with FileNotFoundError: the cleanup of 2026-12-15 had moved their inputs
  to LabServer63. The inputs were restored with sha256 verification and the identical commands were rerun. The failed folders are kept.

### 5.3 Amendment 3 and Amendment 5
- **Amendment 3: NOT_TRIGGERED.** No arm ended `STOP_DEAD_1000`; all eight runs completed. No MIS code was written.
- **Amendment 5** (two training processes at once on LabServer69) was drafted at the owner's request. It was never approved or applied. Its
  purpose ended when both scalar runs finished on 12-16. The draft is committed for the record only.

## 6. Training (LabServer69, finished 2026-12-17 18:50)

All runs: 24,000 steps, status completed, no collapse.

| Run | Validation rel L1, whole | Single flight | Global | Time | Peak memory |
| --- | --- | --- | --- | --- | --- |
| LR3 scalar s13201 / s13202 | 10.92 / 10.88 % | 17.8 / 17.7 % | 12.3 / 12.3 % | 15.6 / 10.2 h | 4.6 GB |
| LR3 H2 s13201 / s13202 | 10.97 / 10.96 % | 18.6 / 18.6 % | 12.4 / 12.4 % | 18.8 / 18.8 h | 7.8 GB |
| D01 scalar s13211 / s13212 | 7.94 / 7.93 % | 10.5 / 10.5 % | 9.6 / 9.6 % | 6.0 / 6.0 h | 1.2 GB |
| D01 H2 s13211 / s13212 | 7.89 / 7.89 % | 10.5 / 10.5 % | 9.6 / 9.6 % | 8.7 / 8.7 h | 1.5 GB |

The historical native LR3 run gives 10.90 %. D01 validation covers opaque paths only. The recorded time of scalar s13201 includes
the part of the run that shared the GPU with the D01 group. The recorded 7.8 GB for the LR3 H2 runs is far below the
22 GB probe measurement that motivated Amendment 2 (§3.1). The cause of the difference was not investigated. (The Amendment 5 draft attributes the
22 GB figure to the 5080; the Amendment 2 record says LabServer69.)

## 7. Phase 2 execution record (local RTX 5080, 2026-12-17 19:03–20:40)

- **Waiter restarts.** The detached waiter died when the PC was shut down on 12-16 02:06, and again when the owner rebooted the PC on 12-16 23:37. It was relaunched
  each time. No data was lost.
- **Copy-back.** 424 files passed the sha256 check.
- **eval_lr3 ended with rc 1.** The chain passed a relative `--out`, and the workers run from `experiments/ecro_int132`, so their records were
  written below that folder. This is the same class of defect as §3.1. The 25 files were copied into `primary/eval/lr3` with a sha256 check and
  the aggregation was rerun with an absolute path. Nothing was rendered again. All internal checks then pass. The failed result and its log are kept
  (`lr3_result_FAILED_relative_out.json`, `misplaced_outputs.sha256`). `phase2_steps.tsv` still shows rc 1 for this step.
- **Other steps:** rc 0. The exclusive-GPU check of the timing steps passed.
- **Preview outside the protocol.** At the owner's request, H2 s13201 was rendered on 12-17 01:26, before phase 2
  (`results/int132/preview`). It used the historical reference. No verdict reads it, and no setting changed after it.

## 8. Verdicts

`results/int132/primary/verdict132.json`, rules frozen at 67bc609e. Nothing is missing.

| Verdict | Label | Deciding evidence |
| --- | --- | --- |
| V1 native parity | NOT_SUPPORTED | B6 fails 23 of 152 checks at about 1e-7 relative; B3 fails only through B6; B1, B4, B5, B7 pass |
| V2 functional contract | NOT_SUPPORTED | the group z SD clause (2.13); the other seven clauses pass |
| V3 H2 training | SUPPORTED | both seeds complete, nonzero functional-head gradients |
| V4 native coupling consumes H2 | INCONCLUSIVE | B6 clause false; the other three clauses true |
| V5 receiver functional output | CONDITIONALLY_SUPPORTED | median spread 0.60 / 0.61; VE not above 0 |
| V6 optical composition | SUPPORTED | D2 and D3 execute on both spheres with frozen weights |
| V7 witness A | SUPPORTED | 1.078 / 1.070 (replicate 1.069 / 1.062), band 0.75 to 1.33 |
| V8 witness B | SUPPORTED | 1.149 / 1.124 (replicate 1.159 / 1.137) |
| V9 witness C | SUPPORTED | 1.081 / 1.073 (replicate 1.072 / 1.065) |
| V10 path ownership | INCONCLUSIVE | no flag in D2P; D3 flagged in HIGH_LS, HIGH_MID, HIGH_opq |
| V11 complete RAW frames | INCONCLUSIVE | the rough sphere has no camera-side excursion (plan 2.4); LR3 and the smooth sphere are complete |
| V12 LR3 scene quality | CONDITIONALLY_SUPPORTED | (i)–(iii), (v) pass on both seeds; (iv) fails on both |
| V13 frozen-weight edits | SUPPORTED | 4 of 4; selective update NOT MEASURED |
| V14a / b / d | SUPPORTED | native modes bitwise; H2 qualification passes; transfer within 1.10× in U, G and T |
| V14c | CONDITIONALLY_SUPPORTED | diagnostic only (no D01-trained network) |
| V14e | CONDITIONALLY_SUPPORTED | lifecycle passes; overhead B / I 1.049 [1.019, 1.071], bound 1.05 |
| V15 BMW27 | NOT_TESTED | Stage F was not opened |
| V16 relation backends | CONDITIONALLY_SUPPORTED | selective update not measured |
| V17 economics | CONDITIONALLY_SUPPORTED | fully itemised; integrated native frame 6.26× the historical one, bound 1.25× |

Where two values are separated by a slash in V7–V9, the first is the smooth sphere and the second the rough sphere.

- **ORIGINAL_FROZEN_VERDICT: central NOT_SUPPORTED**, through V1 and V2.
- **AMENDMENT_4 corrected central: NOT_SUPPORTED** (`results/int132/amendment4/corrected_central.json`). The frozen mapping turns an INCONCLUSIVE item
  into NOT_SUPPORTED for V1' and V2', and V4' stays INCONCLUSIVE.
- Descriptive only: had both Amendment 4 items been SUPPORTED, the central rule would have given INCONCLUSIVE, because of V10 and V11.

## 9. Results

### 9.1 Living room (LR3)
Reference: same stack, 65,536 spp. Arms: 2 × 512 spp. LDR RMSE in display units.

| Arm | Indirect LDR RMSE | Indirect rel L1 | Indirect bias | Full-image LDR RMSE |
| --- | --- | --- | --- | --- |
| C1 historical native = C2 integrated | 0.0157 | 3.65 % | −1.96 % | 0.0147 |
| C3s scalar s13201 / s13202 | 0.0158 / 0.0161 | 3.68 / 3.77 % | −2.04 / −2.24 % | 0.0148 / 0.0150 |
| C3 H2 s13201 / s13202 | 0.0159 / 0.0160 | 3.79 / 3.84 % | −2.32 / −2.48 % | 0.0148 / 0.0149 |
| Zero output | 0.338 | – | – | – |

- The sampling noise of one arm's frame is about 0.010.
- **VE** (H2 against scalar on the pointwise validation targets): −0.11 % [−0.15, −0.06] and −0.14 % [−0.18, −0.10]. Each target is one Monte Carlo
  sample. The noise share is not measured, so VE is not a fraction of explainable signal.
- **C4 cohorts (descriptive).** On receivers with near senders VE is +0.24 % / +0.22 % with native coupling and +0.27 % / +0.26 % with dense coupling; the intervals
  exclude 0. On random receivers all intervals include 0.

### 9.2 Room with a glass sphere (D01)

Energy of each path family divided by a reference restricted to the paths the arm covers. Smooth sphere / rough sphere, seed 13211.

| Arm | Room light entering the glass (A) | Glass light at the receiver (B) | HIGH_LS |
| --- | --- | --- | --- |
| D2P all physical | 1.001 / 0.999 | 1.002 / 1.001 | 1.004 / 1.001 |
| D3 integrated H2 | 1.078 / 1.070 | 1.149 / 1.124 | 1.245 / 1.193 |
| D3S scalar state | 1.194 / 1.188 | 1.173 / 1.159 | 1.147 / 1.118 |
| D4Q physical query, H2 receiver | 1.168 / 1.155 | 1.199 / 1.173 | 1.233 / 1.185 |
| D4R H2 query, physical receiver | 0.928 / 0.931 | 0.958 / 0.962 | 1.002 / 1.010 |

- For D2P and D4R, column B counts any receiver, because these arms have no learned receiver.
- D2 (physical optical response instead of LearnK) stays within 0.03 of D3 in every column.
- Witness D (second pass): 1.052 / 1.016 (replicate 1.075 / 1.040).
- Paths that never touch the glass (HIGH_opq) are 0.2–0.3 % above the reference.
- Complete frame against the full reference, smooth sphere: D2P 0.9994, D3 1.0010, D3S 1.0001. Rough sphere: 0.983–0.985, because the camera-side family is missing.

**Image error (post hoc, descriptive).** The family ratios compare total energy and do not show where the light lands. The smooth-sphere frames were therefore also compared as
images. The measure is the squared error of linear indirect light divided by the squared reference. Sampling noise is removed using the 10 independent
batches of both sides. The ± value is a jackknife SE.

| D2P | D4R | D3 s13211 / s13212 | D4Q | D3S scalar |
| --- | --- | --- | --- | --- |
| −0.0000 ± 0.0002 | 0.0025 ± 0.0003 | 0.0382 ± 0.0013 / 0.0352 ± 0.0012 | 0.0394 ± 0.0012 | 0.1039 ± 0.0019 |

The error sits on the bright spot under the sphere. The scalar state paints it as whole floor patches; H2 varies inside the patch and follows its shape more closely. Only one
scalar seed was rendered. No pixel reference was stored for the rough sphere.

### 9.3 Frozen-weight edits

| Edit | Updated | Not updated | Update cost |
| --- | --- | --- | --- |
| LR3 sofa moved and turned: LDR RMSE, changed region | 0.0218 | 0.0265 | 2.33 s |
| LR3 one point light: LDR RMSE, full frame | 0.0131 | 0.1727 | 0.57 s |
| D01 sphere moved: rel L1 of the averaged frame, changed region | 4.42 % | 4.77 % | 2.3 s |
| D01 orange lamp: GI error relative to that of the unedited scene | 0.98× | 1.86× | 0.47 s (state) |

- Parameters are identical before and after every edit. Every update is a full rebuild.
- In the sphere move, the stale arm keeps only the old room state. The glass is at its new place in both arms, so the gap is small. 574 receivers that did not
  move have changed relation records.

### 9.4 Reconstruction
Error of the reconstructed 4-spp frame divided by the error of the raw frame:

| Mode | Native C2 | H2 s13201 / s13202 |
| --- | --- | --- |
| U | 0.0111 | 0.0113 / 0.0115 |
| G | 0.0105 | 0.0109 / 0.0111 |
| T | 0.0095 | 0.0099 / 0.0101 |

### 9.5 Cost (RTX 5080, exclusive, medians in ms)

| Stage | Historical native (C1) | Integrated native (C2) | Integrated H2 (C3) |
| --- | --- | --- | --- |
| Relation rebuild | 1.2 | 108 | 214 |
| Source | 4.1 | 141 | 1,107 |
| Generator | 10.9 | 23.7 | 20.4 |
| Transport step | 2.4 | 9.6 | 59.4 |
| Frame, 640 × 360, 1 spp | 1.03 | 6.44 | 11.98 |
| Resident state (MiB) | 265 | 282 | 1,060 |

- The historical code runs recorded (frozen) GPU programs; the integrated frame is built eagerly at each call. In C2, the Dr.Jit launch takes
  1.16 ms and the host copy and record 0.97 ms. The rest of the 6.44 ms was not itemised.
- The 6.9 ms that the XRI timing shows over the historical frame (B / A0) is this same integration cost. The reconstruction interface itself adds 0.37 ms (B / I).
- D01: the optical pipeline build takes 13.7 s and one camera batch (128 × 128, 32 spp) 1.3 s.

## 10. Author's assessment

This section is my own reading. It was written after the results, it is not part of the frozen rules, and it changes no label.

- **Central NOT_SUPPORTED: I accept the label, but I do not read it as a broken integration.**
  - It comes from two qualification clauses. For B6, the historical code fails the same control against itself, and 70 tables are bitwise equal under deterministic mode. For V2, the sidecar agrees with the native
    estimator, and a bias of 0.06 % would have been detected.
  - A table that differs between the two codes under deterministic mode, or a biased sidecar mean, would change this view.
  - The label would not have become SUPPORTED either way: V10 and V11 are open for other reasons.
- **V7 and V9 SUPPORTED: the path works, but the 7–8 % figure looks better than the parts.**
  - With a physical receiver, the H2 query is about 7 % low. With a physical query, the H2 receiver is about 17 % high. The product, 0.928 × 1.168 = 1.084, is close to the measured
    1.078. I therefore read the small total error as partial cancellation.
  - The band of 0.75 to 1.33 tests that the path is consumed at the right scale. It is not an accuracy criterion.
- **V8 SUPPORTED: this is the weakest of the three witnesses in accuracy.**
  - Focused lamp light read by the H2 receiver is 19–28 % too bright, and scalar is closer in total energy (12–15 %). With a physical receiver the excess disappears. The excess therefore sits in the learned receiver.
  - I have not identified the mechanism.
- **H2 in the glass scene: more positive than the labels show.**
  - The image error of H2 is about 2.7 to 3 times smaller than that of scalar, because the scalar state cannot place light inside a patch. No frozen verdict measures this.
  - It agrees in direction with what WL130A and WL130B reported on information loss.
  - Limits: one scene, the smooth sphere, one scalar seed, post hoc.
- **V10 INCONCLUSIVE: I think double counting is unlikely.**
  - The physical arm D2P uses the same path bookkeeping and matches its reference. Replacing only the receiver removes the excess in HIGH_LS. The flag is a significance test, so it cannot tell an inaccurate learned value from a path counted twice.
  - The bookkeeping that exists only in the learned receiver is not covered by D2P, so this is not proven.
- **V11 INCONCLUSIVE:** this is a known missing part (rough glass seen directly by the camera), not an unexpected failure.
- **V5 and V12 CONDITIONALLY_SUPPORTED: H2 does no harm in the living room, and it brings no measurable gain there.**
  - The scene is mostly diffuse, and the native relation reads few of the functional coefficients. The small positive VE near senders fits that explanation but does not prove it.
  - Single-flight validation is about 5 % worse for H2 than for scalar on both seeds (18.6 against 17.7 %). This should not be overlooked.
- **V13 SUPPORTED: I fully accept the two light edits, and the geometry edits less strongly.** The geometry effects are real but small: 18 % in the sofa region and 0.35 points for the sphere. Both edits rebuild everything.
- **V17: the cost is the clearest negative finding.** H2 needs 1.1 s for a light change, against 4 ms in the historical code. Part of the gap comes from running without recorded programs, since the same native weights already
  cost 6 times more per frame. How much of the H2 cost is inherent was not measured.

## 11. Unresolved
- The cause of the learned receiver's excess brightness.
- The noise share of the pointwise targets, and therefore the size of the explainable within-patch signal.
- Camera paths through rough glass, and a pixel reference for that scene.
- Selective relation update.
- The cost of H2 under recorded execution.
- Cross-process reproducibility of the WL126D tables, and calibration of the z statistic on the native estimator.
- BMW27 (Stage F). Its gate condition, V12 not NOT_SUPPORTED, is met. Opening it needs its own frozen amendment and the owner's decision. It was not started.

## 12. Files
- Verdicts: `results/int132/primary/verdict132.json`, `results/int132/amendment4/`.
- Reviewer package: `evaluation/132/` (index.html, index.pdf, 15 figures, manifest with sha256), built by `experiments/ecro_int132/package132.py`.
- Corrected central: `experiments/ecro_int132/a4/a4_central132.py`.
- Raw data: `results/int132/` (local, not in git) and `~/rest_int132` on LabServer69.

Nothing is adopted or merged. No successor is authorised.

**The copy on LabServer69 (`~/rest_int132`) was removed on 2026-12-30, by the owner's decision as another session reports it, without a comparison with copies.** `results/int132/` on the owner's PC (85 GB) is there. Lists: `results/cleanup_20261230/` on the owner's PC (untracked).
