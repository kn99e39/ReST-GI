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
