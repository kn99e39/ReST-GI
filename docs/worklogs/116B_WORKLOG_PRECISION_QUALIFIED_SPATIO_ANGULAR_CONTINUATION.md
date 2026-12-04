# Worklog — WL116B: Precision-Qualified Compact Spatio-Angular HIGH Representation and Conditional WL116 Completion (2026-11-30 – 2026-12-04)

> **Close-out note.** §1–§8 were written as an uncommitted draft on 2026-12-03 (~12:40, LabServer69 clock; the local PC clock is ~3.4 min ahead), at the owner's request. They are kept with their numbers unchanged. The draft's "current state / remaining plan" and "PENDING" sections were replaced by §9–§17 at close-out. One draft number is corrected explicitly: the discarded F0 L2 ran ~34 min, not ~45 min (§9).

**Final outcome in one line.** Stage A complete (A3 = D_JOINT_AND_FORM_ADEQUATE); the formal Stage B rule stopped the batch with **STOP_COMPRESSION_INADEQUATE** (2026-12-03 20:19:31): only hat5x3 (J = 15) meets s1–s4, and its source-transfer s5 median over the 8 probe lights is 1.326 > 1.25. Stages C–H NOT_RUN. Nothing selected, trained or adopted; Mandatory SSS Gate NOT_RESOLVED.

**Batch class.** Suffix batch of WL116 (AGENTS.md rule (2): a dependent evidence-gap follow-up).
- It closes the oracle-precision gap that WL116A left open, at the same representation resolution.
- It then continues the authorised WL116 Stages B–H with their original frozen rules.
- It introduces no new architecture hypothesis.

**Owner brief.** "ReST-GI — WL116B: Precision-Qualified Compact Spatio-Angular HIGH Representation and Conditional WL116 Completion" (2026-11-30). Three owner-approved amendments are in force (§3). The third is the owner's brief titled "WL116B Amendment 1 — Evidence-efficient Execution and Representation-neutral Oracle Qualification", recorded as Amendment 3 on the owner's instruction.

**State.**
- **Stage A is complete: A3 = D_JOINT_AND_FORM_ADEQUATE** (J16_8 46 / 48 and CARA8 45 / 48 contact-valid views pass the full static gate, against a need of 44; R7 holds at every tracked view; every view is precision-qualified).
- The Amendment 3 exploratory Stage 1C gave **EARLY_DIAGNOSTIC_INCONCLUSIVE**.
- **Formal Stage B: STOP_COMPRESSION_INADEQUATE** (§10). A post hoc matched-noise analysis (§11, descriptive) finds a light dependence of the geometry-only modulation beyond estimator noise, next to the s5 statistic's own noise floor.

**Locations.**
- **Code:** `experiments/ecro_sa116/`. Protocol `protocol/sa116b.json`, frozen at `141d90d8` before any WL116B evidence. Amendments: `protocol/sa116b_amendment{1,2,3}.json`.
- **Primary run:** LabServer69 `~/rest_sa116b/repo/results/ecro_sa116b/primary/` (`status.txt`, `logs/`, `analysis/`, `stageA/`, `stageB/`, `stageC/`).
  - The staged copy is not a git repository. It carries `COMMIT` / `COMMIT_AM3` files.
  - Until the handover (2026-12-02 01:55) the run was local, in `results/ecro_sa116b/primary/`.
- **Reviewer package:** [`evaluation/116B/`](../../evaluation/116B/): `index.html`, its PDF `index.pdf`, `manifest.json` (sha256 of every file), 15 figures, review copies of the decision / precision / test / exploratory / post hoc JSONs, the resource accounting and the sha256 list of all 716 raw result files on LabServer69.

## 1. Preserved state

Unchanged by this batch:
- **Verdicts.** WL114 H1 = INCONCLUSIVE; WL115 H2 = INCONCLUSIVE.
- **WL116.** STAGE_A_NOT_ADEQUATE, with its historical label MEASURE_LIMIT_REMAINS_AT_TESTED_RESOLUTION.
- **WL116A.** A_PRECISION_UNRESOLVED.
- **Gates and status.** Mandatory SSS Gate = NOT_RESOLVED. CAR-16 remains experimental. CARM is not qualified and not adopted. R3 / R9 = NOT_RUN.
- **sa116.json invariants:**
  - ER / SDM; LOW events 1–2 and learned HIGH events 3–24; the qualified full-depth target; contact-valid semantics; camera independence; the source-independent linear non-negative response;
  - CAR-16 support and activation;
  - J16_8 / CARA8 definitions (16 × 16 cells × 64 bins × 8 × 8 sub-bins);
  - the CARM class and ladder, s1–s5, C1–C7, H3, E1–E4;
  - the approved 3 % gate; B1 / B2 / CAR1 / CAR2.
- **Historical files.** Protocols `sa116.json` (`58bef2cb`) and `sa116a.json` (`ab314f85`) and the WL116 / WL116A worklogs are not edited.

## 2. Design (protocol `141d90d8`, committed before any WL116B evidence)

**Change only.**
- The oracle per-slot sample budget: a ladder of 2,048 / 4,096, escalated by precision only.
- Precision coverage: every contact-valid SELECTION view and every Stage C view.
- Execution and memory efficiency.
- Experiment-local continuation code, so that the WL116 stages run on geometry-specific levels.

**Precision rules.** The WL116A rules are unchanged; the authoritative implementation is `analyzeA116a.precision_view`. They are evaluated for J16_8 and CARA8 from the two parity half tables of the same level.

| Rule | Quantity | Limit |
|---|---|---|
| P1 | Silhouette table-noise relative RMSE | ≤ 0.5 × the R5a limit (1.10 × PC4 RMSE at that view) |
| P2 | 99th percentile over R1L windows of the pooled-table window noise SD | ≤ 0.5 % |
| P3 | \|b_h0 − b_h1\| / 2, near ROI and every ring | ≤ 0.3 % |

**Stage A.**
- **A1:** the four WL116A pilot geometries extend the authenticated WL116A N = 1,024 sums to 2,048 (nested). A geometry with an unqualified pilot view goes to 4,096. Any pilot view still unqualified at 4,096 → STOP A_PRECISION_UNRESOLVED.
- **A2:** the other 7 SELECTION geometries extend the WL116 n = 64 sums to 2,048. P1–P3 are checked at every contact-valid SELECTION view. A geometry with any unqualified view (either arm) goes to 4,096, and there is no sampling beyond that.
- **No correctness feedback.** No gate metric is computed before the levels are final.

**A3: original WL116 Stage A rule on the final tables.**
- **JOINT_ADEQUATE:** J16_8 passes the full approved static gate at ≥ ceil(0.9 n_cv) = 44 contact-valid views, and R7 at every tracked view.
- **FORM_ADEQUATE:** the same rule for CARA8.
- **D_JOINT_AND_FORM_ADEQUATE** requires both, plus every contact-valid view precision-qualified for both arms. Only D proceeds.
- A remaining precision failure is never classified as a capacity failure; the B / C / A mappings are in the protocol.

**Stages B–H.** The WL116 rules are unchanged:
- B: CARM ladder hat2x1 … pcs4 and s1–s5 with CARA8 as reference; SELECTION only; probes at the final level of their geometry.
- C: every evaluation geometry from scratch at 2,048, precision-only escalation to 4,096, original C1–C7, plus a precision condition for admission.
- D–H: unchanged.

**Execution changes (no estimator change).**
- **Pass-outer readouts.** Validated on the authenticated WL116A N = 1,024 F3_W0 streams: every array within 1.2e-7 relative; 20 / 19 s per stream instead of 104 / 1,628 s.
- **Construction launch size.** 2 support patches × 16 proposals per launch.
- **Seed scheme.** 11640000 + 100 i + 4 m for SELECTION pieces, 11650000 + … for Stage C extensions. This avoids WL116A's chunk-seed aliasing.
- **Order.** D116 data is generated after the Stage C admission.

**Disclosed WL116A findings (in the protocol).**
- **Chunk-seed aliasing across WL116A pieces.** Within a slot the estimator stays unbiased; the noise of patches 32 apart is correlated.
- **tests116a X3 uint32 overflow.** Recomputed in int64, the conclusion holds.

## 3. Amendments (all owner-approved; recorded append-only in their JSON files)

| # | Commit(s) | Class | Content |
|---|---|---|---|
| 1 | `7ec2787f` | Execution correction, before any A3 decision | Views belong to the geometry whose table they read (same digest). 20 of 49 SELECTION views belong to sequence states that share a constructed geometry with another key. They had received no WL116B streams and no precision check, and `decideA3` raised a KeyError before computing anything. The same structure in the Stage C code (14 of 78 views) was fixed before Stage C. Pre-amendment files are preserved in `analysis/pre_amendment1/`, `logs/*.pre_am1` and `stageA/*.pre_am1`. |
| 2 | `25db1114` | Execution change (throughput) | Constructions from scratch run as two processes (main + worker) at 8 proposals per launch, with an atomic lock directory per construction. The F0 L2 probe in progress at 16 per launch (~45 min, no partial state) was discarded and rebuilt. Stage B probe tables are therefore mixed (F0 L1 at 16 per launch, the others at 8); both are realisations of the same estimator with the predeclared seeds. |
| 3 | `7659a556`, `56e19bea`, `7559e3e9`, `fab62ce2` | Execution order, resource policy and exploratory diagnostics (owner brief "Amendment 1") | Stage 0 (safe hold, evidence inventory, resource accounting); Stage 1 exploratory early CARM diagnostics with a rule predeclared before any CARM result; Stage 2 efficiency / allocation; Stage 3 NOT APPLICABLE (original estimator preserved); Stage 4 already complete (A3 = D before the amendment); Stage 5 = original Stages B–H. Principle recorded: *"Representation-specific efficient training targets are permitted. Representation-specific physical validation that hides unsupported transport information is not permitted."* |

## 4. Execution record (facts, including the incidents)

**Machines.**
- **Local RTX 5080** (Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.7.1): 2026-11-30 21:59 → 2026-12-02 01:55.
- **LabServer69 RTX 3090 GPU 0** (same Mitsuba / Dr.Jit, torch 2.3.1): from 2026-12-02 01:56.
- **Owner order 2026-12-02 01:52.** Move everything to the 3090. The 5080 is the owner's personal PC and carries a personal cost regardless of efficiency. Nothing of WL116B has run on the 5080 since.

**Timeline (status.txt; 69 clock from 12-02 01:56).**

| Time | Event |
|---|---|
| 11-30 21:59 | Chain start, local, commit `141d90d8` |
| 12-01 00:23 | A1 extensions to 2,048 done: F0 2,042 s, F3 2,545 s, SEQ_A_lift_3 1,801 s, SEQ_B_slide_2 2,216 s (5080) |
| 00:24 / 00:36 | A1 tests Y1–Y5 ALL True; A1 streams; **A1 PILOT PRECISION QUALIFIED at 2,048** (no 4,096 pilot) |
| 00:42 | The PC was shut down and the running A2 extension died; relaunched 14:59 |
| 16:36 onward | A VisModeling build (24 WSL workers) shared the CPU: GPU mean utilisation 76 → 65 %, per-geometry construction time unchanged |
| 18:47 | An orphaned duplicate presync loop and waiter from a Claude restart were killed, with owner approval |
| 19:12:40 – 19:56:54 | Owner-approved pause for the WL117 local timing run (`pause116b.sh`, `a9388f1e`), at a piece boundary, partial state kept; seeds contiguous after resume |
| 12-02 00:09 | A2 extensions to 2,048 done (7 geometries, 2,748–4,442 s each on the 5080, from the step log and the run notes; SEQ_A_lift_2 spans the WL117 pause; per-piece seconds are in each `meta.json`) |
| 00:11 / 00:27 / 00:28 | Tests ALL True; A2 streams; A2 precision at 2,048: F0 and F3 have unqualified views → 4,096 |
| ≈ 00:28 – 01:55 | F0 extended to 4,096 on the 5080 (4,179 s); F3 started (to 2,304) |
| 01:55 / 01:56 | Handover: local chain stopped, resumed on LabServer69 (`handover.sh`) |
| 03:48 | Side job: Stage C FRESH2 references (58 renders, unchanged code and seeds, independent of any Stage B selection) done beside the chain under a VRAM guard |
| 05:03 | F3 at 4,096 done (log total 11,204 s across both machines); tests ALL True |
| 05:23 | 4,096 precision qualified; finalize: F0 / F3 at 4,096, the other 9 at 2,048 |
| 05:25 | `decideA3` FAILED (KeyError, §3 Amendment 1) |
| 05:25 – 10:45 | GPU idle, because the waiters that were to react died with the previous Claude session |
| 10:47 – 11:34 | Streams of the 20 missing views computed with the unchanged code |
| 11:34 – 11:43 | Amendment 1 re-run: A2 precision over all 49 views (still only F0 and F3 failing at 2,048, so no new escalation); 4,096 precision qualified; **A3 = D** |
| 11:43 | Stage B probes start (one process, 16 per launch) |
| 16:34 | A Stage C dense side job was killed by its VRAM guard after 8 s (it did not fit beside a 16-per-launch construction) |
| 16:53 | Amendment 2: chain relaunched with two processes at 8 per launch; F0 L1 (16,558 s) kept, F0 L2 restarted |
| 20:48:32 | Amendment 3 Stage 0 hold on the five unstarted probe items; the two in-flight probes continue |
| 21:28 / 00:26 | In-flight probes done: SEQ_C_independent_1 L2 (16,500.7 s), F0 L2 (27,177.9 s) |
| 12-03 00:27 – 08:45 | GPU idle ~8.3 h: the local waiter for the Stage 1 follow-up died with the session. Since then every follow-up runs as one detached server-side script (`am3_after.sh`) |
| 08:53:11 | Stage 1C = EARLY_DIAGNOSTIC_INCONCLUSIVE; the hold was released automatically and the chain took over the held items |
| ~13:13 / ~13:38 | F2 L1 (main, 15,616.1 s) and SEQ_C_independent_1 L1 (worker, 17,084.0 s) done; main takes F2 L2, worker SEQ_A_lift_3 L2 |
| ~17:21 / ~17:28 | SEQ_A_lift_3 L2 (worker, 13,370.8 s) done; the worker takes over SEQ_A_lift_3 L1 from the released hold lock. F2 L2 (main, 15,312.9 s) done; main has nothing left |
| 20:00:28 | SEQ_A_lift_3 L1 (9,552.0 s, alone on the GPU for its last ~2.5 h) done; probes complete; Stage B starts (streams already present) |
| 20:09:44 | Execution fix (see below), before analyzeB ran |
| 20:15:56 / 20:19:31 | tensorB (CPU) and analyzeB done: **STOP STOP_COMPRESSION_INADEQUATE**; `CHAIN116B END (stop condition recorded)` |
| 12-04 10:32 – 10:43 | Close-out on LabServer69, CPU only, detached: post hoc matched-noise analysis (`posthocB116b.py`, 4 processes, 395–471 s), figures (`figures116b.py`), sha256 of all raw files |

**Execution fix after the draft (non-scientific; Amendment 3 log entry 20:09:44).** The staged copy on LabServer69 is not a git work tree. The predeclared selection-freeze step of `chainB116.sh` copies the decision to `protocol/stageB_selection.json` and commits it; that commit would have failed and stopped the chain after a successful selection. Before analyzeB ran, a server-local git repository was initialised in the staged copy (repo-local identity "WL116B chain (LabServer69 staged copy)"; the commit path was tested in a scratch repository first). No script, rule, input or result was changed. Because no rung was selected, the chain stopped before that step, so the repository was never used and holds no commit.

**Execution-only commits (no scientific change).**
- `d999681a`: piece-level resume of the extensions.
- `4bd26a08`: local watchdog.
- `a9388f1e`: pause / resume at piece boundaries.
- `a326dd41`: keep the active step log on resume. Before this fix one relaunch truncated `extA2_2048.log`; the per-piece seconds survive in each construction's `meta.json`.

**Minor record defects.**
- On LabServer69, `status.txt` prints an empty `commit=`: the staged copy is not a git repository. The `COMMIT` file holds `0712686d`, and `COMMIT_AM3` holds the Amendment 3 commits.
- Locally, the host name is mis-encoded in `status.txt`.

## 5. Stage 0 authentication (before any WL116B evidence)

- **WL116 n = 64 constructions (11).** Per-patch, per-parity counts are equal and the sums identical (max relative difference 0.0) to the vislab70 evidence digest. The local copy is the only remaining one.
- **Captures and WL116A raw data.** The 8 WL116 captures are hashed. 84 / 84 WL116A raw files match `evaluation/116A/manifest.json`.
- **Checkpoints.** B1 / B2 / CAR1 / CAR2 `model.pt` sha256 equal their training records (`stage0/auth_checkpoints.json`).

## 6. Stage A results

### A1: pilot precision at 2,048 (`analysis/precision_a1_n2048.json`)

Each value is the ratio to its frozen limit; ≤ 1 passes.

| View | J16_8 P1 / P2 / P3 | CARA8 P1 / P2 / P3 | WL116A N = 1,024 J16_8 (for comparison) |
|---|---|---|---|
| F3_W0 | 0.62 / 0.69 / 0.15 | 0.43 / 0.66 / 0.15 | 0.84 / 1.04 / 0.51 |
| F0_V0 | 0.56 / 0.64 / 0.08 | 0.49 / 0.64 / 0.08 | 0.77 / 0.90 / 0.16 |
| SEQ_A_lift_3_V0 | 0.55 / 0.67 / 0.05 | 0.49 / 0.67 / 0.05 | 0.72 / 0.78 / 0.10 |
| SEQ_B_slide_2_V0 | 0.58 / 0.71 / 0.09 | 0.36 / 0.71 / 0.09 | 0.75 / 0.89 / 0.26 |

- All 8 pilot (view, arm) checks qualify at 2,048. No pilot went to 4,096.
- **Bootstrap reliability diagnostic** (descriptive). The fraction of P2 resamples above 0.5 % is 0 at three views and 0.0375 at SEQ_A_lift_3_V0.

### A2: precision over the SELECTION set

**At 2,048 (49 views, 48 contact-valid; after Amendment 1).**
- Unqualified views:
  - J16_8 (5): F0_H2, SEQ_A_lift_0_H2, SEQ_A_lift_5_H2 (all F0 digest; P2 1.06–1.07), F3_W1 (P3 1.23), F3_W2 (P2 1.06).
  - CARA8 (4): the same views except F3_W2.
- F0 and F3 therefore escalated to 4,096.
- The pre-amendment run had covered only 29 views and also flagged F0 and F3. Amendment 1 added no escalation.

**At 4,096 (17 views of the F0 / F3 digests, 16 contact-valid).** All qualified. Worst ratios:

| | P1 | P2 | P3 |
|---|---|---|---|
| J16_8 | 0.56 (F0_H5) | 0.78 (F3_W2) | 0.98 (F3_W1) |
| CARA8 | 0.41 | 0.68 | 0.98 (F3_W1) |

- F3_W1 P3 qualifies with a 2 % margin. P3 does not fall as 1/√N (2B: 2,048 → 4,096 ratio 0.86); this is disclosed, not interpreted.

**Final levels** (`analysis/levels.json`). F0 and F3 at 4,096; F1, F2, SEQ_A_lift_1/2/3, SEQ_B_slide_1/2 and SEQ_C_independent_1/3 at 2,048. Views are grouped by geometry digest.

**Accumulation tests.** Y1 accumulation, Y2 seed separation, Y3 parity balance, Y4 nesting and Y5 accounting pass at every geometry, at 2,048 and at 4,096 (`tests/tests116b_A_n{2048,4096}.json`). The WL116A aliasing pairs in the nested source are reported there.

### A3: original WL116 Stage A rule (`analysis/stageA3_decision.json`, 2026-12-02 11:43:44)

n_cv = 48, need 44 all-pass. All comparisons are on the final, geometry-specific levels.

| Arm | All-pass | R1L failing windows (views) | Requirements passed at fewer than 48 views (number of views passing) | Near bias (mean) | R7 all |
|---|---|---|---|---|---|
| PC4 | 0 | 13,848 (48) | R1 43, R1L 0, R2 45, R4 16 | +1.61 % | no |
| CAR | 9 | 2,654 (33) | R1L 15, R4 13, R5b RMSE 46 | +2.38 % | yes |
| J16_1 | 9 | 2,646 (33) | R1L 15, R4 13, R5b RMSE 47 | +2.38 % | yes |
| J16_4 | 40 | 40 (4) | R1L 44, R4 44 | +0.93 % | yes |
| **J16_8** | **46** | 7 (2) | R1L 46 | +0.45 % | **yes** |
| CARA4 | 39 | 46 (5) | R1L 43, R4 44 | +0.93 % | yes |
| **CARA8** | **45** | 13 (3) | R1L 45 | +0.45 % | **yes** |
| J16_8 half 0 / half 1 | 44 / 43 | 11 / 18 | | +0.45 % | |
| CARA8 half 0 / half 1 | 43 / 42 | 17 / 24 | | +0.45 % | |

- **Failing views.** J16_8 fails F2_W2 (R1L 5) and SEQ_C_independent_1_W0 (R1L 2). CARA8 fails those two and F2_W1 (R1L 6). Every failure is R1L only.
- **R7.** Slopes for J16_8 are 1.004–1.010 (corr ≥ 0.99999) at SEQ_A_lift V0 / H2 and SEQ_C_independent W0 / W2; for CARA8 1.004–1.010. PC4 fails R7 at SEQ_A V0 and SEQ_C W2.
- **Precision condition.** 0 unqualified views for either arm (fraction 1.0).
- **Outcome: D_JOINT_AND_FORM_ADEQUATE → PROCEED.**
- **Replica (half-table) gate agreement:** 0.896 for both arms. The half tables carry half the samples, and one replica of each arm falls below 44 (J16_8 half 1: 43; CARA8 halves 43 / 42). Reported descriptively; the frozen rule reads the pooled table.

**Comparison across levels, same 48 views.**

| Arm | All-pass WL116 n = 64 → final | R1L total n = 64 → final | Near bias mean n = 64 → final | Max per-view change of near bias |
|---|---|---|---|---|
| J16_8 | 0 → 46 | 4,845 → 7 | +0.465 → +0.455 % | 0.10 pp |
| CARA8 | 0 → 45 | 4,390 → 13 | +0.465 → +0.455 % | 0.10 pp |
| J16_4 | 19 → 40 | 277 → 40 | +0.94 → +0.93 % | |

- **WL116A pilots.** At the four pilot views, J16_8 / CARA8 pass at the final level, as in the WL116A post hoc N = 1,024 check.
- **J16_4 control.** J16_4 keeps 13 R1L windows at SEQ_A_lift_3_V0 at every level. Its final failures are R1L at F2_W2, SEQ_A_lift_3_V0, SEQ_A_lift_6_V0 and SEQ_C_independent_1_W0, and R4 at F1_W1, SEQ_A_lift_5_V0, SEQ_B_slide_3_V0 and SEQ_B_slide_4_V0. This is the systematic Ka = 4 residual that WL116A saw at the pilots.
- **Comparability note.** Levels differ by geometry (2,048 / 4,096). The A3 rule is applied to each view at its own geometry's final level.

## 7. Amendment 3 Stages 0 and 2 (resource policy and efficiency)

**Stage 0.**
- **Hold.** Lock directories on the five unstarted probe items (F2 L1 / L2, SEQ_A_lift_3 L1 / L2, SEQ_C_independent_1 L1), owned by a holder process, at a safe boundary. Nothing was deleted.
- **Inventory.** 504 evidence files, 46.3 GiB, sha256-hashed and committed as `protocol/sa116b_am3_inventory.json` (`56e19bea`) before any new primary evidence.
- **Resource accounting to 12-02 20:24.** From the chain's 5 s `nvidia-smi` log; device-level.

  | Machine | Occupancy | Utilisation-weighted | Mean utilisation |
  |---|---|---|---|
  | RTX 5080 | 12.62 h | 9.11 h | ~72 % |
  | RTX 3090 | 12.02 h, + ~0.8 h of Amendment 1 streams outside the log | 9.85 h | ~80 % |
  | **Total** | **~25.4 h** | **~19.6 h** | |

  - The owner's figure of "~25 GPU-hours" is this occupancy.
  - The owner's "five days" refers to all remaining Stages B–H, of which ~60–70 % is the 29 Stage C constructions.
- **Measured throughput.**
  - The 3090 takes ~2.0× the 5080 time per sample (2.04×).
  - Under Amendment 2, two processes at 8 per launch gave ~1.1× the combined throughput of one process at 16 per launch. SEQ_C_independent_1 at 2,048 took 16,500.7 s per process, against ~9,100 s expected for a single process.

**Stage 2.**
- **2B (CPU only, from existing precision results).**
  - A 1,024 entry level would have qualified only 2 of 11 SELECTION geometries (SEQ_C_independent_1 and _3). This holds under both √2 scaling and the measured scaling (median 1,024 → 2,048 ratios P1 1.31, P2 1.32, P3 2.47).
  - Transferred to Stage C, that is ~5 of 29 geometries, ~7 % of Stage C, against the added qualification cost.
  - **Not pursued**; the original allocation is retained.
- **2A.**
  - Amendment 2 is the implemented change.
  - Profiling the construction shows per-launch host synchronisations (host copies of the buffers and a float conversion of a diagnostic sum). Removing them would need Dr.Jit 1.x frozen kernels, with an equivalence risk.
  - No further change. The 2× faster RTX 5080 is excluded by the owner.
- **2C and Stage 3.** Not applicable: no alternative estimator was introduced.

## 8. Amendment 3 Stage 1: exploratory early CARM diagnostics (evidence class B; not a formal Stage B selection)

**Inputs.** The original `stageB116` streams for every CMP rung on all 49 SELECTION views. These are formal Stage B evidence, collected early (21:30–22:53 on 12-02, peak 6.6 GB) and reused unchanged by the chain. The original `analyzeB116` s1–s4 formulas were applied, with output written only to `analysis/am3/`.

### 1A: formal quantities s1–s4 on all 48 contact-valid views (`analysis/am3/early_s14.json`)

Reference CARA8: all-pass 45, R1L 13, near bias +0.45 %. Thresholds: s1 ≥ 42; s2 ≤ 66.25; s3 \|Δ near bias\| ≤ 0.5 pp; s4 R7.

| Rung (J) | All-pass | R1L total | Near bias | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|---|
| hat2x1 (2) | 2 | 1,533 | +2.59 % | ✗ | ✗ | ✗ | ✓ |
| hat3x1 (3) | 37 | 97 | +1.20 % | ✗ | ✗ | ✗ | ✓ |
| hat2x2 (4) | 2 | 1,682 | +2.51 % | ✗ | ✗ | ✗ | ✓ |
| pcs2 (4) | 0 | 15,435 | +3.31 % | ✗ | ✗ | ✗ | ✓ |
| hat5x1 (5) | 39 | 26 | +0.56 % | ✗ | ✓ | ✓ | ✓ |
| hat3x2 (6) | 42 | 73 | +1.12 % | ✓ | ✗ | ✗ | ✓ |
| hat3x3 (9) | 42 | 73 | +1.12 % | ✓ | ✗ | ✗ | ✓ |
| **hat5x3 (15)** | **45** | **20** | **+0.50 %** | ✓ | ✓ | ✓ | ✓ |
| pcs4 (16) | 37 | 71 | +1.08 % | ✗ | ✗ | ✗ | ✓ |

- **R14 = {hat5x3}.** R7 holds for every rung (slopes 1.001–1.037).
- **hat5x3 failures.** R1L only, at 3 views. The other rungs fail mainly on R1L and R4.

### 1A: split-half table diagnostic (`analysis/am3/splithalf.json`)

Each rung is fitted on one parity half and evaluated on the other.

**Query-weighted, 8 captured geometries.**
- Excess over the explicit Ka = 8 cross error is ≤ 0 at all 8 geometries for every rung except hat2x1 (> 0 at 1 of 8) and pcs2 (> 0 at 4 of 8).
- hat5x3: median −0.53 pp, range −0.66 to −0.30 pp. The explicit Ka = 8 cross error has median 3.5 % and the half-noise median is 1.7 %.

**Uniform weights, 11 geometries.** Excess ≤ 0 for every rung at every geometry.

**Fit.** At most 0.035 % of coefficients sit at the g ≥ 0 bound, and the projection changes the modulation by ≤ 6e-5 relative.

**Rule input.** Not decisive for 1C, because R14 is non-empty.

### 1B: early source transfer (s5 quantities) on the probe lights complete at receipt (`analysis/am3/s5_early.json`)

| Rung | F0 L1 (4,096, 16 / launch) | F0 L2 (4,096, 8 / launch) | SEQ_C_independent_1 L2 (2,048, 8 / launch) |
|---|---|---|---|
| hat2x1 | 1.022 | 1.019 | 1.034 |
| hat5x1 | 1.081 | 1.076 | 1.121 |
| hat3x3 | 1.168 | 1.155 | 1.186 |
| **hat5x3** | **1.288** | **1.281** | **1.330** |
| pcs4 | 1.226 | 1.220 | 1.264 |

Each value is e_trans / max(e_same, e_noise). Limit 1.25; the formal s5 is the median over all 8 probe lights.

**Light dependence of the profile.** The within-bin profile change relative to the fixture light (query-weighted relative L1: 2.4 / 2.2 / 3.1 %) is below 2 × its half-noise (3.2 / 3.2 / 3.7 %) at all three lights.

**Observation (descriptive).**
- Across the ladder, e_trans stays nearly flat (F0 L1: 2.0–2.6 %), while e_same falls as the coefficient count grows (2.3 → 1.6 %). The ratio therefore rises with J.
- No mechanism is attributed here.

### 1C: early outcome (`analysis/am3/early_decision.json`, 2026-12-03 08:53:11)

**EARLY_DIAGNOSTIC_INCONCLUSIVE.**
- R14 is non-empty.
- **Feasibility not met.** hat5x3's early median 1.288 is > 1.25.
- **Falsification not met.** The median is < 2.0 and the profile is not source-dependent beyond 2 × half-noise.
- **Consequence (predeclared).** The hold was released for the five probes. The formal s5 needs all 8 lights.
- This outcome selects nothing, tunes nothing, and is not a formal verdict.

## 9. Stage B source probes (formal evidence)

**Correction to §3 and to the Amendment 2 record.** The F0 L2 probe discarded at the Amendment 2 switch had run **~34 min**, not "~45 min". F0 L1's `meta.json` is dated 2026-12-02 16:19:44 and the chain stopped at 16:53:44. The ~45 min was an estimate written at the time of the switch. The committed Amendment 2 file is not edited.


Each probe is a joint construction J of a PROBE_KEYS geometry under an independent probe light, at the final level of that geometry, with the WL116 probe seeds.

| Probe | Level | Launch / processes | Seconds (RTX 3090) | Finished (69 clock) |
|---|---|---|---|---|
| F0 L1 | 4,096 | 16 per launch, 1 process | 16,557.8 | 12-02 ~16:19 |
| F0 L2 | 4,096 | 8, main (rebuilt after Amendment 2) | 27,177.9 | 12-03 00:26 |
| SEQ_C_independent_1 L2 | 2,048 | 8, worker | 16,500.7 | 12-02 21:28 |
| F2 L1 | 2,048 | 8, main | 15,616.1 | 12-03 ~13:13 |
| SEQ_C_independent_1 L1 | 2,048 | 8, worker | 17,084.0 | 12-03 ~13:38 |
| F2 L2 | 2,048 | 8, main | 15,312.9 | 12-03 ~17:28 |
| SEQ_A_lift_3 L2 | 2,048 | 8, worker | 13,370.8 | 12-03 ~17:21 |
| SEQ_A_lift_3 L1 | 2,048 | 8, worker (alone for its last ~2.5 h) | 9,552.0 | 12-03 20:00 |

- SEQ_A_lift_3 has 76 support patches (the others 84–92), hence its shorter constructions.
- The three probes that existed at the Amendment 3 diagnostics (F0 L1 / L2, SEQ_C_independent_1 L2) reproduce their early s5 values exactly in the formal analysis (§10.3).

## 10. Formal Stage B result (`analysis/stageB_decision.json`, 2026-12-03 20:19:31)

### 10.1 Rule s1–s5 on the 48 contact-valid SELECTION views (reference CARA8: 45 passes, R1L 13, near bias +0.45 %)

| Rung (J) | All-pass | R1L total | Near bias | s1 | s2 | s3 | s4 | s5 median |
|---|---|---|---|---|---|---|---|---|
| hat2x1 (2) | 2 | 1,533 | +2.59 % | ✗ | ✗ | ✗ | ✓ | 1.031 ✓ |
| hat3x1 (3) | 37 | 97 | +1.20 % | ✗ | ✗ | ✗ | ✓ | 1.058 ✓ |
| hat2x2 (4) | 2 | 1,682 | +2.51 % | ✗ | ✗ | ✗ | ✓ | 1.079 ✓ |
| pcs2 (4) | 0 | 15,435 | +3.31 % | ✗ | ✗ | ✗ | ✓ | 1.059 ✓ |
| hat5x1 (5) | 39 | 26 | +0.56 % | ✗ | ✓ | ✓ | ✓ | 1.105 ✓ |
| hat3x2 (6) | 42 | 73 | +1.12 % | ✓ | ✗ | ✗ | ✓ | 1.134 ✓ |
| hat3x3 (9) | 42 | 73 | +1.12 % | ✓ | ✗ | ✗ | ✓ | 1.185 ✓ |
| **hat5x3 (15)** | **45** | **20** | **+0.50 %** | ✓ | ✓ | ✓ | ✓ | **1.326 ✗** |
| pcs4 (16) | 37 | 71 | +1.08 % | ✗ | ✗ | ✗ | ✓ | 1.265 ✗ |

- Thresholds: s1 ≥ 42 passes; s2 ≤ 66.25 windows; s3 |Δ near bias| ≤ 0.5 pp; s4 R7 at every tracked view; s5 median ≤ 1.25.
- s1–s4 are identical to the Amendment 3 Stage 1A values (same streams, same formulas).
- **Outcome: SELECTED = None → STOP_COMPRESSION_INADEQUATE.** No rung satisfies all five criteria. The rungs that pass s5 fail s1–s3; the only rung that passes s1–s4 fails s5.
- **hat5x3 failures.** R1L only, at F2_W1 (6 windows), F2_W2 (5) and SEQ_C_independent_1_W0 (9). These are the same three views at which CARA8 fails (6 / 5 / 2).
- **R7.** Every rung tracks the reference change (slopes 1.001–1.037).

### 10.2 Images

`evaluation/116B/stageB_<view>_reference_CARA8_and_CARM_hat5x1_hat5x3_pcs4_frames_with_absolute_residual_maps.png` show the reference and the CARA8 / hat5x1 / hat5x3 / pcs4 frames with absolute luminance residuals at F0_V0 (all pass) and the three failing views, on one absolute scale (max 0.241). At this scale the four arms' residual maps are visually alike; the differences that decide s1–s3 are window-level (R1L) and near-floor bias statistics.

### 10.3 s5 per probe light

| Rung | F0 L1 | F0 L2 | F2 L1 | F2 L2 | SEQ_A_lift_3 L1 | SEQ_A_lift_3 L2 | SEQ_C_independent_1 L1 | SEQ_C_independent_1 L2 | Median |
|---|---|---|---|---|---|---|---|---|---|
| hat2x1 | 1.022 | 1.019 | 1.032 | 1.042 | 1.030 | 1.022 | 1.033 | 1.034 | 1.031 |
| hat5x1 | 1.081 | 1.076 | 1.110 | 1.137 | 1.100 | 1.080 | 1.111 | 1.121 | 1.105 |
| hat3x3 | 1.168 | 1.155 | 1.202 | 1.241 | 1.184 | 1.151 | 1.192 | 1.186 | 1.185 |
| **hat5x3** | 1.288 | 1.281 | 1.346 | 1.401 | 1.334 | 1.284 | 1.322 | 1.330 | **1.326** |
| pcs4 | 1.226 | 1.220 | 1.275 | 1.324 | 1.295 | 1.256 | 1.265 | 1.264 | 1.265 |

- Every one of the 8 lights is above 1.25 for hat5x3.
- **Components** (medians over the 8 lights): e_transfer stays at 2.3–2.5 % across the ladder (hat5x3 2.36 %), e_same falls with J (hat2x1 2.44 % → hat5x3 1.76 %), and e_noise is 1.70 %. Because max(e_same, e_noise) = e_same for every rung, the ratio rises with J. This is the trend already seen at three lights in Amendment 3 Stage 1B.

### 10.4 Information requirements (descriptive tensor analyses, `analysis/stageB_tensor.json`)

The protocol asks for the information requirements when Stage B stops.

- **Static compression (s1–s3).** Of the frozen ladder only the 15-coefficient piecewise-linear basis with 5 nodes along the bin's z coordinate and 3 along its azimuth meets s1–s3. Every rung with ≤ 9 coefficients fails at least one of them, and so does the 16-coefficient piecewise-constant pcs4.
- **Table-level error under the fixture light** (query-weighted relative L1 against the Ka = 8 truth). hat5x3: 1.57 / 2.11 / 1.86 / 1.83 % at F0 / F2 / SEQ_A_lift_3 / SEQ_C_independent_1. Truth half-noise: 1.40 / 2.01 / 1.93 / 1.72 %. No modulation (CAR): 2.87 / 3.33 / 2.90 / 3.21 %.
- **Where the within-bin structure is.**
  - The query-weighted deviation of the relative profile from 1 is 17–19 % in the grazing bin row of the sphere patches, against 3.5–6.6 % in the other rows. On the floor patches it is 1.4–2.3 % in every row.
  - The within-bin profile is almost separable: query-weighted rank-1 energy of the 8 × 8 (fz × fp) profile is 0.9987–0.9991. Its mean shape is a tilt along fz, from +1.6…+2.3 % at one end to −1.7…−2.5 % at the other.
- **Position.** A child's profile differs from its parent cell's mean profile by 1.77–2.49 %, against a half-noise of 1.62–2.39 %.
- **Spectra.** A 2 % Frobenius approximation of a sphere patch's [children × (bin, sub-bin)] luminance table needs rank 120–147 (median) of 256; floor patches need 1–62. The 2 % level is comparable to the table noise, so these ranks include noise. At 5 % the sphere patches need rank 25–40 and the floor patches 1.
- **Source dependence of the profile.** The query-weighted change of the relative profile between the fixture light and a probe light is 2.2–3.6 %, which is 1.35–1.70 × the fixture table's half-noise at every light. Two independent tables of pure noise would differ by about √(1 + (σ_probe / σ_fixture)²) × the half-noise, i.e. 1.29–1.52 × here (using the table-noise ratio as a proxy for the profile-noise ratio). The measured change exceeds that by 2–13 % at every light. This is a descriptive comparison; §11 tests it directly.

## 11. Post hoc: matched-noise source-transfer analysis (descriptive; no decision role)

**Why.** The s5 ratio compares an out-of-sample error (e_transfer: coefficients fitted on another table) with an in-sample one (e_same: coefficients fitted on the evaluated table). With noise alone, the out-of-sample error is larger, roughly by √((1 + J/64) / (1 − J/64)). That is 1.27 at J = 15 and already above 1.25. The e_noise floor in the denominator is meant to cover this, but e_same > e_noise for every rung here (§10.3). Before writing a representation conclusion, I checked whether the s5 failure is only this estimator effect.

**Method** (`experiments/ecro_sa116/posthocB116b.py`, written and run 2026-12-04 after the formal stop; CPU only, existing tables, no new construction; output `analysis/posthoc_B/s5_matched_noise_null.json`). For each probe geometry, probe light and rung, the error is evaluated on one parity half of the probe table, with the frozen `rung_error`:
- **e_fix**: modulation fitted on a half table of the fixture light (both halves, both directions averaged);
- **e_indep**: modulation fitted on the other half of the same probe table (same light, independent samples, same sample count);
- **e_in**: modulation fitted on the evaluated half itself.

M = e_fix / e_indep is about 1 if the geometry-only modulation transfers across lights as well as across independent same-light samples. The same-light null ratio e_indep / max(e_in, √2 σ_probe) and the cross-light ratio e_fix / (same denominator) are the s5 analogues at half-table noise.

**Results** (medians over the 8 probe lights).

| Rung | Same-light null ratio | Cross-light ratio | M (range over 8 lights) |
|---|---|---|---|
| hat2x1 | 1.010 | 1.026 | 1.016 (1.010–1.025) |
| hat3x1 | 1.022 | 1.051 | 1.028 (1.015–1.048) |
| hat2x2 | 1.036 | 1.067 | 1.031 (1.019–1.051) |
| pcs2 | 1.030 | 1.054 | 1.023 (1.014–1.034) |
| hat5x1 | 1.050 | 1.095 | 1.041 (1.026–1.067) |
| hat3x2 | 1.064 | 1.116 | 1.048 (1.029–1.085) |
| hat3x3 | 1.104 | 1.160 | 1.055 (1.036–1.101) |
| **hat5x3** | **1.186** | **1.274** | **1.070 (1.052–1.131)** |
| pcs4 | 1.213 | 1.256 | 1.042 (1.029–1.098) |

- **M > 1 for every rung at every light.** It grows with J. For hat5x3 the fixture-light fit is 5–13 % worse than an independent same-light fit at matched noise: e_fix 3.12 % against e_indep 2.86 % (medians).
- **Noise-level check.** The relative noise of the probe and fixture tables differs (σ_probe / σ_fixture 0.83–1.14). A noisier fixture table alone would push M above 1. At the lights where the fixture is at most as noisy as the probe (F0 L1 0.99, F2 L1 1.02, SEQ_C_independent_1 L1 / L2 1.13 / 1.14), M for hat5x3 is still 1.061 / 1.080 / 1.057 / 1.061.
- **Noise floor of the statistic.** With no change of light, the s5 analogue at half-table noise is already 1.186 for hat5x3 and 1.213 for pcs4.

**Reading (post hoc, not a verdict).**
- The formal s5 failure is not only an estimator-precision artefact. A light dependence of the geometry-only within-bin modulation is measured beyond the estimator noise, at every probe light, every probe geometry and every rung.
- It is small in absolute terms (≈ 0.26 pp of a ≈ 2.9 % half-table error for hat5x3).
- It coexists with a noise floor of the s5 statistic that is close to the 1.25 limit at J = 15–16.
- How far a noise-free s5 ratio would sit from 1.25 is not established by this analysis.
- The frozen verdict STOP_COMPRESSION_INADEQUATE is unchanged by it.

## 12. Resources (`evaluation/116B/resource_accounting_gpu_hours_by_activity.json`)

Device-level `nvidia-smi` log every 5 s. Active means utilisation ≥ 5 %; memory held while idle means ≥ 2,000 MiB with utilisation < 5 %. Activity boundaries come from `status.txt`.

| Machine | Wall in segments | GPU active | Utilisation-weighted | Memory held, idle |
|---|---|---|---|---|
| RTX 5080 (to 12-02 01:55) | 27.9 h (incl. 14.4 h with the PC off) | 12.59 h | 9.25 h | 0.24 h |
| RTX 3090 (from 12-02 01:56) | 42.4 h | 27.18 h, + ~0.8 h Amendment 1 streams outside the log | 22.31 h | 8.44 h |
| **Total** | 70.3 h (11-30 21:59 → 12-03 20:19) | **≈ 40.6 h** | **≈ 31.6 h** | 8.7 h |

**By activity** (active hours).
- **Stage A precision:**
  - A1 extensions 2.39 h;
  - A2 extensions 8.36 h;
  - F0 / F3 to 4,096: 1.44 h (5080) + 3.11 h (3090, with the FRESH2 reference side job);
  - tests / streams / precision ≈ 0.5 h.
- **Stage B probes:**
  - one process at 16 per launch: 5.16 h (incl. ~34 min of the discarded F0 L2);
  - two processes at 8 per launch, before / during / after the Amendment 3 hold: 3.91 + 3.64 + 11.12 h.
- **Stage B analysis:** 0.32 h wall, CPU only.

**Idle.**
- 5.33 h after the decideA3 failure (12-02, no GPU process).
- 8.44 h during the Amendment 3 hold (12-03 00:27–08:53). The chain's probe processes held 7–8 GB each while waiting on locks, and the follow-up waiter had died with the session.
- Since 12-03 08:45, every follow-up has run as a detached server-side script.

**Not incurred.** Stage C (declared 60–110 h wall, central ~80 h) and Stages D–H (11–15 h) did not run, because the frozen Stage B rule stopped the batch.

## 13. Classifications

### 13.1 WL116B brief

| # | Item | Classification | Evidence and scope |
|---|---|---|---|
| 1 | Oracle precision | **SUPPORTED** | P1–P3 qualified for J16_8 and CARA8 at all 48 contact-valid SELECTION views at the final levels (F0 / F3 4,096, the rest 2,048). Stage C views NOT_RUN. |
| 2 | Joint physical information adequacy | **SUPPORTED** (frozen A3 JOINT_ADEQUATE) | J16_8 46 / 48 ≥ 44, R7 holds; SELECTION only. |
| 3 | Deployable-form adequacy | **SUPPORTED** (frozen A3 FORM_ADEQUATE) | CARA8 45 / 48, R7 holds; SELECTION only. |
| 4 | CARM physical compressibility | **NOT SUPPORTED** (frozen STOP_COMPRESSION_INADEQUATE) | This ladder, SELECTION, 4 probe geometries × 2 lights. |
| 5 | Geometry-only modulation adequacy | **CONDITIONAL** | Under the fixture light, hat5x3 (J = 15) meets s1–s4 on the full SELECTION set. It does not transfer across lights within the s5 limit (item 6). |
| 6 | Source-transfer compatibility | **NOT SUPPORTED** (frozen s5) | No rung that meets s1–s4 passes s5 (hat5x3 1.326, 8 / 8 lights > 1.25). Post hoc (§11): a measured light dependence beyond estimator noise, next to the statistic's noise floor. |
| 7 | Independent compact-oracle correctness | NOT_RUN | Stage C not reached. |
| 8 | Learned reproduction | NOT_RUN | |
| 9 | Static learned correctness | NOT_RUN | |
| 10 | Dynamic correctness | NOT_RUN | Stage F. Descriptive: physical-oracle R7 tracking holds for every rung and arm on SELECTION. |
| 11 | Source-independent transport reuse | NOT_RUN | Stages F / G. Its operator-level prerequisite s5 is NOT SUPPORTED. |
| 12 | R9 generalisation | NOT_RUN | |
| 13 | R3 equal-time performance | NOT_RUN | |
| 14 | Actual runtime viability | NOT_RUN | No WL116B runtime measurement. |
| 15 | Mandatory SSS Gate | **NOT_RESOLVED** | Unchanged. |

### 13.2 Amendment 3 brief

| Item | Classification | Evidence and scope |
|---|---|---|
| Early CARM feasibility | **NOT SUPPORTED** | The predeclared condition (a rung in R14 with early s5 median ≤ 1.25) was not met: hat5x3 1.288. Early label EARLY_DIAGNOSTIC_INCONCLUSIVE. |
| Early CARM falsification | **NOT SUPPORTED** | Median < 2.0, and the profile change was below 2 × its half-noise. |
| Oracle execution efficiency | **CONDITIONAL** | Amendment 2: ~1.10× throughput. Pass-outer readouts 20 / 19 s instead of 104 / 1,628 s per stream. Against this, 13.8 h of idle from session-bound waiters (5.3 h before, 8.4 h under the amendment), since replaced by server-side chains. |
| Alternative estimator physical equivalence | NOT APPLICABLE | No alternative estimator was introduced (Stage 3). |
| Alternative estimator evaluation neutrality | NOT APPLICABLE | Same. |
| Failure sensitivity | NOT APPLICABLE | No alternative estimator. The retained original estimator still shows the known systematic Ka = 4 failures at the qualified level (J16_4 40 / 48, CARA4 39 / 48: R1L / R4). |
| Formal joint adequacy | **SUPPORTED** | A3, completed before the amendment. |
| Formal deployable-form adequacy | **SUPPORTED** | A3. |
| Compact representation adequacy | **NOT SUPPORTED** | Frozen STOP_COMPRESSION_INADEQUATE. |
| Source-transfer compatibility | **NOT SUPPORTED** | Frozen s5. Mechanism partly attributed post hoc (§11). |
| Learned adequacy | NOT_RUN | |
| Dynamic correctness | NOT_RUN | |
| Generalisation | NOT_RUN | |
| Runtime viability | NOT_RUN | |
| Mandatory SSS Gate | **NOT_RESOLVED** | |

## 14. Answers to the Amendment 3 questions

1. **The ~25 GPU-hours at receipt** (12-02 ~20:24): 12.6 h on the 5080 (A1 extensions 2.4 h, A2 extensions 8.4 h, F0 / F3 to 4,096 1.4 h, tests and streams) and ~12.8 h on the 3090. The 3090 share was the F3 4,096 extension with the FRESH2 references 3.1 h, A2 tests / streams 0.24 h, Stage B probes 8.7 h (one process 5.2 h, incl. ~34 min discarded at the Amendment 2 switch; two processes 3.5 h), and ~0.8 h of Amendment 1 streams outside the log. Roughly 16 h went to Stage A precision and ~9 h to Stage B probes.
2. **Remaining cost under the original policy.** Declared at receipt: probes ~10–12 h wall, Stage C 60–110 h, Stages D–H 11–15 h. Actually spent after receipt: 14.8 h of GPU activity (3.6 h in-flight probes with the early Stage B streams + 11.1 h for the held probes) over 23.3 h wall, of which 8.4 h was idle under the hold, plus 0.3 h of CPU analysis. The frozen stop then removed Stages C–H.
3. **Preserved and reused evidence.**
   - Nested in the sums: the WL116 n = 64 tables and the WL116A N = 1,024 sums.
   - The WL116 captures.
   - The FRESH2 references (built, never inspected or used).
   - F0 L1 and both in-flight probes, kept through the hold.
   - The Stage B streams built early, which the chain reused unchanged.
   - The B1 / B2 / CAR1 / CAR2 checkpoints, authenticated but not needed.
4. **Interpretable early result?** Partly.
   - Stage 1A computed the formal s1–s4 on the complete set and identified R14 = {hat5x3}; the formal analysis reproduced it exactly.
   - Stage 1B's three early s5 values equal the formal values at those lights, and their median (1.288) already exceeded 1.25.
   - The predeclared early rule nevertheless gave EARLY_DIAGNOSTIC_INCONCLUSIVE, because neither its feasibility nor its falsification condition held.
5. **Limitation identified?**
   - The early diagnostics identified the static requirement: only the J = 15 hat basis meets s1–s4.
   - They did not establish a source-transfer limitation, because the profile change was below 2 × half-noise.
   - After the formal stop, the post hoc analysis measures a light dependence beyond noise (§11). Its size relative to the s5 limit at full precision is not established.
6. **Avoided expensive work.**
   - Stage C (~60–110 h) and Stages D–H (~11–15 h) were avoided by the frozen Stage B rule (no rung meets s1–s5), not by the amendment.
   - The 1,024 entry level was not pursued, on the 2B analysis (it would have qualified 2 of 11 geometries).
   - The early hold avoided nothing: the held probes were run because 1C was inconclusive.
7. **Oracle-execution improvements.**
   - Amendment 2: two processes at 8 proposals per launch with atomic per-construction locks.
   - Pass-outer readouts.
   - Piece-level resume.
   - Early Stage B streams as a guarded side job.
   - Server-side detached follow-up scripts (`am3_after.sh`).
   - The execution fix of 12-03 20:09.
8. **New construction or allocation method required?** No.
9. **Same physical quantity?** NOT APPLICABLE.
10. **Independent physical correctness preserved?** NOT APPLICABLE; the original estimator and references were kept.
11. **Sensitivity to systematic failures?** NOT APPLICABLE for an alternative. The original estimator still shows the Ka = 4 systematic failures.
12. **Preferential benefit to CARM?** NOT APPLICABLE. CMP rungs and CARA8 share the same tables and readout seeds.
13. **Estimator qualification verdict and scope.** The original WL116B estimator is precision-qualified (P1–P3) at the final levels for all 48 contact-valid SELECTION views, for the J16_8 and CARA8 tables at 16 × 16 cells × 64 bins × 8 × 8 sub-bins. No new estimator was qualified.
14. **Measured cost reduction at comparable quality.**
    - ~1.10× construction throughput (Amendment 2; same estimator and seeds).
    - Readouts 5–85× faster per stream (protocol execution change).
    - Nothing else was measured.
    - The hold added 8.4 h of idle.
15. **Completed formal stages.** Stage 0, A1, A2, A3 (D), Stage B (formal STOP), and Amendment 3 Stages 0, 1 and 2.
16. **Unmeasured requirements.**
    - Stage C: C1–C7 independent compact-oracle qualification on FRESH2 and the Stage C precision condition.
    - D116 data and learned reproduction (D), static learned evaluation (E), dynamic and source-response evaluation (F), G, H3, E1–E4, cost (H).
    - R3 and R9.
    - The remaining Mandatory SSS Gate requirements.
17. **CARM verdict.** STOP_COMPRESSION_INADEQUATE under the frozen Stage B rule.
    - Scope: the frozen 9-rung ladder; SELECTION (48 contact-valid views, 11 geometries); 4 probe geometries × 2 lights; Ka = 8 truth at the final precision-qualified levels.
    - Not adopted. CARM remains unqualified.
18. **Mandatory SSS Gate:** NOT_RESOLVED.

## 15. Representation-class answer and comparison

**Which class does the current representation fall into?** Multiple classifications are given; none is forced.
- **Physically inadequate:** no, for the explicit joint and form tables on SELECTION (A3 = D at Ka = 8).
- **Physically adequate but not compressible:** yes, under the frozen rule. The explicit tables are adequate. The CARM ladder compresses them statically at J = 15 (s1–s4), but no rung meets the source-transfer criterion s5. Post hoc, a light dependence of the geometry-only modulation contributes to that failure.
- **Compressible but not learnable under the tested recipe:** NOT EVALUABLE (no compression selected; learning NOT_RUN).
- **Learnable but dynamically inadequate:** NOT EVALUABLE.
- **Physically and dynamically adequate but too expensive:** NOT EVALUABLE.
- **Eligible for subsequent architecture adoption review:** no.

**Comparison** (same SELECTION contract and reference regime unless stated).

| Batch | Stopped at | Comparable quantity |
|---|---|---|
| WL116 | Stage A, n = 64 per slot | J16_8 0 / 48 passes, R1L 4,845, near +0.465 %. At the WL116B final levels: 46 / 48, R1L 7, near +0.455 %. The WL116 stop reads as estimator precision, as the WL116A post hoc pilots suggested. |
| WL116A | A1, N = 1,024 | P2 of J16_8 at F3_W0 was 0.519 % (ratio 1.04). At 2,048 the ratio is 0.69 and every pilot check qualifies. |
| WL115 | CAR-16 learned H2 INCONCLUSIVE | Its near over-brightness (+2–2.6 %) is reproduced by the CAR arm on the final tables: 9 / 48 passes, near +2.38 %. CARA8 removes it (+0.45 %). |
| WL101 | — | No WL116B runtime or learned candidate exists, so no aligned comparison is possible. WL101 latency is not recovered or re-measured here. |

## 16. Unresolved question and what was not evaluated

**Unresolved.** Is the within-bin angular modulation needed for the static gate (J = 15) light-dependent enough that a geometry-only modulation cannot meet the frozen s5 rule even at full precision, or does the measured light dependence fall within the s5 limit once the statistic's estimator-noise floor is removed? The post hoc analysis measures the light dependence (M 1.05–1.13 for hat5x3), but it cannot place a noise-free s5 ratio relative to 1.25.

**Cost to measure it** (estimate from this batch's measured constructions; not a plan or a request). A second independent fixture-light construction at the final level of each probe geometry would give a full-sample same-light null. That is 4 constructions. At the two-process speeds measured here (§9) they take ≈ 72,000 process-seconds on the RTX 3090, i.e. ≈ 10 h wall with two processes (≈ 20 process-hours). The frozen Stage B verdict would remain as recorded; any such measurement is a new owner decision.

**Not evaluated.** Every item listed in §14 Q16.

## 17. Reproducibility

**Commits.**
- `141d90d8`: protocol and code, before evidence.
- `d999681a`, `4bd26a08`, `a9388f1e`, `a326dd41`: execution only.
- `0712686d`: the commit staged on LabServer69.
- `7ec2787f`: Amendment 1.
- `25db1114`: Amendment 2.
- `7659a556`, `56e19bea`, `7559e3e9`, `fab62ce2`: Amendment 3.
- The close-out commit adds this worklog, the Amendment 3 log entry of 12-03 20:09:44, `posthocB116b.py`, `figures116b.py`, `package116b.py` and `evaluation/116B/`.

**Code.**
- `stageA116b.py`, `analyzeA116b.py`, `stageC116b.py`, `tests116b.py`, `chain116b.sh`.
- `srv116b/{handover,watchdog116b,pause116b}.sh`.
- `am3_116b.py`, `am3_after.sh`.
- Close-out: `posthocB116b.py`, `figures116b.py`, `package116b.py`.
- The unchanged WL116 / WL116A modules (`stageB116`, `analyzeB116`, `tracer116`, `analyzeA116a`, `figures116`, …). Their LabServer69 copies were checked byte-identical to HEAD before the close-out.

**Seeds.**
- SELECTION pieces: 11640000 + 100 i + 4 m.
- Stage C extensions: 11650000 + 100 i + 4 m.
- Stage C constructions: the WL116 Stage C seeds 11612000 + 100 i.
- Probes: the WL116 probe seeds 11611000 + 100 i + 10 k.
- Chunk seed = seed × 16 + c; launch seed = chunk seed × 1000003 + launch.
- Readouts use the WL114 reference seeds.

**Commands (LabServer69).**
- Chain: `bash experiments/ecro_sa116/chain116b.sh results/ecro_sa116b/primary`, with the environment of `chain116b.sh`.
- Close-out: `python experiments/ecro_sa116/posthocB116b.py results/ecro_sa116b/primary`, then `python experiments/ecro_sa116/figures116b.py results/ecro_sa116b/primary <out>`.
- Locally: `python experiments/ecro_sa116/package116b.py`.

**Data.**
- Raw results stay on LabServer69 under `~/rest_sa116b/repo/results/ecro_sa116b/primary` (git-ignored, ~60 GB). Their 716-file sha256 list is `evaluation/116B/raw_results_sha256_labserver69.txt`, taken after the close-out analyses.
- The Amendment 3 inventory (`protocol/sa116b_am3_inventory.json`) covers the 504 files that existed on 12-02.

**Environment.** Mitsuba 3.5.1 / Dr.Jit 0.4.6 on both machines (torch 2.7.1 on the 5080, 2.3.1 on LabServer69). Construction is bit-identical across 5080 / 3090 (WL116 cross-machine check).
