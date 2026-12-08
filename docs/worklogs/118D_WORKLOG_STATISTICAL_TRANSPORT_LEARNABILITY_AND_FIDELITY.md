# Worklog — Statistical Transport Learnability and Fidelity Resolution (2026-12-08)

This is a suffix batch of WL118B / WL118C (owner brief "WL118D — Statistical Transport Learnability & Fidelity Resolution"). It asks why BMW27 fails to train. The candidate explanations are:
- true high-frequency transport;
- Monte-Carlo supervision noise;
- loss bias or variance;
- the limits of generator optimisation or approximation;
- oracle estimation error;
- representation / readout error.

The ECRO representation and its ownership are unchanged. Nothing is adopted.

**Result.**
- **Stage A, A1 (target reliability).** BMW27 targets carry large Monte-Carlo noise with finite variance: variance falls as 1/s. The noise sits on top of persistent, concentrated transport. The OWN loss prefers near-zero output at every budget tested (64–1,024 spp).
- **Stage A, A2 (oracle fidelity).** The representation's own oracle table is **representation-limited** on BMW27's learned part (events 3–96). Its noise-corrected systematic error is 0.62 at 16 × 16 blocks, and its bias is −17.1 % ± 2.5 %. Explicit events 1–2 are exact.
- **Stage A, A3 (controlled learnability).** The 1,024-spp targets have 16× less variance. Even with them, neither loss learns BMW27 on independent targets, and OWN still collapses. LR3 learns under every arm.
- **Stage B.** The frozen mapping **M_c** applies: reliable-target learnability is not demonstrated. **Stage B stops for an owner decision.** No correction was frozen or run.
- **Stages C and D** did not run.
- **Verdicts (§11).**
  - target-noise attribution NOT_SUPPORTED as the cause;
  - oracle / representation fidelity NOT_SUPPORTED;
  - controlled learnability NOT_SUPPORTED on BMW27;
  - correction validity, short run, full training and LR3 non-regression NOT_RUN;
  - contracts CONDITIONAL;
  - overall NOT_SUPPORTED.

| Item | Value |
|---|---|
| Branch | `ecro_lr3_adapter` (local; not pushed) |
| Code | [`experiments/ecro_learn118d/`](../../experiments/ecro_learn118d/) |
| Commits | `5e5147ef` Stage A freeze (before any Stage A evidence). `d3eb7cd1` Amendment 1 and `3883fd1b` Amendment 1b (execution only, during Stage A, before any evaluation output). `c0e467eb` Amendment 2 (descriptive renders, after the Stage A rules). Close-out commit: this worklog and the package |
| Protocols | [`protocol/stageA_118d.json`](../../experiments/ecro_learn118d/protocol/stageA_118d.json) (amendments 1 / 1b recorded inside), [`protocol/amendment2_118d.json`](../../experiments/ecro_learn118d/protocol/amendment2_118d.json) |
| Machine | LabServer69, RTX 3090 24 GB (owner choice). Trainer stack: torch 2.3.1+cu121, the WL114C / WL118C stack. BMW27 targets and frames: env117 (Mitsuba 3.8.0). LR3 targets: Mitsuba 3.6.4 (transgi venv, the stored LR3 data's stack) |
| Raw results | LabServer69 `~/rest_learn118d/results/stageA`, with checkpoints, replicas and frames (kept). Local copy without checkpoints, replicas or targets: `results/ecro_learn118d/stageA/` (gitignored) |
| Reviewer package | [`evaluation/118D/`](../../evaluation/118D/) (13 figures, 14-page PDF, manifest) |

## 1. Owner decisions in this batch

| Topic | Decision |
|---|---|
| Brief | WL118D brief (pasted, 2026-12-08) |
| Placement | "LabServer69 (Recommended)" (AskUserQuestion answer) |
| Execution (Amendment 1) | While Stage A was in its tail, the owner objected to the GPU being under-used: 「그냥 서버를 쓰는 둥 마는 둥 하는게 마음에 안들어서 그런건데」. The evaluation invocations were then made concurrent (§8) |
| Denoiser | The owner asked whether the latest ECRO carries the WL118A (Denoise_Reconstructor) denoiser. Answered in chat: U/G/T are optional experimental frame reconstructions. They act after the table readout, cannot affect table learning, and have no BMW27 adapter. The brief fixes Stage D to native RAW. No change was made |

## 2. Implementation facts

- **Targets: [`rep118d.py`](../../experiments/ecro_learn118d/rep118d.py).** It calls the unchanged generator (`gen114a.deep_targets` → `pt114a.Ctx.field_deep`) with new seed ranges, disjoint from the stored data and from each other (seed rules in the protocol).
  - Modes:
    - `auth`: regenerate a stored target and compare;
    - `reps`: A1 replicas;
    - `items hp`: 1,024-spp training targets;
    - `items eval`: two independent 512-spp halves.
  - The HP and EVAL items use the same sources (light positions) and item order as the stored training items g000–g011. The sources are checked equal.
- **A1 statistics: [`a1stat118d.py`](../../experiments/ecro_learn118d/a1stat118d.py).** A process pool over lights. The replicas split into:
  - set A (even replicas): realizations at budgets s = 64k;
  - set B (odd replicas): P, the independent stand-in for the expectation;
  - SEL (second half of A): selects the scored low-positive class, independent of the scored data.

  It also computes the loss-optimal scales of the OWN and PRD losses for P against target realizations.
- **A2 frames and statistics: [`frames118d.py`](../../experiments/ecro_learn118d/frames118d.py), [`a2stat118d.py`](../../experiments/ecro_learn118d/a2stat118d.py).** BMW27 uses the scene emitter and the six WL118B cameras. The inputs are:
  - 8 reference halves of 8,192 spp (h0 / h1 are WL118C Amendment 1's);
  - 64 oracle replicas of 256 spp, forming T_A / T_B and 8 group tables;
  - readouts of the tables O512 (WL118C), T_A and T_B, with the same 4 × 2,048-spp camera samples;
  - 8 group readouts, each with its own camera samples, paired with reference half h = g.

  The estimators are unchanged (`frames118b.ref_deep`, `lr3_r115.LR3.frame9`).
  - Noise-corrected systematic error: sys² = Σ[(X̄ − R̄)² − (X1 − X2)²/4 − (R1 − R2)²/4], with a noise-corrected denominator.
  - Group bias: mean of 8 fully independent pair differences, SE = std/√8 (7 dof).
- **A3 evaluation: [`eval118d.py`](../../experiments/ecro_learn118d/eval118d.py), [`mkset118d.py`](../../experiments/ecro_learn118d/mkset118d.py).** Every checkpoint is scored on three sets:
  - EVAL: 2 × 512 spp of the 48 training sources;
  - DEVHP: 2 × 2,048 spp of the 16 dev lights, built from the A1 replicas;
  - VAL118C: the stored 2 × 128-spp dev items.

  Per component the scores are rel L1, the noise floor F, the progress threshold (1 + F)/2, prediction / target and the noise-corrected relative RMSE. Classes are selected on half 0 and scored on half 1.
- **Training.** `train118c.py` from WL118C, unchanged (sha256 3dcbbadd…; WL114C step verbatim):
  - `--items 12 --kunit 1 --steps 3000 --stop-dead 1000`;
  - checkpoints every 500 steps;
  - loss arm `own` (VDEN OWN, g = 0.5) or `prd` (WL118C's prediction-referenced denominator, training-only).
- **Rules: [`decide118d.py`](../../experiments/ecro_learn118d/decide118d.py).** a12 computes N1–N4, R1–R3 and completeness; a3 computes L1–L4 and A3x.
- **Synthetic tests: [`test_stats118d.py`](../../experiments/ecro_learn118d/test_stats118d.py)** (all pass):
  - noise-corrected estimator recovers a known 20 % systematic error as 0.176 and a zero one as 0.000;
  - 3-SE false-positive rate of the group SE is 1.1 %, against 17.6 % for one split-half pair;
  - the expectation predictor has nc rel RMSE 0.000 and rel L1 0.47.
- **Pre-freeze review.** An independent subagent review found 9 defects. Eight were corrected before the freeze commit (listed in the protocol):
  - stale FAILED on relaunch;
  - late failure detection;
  - a 1-dof bias SE;
  - class selection on data containing the scored sample;
  - non-atomic npz writes;
  - rules not computed by code;
  - A3x arm choice after filtering;
  - noise-inflated denominators.

  The ninth, concurrent GPU memory, was budgeted rather than tested.

## 3. A0 — authentication

- **Generators.** Regenerating stored val g000 light 0 at 128 spp gives a rel L1 against the stored half 0 of:
  - BMW27: 1.2e-6 (f2) and 2.5e-6 (fhF);
  - LR3: the same order of magnitude.

  Sources are equal, and repeated calls are bitwise equal.
- **Data and checkpoints.** The BMW27 data manifest (150 files) matches. All 12 WL118C Stage C checkpoints match their recorded sha256. The WL118C Amendment 1 frames and the LR3 items are hashed (`auth_hashes.json`).

## 4. A1 — target reliability (16 dev lights per scene, 64 × 64-spp replicas; the 4 g000 lights 128)

Pooled values, weighted by light energy, for the whole component:

| Quantity | BMW27 64 spp | BMW27 1,024 spp | LR3 64 spp | LR3 1,024 spp |
|---|---|---|---|---|
| rel L1, two independent estimates | 0.838 | 0.442 | 0.219 | 0.059 |
| energy share with rel. std. error > 1 | 0.363 | 0.142 | 0.002 | 0.000 |
| energy share with rel. std. error > 0.3 | 0.765 | 0.327 | 0.098 | 0.001 |
| variance scaling ratio (1 = 1/s) | 1.25 | 1.13 | 1.00 | 1.10 |
| top-1 % slot precision vs P | 0.75 | 0.86 | 0.61 | 0.86 |
| OWN loss-optimal scale γ* (median) | 0.011 | 0.047 | 0.997 | 0.998 |
| PRD γ* (median) | 0.845 | 0.870 | 0.998 | 0.999 |
| OWN loss at scale 1 / at zero output | 84 | 18 | 0.06 | 0.005 |

- **BMW27 global component** is noisier than the whole: rel L1 1.09 at 64 spp and 0.61 at 1,024 spp.
- **Concentration.** The REF top-0.1 % slots carry 28 % of BMW27 energy, against 0.8 % for LR3.
- **REF self-check.** On the 4 lights with 128 replicas, two disjoint 4,096-spp halves differ by rel L1 0.24–0.30 (BMW27) and 0.02–0.03 (LR3).

**Rules** (`a12_rules.json`):

| Rule | Meaning | BMW27 | LR3 |
|---|---|---|---|
| N1 | noise-dominated at the training budget (≥ 50 % of energy) | not met (36 %) | not met |
| N2 | finite-variance scaling | holds | holds |
| N3 | persistent concentrated transport | holds (0.28 share, precision 0.86) | not met (0.008) |
| N4 | OWN bias is precision-dependent (OWN/PRD 0.013 → 0.054) | holds | not met (≈ 1) |

## 5. A2 — oracle and readout fidelity (BMW27, six cameras, learned part = events 3–96)

- **C0, the WL118C condition, reproduces:** HIGH rel L1 0.711, bias −14.0 %.
- **C1, precision ladder** (raw HIGH rel L1 / bias):

  | Table | Camera spp | Reference spp | rel L1 | Bias |
  |---|---|---|---|---|
  | O512 | 2,048 | 16,384 | 0.705 | −14.0 % |
  | O512 | 8,192 | 16,384 | 0.703 | −14.0 % |
  | O512 | 8,192 | 65,536 | 0.693 | −14.0 % |
  | T_A | 8,192 | 65,536 | 0.631 | −20.2 % |
  | T_A + T_B | 8,192 | 65,536 | 0.652 | −17.1 % |

  R1 requires ≤ 0.356: **not met**. Precision does not explain the WL118C discrepancy.
- **C2, noise-corrected systematic HIGH error:**

  | Block | Systematic | Noise removed | Established |
  |---|---|---|---|
  | 1 × 1 | 0.679 | 0.537 | not established |
  | 4 × 4 | 0.667 | 0.229 | established |
  | 16 × 16 | **0.624** | 0.121 | established |

  - **CG group bias:** HIGH **−17.1 % ± 2.5 %** (t = −6.9, 7 dof); GI −3.7 % ± 0.5 %.
  - **R2: representation-limited.**
- **C4 / R3, LOW (events 1–2):** systematic 0.005 at 16 × 16, bias +0.0001 ± 0.0004. LOW equivalent: holds.
- **C3, table noise** (same camera samples):
  - O512 vs the full table: rel L1 0.33;
  - T_A vs T_B: 0.21.
- **Regions** (4 × 4 blocks, descriptive; several are not established):

  | Region | Systematic | Bias |
  |---|---|---|
  | headlight interior | 0.91 | −70 % |
  | wheel | 0.54 | −26 % |
  | near-black underbody | 0.49 | −32 % |
  | glossy paint | 0.46 | −4 % |
  | floor contact | 0.09 | −2 % |

- **Post hoc, descriptive.** One group pair (g = 6) has HIGH d ≈ −0.003 while the others lie between −0.18 and −0.23.
  - The cause is one slot of oracle replica 55, holding 1,862. Other replica maxima are 60–790.
  - The slot is seen by cameras 2 and 3: the top 100 pixels hold 29 % of camera 2's HIGH.
  - The reference halves are stable (camera 2: 419–478).
  - This is a heavy-tail draw of the oracle estimator, not a data defect. It is inside T_B too, and the frozen SE includes it.

## 6. A3 — controlled learnability (48 training lights, 3,000 steps, 2 seeds)

EVAL values are rel L1 and noise-corrected rel RMSE at step 3,000, seeds 10202 / 10203, whole component.

| Scene / arm | EVAL whole rel L1 | EVAL whole nc rel RMSE | L1 form (EVAL) | DEVHP form | Collapsed |
|---|---|---|---|---|---|
| BMW27 OWN, 64-spp targets | 1.000 / 1.000 | 1.000 / 1.000 | fail / fail | fail / fail | yes / yes (step 1,081 / 1,079) |
| BMW27 OWN, 1,024-spp targets | 1.000 / 1.000 | 1.000 / 1.000 | fail / fail | fail / fail | yes / yes |
| BMW27 PRD, 64-spp targets | 1.146 / 1.088 | 1.157 / 1.140 | fail / fail | fail / fail | no |
| BMW27 PRD, 1,024-spp targets | 0.992 / 1.072 | 0.988 / 1.038 | fail / fail | fail / fail | no |
| LR3 OWN, 64-spp | 0.104 / 0.107 | 0.142 / 0.142 | pass / pass | pass / pass | no |
| LR3 OWN, 1,024-spp | 0.104 / 0.109 | 0.139 / 0.144 | pass / pass | pass / pass | no |
| LR3 PRD, 64-spp | 0.095 / 0.095 | 0.118 / 0.117 | pass / pass | pass / pass | no |
| LR3 PRD, 1,024-spp | 0.095 / 0.092 | 0.117 / 0.117 | pass / pass | pass / pass | no |

- **Progress thresholds (1 + F)/2** on EVAL (whole / single / global): BMW27 0.64 / 0.64 / 0.69; LR3 0.52 / 0.53 / 0.53. On DEVHP, BMW27 whole is 0.585.
- **BMW27 PRD, prediction / target at 3,000 (single / global):** 1.05–1.24 / 0.51–0.54. The global component is under-predicted.
- **Rules:**
  - L1 not met for either BMW27 loss.
  - L2 not met: hp/ord nc ratio 0.85 / 0.91 against the 0.8 rule.
  - L3 not met for every BMW27 arm.
  - L4 not met, because OWN collapses with 1,024-spp targets as well.
  - LR3 meets L1 and L3 under every arm. L2 for LR3 is not met: precision makes no difference there.
- **A3x** (extension to 9,000 steps): none. The frozen rule picks the hp arm with the lower mean EVAL whole rel L1 at 3,000.
  - That is the dead OWN arm (1.000, against PRD 1.032), which stopped early and is not eligible, so nothing was extended.
  - Post hoc, PRD-hp would not have qualified either: its 2,000 → 3,000 drop is 0.154 / 0.029 against the rule ≥ 0.05 on both seeds.
- **WL118C Stage C checkpoints** (equal-cost reference: 32,768 light-spp against HP's 49,152) on DEVHP, whole rel L1:
  - PRD candidates: 1.31 / 1.26 / 1.17;
  - OWN baselines: dead (1.0).
- **Amendment 2 renders** (descriptive; [`amendment2_image_metrics_descriptive.json`](../../evaluation/118D/amendment2_image_metrics_descriptive.json)). BMW27 learned part against reference events 3–96, rel L1 / bias:

  | Table | rel L1 | Bias |
  |---|---|---|
  | oracle | 0.73 | −13 % |
  | PRD-hp seed 10202 | 0.89 | −5 % |
  | PRD-hp seed 10203 | 1.14 | +48 % |
  | PRD-ord seed 10202 | 1.02 | +24 % |
  | OWN-hp | 1.00 | −100 % |

  - Learned part against the oracle: PRD-hp 0.77 / 1.05.
  - LR3 GI against Ref-65: oracle F 0.035, every Stage A checkpoint 0.035.

## 7. Stage B mapping, and Stages C / D

The mapping was frozen in the Stage A protocol.

| Mapping | Condition | Applies? |
|---|---|---|
| M_a, M_b | an hp arm meets L1 | no |
| **M_c** | no BMW27 hp arm meets L1 (nor L1x) | **yes**: Stage B stops with an architecture / horizon decision for the owner |
| M_d | R2 representation-limited | yes: the oracle is the bound on physical fidelity, and no physical-fidelity claim beyond it is made |
| M_e | invalid or incomplete evaluation | no (A0 passed, evaluation complete) |

Consequences: no Stage B protocol was written, no candidate was frozen, and Stages C and D did not run.

## 8. Runtime and compute

| Phase (wall time on LabServer69, UTC) | Value |
|---|---|
| Stage A chain | 01:26–09:28; up to ~15 min of it was the Amendment 1 hang (§9) |
| GPU utilisation, hourly mean | 89–93 % from 01 to 08 UTC (two generators + one trainer concurrently); 38 % in the tail (A2 frames alone) |
| HP targets (12 items, 1,024 spp) | BMW27 95 min, LR3 109 min (contended) |
| EVAL targets | BMW27 95 min, LR3 106 min |
| A1 replicas (1,280 per scene) | BMW27 165 min, LR3 179 min |
| A2 frames | 104 min |
| Training (contended, not cost evidence) | BMW27 OWN 21 min to the dead stop, PRD 47–48 min per 3,000 steps (peak 14.1–14.3 GB); LR3 12–19 min (5.1–5.2 GB) |
| Evaluation (Amendment 1, concurrent) | started 09:07, finished between 09:10 and 09:24 UTC (exact end not recoverable: the 1b relaunch's skip pass rewrote the logs) |
| Amendment 2 renders | 2 min |

## 9. Disclosures

- **Amendment 1 (execution).** The chain originally ran evaluation sequentially after every queue. During the A2-frame tail the owner objected to the under-used GPU.
  - The chain was relaunched with the 10 evaluation invocations running 4 at a time beside the A2 statistics. Code, specs, rules and outputs were unchanged.
  - The relaunch killed the old chain's frames process. The old chain's genB then wrote a FAILED flag into the shared results directory. It was removed by hand within a minute and annotated in `chain.log`, and the new chain was unaffected.
- **Amendment 1b (execution).** Amendment 1's bare `wait` also waited for the nvidia-smi logger. The chain hung after every evaluation had finished, until the hang was noticed at 09:24 UTC (up to ~15 min). Fixed to wait for the evaluation pids only, and relaunched. No evidence changed.
- **A3x rule.** The frozen rule ranks hp arms by EVAL whole rel L1, under which a dead zero-output arm (1.000) outranks a live arm that is slightly worse than zero (1.032). The post hoc check (§6) shows the outcome is unchanged.
- **Unestablished comparisons.**
  - R3 (LOW) is not "established" at any block: its systematic part is tiny, so noise dominates. The rule does not require establishment.
  - C2 at 1 × 1 and several region comparisons are not established.
- **Interim chain statement corrected.** During the run I stated in chat that BMW27 noise "falls more slowly than 1/√s". That was based on rel L1 ratios. A1's variance scaling (N2) shows the variance does fall as 1/s; rel L1 of a heavy-tailed estimator is not a variance measure.
- **Interim look.** Before the rules were computed, an interim chat report used a read-only CPU check of target half differences and the trainers' own logs. Nothing was changed by it.
- **Session gap.** The Stage A chain finished at 09:28 UTC; close-out began at 10:37 UTC because the session's watcher had ended with the previous session. No evidence was affected.
- **Contended timings.** Training times are contended and are not cost evidence.

## 10. Observations and interpretation (labelled)

- **Measured.** On BMW27:
  - With 16× lower target variance, the learned table is still no closer to the expectation than the zero output (noise-corrected rel RMSE 0.99 / 1.04).
  - OWN still collapses.
  - Under the same recipe, LR3 reaches 0.12–0.14.
- **Measured.** The OWN loss on BMW27 prefers near-zero output even for the expectation stand-in. The preference shrinks with precision (γ* 0.011 → 0.047 from 64 to 1,024 spp) but remains far from 1.
- **Measured.** The table representation itself, filled with its own oracle, reproduces BMW27's learned part with a systematic error of 0.62 at 16 × 16 blocks and a −17 % bias. The error concentrates in the headlight interior, wheels and dark underbody.
- **Interpretation (not a decision).**
  - Supervision noise is real and feeds the OWN loss bias, but it is not sufficient to explain the failure to learn.
  - Two further limits are measured, and this batch did not separate them:
    - **Learnability of the table at this recipe and horizon:** generator approximation or optimisation, with concentrated transport (N3) as the scene property that differs most from LR3.
    - **The representation's own fidelity bound (R2):** this applies to the readout even if the table were learned exactly.

## 11. Verdicts (scoped)

| # | Item | Verdict | Basis |
|---|---|---|---|
| 1 | Target-noise attribution | **NOT_SUPPORTED** (as the cause of the failure) | Noise measured and large, finite variance. 1,024-spp targets leave BMW27 unlearned (L1, L2 not met), and OWN still collapses (L4 not met). Noise contributes to the OWN bias (N4) |
| 2 | Oracle / representation fidelity | **NOT_SUPPORTED** | R2 representation-limited (0.62 systematic, −17.1 % ± 2.5 % bias). R1 not met. LOW equivalent |
| 3 | Controlled learnability | **NOT_SUPPORTED** on BMW27 | No loss / precision / seed meets L1 or L3. LR3 control passes every arm |
| 4 | Correction's statistical validity | NOT_RUN | Stage B stopped (M_c) |
| 5 | Multi-seed short run | NOT_RUN | — |
| 6 | Full training and held-out | NOT_RUN | — |
| 7 | LR3 non-regression | NOT_RUN | No candidate. LR3 Stage A controls meet L1 / L3 |
| 8 | Physical / runtime contract | **CONDITIONAL** | Generators authenticated; HP / EVAL estimate the same expectation; LOW estimator equivalent; ECRO representation and ownership unchanged. Conditional on the two execution amendments and the A3x rule disclosure |
| 9 | Overall eligibility | **NOT_SUPPORTED** | Stopped at Stage B by the frozen mapping M_c; nothing adopted |

## 12. Unresolved questions

- Does BMW27 table learning change at the full 24,000-step horizon? A3x did not trigger, so the horizon is untested here.
- How does the A3 failure divide between generator approximation (capacity / structure) and optimisation? These were not separated.
- What, on the BMW27 materials, produces the representation's systematic HIGH error (headlight interior, wheels, underbody)? Candidates are the event-2 readout vertex semantics, the patch / bin resolution, or the transport itself. The A2 maps localise the error but do not attribute it.
- How large is the near-delta (alpha 0.01) rough-plastic floor and paint's share of the concentrated transport (N3)? This was not isolated.

## 13. Reproducibility

- **Code.** `experiments/ecro_learn118d/` at the commits above; the trainer is `experiments/ecro_stab118c/train118c.py`, unchanged.
- **Chain.** [`chain_a118d.sh`](../../experiments/ecro_learn118d/chain_a118d.sh) is detached and resumable (Amendment 1b version). [`chain_amd2_118d.sh`](../../experiments/ecro_learn118d/chain_amd2_118d.sh) runs the renders.
- **Server.** The repository tree is a `git archive` of `5e5147ef`, with the amendment files copied in (`COMMIT`, `COMMIT_AMD1`, `COMMIT_AMD2`).
- **Package.** `python experiments/ecro_learn118d/package118d.py` (TransGI_Reproduction venv) rebuilds `evaluation/118D/` from `results/ecro_learn118d/stageA/` and the WL118C Amendment 1 frames. The manifest holds the sha256 of every package file and source frame.
- **Seeds.** Every seed rule is in the protocol (`seeds`) and in each script's docstring.
