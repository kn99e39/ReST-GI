# Worklog — Cross-scene Generator Stability and Collapse Resolution (2026-12-07)

Suffix batch of WL118B (owner brief "WL118C — Cross-scene Generator Stability & Collapse Resolution"). It closes WL118B's open question (why the unchanged WL114C ECRO training collapses on BMW27) and tests one scene-independent stabilisation mechanism under a frozen protocol. Nothing is adopted. WL118B's evidence and every historical checkpoint are unchanged.

**Result.**
- **Stage A.** The BMW27 collapse reproduces on 3 / 3 seeds, with 12 and 128 items and in both target units. LR3 recovers in every matched run, bitwise equal to WL114C. Attributed cause: the VDEN OWN denominator is computed from the same noisy target sample it compares against, which moves the loss's optimum toward zero output on BMW27's heavy-tailed targets (optimal common scale at initialisation 0.021 vs LR3 0.196). Only removing the loss's pull on the output scale avoids the collapse. The trunk runaway, global mean, relation message, optimiser state and head saturation are the route or the recovery blocker, not the cause.
- **Stage B.** One candidate was frozen: PRD, a detached prediction-referenced denominator, training-only.
- **Stage C.** **GATE_C = FAIL.** PRD removes the collapse but does not learn BMW27: dev rel L1 1.23–1.38, worse than the zero output. LR3 passes 3 / 3 seeds.
- **After the gate.** Stage D was not run. Nothing is adopted. Amendment 1 renders and contract checks of the Stage C checkpoints are descriptive.
- **Verdicts (§10).** Attribution SUPPORTED / CONDITIONAL; short-run stabilisation NOT_SUPPORTED; full training, fidelity and non-regression NOT_RUN; contracts CONDITIONAL; NOT ELIGIBLE.

| Item | Value |
|---|---|
| Branch | `ecro_lr3_adapter` (local; not pushed) |
| Code | [`experiments/ecro_stab118c/`](../../experiments/ecro_stab118c/) |
| Commits | `ff228275` Stage A freeze (before any Stage A evidence); `0180ce10` Stage B/C/D freeze (after the Stage A training runs, before any candidate step); `80ae8fff` Amendment 1 (after GATE_C = FAIL, before any candidate render); close-out commit (this worklog, package) |
| Protocols | [`protocol/stageA_118c.json`](../../experiments/ecro_stab118c/protocol/stageA_118c.json), [`protocol/stageCD_118c.json`](../../experiments/ecro_stab118c/protocol/stageCD_118c.json), [`protocol/amendment1_118c.json`](../../experiments/ecro_stab118c/protocol/amendment1_118c.json) |
| Machine | LabServer69 RTX 3090 24 GB (owner placement rule: 「5080 썼을 때 4시간 안쪽의 소요시간을 예상한다면 5080, 아니면 69번 서버」; the batch exceeds 4 h). Trainer stack `~/NeuralShaderDemo/external/8dna26/.venv` (torch 2.3.1+cu121, the WL114C stack) |
| Raw results | LabServer69 `~/rest_stab118c/results/{stageA,stageCD}`; local copy without checkpoints `results/ecro_stab118c/` (gitignored) |
| Reviewer package | [`evaluation/118C/`](../../evaluation/118C/) |

## 1. Owner decisions in this batch

| Topic | Decision |
|---|---|
| Brief | WL118C brief (pasted, 2026-12-07) |
| Placement | 「5080 썼을 때 4시간 안쪽의 소요시간을 예상한다면 5080, 아니면 69번 서버.」 → LabServer69 |

No other owner input was given during the batch.

## 2. Authentication (Stage A1)

**Sources recovered.**
- WL114C LR3 recipe: `experiments/ecro_lr3_114c/train114c.py` (VDEN, F depth), protocol `wl114c.json`; checkpoints and logs on LabServer69 `~/rest_wl114c/results/VDEN/F_{10202,10203,10208}`.
- WL118B BMW27: local `experiments/ecro_bmw118b/` (commits `f08d5709`, `37ae3b6d`, not pushed) and the retained dataset `results/ecro_bmw118b/primary/data` (128 train / 16 val / 1 test items, N = 20,911, K* = 96). It was relayed to LabServer69 and verified against a sha256 manifest of all 150 files (`protocol/bmw_data_sha256.txt`) before any BMW run.

**Instrumented trainer** ([`train118c.py`](../../experiments/ecro_stab118c/train118c.py)). It runs train114c's step verbatim: seeding and RNG call order, item order, warm-up 500 then cosine to 1e-5 over the 24,000-step horizon, OWN loss with g = 0.5, Adam eps 1e-8, clip 10. The forward is model86's `factors` written op by op so that the trunk can be measured.

**Equivalence checks (measured).**
- The re-written forward equals `model86.factors` at step 1: max |difference| 0.0.
- `A1_lr3_128_s{10202,10203,10208}` equal the historical WL114C F runs at every logged step to 1,000: OWN terms and pre-clip gradient norms are bitwise equal (`auth_lr3_*.json`).
- BMW27 12 items, seed 10202 reproduces WL118B diag2 at step 100: prediction / target 0.005428 and the losses 1.88 / 1.456 / 0.328. This is a cross-stack reproduction: WL118B ran on the local RTX 5080 with torch 2.8.
- Resume from a checkpoint is deterministic (dev check).

**A WL118B confound recorded.** WL118B's 700-step probes compressed the cosine schedule to 700 steps. Every WL118C run uses the full 24,000-step schedule, including short probes.

**BMW mesh file-name collision (execution fix, no data change).** On Windows, the WL118B export wrote the meshes `LowerIntake` and `lowerIntake` to one file name. The dataset holds both shapes with identical geometry (280 patches, 1.3 % of N). On LabServer69 the missing names `lowerIntake__0{0,1}__MatteBlack.ply` were added as symlinks to the existing file. This was needed only to render frames; training data are unchanged.

## 3. Stage A — matched controls and causal attribution

Protocol `stageA_118c.json` was committed before any Stage A run. Every run uses the 24,000-step schedule and stops early (1,000 steps for controls, 600 for diagnostic arms). Classification uses the protocol's definitions:
- **Historical collapse (WL118B):** prediction / target < 0.05 at a step > 25, and never > 0.2 afterwards.
- **Dead output state:** a historical collapse, and over the last 200 logged steps either the median c-head softplus' < 1e-3 or the median fraction of Q pre-activations below −20 > 0.5.

### 3.1 Controls (B1 / B2)

| Run | Items | Target unit k | Seed | Collapse | Dead state | Minimum prediction / target (step) | Peak trunk RMS | Last-100 median prediction / target | Train-fit rel L1 at 1,000 (whole / single / global) |
|---|---|---|---|---|---|---|---|---|---|
| LR3 128 | 128 | 1 | 10202 | no (recovers) | no | 0.044 (75) | 3.77 | 0.90 | 0.29 / 0.31 / 0.35 |
| LR3 128 | 128 | 1 | 10203 | no (recovers) | no | 0.043 (81) | 2.86 | 0.90 | 0.30 / 0.31 / 0.37 |
| LR3 128 | 128 | 1 | 10208 | no (recovers) | no | 0.034 (76) | 3.62 | 0.89 | 0.28 / 0.35 / 0.35 |
| LR3 12 | 12 | 1 | 10202 / 10203 / 10208 | no | no | 0.054 / 0.046 / 0.051 | 2.5–3.1 | 0.90–0.92 | 0.27–0.29 / 0.31–0.38 / 0.36–0.38 |
| LR3 128, k rule | 128 | 0.637 | 10202 | no (recovers) | no | 0.040 (77) | 5.00 | 0.89 | 0.31 / 0.28 / 0.37 |
| BMW27 12 (WL118B set) | 12 | 122.9 (rule) | 10202 | **yes** | no | 0.0027 (97) | 9.66 | 0.023 | 1.01 / 1.00 / 1.06 |
| BMW27 128 | 128 | 113.3 (rule) | 10202 | **yes** | no | 0.0022 (95) | 10.97 | 0.020 | 1.01 / 1.00 / 1.04 |
| BMW27 128 | 128 | 113.3 | 10203 | **yes** | no | 0.0016 (101) | 8.22 | 0.021 | 1.01 / 1.00 / 1.04 |
| BMW27 128 | 128 | 113.3 | 10208 | **yes** | no | 0.0040 (169) | 8.03 | 0.018 | 1.01 / 1.00 / 1.04 |
| BMW27 128, original units | 128 | 1 | 10202 | **yes** | **yes** | 3.9e-9 (190) | 20.6 | 1.4e-8 | 1.00 / 1.00 / 1.00 |

Train-fit rel L1 is measured on the first four training items of the run; a zero output gives 1.0.

**What the controls resolve.**
- **Item count:** not the cause. BMW27 collapses with 12 and with 128 items; LR3 recovers with both.
- **Target unit k:** not the cause. In original units (k = 1) BMW27 collapses deeper. Its initial prediction is 60–100× the target, the descent overshoots, and the heads saturate fully (c-head softplus' 1.7e-6, trunk RMS 20.6, gradient norm ~1e-6). This is the only run in the dead state. With the k rule, the collapse stops at prediction / target ≈ 0.02. Applying the k rule to LR3 (k 0.637) does not make LR3 collapse.
- **Seeds:** BMW27 collapses on 3 / 3 seeds; LR3 recovers on 3 / 3.
- **Full-spp BMW27 data:** the collapse persists with the ordinary 128-item dataset.

### 3.2 Diagnostic arms (D), BMW27, 128 items, k rule, seed 10202, 600 steps

| Arm (single change) | Collapse | Minimum prediction / target (step) | Peak trunk RMS | Last-100 median prediction / target |
|---|---|---|---|---|
| none (baseline) | yes | 0.0022 (95) | 10.97 | 0.020 |
| no per-round global mean | yes | 0.0008 (140) | 7.92 | 0.020 |
| no relation message | yes | 0.0032 (95) | 8.25 | 0.020 |
| trunk frozen (heads only) | yes | 0.018 (299) | 0.22 | 0.017 |
| heads read RMS-normalised tokens | yes | 0.013 (235) | 0.62 | 0.022 |
| fresh Adam state at step 65 | yes | 0.0033 (113) | 6.03 | 0.022 |
| fresh Adam state at step 90 | yes, no recovery | 0.0054 (91) | 8.36 | 0.043 |
| loss evaluated at its optimal common output scale (scale_free) | **no** | 0.53 (29) | 2.47 | — (raw scale is free) |

Every arm except scale_free falls to the same level, prediction / target ≈ 0.02, whichever pathway is removed (`bmw27_diagnostic_arms_prediction_over_target_by_step.png`). The scale_free arm does not collapse, but its train fit does not improve either (rel L1 ≈ 1.0 at the optimal scale).

### 3.3 Dynamics at matched steps (seed 10202, k rule BMW27 vs LR3)

| Step | BMW27 prediction / target | BMW27 γ* | BMW27 trunk RMS (round 3) | LR3 prediction / target | LR3 γ* | LR3 trunk RMS |
|---|---|---|---|---|---|---|
| 1 | 0.55 | 0.023 | 0.22 | 0.70 | 0.23 | 0.17 |
| 40 | 0.92 | 0.028 | 0.25 | 0.59 | 0.24 | 0.20 |
| 65 | 0.68 | 0.047 | 0.99 | 0.27 | 0.54 | 1.01 |
| 75 | 0.086 | 0.30 | 3.39 | 0.044 | 2.25 | 2.71 |
| 90 | 0.0059 | 4.2 | 8.14 | 0.096 | 1.30 | 3.37 |
| 150 | 0.0033 | 2.7 | 10.8 | 0.21 | 1.08 | 1.84 |
| 1000 | 0.018 | 1.8 | 1.97 | 0.95 | 1.01 | 2.25 |

γ* is the loss-optimal common output scale of the step's OWN loss: the factor by which scaling every output would minimise the loss. Below 1, the loss pulls all outputs down.

- **(d) Loss-induced suppression.** At initialisation the OWN loss's optimal common scale is 0.021 on BMW27 against 0.196 on LR3 (all 128 items each, `stats_*.json`). The separate optimal scales are 0.035 / 0.018 (single / global) against 0.27 / 0.15. Both scenes start with a downward pull; on BMW27 it is 10× stronger, and it stays below 1 until step ~83 (LR3 ~69).
- **After the collapse, BMW27 sits at the loss's own optimum.** With the k rule, γ* fluctuates around 1 from step ~100 on, at prediction / target ≈ 0.02, with c-head softplus' 0.03–0.05 and no Q saturation. The near-zero output is held by the loss's minimum, not by saturated heads. Only the original-unit run reaches the saturated dead state; there γ* grows to 10^5 with no usable gradient.
- **(a) Forward amplification.** The round-3 trunk RMS runs away during the collapse: 0.99 → 8.1 between steps 65 and 90. Every first-layer input of the update MLP grows; at step 90 the global-mean contribution is the largest (2.9 vs 2.1 token, 1.9 message). The runaway is the path of the descent, but it is not necessary: trunk-frozen and RMS-normalised heads reach the same level without it. Removing the global mean or the message does not prevent the collapse either.
- **Transplant probe (same parameters, both geometries; `probe_transplant.json`).** At fixed parameters, BMW27 geometry gives a 1.3–1.8× larger round-3 trunk RMS than LR3 geometry along both trajectories (e.g. BMW parameters at step 150: 10.8 vs 6.5; LR3 parameters at step 1000: 4.0 vs 2.3). The scene input therefore contributes some forward amplification. The parameter trajectory contributes more: BMW-trajectory parameters reach 6.5 on LR3 geometry, against LR3's own peak of 3.4. The perturbation gain stays 1.02–1.56 in every state, so there is no forward instability at fixed parameters.
- **(b) Gradient conflict.** Up to step ~70, the per-term trunk gradients (whole / single / global) are aligned on both scenes, with pairwise cosines 0.6–1.0 (`bmw27_vs_lr3_per_loss_term_trunk_gradient_norm_and_cosine.png`). No conflict between terms drives the descent. After the collapse, BMW27's single-term trunk gradient falls from ~0.1 to 1e-6–1e-5. LR3's stays at ~1e-2.
- **(c) / (e) Optimiser and saturation.** After the collapse, BMW27's current-gradient / Adam second-moment ratio drops to 0.007–0.015 for the c head; LR3's is 0.13–0.79. A fresh Adam state at step 65 or 90 still returns to prediction / target ≈ 0.02. The optimiser state is therefore not what holds the collapse. Saturation blocks recovery only in the original-unit run.

### 3.4 Scene and target statistics (observational)

| Quantity | BMW27 | LR3 |
|---|---|---|
| Patches N | 20,911 | 8,051 |
| Openness (1 − form-factor row sum), mean | 0.37 | 0.38 |
| Relation degree (median / 90th percentile) | 76 / 205 | 31 / 322 |
| Zero-target cell fraction | 0.48 | 0.40 |
| Single share of the target | 0.82 | 0.25 |
| Within-patch, across-bin coefficient of variation of the target (median) | **3.87** | 0.38 |
| Initial loss share of cells over-predicted > 10× | 0.73 | 0.70 |

Mean openness and relation sums are alike. BMW27's targets are 10× more variable across the 64 bins of a patch: they are heavy-tailed at the training sample count (64 spp).

**Exploratory design measurements (dev, no model; read the target halves of all 16 validation items of each scene; not prospectively specified; `results/ecro_stab118c/dev_exploratory/`).**
- **OWN loss of the other half (`noise118c`).** One half of the validation target is used as the prediction of the other half, an unbiased estimate of its expectation. Its VDEN OWN loss (median over items, whole term) is 1,693 on BMW27, against 1.26 for the zero output. On LR3 it is 0.026, against 0.29 for the zero output.
- **Loss-optimal scale of an unbiased predictor (`bias118c`).** With the prediction = half 0 and the target = half 1:

  | Scene | γ* (half 0 as prediction) | γ* (bin-mean of half 0) | OWN loss at scale 1 | OWN loss at zero |
  |---|---|---|---|---|
  | BMW27 | 0.0007 | 0.005 | 3,386 | 2.43 |
  | LR3 | 0.95 | 1.00 | 0.051 | 0.49 |

  On BMW27, the OWN loss prefers the zero output to an unbiased estimate of the expectation. On LR3 it does not.
- **Rel L1 noise of the targets.** Half vs half rel L1 (median over items) is 0.76 / 0.76 / 0.93 (whole / single / global) on BMW27 and 0.18 / 0.23 / 0.21 on LR3. These values set the scale of the Stage C progress rule; the frozen rule recomputes them on the dev items.
- **Generator check.** On LabServer69, regenerating validation item g000 light 0 with its original seed reproduces the stored half to rel L1 1.2e-6 (BMW27, Mitsuba 3.8.0 against WL118B's 3.9.1) and 1.1e-4 (LR3).

### 3.5 Attribution (Stage A answer)

| Question | Answer | Evidence type |
|---|---|---|
| What causes the BMW27 collapse? | **The VDEN OWN loss's weighting interacting with heavy-tailed target noise.** The denominator is computed from the same noisy sample it compares against, which moves the loss's minimum to near-zero output on BMW27 (γ* 0.0007 for an unbiased predictor) but not on LR3 (0.95–1.00). | Intervention: scale_free, the only arm that avoids the collapse. Observation: γ* at init and after the collapse, every arm falling to the same level. Exploratory: bias / noise measurements |
| Role of the trunk runaway | The means of the descent, not necessary. Trunk-frozen and RMS-head arms collapse without it. The scene input amplifies it somewhat (1.3–1.8× at fixed parameters) | Intervention + same-state transplant |
| Global mean / relation message | Not the cause: removing either still collapses | Intervention |
| Gradient conflict between terms | Not observed | Observation |
| Optimiser state | Not what holds the collapse: a fresh Adam state does not recover | Intervention |
| Softplus saturation | Holds only the original-unit run (dead state). With the k rule the collapsed model is at the loss's optimum, not saturated | Observation |
| Origin | Optimisation objective (loss × data) first; forward dynamics is the route | — |
| Unresolved | Why the trajectory overshoots into full saturation in original units, rather than stopping at the biased optimum; one diagnostic seed per arm | — |

The WL118 global-dependency finding (the generator reads a scene-global context) and WL118B's amplification finding are different things. Removing the global mean leaves the collapse intact, so the global pathway is not its cause.

## 4. Stage B — the frozen candidate

The protocol `stageCD_118c.json` and the code were committed (`0180ce10`) after the Stage A training runs and before any candidate step. The Stage A scene statistics and the transplant probe were still running at that time; they are observational and did not enter the choice.

- **Attributed mechanism.** The loss weighting is correlated with target noise, which moves the minimum toward zero output (§3.5).
- **Hypothesis.** A denominator that does not depend on the target sample removes the pull toward zero. The expected gradient then vanishes at the expectation, so the unchanged generator stays on the target scale on both scenes and learns both components.
- **Candidate PRD (prediction-referenced denominator, training-only).** The same three OWN terms, with the same g = 0.5, use the detached prediction p = a + b instead of the target:
  den_p[l,n,c] = stopgrad(mean_d p[l,n,d,c] + 0.5 · mean p[l]).
  Code: `stab118c.prd_losses`; trainer flag `--loss-arm prd`.
- **Why this addresses the mechanism rather than its consequence.** It removes the correlation between the error weight and the sample, the cause. Trunk growth and saturation follow from that cause and are left as they are. Generator, heads, softplus outputs, targets and term weights are unchanged.
- **What it may change or remove.** No information or expressivity is removed from the generator. Weights follow the current prediction, so a target firefly is no longer damped by its own denominator: gradient variance is larger. Under-predicted cells get larger weights than under OWN. Early weighting differs from VDEN on LR3 too.
- **Constants.** g = 0.5 (VDEN, unchanged) and target unit k = 1 (original units) on both scenes. No new constant.
- **Controlled variable.** The loss denominator. The matched baseline is the unchanged OWN loss with the same k = 1 and the same seeds.
- **Unit tests (synthetic, `test118c.py`, all pass).**
  - The PRD denominator equals OWN's when prediction = target.
  - The gradient is analytic with the denominator detached.
  - Under multiplicative heavy-tailed noise, the expected PRD gradient on the common scale is 0 at the expectation: −0.0026 ± 0.0016, while OWN's is +0.228 ± 0.0015, a push down.
  - The denominator is positive and finite.

## 5. Stage C — matched short-run gate

Twelve runs: CAND (PRD) and BASE (unchanged OWN), both with k = 1, on BMW27 and LR3, seeds 10202 / 10203 / 10208. Each run covers 3,000 steps of the 24,000-step schedule and is validated every 250 steps on dev items val g000–g003. The chain [`chain_cd118c.sh`](../../experiments/ecro_stab118c/chain_cd118c.sh) ran on LabServer69 from commit `0180ce10`; the unit tests ran first, all pass. GATE_C was written at 17:38:55Z.

**Authentication (passed).**
- BASE_bmw_s10202 equals Stage A `A1_bmw128_k1_s10202` bitwise at every logged step to 1,000 (`auth_base_bmw_10202.json`).
- BASE_lr3_s10202 equals WL114C VDEN `F_10202` bitwise over 1,080 logged steps to 3,000 (`auth_base_lr3_10202.json`).

**Floors.** F_c is the dev-item half-vs-half noise floor; T_c = (1 + F_c) / 2.

| Scene | F (whole / single / global) | T (whole / single / global) |
|---|---|---|
| BMW27 | 0.346 / 0.348 / 0.452 | 0.673 / 0.674 / 0.726 |
| LR3 | 0.079 / 0.097 / 0.092 | 0.540 / 0.548 / 0.546 |

### 5.1 Gate results (GATE_C = FAIL)

| Run | C1 | C2 | C3 | C4: val rel L1 at 3,000 (whole / single / global) | C4: val prediction / target (whole / single / global) | C5 | C6 | Pass |
|---|---|---|---|---|---|---|---|---|
| CAND BMW27 s10202 | ✓ | ✓ | ✓ | 1.379 / 1.507 / 1.372 ✗ | 1.37 / 1.53 / 0.62 | ✓ (1.379 vs 1.343 at 2,000) | ✗ (baseline 1.000) | **no** |
| CAND BMW27 s10203 | ✓ | ✓ | ✓ | 1.333 / 1.525 / 1.150 ✗ | 1.40 / 1.63 / 0.31 ✗ | ✗ (1.333 vs 1.248 + 0.05) | ✗ (baseline 1.000) | **no** |
| CAND BMW27 s10208 | ✓ | ✓ | ✓ | 1.233 / 1.347 / 1.243 ✗ | 1.17 / 1.32 / 0.44 ✗ | ✓ (1.233 vs 1.185) | ✗ (baseline 1.000) | **no** |
| CAND LR3 s10202 | ✓ | ✓ | ✓ | 0.122 / 0.176 / 0.142 ✓ | 1.02 / 1.03 / 1.02 | ✓ | ✓ (BASE 0.130 / 0.185 / 0.152) | yes |
| CAND LR3 s10203 | ✓ | ✓ | ✓ | 0.120 / 0.171 / 0.136 ✓ | 1.02 / 1.02 / 1.02 | ✓ | ✓ (BASE 0.150 / 0.177 / 0.181) | yes |
| CAND LR3 s10208 | ✓ | ✓ | ✓ | 0.131 / 0.178 / 0.149 ✓ | 1.05 / 1.05 / 1.06 | ✓ | ✓ (BASE 0.122 / 0.175 / 0.143) | yes |

Matched baselines:
- **BASE BMW27, all 3 seeds:** historical collapse, then STOP_DEAD_1000 at steps 1,078–1,081. Last validation at step 1,000: rel L1 1.000 on every component; prediction / target 1e-9 to 1e-7 (single 1e-18 to 1e-15).
- **BASE LR3:** completes 3,000 steps with prediction / target 0.97–1.00.

The gate requires all six candidate runs to pass, so **GATE_C = FAIL**. Per the protocol, the intervention ends here: no Stage D, no further mechanism.

### 5.2 What the candidate changed (descriptive, `stage_c_runs_summary.json`, figures in `evaluation/118C/`)

| Quantity, median over steps 2,501–3,000 | CAND BMW27 (3 seeds) | CAND LR3 (3 seeds) | BASE BMW27 |
|---|---|---|---|
| Training prediction / target | 1.09–1.14 | 0.98–0.99 | dead (< 1e-7) |
| single / t2, global / th | 1.22–1.28, **0.42–0.46** | 1.02–1.04, 0.97–0.98 | — |
| Loss-optimal scale of the PRD loss | 0.96–1.01 | 1.00–1.01 | — |
| Loss-optimal scale of the OWN loss at the same prediction | **0.033–0.047** | 0.98–0.99 | — |
| PRD loss whole / single / global (median; maximum) | 247–416 / 222–350 / 10–27 (maxima 4,000–5,200) | 0.033–0.047 / 0.006–0.009 / 0.025–0.034 | — |
| Peak / late round-3 trunk RMS | 7.3–9.0 / 1.7–2.1 | 2.2 / 1.9 | 20.6 (seed 10202) / — |
| Fraction of Q / P outputs < 1e-6 | 0.19–0.30 / 0.22–0.32 | 0.03–0.06 / 0.28–0.35 | — |

- **The mechanism acts as designed on the output scale.** On BMW27, the PRD loss's optimal common scale stays at ≈ 1, while the OWN loss evaluated at the same predictions still asks for 0.03–0.05. The candidate never reaches prediction / target < 0.05 (C2): its minimum over the last 1,000 training steps is 0.71–0.79. The trunk still grows early (peak 7.3–9.0, against 8–11 for the k-rule OWN collapse in Stage A) and then settles to ~2.
- **It does not learn BMW27.** Dev validation rel L1 at step 3,000 is 1.23–1.38 (whole), worse than the zero output (1.0), and it is not improving (C5 fails for s10203). The single path is over-predicted (validation 1.32–1.63×). The global path is under-predicted (0.31–0.62×), so C4's per-component scale rule fails on two seeds besides the rel L1 rule.
- **The PRD loss is dominated by heavy-tailed single-path cells.** On BMW27 the single term's median is 65–95 % of the whole term's, the global term's 3–7 %, and single steps reach 4,000–5,000. On LR3 the losses are 0.03–0.05; the single term is 18–21 % of the whole term and the global term 72–75 %.
- **LR3 is not degraded at 3,000 steps.** The CAND rel L1 is within ±0.03 of the same-seed BASE on every component, and below it on 7 of 9 values.
- **Cost.** BMW27 0.65–0.92 s / step (peak 14.3 GB); LR3 0.40 s / step (5.2 GB); BASE is the same per step.

**Interpretation within the measured scope.** Replacing the target-sample denominator removes the loss-induced collapse to zero. It does not give a usable fit on BMW27 within 3,000 steps. The unchanged generator, trained with PRD on 64-spp BMW27 targets, stays on scale but is worse than the zero output on dev items. The run does not separate three explanations, and none is attributed:
- target noise dominating a prediction-weighted loss;
- the generator's capacity on this scene;
- a slower learning phase beyond 3,000 steps.

## 6. Stage D — NOT RUN

GATE_C = FAIL. No Stage D training, held-out evaluation, image rule, LR3 non-regression rule or runtime measurement was run. The fresh held-out items were generated before the gate (`held_bmw`, `held_lr3`; regeneration checks in `held_check.json`) and were not read.

## 7. Amendment 1 — descriptive renders and contract checks of the Stage C checkpoints

[`protocol/amendment1_118c.json`](../../experiments/ecro_stab118c/protocol/amendment1_118c.json) and [`chain_amd1_118c.sh`](../../experiments/ecro_stab118c/chain_amd1_118c.sh) were committed in `80ae8fff` after GATE_C = FAIL and before any render or contract evaluation of a candidate checkpoint.
- **Why.** The brief asks for failed-seed visual evidence and focused contract checks. The frozen Stage D image and contract evaluation applies only to Stage D checkpoints, which do not exist.
- **What it is not.** No gate, verdict, threshold or training change follows from it. Every Amendment 1 artifact is a Stage C checkpoint, descriptive, not a full-training result.
- **Code.** The evaluation code is unchanged. The deployed chain on LabServer69 differs from the committed file in one line: its start-log line was edited with sed to print the commit id.

**LR3 evaluation view.** eval114c ran on LabServer69 with the transgi venv (Mitsuba 3.6.4, the WL114C Amendment-1 platform). Readouts are 2 × 512 spp; analysis by `imgan118c lr3`. WL114C's oracle F and VDEN F_10202 readouts come from the same platform.

| Table | GI vs Ref-65: rel L1 / bias / LDR RMSE | Learned part vs oracle F: rel L1 / bias / LDR RMSE |
|---|---|---|
| WL114C oracle F | 0.0348 / −1.42 % / 0.0152 | — |
| WL114C VDEN F_10202 (24,000 steps) | 0.0365 / −1.95 % / 0.0157 | 0.0095 / −0.69 % / 0.0032 |
| PRD candidate s10202 (step 3,000) | 0.0377 / −1.67 % / 0.0158 | 0.0188 / −0.32 % / 0.0066 |
| OWN baseline s10202 (step 3,000) | 0.0378 / −1.02 % / 0.0158 | 0.0239 / +0.53 % / 0.0083 |

At step 3,000, one-eighth of the horizon, the candidate's LR3 image is level with the same-step baseline's. Its learned-vs-oracle error is 0.8× the baseline's. These are single-seed images and enter no rule.

**BMW27, six WL118B cameras (640 × 360).** frames118c ran on LabServer69 with env117 (Mitsuba 3.8.0). Analysis by `imgan118c bmw`; the I1 / I2 quantities are reported, not applied.
- **Reference.** Transport-semantics-matched, 2 × 8,192 spp: half-vs-half GI noise rel L1 / 2 is 0.07–0.22 per camera.
- **Oracle table.** Full depth, 2 × 256 spp.
- **ECRO frames.** 2 × 256 spp. Events 1–2 are identical for every table (same NEE estimator and seeds): rel L1 0.337 vs the reference, bias +0.2 %.

| Table (scene emitter, a source never seen in training) | Table sum / oracle | Learned part vs oracle learned part: rel L1 / bias | Learned part vs reference events 3–96: rel L1 / bias | GI (e2 + learned) vs reference: rel L1 / bias |
|---|---|---|---|---|
| Oracle table | 1 | — | 0.711 / −14.0 % | 0.425 / −2.3 % |
| PRD s10202 (step 3,000) | 1.28 | 0.950 / +47.8 % | 1.080 / +27.1 % | 0.490 / +7.0 % |
| PRD s10203 (step 3,000) | 1.41 | 0.866 / +19.0 % | 0.970 / +2.4 % | 0.453 / +1.4 % |
| PRD s10208 (step 3,000) | 1.16 | 0.884 / +36.2 % | 1.015 / +17.2 % | 0.476 / +4.8 % |
| OWN s10202 (collapsed, step 1,081) | 1e-8 | 1.000 / −100 % | 1.000 / −100 % | 0.474 / −21.9 % |

- The candidate's table is non-zero and on the oracle's scale, unlike the collapsed baseline's. Its learned part is not the oracle's: rel L1 0.87–0.95 against the oracle learned part, where the I1 quantity would need ≤ 0.5. It is also over-bright. In the learned-part figure it differs visibly from the oracle: bright window and headlight-lens patches, and a more uniform floor.
- The headlight interior and the windows show the table's patch structure in both the oracle and the candidates.
- The GI comparison is dominated by event 2 and the reference noise. The oracle itself is 0.425 from the reference there, so GI differences between tables are small and are not read as fidelity.
- The images are consistent with Stage C's dev-item result: the candidate is on scale, but its fit is not usable.

**Contracts (`contract118c`, Stage C checkpoints; all pass for CAND / BASE on both scenes).**
- Zero source gives exactly 0; all outputs ≥ 0.
- Superposition holds to ≤ 4.1e-7 relative; single + global = full to ≤ 2.7e-7.
- Repeated factors are bitwise equal, and edit-after-base equals a fresh computation bitwise. An edit changes the table by 5.6–8.0 %.
- Inference cost is the same for both arms: BMW27 factors 76–78 ms and apply 21 ms for four lights (6.2 GB, N = 20,911); LR3 25 ms and 8 ms (2.0 GB). PRD is training-only, so inference is unchanged by construction. The contract JSONs record `arm: base` because the generator arm is unchanged.

**Amendment 1 runtime.** 17:41:11Z–17:54:12Z (13 min) on LabServer69. BMW27 reference 42–54 s per half-camera, oracle field probe 19 s per replica.

## 8. Runtime and compute

All on LabServer69 (RTX 3090 24 GB), one detached chain per stage.

| Stage | Wall clock | Notes |
|---|---|---|
| Stage A | 19 training runs + scene statistics + transplant probe; STAGEA_DONE 14:44:02Z | BMW27 ~0.71 s / step (1,000 steps in 703–711 s; 14.1 GB), LR3 ~0.28 s / step (5.1 GB); diagnostic arms 391–490 s per 600 steps |
| Stage C | 12 runs, two queues (BMW27 / LR3 with held-out generation), GATE_C 17:38:55Z | CAND BMW27 1,937–2,755 s per 3,000 steps; CAND LR3 1,212–1,218 s; BASE BMW27 stopped at ~1,080 steps |
| Amendment 1 | 13 min | frames, eval114c, contracts |

Stage C per-step times (BMW27 0.65–1.10 s, LR3 0.40 s) are higher than Stage A's because the two queues shared the GPU. No timing in this batch is a runtime claim.

## 9. Disclosures

- **Cross-stack reproduction.** WL118B ran on the local RTX 5080 (torch 2.8, Mitsuba 3.9.1). WL118C ran on LabServer69 (torch 2.3.1, Mitsuba 3.8.0 for BMW27 frames and held-out items). Authentication is by matched step-100 values (BMW27) and by bitwise equality (LR3 vs WL114C, same machine and stack).
- **WL118B's compressed cosine.** WL118B's short probes used a cosine compressed to 700 steps; every WL118C run uses the full 24,000-step schedule.
- **`lowerIntake` symlinks** on LabServer69 (§2). Needed for frames only.
- **CRLF deployment fix.** `git archive` on Windows produced CRLF scripts. On LabServer69 the line endings were stripped with sed, and the sha256 of the deployed files was checked equal to the committed blobs (`stab118c.py`, `train118c.py`, the chains).
- **Amendment 1 chain log line** (§7). The deployed chain differs from the committed file in one log line.
- **Exploratory measurements.** Those in §3.4 (dev, all 16 validation items of both scenes, no model) informed the Stage B choice and the scale of the Stage C floors. They were not prospectively specified. The frozen floors are recomputed on dev items g000–g003.
- **Training-only change.** Generator, inference, tables and runtime frame are unchanged. The contract checks confirm this for the Stage C checkpoints only.
- **Not used.** The fresh held-out items (`held_bmw`, `held_lr3`) and BMW27 test g000 were not read. The denoiser was not involved.

## 10. Verdicts (scoped)

| # | Question | Verdict | Basis |
|---|---|---|---|
| 1 | Collapse reproduction and attribution | **SUPPORTED** (reproduction); **CONDITIONAL** (attribution) | The collapse reproduces on 3 / 3 seeds, 12 / 128 items, both target units; LR3 recovers in 7 / 7 runs (bitwise WL114C). Attribution to loss weighting × target noise rests on one decisive intervention (scale_free, one seed), consistent observations (γ*, all other arms) and exploratory measurements. It is a single-scene contrast (BMW27 vs LR3). The overshoot into the saturated dead state in original units is not explained |
| 2 | Short-run stabilisation (Stage C) | **NOT_SUPPORTED** | GATE_C = FAIL: 0 / 3 BMW27 candidate runs pass (C4 and C6 on all three, C5 on s10203); LR3 3 / 3 pass. The collapse itself is removed (C2 and C3 pass) |
| 3 | Full-training stability | **NOT_RUN** | Stage D not run (frozen rule after GATE_C = FAIL) |
| 4 | Single / Global fidelity | **NOT_RUN** | No Stage D checkpoint. Descriptive Stage C evidence: BMW27 single over-predicted (validation 1.32–1.63×), global under-predicted (0.31–0.62×) |
| 5 | Cross-scene non-regression (LR3) | **NOT_RUN** (full training) | N1–N4 need Stage D. Descriptive at step 3,000: Stage C LR3 passes C4 to C6 on 3 / 3 seeds; image GI level with the same-step baseline (§7) |
| 6 | Physical / runtime contract preservation | **CONDITIONAL** | Training-only change by construction. Contract checks pass on the Stage C checkpoints (one seed per scene and arm, descriptive). No Stage D checkpoint and no runtime measurement |
| 7 | Overall eligibility | **NOT ELIGIBLE** | Stage C gate failed; the candidate is not adopted |

## 11. What is open

- Why the unchanged generator with a non-collapsing loss does not fit BMW27 within 3,000 steps. Three candidate explanations are not separated: target noise in a prediction-weighted loss, capacity on this scene, a longer learning phase.
- Why original units overshoot to the saturated dead state.
- Whether the attribution holds on other heavy-tailed scenes. Only BMW27 vs LR3 was measured.

## 12. Reproducibility

- **Code.** `experiments/ecro_stab118c/` at the commits above. Raw results on LabServer69 `~/rest_stab118c/results/{stageA,stageCD}` (checkpoints included, kept). The local copy without checkpoints is `results/ecro_stab118c/` (gitignored).
- **Chains.**
  - Stage A: `chain_a118c.sh`.
  - Stage C (and Stage D, not reached): `chain_cd118c.sh`, which ended at STAGEC_FAIL / CHAIN_CD_DONE.
  - Amendment 1: `chain_amd1_118c.sh`, which ended at AMD1_DONE.
- **Summaries and analysis.**
  - Figures: `summ_a118c.py` (Stage A) and `summ_c118c.py` (Stage C).
  - Image analysis: `imgan118c.py`.
  - Reviewer package: `package118c.py`. Run it from the repository root with the TransGI_Reproduction venv.
- **Reviewer package.** `evaluation/118C/` holds:
  - `index.html` and `index.pdf`, one figure per page;
  - 17 figures;
  - protocol copies;
  - JSON summaries;
  - `manifest.json` with sha256 of every file and source.

  Error maps use one absolute scale per scene: M = the 99.9th percentile of |error| luminance pooled over every error panel of that scene, with square-root display. BMW27 M = 3.10 (maximum 36.2, isolated fireflies); LR3 M = 0.143 (maximum 0.246). Values are recorded in `render_figure_error_scales_and_crops.json`. Crop boxes were chosen on the reference frames.
