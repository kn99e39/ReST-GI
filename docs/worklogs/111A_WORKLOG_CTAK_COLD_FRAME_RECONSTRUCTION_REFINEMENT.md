# Worklog — CT-AK Cold-frame Reconstruction Refinement (WL111A, 2026-11-26)

> Append-only execution record. **Batch class: suffix WL111A.** It is a bounded follow-up to WL111: it attributes
> WL111's residual cold-frame quality deficit and corrects it, under WL111's preserved contracts. Owner brief
> "WL111A — CT-AK Cold-frame Reconstruction Refinement", 2026-11-26.
> - Branch `Denoise_Reconstructor`; no new branch or worktree.
> - Denoising Track only. ECRO transport and renderer work belong to another session and branch, and this batch does
>   not touch them.
> - WL111's evidence and its NOT_SUPPORTED verdict are preserved unchanged.

## Authorization and scope (owner brief)

**Question.** What limits the cold-frame (no temporal history) quality of the lightweight CT-AK reconstructor? Can one
evidence-supported correction improve its quality–performance frontier over R3 without losing its low reconstruction
cost?

**Stages.**
- A: baseline recovery, including bias / variance separation.
- B: causal attribution among four hypotheses:
  - H1, guide information (4×4 vs 8×8 sub-pixel guides);
  - H2, structured operator (3 × 5×5 à-trous vs a dense 15×15 kernel);
  - H3, the compact shared predictor;
  - H4, cold / accumulated training-distribution interference.
- C: select ONE intervention, declared before final training; INCONCLUSIVE if no actionable bottleneck exists.
- D: one candidate S111A, at least two realizations, frozen protocol.
- Final evaluation:
  - arms R0, R3, S111 (both realizations) and S111A, plus any required matched control;
  - views: historical V0/H1–H5 and K1–K6, newly sealed views, and qualified edited geometry states, all as cold
    frames;
  - targets T_ECRO (primary) and T_PHYSICAL (descriptive);
  - Routes A and B against R3 at 4 spp in both realizations, measured cost, absolute contract C, reviewer artifacts in
    `evaluation/111A/`.

**Fixed.** ECRO (checkpoint, tables, response, sampling, renderer, geometry update), C1, the R3 checkpoint, both WL111
CT-AK checkpoints, and the evaluation masks and references. No temporal history, and no repair of WL111's camera-motion
failure.

**Resources.** LabServer70 RTX 3090, the owner's current allocation, still at the owner's 250 W power limit and clock
reduction. No CPU caps of my own. Primary timing is single-process and records clock, power and thermal state.

## Inputs read

- **WL111 code and evidence.** Code `experiments/ecro_recon111/`, package `evaluation/111/`. Commits 24211b7, 0c56218,
  d6a6525, a89cfed; package 5bc399d; final report d253f75.
- **R3 = WL105 `Reconstructor('R3')`.** Two separate component U-Nets (widths 32/64/96/128 × 1/√2) predict per-pixel
  15×15 softmax kernels.
  - `net_low` sees log1p(LOW) + 14 aux channels (8×8 guides).
  - `net_high` sees log1p(HIGH) + aux.
  - 1,055,624 parameters.
  - Training: 40 T-views, spp ∈ {4, 16, 32} uniformly, 4 fixed noisy replicates per (view, spp), all cold (single
    frame). Loss: the WL105 relative MSE on LOW + HIGH. 20k iterations, batch 16 × 128². So R3 at 1–2 spp is outside
    its training distribution.
- **CT-AK = WL111 `CompactNet(1.0)`.** One shared trunk on [log1p LOW, log1p HIGH, cover(9), normal(3), depth,
  log2 ESS], with 4×4 guides. It predicts 3 passes × 2 components × 25 logits (5×5, dilations 1, 2, 4).
  - 194,102 parameters.
  - Training: the same 40 T-views as a 12-level spp ladder × 2 replicates. spp ∈ {1: .25, 2: .25, 4: .25, 8: .1,
    16: .1, 32: .05}. Synthetic age maps: 35 % age 1, 30 % uniform age 2–64, 35 % spatially varying.
  - Loss: relative MSE on LOW + HIGH + TOTAL. Same steps, batch and schedule as R3. Seeds 17950001 / 17950002.
- **Contract differences R3 vs CT-AK, all confounds of the WL111 comparison.** Guide resolution, operator, predictor
  (separate vs shared), spp distribution, age distribution, loss (CT-AK adds a TOTAL term), replicate data (fixed 4
  vs ladder 2).

## Plan for Stages A–B (development data only; written before any WL111A measurement)

**Development data.**
- The 8 WL105 validation views Q00–Q07. They are held out from both R3's and CT-AK's training.
- They are not WL111 or WL111A evaluation views. Historical V0/H1–H5, K1–K6, the new sealed views and the edited states
  are used only in the final evaluation.
- Dev references: new T_ECRO references of the frozen renderer, 64 independent blocks × 1,024 spp per view. They store
  per-component (LOW, HIGH, TOTAL) mean and variance of the mean. These are needed for an expectation-error estimate.
  The WL105 4,096-spp targets store no variance.

**Stage A (baseline recovery).**
- **Identities.** Frozen renderer admission (G0), R3 and S111 checkpoint hashes, and a replay of one WL111 static item
  (R3 / S0 / S1 frame-1 metrics) under the WL111A code path.
- **Realization sets.** On each dev view at spp 1, 2, 4, 8: N = 24 independent frames, from seeds of a WL111A family
  distinct from every WL111 family. R0, R3, S111 r0 and r1 reconstruct each frame (cold: ESS = spp, no history).
- **Per arm, view, spp, ROI and component (LOW, HIGH, TOTAL).**
  - MSE.
  - Variance: per-pixel sample variance across the N frames.
  - Expectation error:
    `|mean_N − T|² − Var(T mean) − Var(y)/N`, i.e. the squared bias of the reconstruction expectation, debiased for
    both noise terms.
  - Signed luminance bias, gradient ratio.
- ROIs are WL111's (`common_r111.rois`). Contact is separate.

**Stage B (attribution). Discriminating controls, cheapest first.**
- **H4 (training distribution) and H1 (guides): one matched 2×2 factorial.**
  - Factors: age distribution {mixed as WL111, cold-only: every crop at age 1} × guides {sub 4, sub 8}.
  - Everything else matches WL111: architecture, data source (the WL111 ladder; sub-8 guides regenerated for the same
    views), spp distribution, loss, steps, batch, schedule, and the same two seeds. So initialization matches for the
    same sub; with sub 8 only the guide values change, not the input channel count.
  - Cell (mixed, sub 4) is the frozen S111 itself. Three new cells × 2 seeds = 6 trainings.
  - Evaluation: the Stage A dev realization sets (cold).
- **H2 (operator) capacity witness.**
  - On dev crops at 4 spp (and 1 spp), the actual composed CT-AK operator is optimized directly: the 150 logits per
    pixel, with cross-pixel dependencies through the three passes. R3's dense 15×15 operator (225 logits per pixel per
    component) is optimized the same way.
  - Both oracles use noise-independent per-pixel weights fitted to the reference on K_fit = 8 realizations, and are
    scored on K_test = 8 held-out realizations. This prevents per-noise overfitting.
  - These are capacity witnesses of a non-adaptive family, not deployable results and not certificates. An
    input-adaptive predictor can do better than or differently from them.
- **H3 (predictor).** Compare the learned predictor with the CT-AK oracle and the factorial arms, per component (LOW,
  HIGH) and ROI. An oracle-to-predictor gap is not attributed to capacity alone; training and information confounds
  will be stated.

**Selection rule (fixed now, applied in Stage C).**
- A hypothesis is actionable if its matched control reduces the dev cold-frame primary MSE at 4 spp, pooled over the 8
  views, by ≥ 10 % relative to S111, in both seeds.
  - For H2 the comparison is the CT-AK oracle against the R3 oracle: H2 is actionable only if the CT-AK operator's
    held-out witness error is ≥ 10 % worse than R3's.
- Among actionable hypotheses, the one with the largest pooled reduction is selected, subject to its predeclared cost
  consequence. Cost futility is declared in Stage C.
- If none is actionable, the batch stops as INCONCLUSIVE.

## Stage A, first run: stopped by a zero-reference view (2026-11-26 22:19 KST)

- **Completed before the stop.** Identities passed: renderer admission G0, R3 and S111 hashes, S111 hashes equal to
  their WL111 training logs. The WL111 static-item replay (V0, 4 spp, replicate 0, frame 1) is exact for R3, S0 and S1
  in every ROI. All 8 dev references were built.
- **The stop.** The devset step stopped at Q05 with a division by zero in the relative metrics.
- **Cause.**
  - Q05 renders an empty image. Its WL105 4,096-spp target is all zero as well, so the camera sees no geometry. This is a
    pre-existing property of the WL105 validation set, not a renderer or GPU fault.
  - A fresh 4-spp frame confirms it: the mean is 0.0 for Q05, against 1.036 for Q04 and 0.772 for Q06, both equal to their
    WL105 targets.
- **Correction (a code defect, before any attribution evidence).**
  - Q05 is excluded from the dev set (`DEV_EMPTY`). It keeps its index, so the other views' seeds do not move.
  - A zero-reference ROI now yields no relative metric instead of an error.
  - The devset step writes its results after every cell.
  - Dev views are therefore Q00–Q04 and Q06–Q07 (7 views). The devset rerun recomputes every cell with the same seeds.

## Execution notes, 2026-11-27 (no evidence affected)

- **Stage A rerun.** It completed at 11:00 KST. All seven dev views produced results; the values are reported in the
  Stage A results section.
- **Stage B smoke.** The first smoke stopped at the guide step. My consistency check compared a camera in
  `engine.cam_dict` form (with `res`) against the manifest form (without it). The cameras are identical. The check was
  fixed (`75c5274`), the smoke passed, and Stage B started at 11:03. The sub-8 guides were written at 11:03:49.
- **Device move (owner request, 11:10).** The owner asked me to move to the RTX 3080 Ti once it is free, minding its
  12 GB of VRAM. It is held by another project's container (`vism_wl119_train_B2`), so I wait.
  - A host monitor (`tiwatch_r111a.sh`, no GPU use) writes `use_ti` after the 3080 Ti has had no compute process for
    120 s.
  - Chain v2 (`chainB2_r111a.sh`) replaced the v1 wrappers. The three running wave-1 training containers were kept, not
    duplicated.
  - Device choice per step:
    - before `use_ti`: the RTX 3090, up to 3 concurrent trainings (6.6 GB each);
    - after `use_ti`: the RTX 3080 Ti, one process at a time (two trainings would need 13.2 GB), each under
      `guard_r111.py --gpu-uuid <3080 Ti>`, which yields to any other process.
  - Each run's device is logged in `devices.txt`.
  - Mixed devices change only floating-point details of development runs. Primary timing will be measured on one stated
    device.
- **CUDA out-of-memory handling (owner request, 11:22).** Chain v3 (`chainB3_r111a.sh`) replaced the v2 wrapper. No v2
  launch was in flight, and the wave-1 containers were kept.
  - Any step whose log shows a CUDA OOM is retried after 120 s, up to 3 times. OOM retries do not count as failures.
    The OOM log is kept as `<step>_oom<k>.log`.
  - Training batch sizes are WL111's and never change.
  - Inside `oracle_r111a.py`, a fit that runs out of memory restarts with chunked gradient accumulation over the fit
    frames (8 → 4 → 2 → 1). The objective is the same frame mean, so only floating-point summation order changes.
    The chunk used is recorded per cell.

## Stage A results (development data; 7 dev views, 64 independent cold frames per view × spp)

- **Identities and replay.** Renderer admission G0 passes. R3 and both S111 checkpoints match their hashes. The WL111
  static-item replay is exact. Stage B's paired rerun reproduces Stage A's S111 cells bitwise (primary MSE identical).
- **Bias / variance, pooled primary ROI, TOTAL.** "bias" is the root of the debiased squared expectation error, "share"
  is bias² / MSE; all values are relative.

  | spp | R3 RMSE / bias (share) | S111 r0 | S111 r1 | MSE S111 / R3 |
  |---|---|---|---|---|
  | 1 | 2.30 % / 1.02 % (0.20) | 2.43 / 1.57 (0.42) | 2.57 / 1.64 (0.41) | 1.11 / 1.24 |
  | 2 | 1.72 / 0.86 (0.25) | 1.97 / 1.38 (0.49) | 2.06 / 1.42 (0.47) | 1.31 / 1.44 |
  | 4 | 1.32 / 0.75 (0.32) | 1.61 / 1.20 (0.56) | 1.67 / 1.22 (0.54) | 1.48 / 1.60 |
  | 8 | 1.04 / 0.66 (0.40) | 1.33 / 1.04 (0.62) | 1.36 / 1.04 (0.58) | 1.62 / 1.70 |

- **The deficit is systematic.** At every spp the variance of S111 equals R3's (std ≈ 1.07–1.09 % at 4 spp), and the
  whole MSE excess is squared expectation error. The ratio grows with spp as noise falls.
- **Where it sits (4 spp).** MSE S111 / R3, with bias R3 → S111:

  | ROI | MSE S111 / R3 | Bias R3 → S111 |
  |---|---|---|
  | Material boundary | 1.8–2.8 | 5.8 → 9.0–11.2 % |
  | Contact | 2.0–2.7 | 3.8 → 7.7–9.5 % |
  | Silhouette | 1.4–1.5 | |
  | Control | 1.2–1.3 | 0.18 → 0.30–0.34 % |
  | SSS interior | 0.8–0.9 | S111 better |

- **By component.** The excess is mostly in LOW: bias share 0.59–0.63 against R3's 0.37. HIGH differs little.

## Stage B results (development data, paired with Stage A seeds)

**Matched H1 × H4 factorial.**
- **Setup.**
  - Same architecture, data stream, loss, schedule and seeds as WL111.
  - Initial weights equal WL111's in all 6 runs (hash check).
  - Training time 2,190–2,524 s each, 3 concurrent on the RTX 3090.
- **Primary MSE at 4 spp, relative to S111 of the same seed:**

  | Cell | r0 | r1 |
  |---|---|---|
  | C4 (cold-only, sub 4) | 1.000 | 0.790 |
  | M8 (mixed, sub 8) | 1.015 | 1.103 |
  | C8 (cold-only, sub 8) | 0.977 | 0.901 |
  | R3 (reference) | 0.675 | — |

- **Other spp.** The same pattern holds at 1, 2 and 8 spp: no cell improves both seeds by ≥ 10 %.
- **Effect at the localized ROIs (4 spp).** Material boundary C4 0.91 / 0.58, C8 0.95 / 0.63. Contact C4 0.76 / 1.02,
  C8 0.88 / 0.70. These are seed-dependent, and every cell stays 1.3–2.3× R3 on boundary ROIs.
- **Seed effect.** The seed-to-seed difference within a cell (up to 0.21) is as large as any factor effect.

**Operator capacity witnesses (H2).**
- **Setup.** 7 dev views, 256² crops around the sphere, 8 fit + 8 held-out frames, 600 Adam steps. Both oracles stayed in
  chunk 8: no OOM.
- **Overfitting.** Both non-adaptive oracles overfit the fit frames (fit RMSE 0.0–0.9 %). Their held-out variance is
  inflated, R3's 225-tap oracle most: held-out std 2.66 % vs CT-AK oracle 1.42 % at 4 spp primary.
- **Held-out expectation error at 4 spp.** "Oracle" values are CT-AK / R3; "learned" values are S111 r0 / r1 / R3.

  | ROI | Oracle bias | Learned bias |
  |---|---|---|
  | Primary | 0.59 / 0.75 % | 1.17 / 1.00 / 0.83 % |
  | Silhouette | 2.12 / 2.12 % | 5.15 / 5.92 / 4.04 % |
  | Material boundary | 1.76 / 1.87 % | 6.62 / 8.10 / 4.31 % |

  At 1 spp the ordering is the same.
- **Reading.** The composed CT-AK operator represents boundary expectations as well as R3's dense operator (bias equal
  or lower in every ROI). Its held-out total error is also lower: primary 1.53 % vs 2.77 %. So H2 is not actionable by
  the predeclared rule. The witnesses are not certificates, and their overfitting differs.

**Status against the predeclared selection rule.**
- No matched control reduces dev primary MSE at 4 spp by ≥ 10 % in both seeds: H1 no, H4 no. H2 is not actionable.
- **H3 has no matched control yet.** My Stage B plan assessed it only through the oracle gap, which is large: S111's
  boundary bias is 3–5× what the same operator family can represent. Neither guides nor training distribution closes
  that gap.
- **Observation, not yet evidence for a mechanism.** CT-AK's predictor has one full-resolution 3×3 convolution (the stem)
  and reaches full resolution otherwise only through bilinear upsampling and 1×1 layers. R3's U-Nets have four
  full-resolution 3×3 convolutions per component.
- **Decision point (owner).** Either stop here as INCONCLUSIVE by the rule as written, or run one additional labelled
  Stage B control for H3 with a rule fixed before it runs.

## Stage B addition: H3 matched control (owner approval 2026-11-27; added after the Stage B results, rule fixed now)

The owner chose to run one additional Stage B control for H3 instead of stopping as INCONCLUSIVE. It is labelled as an
addition made after the Stage B results were seen.

- **Arm P4 (`recon_r111a.FullResNet`).**
  - It is WL111's CompactNet with the full-resolution 1×1 fusion layer replaced by two 3×3 convolutions (48 → 32 → 32
    channels). The predictor then has three full-resolution 3×3 layers instead of one.
  - Trunk, head, inputs, the 150-logit output and the spatial operator are unchanged.
  - About +21.5k parameters (CompactNet 194,102).
- **Contract.** S111's own contract: mixed ages, sub-4 guides, same data stream, loss, schedule, steps, batch and seeds.
  The initial weights necessarily differ from WL111's, because the module set changes.
- **Execution.** RTX 3080 Ti only (owner), one process at a time under `guard_r111.py --gpu-uuid <3080 Ti>`, with CUDA OOM
  retries. A smoke run (200 steps) gates the run.
- **Evaluation.** The Stage A dev realization sets, paired: same seeds, label `devset_H3`.
- **Rule, fixed before the run.**
  - H3 is actionable if P4 reduces the dev cold-frame primary MSE at 4 spp, pooled over the 7 views, by ≥ 10 % relative
    to S111 of the same seed, in both seeds.
  - If H3 is actionable, it is the selected mechanism for Stage C. Stage C then still has to declare cost consequences
    and futility before final training.
  - If H3 is not actionable, the batch stops as INCONCLUSIVE.
  - ROI and component effects are reported descriptively.

### H3 control result (2026-11-27 13:41 KST; RTX 3080 Ti; 215,638 parameters; 889 s / 860 s per training)

- **Primary MSE, P4 relative to S111 of the same seed:**

  | spp | r0 | r1 | P4 / R3 |
  |---|---|---|---|
  | 1 | 0.858 | 0.756 | 0.94–0.96 |
  | 2 | 0.819 | 0.724 | 1.04–1.07 |
  | 4 | **0.792** | **0.690** | 1.10–1.17 |
  | 8 | 0.767 | 0.671 | 1.14–1.24 |

- **Rule.** At 4 spp both seeds are ≥ 10 % lower, so **H3 is actionable**, and it is the selected mechanism for
  Stage C.
- **What changed.**
  - The reduction is systematic error: bias 1.20 / 1.22 % → 0.99 / 0.88 % at 4 spp.
  - It comes mainly from LOW (P4 / S111 0.78 / 0.67); HIGH changes less (0.86 / 0.89).
- **ROIs at 4 spp, P4 / S111.**
  - Silhouette 0.73 / 0.74, now 1.01–1.07× R3.
  - Material boundary 0.75 / 0.46, still 1.28–1.37× R3.
  - Contact 0.45 / 0.78.
  - Control 0.86 / 0.97.
  - SSS interior 0.87 / 1.09, still better than R3.
- **Not closed.** P4 does not close the gap to R3 at equal spp: 1.10–1.17× at 4 spp. Material-boundary bias stays
  6.8–7.5 %.
- **Interpretation.** Within this evidence, the cold-frame boundary bias of CT-AK is mainly a predictor limitation: the
  depth of full-resolution processing.
  - The operator witness had already shown that the same operator can represent lower boundary bias.
  - Guide resolution and training distribution did not reduce it.
- **Confound.** P4 adds capacity (+11 % parameters) and full-resolution receptive field at once. This control does not
  separate them.

## Stage C — selected intervention (declared 2026-11-27, before final training)

**Development cost check.**
- `prof_r111a.py`, RTX 3080 Ti, 4 spp, 60 interleaved rounds, CUDA graphs, median synchronized wall time.
- Results (static form = reconstruction only; camera form = with online guides):

  | Arm | Static form | Camera form |
  |---|---|---|
  | R3 | 10.56 ms | 14.31 ms |
  | S111 | 2.08 ms | 3.38 ms |
  | P4 architecture | 2.35 ms | 3.65 ms |

- P4 adds +0.27 ms static over S111; its camera form is 0.25× R3's. Peak allocated memory was 279 MB.

**Declaration.**
- **Selected hypothesis.** H3, predictor limitation: insufficient full-resolution processing depth to predict boundary
  weights.
- **Supporting evidence.** On development data only:
  - The S111 deficit is systematic, boundary-localized and mostly in LOW (Stage A).
  - The composed CT-AK operator can represent lower boundary bias than R3's (H2 witness).
  - Neither 8×8 guides nor cold-only training closes the gap in both seeds (H1 / H4 factorial).
  - The matched full-resolution predictor control reduces dev primary MSE to 0.79 / 0.69× S111 at 4 spp, mainly as bias.
- **Remaining confounds.**
  - Added capacity (+11 % parameters) and added full-resolution receptive field are not separated.
  - Seed variance is large: up to 0.21 in the factorial.
  - The evidence comes from 7 dev views of one scene.
  - Mixed-age training is kept, because cold-only training was not supported.
- **Candidate S111A, exactly the P4 architecture.**
  - `recon_r111a.FullResNet(1.0)`, 215,638 parameters, the unchanged 3 × 5×5 à-trous operator, sub-4 online guides.
  - Executed as WL111's S-mode CUDA graph (`GraphCandidate`) with no history (ESS = spp).
- **Training contract.**
  - WL111's in every respect: ladder data, mixed-age synthesis, spp distribution, loss, Adam 2e-4 with cosine schedule,
    20,000 steps, batch 16 × 128².
  - New seeds 17950021 / 17950022, used nowhere before. So the final checkpoints are not the dev runs that selected the
    mechanism.
  - Final weights only, no selection. Device: RTX 3080 Ti.
- **Preserved control.** S111 r0 / r1: the identical contract with WL111's one-layer full-resolution fusion. The dev P4
  runs are kept as a replication reference.
- **Expected effect.**
  - Primary MSE ≈ 0.7–0.8× S111 at equal spp.
  - Still ≈ 1.1–1.2× R3 at equal spp, so any frontier gain over R3 must come from cost. A route is not assured.
- **Expected cost.** ≈ +0.3 ms static over S111.
- **Cost futility (fixed now).** The batch stops before final quality evidence if, on the final timing device, either:
  - S111A's camera-form subsystem is ≥ 0.70× R3's camera form; or
  - its static reconstruction overhead (E2E minus R0 E2E at equal spp) exceeds 4 ms.

## Execution: guard fast start (owner request, 2026-11-27 ~13:55)

- **Request.** The owner asked that a step not wait another 120 s when the GPU was just used by this batch, or had
  already been idle for 120 s when the guard started.
- **Monitor.** `gpumon_r111a.py` is a host process with no GPU library. Every 2 s it records, for the RTX 3080 Ti, the
  last time a compute process outside this batch's `recon111a_*` containers was present.
  - A foreign process counts only if seen in two consecutive polls and still in `/proc`, the same rule as WL111 fix 1.
  - The monitor's own start time counts as foreign activity, because the history before it is unknown.
  - It writes `results/ecro_recon111a/gpumon_ti.json`.
- **Guard.** `guard_r111a.py` is `guard_r111.py` with `--idle-file`. It starts at once (event `idle_fast`) only if all
  of these hold:
  - the monitor is alive (state updated within 10 s);
  - no foreign process is present;
  - the last foreign activity is at least `--free` s old;
  - no tmux session exists.
  Otherwise the unchanged 120 s wait applies. Preemption, retry and kill behaviour are unchanged.
- **Scope.** Used by the chains launched from now on. The Stage D chain already running keeps `guard_r111.py`. This
  changes start latency only, not any evidence.

## Stage D: final S111A training (completed 2026-11-27 14:29)

- **Device.** RTX 3080 Ti on LabServer70, one process at a time, under `guard_r111.py`. The smoke run (200 steps)
  passed first.
- **Runs.** S111A r0 took 874 s and r1 took 882 s, each 20,000 steps.
  - FullResNet has 215,638 parameters.
  - Seeds 17950021 / 17950022. Init sha256 r0 `5340e815…`, r1 `9dbeb31b…`.
- **Final weights**, with no checkpoint selection:
  - `results/ecro_recon111a/models/S111A_r0.pt` sha256 `f4cf6b7f04db1d4ef7559d03732fd2c388f5694ec949b33fe2d38312f9511760`
  - `results/ecro_recon111a/models/S111A_r1.pt` sha256 `be92b7e2b49c5e37635478e3fe5af6b99eb64367c4884c6039fc4e5c7f75ecfd`
  - The training logs (`S111A_r*_log.json`) record the device, seed, init hash, step count, views and the code hashes.

## Final evaluation protocol freeze (before any final evidence)

- **What is frozen.** `experiments/ecro_recon111a/protocol/recon111a.json` is frozen by the commit that adds this
  section, before the final chain runs. The 48ae90f draft was completed with:
  - the guard and its fast start;
  - the seed index layout;
  - the decision-set qualification rule: all 12 sealed views must qualify, otherwise INCONCLUSIVE;
  - the quality execution: eager per-component metrics plus a graph == eager integrity check on replicate 0 of every item,
    with rel. L1 ≤ 1e-3;
  - the component reference-variance caveat;
  - the T_PHYSICAL estimator;
  - the timing guide semantics and exclusivity.
- **Code.**
  - Quality: `evalF_r111a.py`.
  - Timing and Stage C cost futility: `timingF_r111a.py`.
  - Analysis: `analyzeF_r111a.py`, which uses WL111 `analyze_r111.routes` unchanged.
  - Sealed views N1–N6 and their references: `seal_r111a.py`.
  - Chain: `lab70/chainF_r111a.sh`.
  - `common_r111a.FAMILIES` now carries the protocol families `eval_static`, `eval_edit`, `ref_new` and `timing`. Before
    this, `seal_r111a.py` could not have run, so no evidence was produced with the old table.
- **Chain** (RTX 3080 Ti, one process at a time, `guard_r111a --idle-file`, OOM retry):
  1. Smoke in `final_smoke`.
  2. Seal: N1–N6 and 32 × 8192-spp references.
  3. Timing, followed by the cost-futility check. A stop here means no quality evidence is collected.
  4. Quality: 26 keys × 7 spp × 8 replicates.
  5. Analysis.

## Final chain: smoke passed (2026-11-27 16:53); evidence chain running

- **Smoke run** (`final_smoke`). Every step completed: seal (2 views at 2 × 64 spp), timing (3 rounds), quality
  (V0 and E_cfg1 at 1 / 4 spp × 2 replicates) and analysis. Its verdict was INCONCLUSIVE, as a smoke run must be:
  there is no decision set and no exclusivity record.
  - On every item, the graph and eager TOTAL had rel. L1 = 0.
  - The guard fast start was used (`idle_fast`).
- **Reviewer-artifact changes after the freeze commit 5b65297.** These were made before any quality evidence and enter
  no decision.
  - `evalF` also stores the geometry ROI masks in the map files, for the boundary crops.
  - `figs_r111a.py` was added to make the figures, tables and the `evaluation/111A` package. It was tested on the smoke
    output.
- **Evidence chain** started at 16:53, beginning with the seal step.

## Final chain completed (2026-11-27 19:00); the final report follows below after the owner-requested addition

The chain ran: seal (18:20), timing and futility (pass), quality (182 items × 8 replicates; 18:57) and analysis (19:00,
verdict mapping NOT_SUPPORTED). The interpretation is given in the final report.

## Owner-requested addition (2026-11-30): WL110 S0 H1 / H2 camera-cache correction

- **Owner decision.** While reviewing the WL111A results the assistant found a WL110 defect. The owner approved
  correcting it as an addition to WL111A, not as a separate WL110A batch. WL110's worklog, evidence and evaluation/110
  stay unchanged. The corrected evidence and its interpretation are recorded here.
- **How the defect was found.** WL111A's T_PHYSICAL comparison gave |T_PHYSICAL − T_ECRO| = 139 % at H1 and 164 % at
  H2, against 1.45 % at V0. The WL110 `S0_H1` / `S0_H2` FULL references correlate 0.99999 with `S0_V0`, and their
  difference is MC noise (0.27 % mean abs). The WL110 quality rows for H1 / H2 have the same `mean_ref` as V0 (3.8909).
- **Cause.** Four functions cache their frozen frame program per runtime under a key without the camera, and capture
  the camera by closure on the first call:
  - frozen WL101 `rt101.RT.frame`, key `(res, spp)`;
  - `rt101.render_hq`, key `('hq', res, b)`;
  - WL110 `pt111.PT111.pt_frame`, key `('pt', res, spp, kmax, rr)`;
  - `pt111.pt_hq`, key `('pthq', res, b, kmax, rr)`.

  WL110 `run111` rendered S0 V0 first on one runtime. Every S0 H1 / H2 image was therefore rendered from the V0
  camera: REF_FULL, REF_D6, ECRO, ECRO_CONV, PT and PTDN. The masks come from uncached gbuffer and explicit rays, so
  they are the true H1 / H2 masks. The H1 / H2 rows thus scored V0 images inside H1 / H2 masks. The JSON records show
  the requested camera.
- **Consequence for WL110.** The "held-out view" results for H1 / H2 are not held-out evidence. This covers H1 / H2
  quality, the near-contact signed bias (−6.6 % at H1, +1.2 % at H2), "H1 / H2 within ±1 % of V0", and every
  cross-view SSS statement derived from them.
- **Not affected.**
  - All other WL110 states (S1, SL, N0) are V0-only per runtime.
  - The WL111 / WL111A ECRO data are not affected. `engine_r111` passes the camera to its frozen programs as an
    argument. The WL111A quality ROI assert passed, and the WL111A H1 T_ECRO reference mean is 5.01, different from
    V0's 11.46.
  - The WL105 data generation called `rt._frame_prog` with the camera directly.
  - A quick scan found that the other `rt101` users render one camera per runtime or manage `_frames` themselves.
    This scan was not an exhaustive audit.
- **Correction method** (`experiments/ecro_recon111a/wl110fix_r111a.py`, chain `lab70/chainW_r111a.sh`). The frozen
  rt101, WL110 `pt111` / `run111` and the WL110 protocol are unchanged.
  - WL110's own `stage_refs` and `stage_quality` run for state S0 (V0, H1, H2). `run111.camera` is wrapped so that
    every camera change clears the runtime's frame-program cache, and programs are rebuilt per camera.
  - The seeds are WL110's (`seed_of`).
  - V0 is re-run as an environment control.
- **Host.** The owner chose LabServer70's RTX 3080 Ti: one process, guarded. WL110 ran on Main (RTX 5080,
  Mitsuba 3.9.1, Dr.Jit 1.5.0). The container here uses Mitsuba 3.8.0 / Dr.Jit 1.3.1. The frozen source,
  checkpoint and protocol hashes are asserted equal to the WL110 manifest.
- **Checks.**
  - Each corrected ECRO_CONV (4096 spp) image is compared with the WL105 frozen-ECRO evaluation target of the same
    camera (2 × 4096 spp, independent call path). Rule: correlation ≥ 0.99.
  - The corrected H1 / H2 references must not correlate with V0 like noise copies (< 0.99).
  - The masks must equal WL110's: bitwise for V0, per-mask pixel counts for H1 / H2.

### Owner-requested addition: execution and result (2026-11-30)

- **Execution.**
  - `chainW` (LabServer70 RTX 3080 Ti, one guarded process): smoke at 00:24, full run 00:24–01:26. One false start
    stopped at the identity assert: LabServer70's deployed WL101 copies are CRLF. The identity check now compares
    content up to line endings and records the form that matched (rt101 raw, the other five sources LF).
  - `chainW2`: H1 / H2 T_PHYSICAL replay (`physfix_r111a.py`), then WL110 re-analysis on the host CPU
    (`lab70/w110analysis_r111a.sh`, with WL110's `analyze111.py` / `figs111.py` unchanged), then the WL111A figures.
    It finished at 01:35.
  - Source commits: 9369d79, c313e89.
- **Identity.**
  - Frozen sources: same content as WL110.
  - SSS checkpoint and WL110 protocol: equal.
  - Environment: Mitsuba 3.8.0 / Dr.Jit 1.3.1 / driver 550, against WL110's Mitsuba 3.9.1 / Dr.Jit 1.5.0 / driver 610.
- **Camera check: PASS** (`evaluation/111A/wl110_correction/check.json`).
  - Cache clears: 6.
  - Corrected ECRO_CONV (4096 spp) vs the WL105 frozen-ECRO target of the same camera:

    | view | corr | rel RMSE |
    |---|---|---|
    | V0 | 0.99999 | 0.33 % |
    | H1 | 0.99996 | 0.68 % |
    | H2 | 0.99995 | 0.69 % |

  - The corrected REF_FULL of H1 / H2 correlates 0.78 / 0.36 with V0. Before the correction it was 0.99999.
  - Masks are equal to WL110's: V0 bitwise, H1 / H2 by per-mask pixel counts.
- **Reproduction.** WL110's `analyze111.py` on the original evidence reproduces the committed `summary111.json` exactly
  (`REPRODUCED`).
- **V0 environment control** (same seeds and code path, other GPU / Mitsuba / driver):
  - ECRO, ECRO_CONV, PT and both references: equal to ≤ 1.5e-6 relative. The median relative change of every
    full-image RMSE is 4e-7.
  - Only PTDN (OptiX AI denoiser) differs, by up to 36 %. For example, PTDN 16 spp full E is 0.0107 on Main and 0.0145
    here. The OptiX denoiser ships with the driver (610 vs 550), so PTDN numbers are driver-specific.
  - The corrected H1 / H2 PTDN rows come from driver 550 and are not comparable with WL110's V0 PTDN.
  - ECRO and PT results are environment-equivalent.
- **Corrected WL110 S0 held-out results** (ECRO; "+" means too bright; source
  `evaluation/111A/wl110_correction/sss_gate_S0_111A.json` and `compare111A.json`):

  | View | ECRO 16 spp full E | near bias, 16 spp [95 %] | converged near | contrast c, 16 spp [95 %] | silhouette / off-target bias | converged contact-disk bias |
  |---|---|---|---|---|---|---|
  | V0 (unchanged) | 0.082 | +10.1 % | +10.1 % | +23.5 % | −2.7 / −1.7 % | +1.4 % |
  | H1, WL110 as reported (invalid) | 0.082 | −6.2 % | −6.6 % | +6.5 % | −1.7 / −1.8 % | −5.4 % |
  | **H1 corrected** | **0.164** | **+10.8 % [+10.5, +11.1]** | +10.9 % | **+25.1 % [+24.7, +25.5]** | −3.4 / −2.9 % | +1.3 % |
  | H2, WL110 as reported (invalid) | 0.082 | +1.3 % | +1.2 % | +13.9 % | −1.5 / −2.0 % | −4.2 % |
  | **H2 corrected** | **0.147** | **+9.8 % [+9.6, +10.0]** | +9.8 % | **+24.3 % [+24.1, +24.6]** | −3.1 / −2.6 % | +0.2 % |

  - Corrected reference self-consistency:
    - half vs half: 0.71 % (H1), 0.66 % (H2);
    - D6 vs FULL: 3.6 % / 3.3 %;
    - D6 near bias: −11.9 % at both views.
  - PT + OptiX at 16 spp (driver 550): near +0.1 % / −0.9 %, contrast +0.8 % / +0.4 %.
- **Interpretation.**
  - The near-contact over-brightness has the same sign and nearly the same size in all three cameras: b_near
    +9.8 … +10.9 %, c +23.5 … +25.1 %.
  - WL110's "resolved sign change between V0 and H1" and "H2 inside 3 %" were products of the defect. They scored
    V0-camera images inside H1 / H2 masks.
  - The camera-independent table therefore carries a consistent, view-stable bias. This strengthens "the bias is the
    representation".
  - The full-image ECRO error at the held-out views is about twice V0's (0.164 / 0.147 vs 0.082 at 16 spp). WL110's
    "H1 / H2 within ±1 % of V0" is withdrawn.
- **Effect on the SSS near-contact gate.** The overall result stays FAIL.
  - R1: now FAIL at V0, H1, H2, S1 and SL.
  - R2: FAIL everywhere.
  - R3 converged disk bias: +1.3 % (H1), +0.2 % (H2).
  - R6b cross-view consistency on the measured views V0 / H1 / H2: spread 1.0 % (b_near) and 1.6 % (c), no sign
    change. This is within the R6b band. The requirement still cannot pass because H3 / H4 were never run and every
    view fails R1 and R2.
- **Effect on the contribution gate.** W1 H1 / H2 stays FAIL, with a larger gap. ReST-GI's error is about twice
  WL110's stated value, about 10× the comparator. The H1 / H2 comparator tier values in WL110 were V0 renders and are
  not re-derived here, because the corrected PTDN runs on another driver.
- **WL111A T_PHYSICAL for H1 / H2** (`physical_corrected111A.json`; descriptive only, enters no decision).
  - Replay of all 14 H1 / H2 items with the stored seeds reproduces every stored T_ECRO metric exactly
    (`replay_exact` = true).
  - Against the corrected references:

    | view | \|T_PHYSICAL − T_ECRO\| primary | signed | ref precision |
    |---|---|---|---|
    | H1 | 2.54 % | +3.2 % | 0.24 % |
    | H2 | 2.60 % | +3.1 % | 0.25 % |

    The values in the frozen `analysis.json` (139 % / 164 %) are invalid and preserved as such.
  - At 4 spp, rel. RMSE vs T_PHYSICAL:

    | view | R0 | R3 | S111 r0 / r1 | S111A r0 / r1 |
    |---|---|---|---|---|
    | H1 | 0.216 | 0.0318 | 0.0336 / 0.0327 | 0.0322 / 0.0316 |
    | H2 | 0.215 | 0.0305 | 0.0313 / 0.0314 | 0.0308 / 0.0313 |

- **Scope and limits.**
  - Only S0 H1 / H2 are affected in WL110. S1, SL and N0 render V0 only.
  - WL110's worklog, evidence and evaluation/110 are unchanged. The corrected figures and tables are in
    `evaluation/111A/wl110_correction/`.
  - The latent camera-cache behaviour of the frozen rt101 runtime is unchanged, because the renderer is frozen. Any
    future multi-camera use of `rt101.RT.frame` / `render_hq` / `pt111` on one runtime must clear `rt._frames` per
    camera, or call `_frame_prog` with the camera.
  - The quick scan of other rt101 users was not an exhaustive audit.

# WL111A Final Report (2026-11-30)

**Verdict: NOT_SUPPORTED** (frozen protocol mapping, `evaluation/111A/analysis111A.json`).

- **Static current-frame:** no route for both realizations, and the mechanism criterion is missed for both.
- **Edited-state:** not qualified. 3 / 8 states qualify, and ≥ 4 are required.

## Implementation Fact

- **Changed.** Only the CT-AK predictor's full-resolution fusion. WL111's 1 × 1 fuse became
  `3×3 (48→32) + ReLU + 3×3 (32→32)` (`recon_r111a.FullResNet`).
  - Parameters went from 194,102 to 215,638.
  - Unchanged: the inputs, the sub-4 online guides, the trunk / head, the 3 × 5 × 5 à-trous operator with fused
    filtering, the S-mode CUDA graph and its GPU-resident buffers, and WL111's training contract (data, mixed ages,
    spp mix, loss, schedule).
  - New seeds: 17950021 / 17950022. Final weights were used, with no selection.
- **Frozen and unchanged.**
  - ECRO (admission G0 table d7e40954…; LOW = E1 + E2, HIGH = HL), the renderer and geometry / transport update.
  - R3 (d51b6919…) and S111 r0 / r1 (088b9936… / 7166e236…).
  - No temporal history, C1 or SVGF in any arm.
- **Control.** S111 r0 / r1 differs from S111A only in the predictor layer and the training seeds.
- **Integrity checks.**
  - 182 items × 8 replicates, 1,456 unique seeds.
  - Graph vs eager TOTAL rel. L1 = 0 for R3 and every CT-AK arm.
  - Device: RTX 3080 Ti for quality and timing.

## Measurement

**Reference qualification: PASS.** All 12 decision views qualify (ref SE / R3 4-spp RMSE 0.039–0.092;
ref SE / smallest arm RMSE 0.053–0.151).

**Cost** (RTX 3080 Ti, static timing, 30 interleaved rounds, exclusivity recorded, no throttle flags):

- Static E2E at 4 spp:

  | R0 | R3 | S111 | S111A |
  |---|---|---|---|
  | 10.87 ms | 21.20 ms | 12.67 ms | 12.93 ms |

  - S111A reconstruction overhead: 2.07 ms, +0.26 ms over S111.
- Per-frame spans at 4 spp, edited frames:

  | arm | geometry update | ECRO frame | guides | reconstruction |
  |---|---|---|---|---|
  | S111A | 13.4 ms | 11.0 ms | 1.51 ms | 2.39 ms |
  | R3 | 13.4 ms | 11.0 ms | 3.66 ms | 10.45 ms |

  - Camera-form subsystem (guides + reconstruction): S111A 3.90 ms vs R3 14.11 ms (0.28×). The cost-futility rule
    (≥ 0.70× or > 4 ms) passed.
- Edited-frame E2E at 4 spp (includes the 13.4 ms geometry update): R0 24.40, R3 37.82, S111 27.23, S111A 27.42 ms.
- The frozen renderer alone (ECRO frame plus geometry update) exceeds a real-time budget; this is not attributed to
  reconstruction.

**Quality, decision set** (K1–K6 + N1–N6, debiased primary relative HDR RMSE, mean over views):

| spp | R3 | S111 r0 / r1 | S111A r0 / r1 |
|---|---|---|---|
| 1 | 2.51 % | 2.68 / 2.57 % | 2.48 / 2.47 % |
| 4 | 1.48 % | 1.74 / 1.65 % | 1.61 / 1.54 % |
| 12 | 1.04 % | 1.24 / 1.19 % | 1.19 / 1.09 % |

**Mechanism: S111A / S111 of the same index, GM primary RMSE ratio [95 %]** (criterion: upper bound < 1.0 at 4 spp):

| | r0 | r1 |
|---|---|---|
| primary, 4 spp | 0.920 [0.833, **1.003**] | 0.945 [0.891, **1.002**] |
| silhouette | 0.857 [0.784, 0.947] | 0.897 [0.821, 0.965] |
| material boundary | 0.861 [0.755, 0.961] | 0.804 [0.712, 0.909] |
| SSS interior | 0.96 [0.89, 1.03] | 1.01 [0.97, 1.05] |
| control | 1.00 | 0.93 [0.73, 1.03] |

- Primary misses the criterion in both realizations, by 0.003 and 0.002.
- Silhouette and material boundary improve in both realizations.
- Other spp: r0 is resolved at 1–3 spp and r1 at 6–12 spp.
- Qualifying edited states (descriptive): 0.940 [0.923, 0.956] for r0 and 0.842 [0.828, 0.858] for r1.

**Routes vs R3 at 4 spp (static).**

- S111A r1 **passes route A** at 6 spp: RMSE ratio 0.903 [0.837, 0.967], E2E 17.91 vs 21.20 ms = 0.845 (limit 0.85),
  decision ROIs noninferior.
- S111A r0 fails:
  - route A: at 6 spp the RMSE upper bound is 1.091, and at 8 spp the E2E ratio is 1.08.
  - route B: at 6 spp D = 0.043 [lower −0.091].
- S111 r0 / r1 pass no route (ROI rule).
- Historical set (reported only): no S111A route. The route-A point at 6 spp misses the ROI rule (silhouette).

**Contract C** (routed point, else 4 spp):

- r0 at 4 spp **FAILS**: boundary RMSE vs R3 upper95 is 1.151 (silhouette) / 1.187 (material boundary), above 1.05.
  - Signed biases are within 1 %: silhouette +0.97 %, the closest.
  - Silhouette gradient ratio 0.94.
- r1 at 6 spp **PASSES**: biases within 1 % (silhouette +0.90 %), gradient ratio 0.97, boundary upper95 0.968 / 0.961.

**Bias / variance at 4 spp** (decision set; relative bias RMS / stochastic std):

| | R3 | S111 r0 / r1 | S111A r0 / r1 |
|---|---|---|---|
| primary bias RMS | 0.84 % | 1.24 / 1.07 % | 1.09 / 0.93 % |
| primary std | 1.20 % | 1.17 / 1.20 % | 1.12 / 1.19 % |
| silhouette bias | 5.4 % | 7.5 / 6.5 % | 6.2 / 5.1 % |
| material boundary bias | 5.1 % | 7.0 / 6.8 % | 6.0 / 5.1 % |

- LOW material-boundary RMSE vs R3: S111 1.26×, S111A 1.09× (r0) and 0.985× (r1).
- HIGH silhouette error stays 1.27–1.34× R3 for S111A.
- Contact region (descriptive): S111A RMSE vs R3 1.28× (r0) / 1.07× (r1). Signed bias +6.2 % (r0) / +2.8 % (r1) vs R3
  +2.0 %.

**Edited states.**

- Qualification: E_cfg1, E_cfg2 and E_l1 qualify (stationary change 4.3 / 4.3 / 51 %, ≥ 10× noise, ref SE
  ≤ 0.1 × R3).
- The five Q4 animation states fail reference precision (64 × 1024 spp: SE 0.09 % > 0.1 × R3 0.85 %).
- 3 < 4 states, so no edited-state claim. The edited-route rows are reported but not interpretable as a claim.

**R3 out-of-distribution anchors** (1 / 2 spp, primary vs R3 at the same spp): S111A 0.99 / 0.98 (1 spp) and
1.04 / 1.03 (2 spp). Intervals include 1.

**T_PHYSICAL** (descriptive): |T_PHYSICAL − T_ECRO| on primary:

| view | value | signed |
|---|---|---|
| V0 | 1.45 % | +1.9 % |
| E_cfg1 | 1.45 % | +1.9 % |
| E_l1 | 1.84 % | +2.2 % |
| H1 (corrected) | 2.54 % | +3.2 % |
| H2 (corrected) | 2.60 % | +3.1 % |

- Against T_PHYSICAL at 4 spp every reconstruction arm is within 1.6–3.6 %, and the arm differences are smaller than
  the transport-depth difference. For example at V0: R3 1.66 %, S111A r1 1.72 %, S111A r0 1.82 %.

## Observation

- **Silhouette.** S111's systematic dark / bright ring at sphere silhouettes is visibly reduced by S111A, most in r1
  (`crops_*`).
- **Box edge.** S111 r0's bright streak on box edges is gone in S111A.
- **Residual.** Expectation error remains concentrated on one-pixel boundary bands and box edges. R3 also shows it
  there, but weaker.
- **Interiors.** SSS interiors and control regions are smooth and unbiased in every arm. CT-AK stays slightly better
  than R3 in the SSS interior (0.92–0.93× at 4 spp).
- **Contact disk.** It remains the worst region for r0 (+6 % bias).

## Interpretation

- **Bottleneck.** Stage B supported H3: the compact predictor's information flow at full resolution. The H3 control was
  the only actionable effect, and an operator witness showed that CT-AK's operator can match R3's boundary bias.
  - The final candidate reduces exactly the error H3 predicted: systematic boundary error, mostly in LOW, with variance
    unchanged.
  - The mechanism is therefore supported directionally, but its full-image effect is smaller than the development
    estimate (0.92 / 0.945 vs about 0.84–0.89 in RMSE). It does not meet the predeclared 4-spp criterion in either
    realization.
- **Cost advantage.** It is preserved: +0.26 ms, 0.28× R3's camera-form subsystem.
- **Frontier.**
  - One realization (r1) reaches a narrow quality-equivalent speedup over R3 at 6 spp (0.845 time ratio against the
    0.85 limit) and satisfies contract C.
  - The other (r0) does not. The predeclared both-realization rule therefore fails.
  - Seed-to-seed spread (r0 vs r1: 0.03–0.06 in ratio) is as large as the mechanism effect. This is the main limit of
    the attribution.
- **Where the remaining gap lives.**
  - The remaining 4-spp gap to R3 (1.04–1.08×) sits in boundary bias. In HIGH, CT-AK's silhouette error is 1.3× R3's.
  - It also sits in the contact region, which the intervention did not address.
- **Attribution limits.**
  - The attribution used 7 development views of one scene.
  - The H1 / H2 / H4 factorial was not actionable. The operator witness is a capacity certificate only for the
    cropped / fitted case.
  - No second mechanism was implemented after this result.

## Unresolved Question

- **Realizations.** Why r0 and r1 differ this much under an identical contract: optimization variance vs a fragile
  boundary solution.
- **HIGH silhouette.** Whether HIGH-component silhouette error requires information the sub-4 guides lack.
  Stage B H1 was not actionable at the full-image level, but it was not tested per component.
- **Contact.** Contact-region bias.
- **Edited states.** Not qualified. Q4 references would need about 4× more samples to qualify.
- **Absolute quality.** No arm meets an absolute production quality contract beyond C. T_PHYSICAL shows a 1.5–2.6 %
  ECRO transport-depth gap that no reconstructor can remove.
- **Generalization.** One scene family, cold frames only; no temporal claim.

## Architecture Verdict

**NOT_SUPPORTED.** The selected intervention (H3: full-resolution predictor fusion) improves CT-AK's boundary quality in
both realizations at the cost CT-AK already had. It does not meet the frozen mechanism criterion in either realization,
and it does not establish a both-realization frontier gain over R3. Static and edited-state results are reported
separately. The edited-state set is not qualified, so no dynamic claim is made. WL111's NOT_SUPPORTED verdict is
preserved. No successor, adoption or merge is authorised.

## Reproducibility

- **Commits.**
  - Stage A–C: ad18a78, 5bbd62b.
  - Stage D: 8898264.
  - Guard / monitor: 48ae90f.
  - **Protocol freeze: 5b65297.** `protocol/recon111a.json` sha256 b340f55a4e023136cf7b1dfece5ecea914480192ad81cc8086e604a9017957ec.
  - Reviewer-artifact code: 7e22239.
  - Owner-requested addition: 9369d79, c313e89.
- **Weights.** S111A r0 f4cf6b7f…, r1 be92b7e2…; R3 d51b6919…; S111 088b9936… / 7166e236….
- **Inputs.**
  - New sealed views N1–N6: `sealed_new111A.json`.
  - Seed families: eval_static 32M, eval_edit 33M, ref_new 34M, timing 35M.
- **Commands.**
  - Main chain: `lab70/chainF_r111a.sh` (seal → timing → quality → analysis).
  - Figures and package: `figs_r111a.py OUT/final OUT/final/figs <commit>`.
  - WL110 correction: `chainW_r111a.sh`, `chainW2_r111a.sh`.
- **Environment.** LabServer70 RTX 3080 Ti; container python 3.10, Mitsuba 3.8.0 / Dr.Jit 1.3.1, torch 2.3.1+cu121.
  Clock, power and temperature are recorded per timing block (`timing/*.json`).
- **Artifacts.**
  - `evaluation/111A/`: figures, `tables.md`, analysis, futility, sealed views, states, corrected physical, and
    `manifest111A.json` with hashes of 211 evidence files.
  - `evaluation/111A/wl110_correction/`.
- **Raw evidence.** `results/ecro_recon111a/final/` on LabServer70; JSON copies are local under
  `results/ecro_recon111a/`.
