# Worklog — LR3 Training Stability and Full-Depth Learning Closure (WL114C) (2026-11-30)

**Batch class.** Suffix batch of WL114A / WL114B, per the owner brief "WL114C — LR3 Training Stability and Full-Depth Learning Closure". It completes WL114A's interrupted matched D6 / full-depth learned comparison with a stabilised loss weighting. There is no architecture change and nothing is adopted.

**Preserved verdicts.** WL114 H1 = INCONCLUSIVE and WL114A H1-LR3 = NOT EVALUABLE are unchanged. All collapsed checkpoints and the original train102 recipe remain as historical baselines.

## 1. Provenance

| Item | Value |
|---|---|
| Protocol | [`experiments/ecro_lr3_114c/protocol/wl114c.json`](../../experiments/ecro_lr3_114c/protocol/wl114c.json), frozen `a307d5c2` before any primary run |
| Commits | `a307d5c2` freeze (loss, training code with instrumentation and resume, preparation, tests, gate, chain); `ab63af9e` execution fix (test T5 checks only the training-input files); `cd26358e` Stage C–E code, committed before any WL114C evidence; `91158dc9` Amendment 1 (execution only) |
| Training machine | LabServer69 RTX 3090 24 GB, torch 2.3.1+cu121 (`~/NeuralShaderDemo/external/8dna26/.venv`); 2 concurrent processes, one seed pair at a time; peak 4.36 GB allocated per process. Another project's TransGI job shared the GPU and was not preempted. |
| Evaluation machine (Amendment 1) | LabServer69, `~/venvs/transgi` (Mitsuba 3.6.4 / Dr.Jit 1.0.5 / torch 2.6, the Mitsuba version of WL114A), `scene_transgi.xml`. The LF-normalised sha256 `62583fb9…` equals the local copy. |
| Local work | Higher-precision probes on the local RTX 5080 (`hp114c.py`); analysis and figures on CPU |
| Raw results | `results/ecro_lr3_114c/` (938 MB, gitignored; sha256 in the reviewer manifest). Server workspace `~/rest_wl114c`. |
| Reviewer package | [`evaluation/114C/`](../../evaluation/114C/) (`index.html`, `manifest.json`) |
| Tests | T1–T10 pass locally and on the server: exact loss formula, zero-target denominator, positive weighting, numerical stability, dataset identity, matched initialisation, seed / item order, checkpoint loading, unchanged inference, reference compatibility |

**Amendment 1** (owner request: keep the local RTX 5080 free for WL116A).
- Stage C renders and the Stage D table analysis run on LabServer69 after the training chain.
- Nothing scientific changed: no criterion, metric, seed, recipe or threshold.
- To keep every compared readout on one platform, the WL114A oracle tables (unchanged, hash-checked) and the historical WL114A B checkpoint were re-rendered there with the WL114A seeds 5001 / 5002.
- Local vs server Mitsuba 3.6.4 differ in a known 208-pixel direct-light wall patch (WL114A). Metrics are reported with and without that patch. The local physical controls `phys_D6_local` / `phys_deep96_local` stay local renders, labelled as such.

**Interruptions.** None. Every run started at step 0 and completed 24,000 steps without resuming.

## 2. Collapse attribution (from WL114B) and the stabilised recipe

**Collapse mechanism (WL114B).**
- Exactly-zero-target cells (35–45 %) with a near-zero OWN denominator drive the multiplicative softplus factors down by orders of magnitude during warm-up.
- Steps near the peak learning rate then kill the heads.

**Exact loss contract**, resolved from code before evidence.

Tensors have shape (L = 4 lights, N = 8,051 patches, D = 64 bins, C = 3). The denominator is

```text
den[l,n,c] = mean_d t[l,n,d,c] + g · mean_{n,d,c} t[l]
loss = mean(((a + b − t)/den)²) + mean(((a − t2)/den)²) + mean(((b − th)/den)²),   t = t2 + th
```

- The original train102 uses g = 0.05. **VDEN** uses g = 0.5 (`loss114c.own_losses(gfloor = 0.5)`).
- **Correction of WL114B's wording.** WL114B describes the floor as "the item's global target mean". The implemented floor is per **light**: g × the mean over that light's whole (N, D, C) table.
- **Zero cells remain supervised.** A cell zero in every bin keeps den = g · mean t[l] > 0. The minimum light-table mean over all items and depths is 0.139. Such a cell gets 1/100 of its original weight, and no cell is excluded.
- Patches at ≥ 10× the light mean keep 0.92–0.94 of their original weight.
- Targets and inference are unchanged.

**Structurally dark (SD) vs finite-sample zeros** (prep, before training).
- **SD:** a cell zero in the full-depth target for all 512 training point lights and in both scene-area-light oracle replicas.
  - 35.11 % of cells are SD.
  - 87 % of SD cells lie in 2,469 patches dark in every bin. All of them are the exterior (pside = +1) faces of floor, walls and paint: faces turned away from the room, whose lights are inside.
- **Light-dependent zeros:** 5.29 % of (light, cell) entries. These are not called SD.
- **Finite-sample zeros (FZ):** cells zero in the 2 × 128-spp validation target but positive in the 2 × 2,048-spp probes (validation items 0–3, 16 lights).
  - FZ is 6.0 % of the full-depth validation-zero cells.
  - They hold 6.1e-5 of the probe energy. SD cells positive in the probes hold 2.0e-7.
  - Valid probe counts do not prove a zero expectation; the SD label is the best available physical evidence, not proof.

**Recipe** (frozen).
- Primary: train102 verbatim plus the VDEN floor. That is ECRO v0 with 735,664 parameters, Adam eps 1e-8, peak lr 1e-3, warm-up 500, cosine to 1e-5, clip 10, 24,000 steps, final step, one item = 4 lights, same RNG and item order.
- Fallback: VLR, used only if any primary run were unstable. **It was not triggered.**

**Seeds** (declared before training).
- 10202: collapsed in WL114A and in WL114B V0.
- 10203: WL114A's successful full-depth arm.
- 10208: fresh, outside WL114B's grid.

**Arms.** A = D6 global target; B = full-depth global target (K* = 96). Within a pair the initial state is identical (hash-checked), and so are item order, budget, loss, optimiser and schedule.

## 3. Full-horizon stability (Stage B)

**Gate: recipe_STABLE = true, all 6 runs** satisfy S1–S4:
- finite;
- final validation whole rel L1 < 0.99;
- no validation ≥ 0.99 at step ≥ 4,000;
- no head with ≥ 50 % of outputs below 1e-6 after step 2,000.

Validation uses own-depth targets, so it measures training-objective fit, not physical fidelity. The validation targets are noisy: see the probes below.

| Run | Final val whole rel L1 | Min pred / target (step) | Train wall, pair (s) |
|---|---|---|---|
| D6 10202 | 0.1227 | 0.036 (77) | 7,883 |
| F 10202 | 0.1090 | 0.044 (75) | 7,883 |
| D6 10203 | 0.1237 | 0.031 (81) | 8,045 |
| F 10203 | 0.1098 | 0.043 (81) | 8,045 |
| D6 10208 | 0.1224 | 0.034 (76) | 10,374 |
| F 10208 | 0.1110 | 0.034 (76) | 10,374 |

**Observations.**
- **The early deep dip still occurs.** Prediction / target falls to 0.03–0.04 around step 75–81 in every run, as in WL114B. Under VDEN it recovers and no head dies.
- F 10203 has one transient validation rise at step 5,000 (≈ 0.22), which recovers by the next validation.
- Gradient clipping engaged at 0–0.2 % of logged steps. One D6 10202 spike reached a pre-clip norm of 505.
- **Loss share by target class**, mean over steps 0–1,000 → mean over steps 20,000–24,000:

  | Class | D6 | F |
  |---|---|---|
  | zero cells | 0.074–0.076 → 0.002 | 0.064–0.068 → 0.001 |
  | low-positive cells | 0.068 → 0.052–0.058 | 0.080 → 0.057–0.061 |
  | other positive cells | 0.86 → 0.94 | 0.85 → 0.94 |

**Training cost.** 7.3 h wall for the three pairs, within the 10 h budget. The GPU logger shows a mean utilisation of 99 %, shared with the other project's job.

## 4. Converged LR3 rendering (Stage C)

Setup:
- The source is the scene area light, never seen in training.
- GI = e2 + HIGH. Readouts are 2 × 512 spp, paired streams.
- Reference noise: Ref-65 LDR 0.0028, Ref-7 0.0025.

| Model | GI LDR RMSE vs Ref-65 | HDR bias vs Ref-65 | Learned vs own oracle (LDR RMSE) | vs Ref-7 | 4-spp operating point vs Ref-65 |
|---|---|---|---|---|---|
| full-depth oracle table | 0.01515 | — | — | — | 0.1172 |
| **F 10202** | **0.01570** | −1.9 % | 0.0028 | — | 0.1167 |
| **F 10203** | **0.01597** | −2.1 % | 0.0033 | — | 0.1168 |
| **F 10208** | **0.01574** | −1.9 % | 0.0031 | — | 0.1166 |
| WL114A B (original recipe, seed 10203; server re-render control) | 0.01573 | — | 0.0030 | — | 0.1166 |
| D6 oracle table | 0.0999 | — | — | 0.0145 | 0.1703 |
| D6 10202 / 10203 / 10208 | 0.1025 / 0.1022 / 0.1022 | — | 0.0035 / 0.0033 / 0.0033 | 0.0153 / 0.0152 / 0.0152 | 0.171 |
| local physical controls (96-event / D6) | 0.0141 (96-event) | — | — | 0.0140 (D6) | — |

- **Platform patch.** Without the 208-pixel platform patch every value changes by ≤ 5e-6. The patch is reported, not masked.
- **Regions** (rug, cushions, sofa, floor, walls, paint):
  - every full-depth arm is within a few percent of the full-depth oracle in every region;
  - every D6 arm carries the D6 truncation, about 4–9× the full-depth error;
  - see `living_room_3_gi_error_by_region_learned_arms_and_oracles.png`.
- **At 4 spp** the learned arms equal their oracles to within noise. Sampling noise dominates the operating point.

**H1-LR3 per pair (WL114A criteria verbatim): SUPPORTED for 10202, 10203 and 10208.**
- B / A RMSE = 0.15–0.16.
- |B bias| = 1.9–2.1 %.
- B learned error ≤ 1.5 × A's + 0.005.
- No arm collapsed.

**WL114C aggregate H1-LR3: SUPPORTED.**

**Reproduction of WL114A B: REPRODUCED (3 / 3 seeds).** Every B arm meets all three thresholds:
- GI LDR RMSE ≤ 0.0200 (0.0157–0.0160);
- |bias| ≤ 5 %;
- learned ≤ 0.0060 (0.0028–0.0033).

Seed-to-seed spread of the full-depth arms is 0.00027 LDR RMSE (1.7 %), below the Ref-65 noise.

## 5. Dark and low-radiance regions (Stage D)

Table level, 16 higher-precision probe lights (2 × 2,048 spp), own-depth probe targets. All quantities are absolute energy fractions of the total target energy unless stated.

| Model | SD leakage | FZ prediction (probe target 6.1e-5 F / 9.9e-5 D6) | Low-positive bias / rel L1 | Bright bias / rel L1 | Whole rel L1 (probe) | Pred / target |
|---|---|---|---|---|---|---|
| WL114A B | 6.4e-5 | 6.8e-5 | −2.2 % / 0.147 | −1.6 % / 0.043 | 0.0442 | 0.991 |
| F 10202 | 8.5e-5 | 8.9e-5 | −0.6 % / 0.187 | −1.4 % / 0.038 | 0.0419 | 0.993 |
| F 10203 | 1.0e-4 | 9.7e-5 | −1.0 % / **0.206** | −1.8 % / 0.041 | 0.0437 | 0.991 |
| F 10208 | 1.3e-4 | 9.0e-5 | −0.2 % / 0.199 | −1.9 % / 0.043 | 0.0458 | 0.991 |
| D6 10202 / 10203 / 10208 | 0.9–1.0e-4 | 1.3–1.4e-4 | +1.0 to +1.4 % / 0.24–0.25 | −1.9 to −2.6 % / 0.045–0.048 | 0.050–0.052 | 0.985–0.988 |

- **No systematic leakage.** Predicted energy in SD cells is ≤ 1.3e-4 of the total, against the D1 limit of 1 %. The largest single patch holds ≤ 4e-6, so there is no spatially localised leakage. The top patch lies in the paint region for every model.
- **Weak transport is not underestimated.** Low-positive bias is −0.2 to −1.0 % for the B arms, against −2.2 % for WL114A B.
- **The lowest positive decile is over-predicted.** It carries 0.005 % of the energy, and the over-prediction is 3.2–3.4× (WL114A B 2.1×). This is visible only in relative terms; in absolute terms it is negligible.
- **Per-cell error on low-positive cells is higher than WL114A B's:** 0.187–0.206 vs 0.147, +27–40 %.
  - This is the expected consequence of VDEN's lower weight on patches dimmer than ~0.5 × the light mean.
  - The comparison with WL114A B is descriptive. That checkpoint is a single original-recipe run on another stack, so this is not a controlled recipe comparison.
- **Regions and materials** (table level, B arms vs WL114A B):
  - rel L1 is between −0.005 and +0.012 in every region (rug, cushions, sofa, floor, walls, paint, other);
  - no material region degrades systematically;
  - energy is redistributed by < 1 % (pred / target 0.991–0.993).
- **Image level (D3).** Dark pixels are the lowest 10 % of Ref-65 GI luminance, 23,040 pixels.
  - Every arm's mean signed error vs its own oracle is −0.7 to −1.1 %, against a limit of 10 %.
  - Full-depth dark-pixel MAE vs Ref-65 is 0.00197–0.00198, equal to WL114A B's 0.00196; the limit is 1.25× plus 2 × readout noise.

**Dark-region acceptance.**

| Run | Result |
|---|---|
| D6 10202 / 10203 / 10208 | accepted |
| F 10202 | accepted |
| F 10208 (low-positive rel L1 0.199 vs limit 0.2035) | accepted |
| **F 10203** | **fails D2:** low-positive rel L1 0.2064 vs limit 1.25 × 0.1468 + 0.02 = 0.2035, a miss of 0.003 (1.5 %). D1, D3 and its D2 bias criterion pass. |

## 6. Stage E — decisions

| Question | Answer (measured scope) |
|---|---|
| 1. Does VDEN prevent collapse through the full horizon? | **Yes:** 6 / 6 runs stable over 24,000 steps on 3 seeds, including the historically collapsed seed 10202. The early dip still occurs and recovers. Three seeds do not estimate a guaranteed success probability. |
| 2. Does full-depth learning consistently improve rendering over matched D6? | **Yes, H1-LR3 SUPPORTED in all 3 pairs.** GI LDR RMSE vs Ref-65 is 0.0157–0.0160 vs 0.102. The improvement is carried by the target depth, since the D6 oracle is itself 0.0999. Learned approximation error is similar in both arms (0.0028–0.0035). |
| 3. Is WL114A's full-depth quality reproducible across seeds? | **Yes: REPRODUCED on 3 / 3 seeds** (0.0157 / 0.0160 / 0.0157 vs WL114A 0.0157; learned vs oracle 0.0028–0.0033 vs 0.0030). |
| 4. Does stabilisation introduce unacceptable physical or regional errors? | **No at the image level** (D3 passes everywhere; regions unchanged; no leakage). **At the table level**, per-cell error on low-positive cells rises, as the weighting predicts. It exceeds the frozen D2 limit by 1.5 % in one of three full-depth arms. |
| 5. Is the recipe eligible for owner-approved adoption on LR3? | **NOT ELIGIBLE** under the frozen rule. Blocker: dark-region acceptance D2 fails for F 10203. Eligibility is not adoption, and nothing is adopted. |

## 7. Report items

- **Full-horizon training stability:** SUPPORTED (6 / 6, 3 seeds, LR3, this recipe).
- **Stabilised loss adequacy:** CONDITIONAL. It stabilises training and preserves image-level dark fidelity, but it raises per-cell low-positive table error; frozen D2 misses in 1 / 3 full-depth arms.
- **Full-depth learned representation adequacy:** SUPPORTED on LR3 for the static scene-area-light evaluation. Learned arms track their oracle within 0.0028–0.0033 LDR RMSE, at a bias of −1.9 to −2.1 % vs Ref-65.
- **Matched D6 / full-depth comparison:** H1-LR3 SUPPORTED, 3 / 3 pairs.
- **Seed-to-seed reproducibility:** REPRODUCED. Full-depth spread is 1.7 % of RMSE.
- **Dark-region fidelity:** image level preserved. Table level: no leakage, no weak-transport underestimation, higher per-cell low-positive error. Frozen acceptance fails in one arm.
- **Remaining gaps:**
  - runtime cost of the learned path on LR3 was not measured here;
  - dynamic validation (geometry edits on LR3) is not run;
  - only one light source configuration is evaluated, the scene area light;
  - the higher-precision probes cover 16 lights;
  - VDEN vs the original recipe is not a controlled rendering comparison.

## 8. Unresolved questions

- Is the F 10203 D2 miss (0.003 above the limit) a seed effect, or a systematic cost of g = 0.5? All three B arms lie at 0.187–0.206, against a limit of 0.2035.
- Would a matched original-recipe checkpoint on the same stack differ in low-positive per-cell error? The only comparator is the single WL114A B, on another stack.
