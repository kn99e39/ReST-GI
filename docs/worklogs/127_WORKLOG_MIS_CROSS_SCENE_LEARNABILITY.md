# Worklog — WL127 MIS-based cross-scene learnability and training stability (2026-12-11 – 2026-12-12)

`ecro_lr3_adapter` · LabServer69 (RTX 3090 24 GB, driver 550.54) · regular numbered batch

## Question

Can the unchanged pre-dielectric ECRO generator and the unchanged VDEN OWN objective learn a complex new scene stably when they are trained on statistically more reliable physical transport targets? Is any improvement attributable to Balance MIS rather than to the change of emitter distribution?

The causal comparison is A1 (area lights, Balance MIS targets) versus A0 (the identical area lights, NEE-only targets). Smooth NoGlass BMW27 is the primary development scene. LR3 is the established learnable control. Historical point-light runs (WL114C / WL118B–D) establish the prior failure mechanism. They are not a matched estimator control, so point-versus-area comparisons are descriptive.

Owner decisions recorded with this brief (living documents updated 2026-12-12; owner decisions, not results):
- Smooth NoGlass BMW27 is an accepted static native-fidelity development benchmark.
- Structural and dynamic fidelity take priority over isolated radiance-magnitude error.
- H1 and H2 are independent tracks.
- Object-local carriers, Adaptive Patch Assignment and incremental generator / global-state updates are future milestones.

## Sessions and provenance

- **2026-12-11, first session (not a Claude Code session on the owner's PC; its transcript is not available here).** It froze the experiment contract: [protocol](../../experiments/ecro_mis127/protocol.json), scene fixture, area estimator and qualification, commit `c17262c6`. A one-line execution fix to the PDF check followed (`24dd0fa9`: pass native scalar coordinates; the first attempt failed on a numpy scalar before any check ran, log preserved in `~/rest_mis127/attempts/numpy_scalar`). The qualification phase then ran on LabServer69 and passed for both scenes (15:19–15:21 KST, `~/rest_mis127/results`). The session also wrote the pilot, dataset, experiment, resume, and render code (15:22–15:25 KST). It left that code uncommitted and untested, and ran nothing further. The GPU stayed idle from 12-11 15:21 to 12-12.
- **2026-12-12, continuation (this worklog's author).** The owner asked for the work to be continued, or performed if it could not be. The frozen contract and the qualification evidence are kept as they are. The uncommitted code was reviewed against the protocol and the historical trainer, then completed, tested on a separate development root (`~/rest_mis127_dev`, non-evidence seeds), and frozen before any primary evidence (section "Implementation freeze").

## Frozen contract (c17262c6, summary)

- **Fixture.** The authenticated Smooth NoGlass BMW27 XML (`dc28384d…`) and the historical LR3 XML (`62583fb9…`) each keep their shapes, materials and patch geometry. Twenty immutable black two-triangle area panels (side 0.20 m) are appended to each.
  - **Placement.** Panels are placed with the historical free-volume sampler (seed 127202600 BMW27, 127202601 LR3). Each centre and corner has 0.15 m clearance, and panels keep 0.6 m from other panels and from the historic emitter centres. Each panel faces the scene AABB centre.
  - **Emission.** Radiance is 750 RGB, which gives a normal-axis intensity of 30, the historic point-light intensity. Exactly one panel emits per illumination, scaled by a white factor in [0.85, 1.15].
  - **Geometry state.** All panels are present for every item and split. They are part of visibility and of the geometry-conditioned state in both arms, even when dark. Each panel adds patches: BMW27 has 19,951 patches (19,882 original), LR3 has 8,131 (8,051 original). The original patch tables are unchanged.
- **Split.** Panels 0–11 are for training, 12–15 for development / validation and 16–19 are held out (rendering). This tests novel within-scene light response, not novel geometry.
- **Estimators (`area127.targets`).** The estimators use the WL118J probe event contract: event 1 is the table patch and owns no light, event 2 is Single Flight and events 3–96 are Global. Each estimator is conditional on the active panel.
  - **NEE (A0).** Light sampling only.
  - **Balance MIS (A1).** The same NEE sample is weighted by the balance heuristic. The BSDF sample already drawn at the same vertex is added when it hits the active panel, with the complementary weight. Delta / null lobes and back-facing directions are excluded as in production.
  - **BSDF-only.** Used only for expectation checks.
  - **Sampling.** The A0 and A1 banks of the same (item, light) share one seed, so they have identical probe rays and accepted counts.
- **Source encoding (`area127.source`).** This is the inherited cosine / solid-angle source-bin measure at the fixed patch source points. Each point uses 128 independent emitter draws, sampled independently of the targets.
- **Training recipe.** The recipe is `train118c` BASE OWN with k = 1: three unit-weight terms, g = 0.5, Adam 1e-3, 500-step warm-up, and a cosine schedule to 1e-5 over the full 24,000-step horizon. Probes keep this horizon. Gradient clip is 10, and the model has 735,664 parameters. Seeds are 10202 and 10203. The probe has 12 training items × 4 lights × 64 proposals per arm and scene, and 4 development items with two independent 512-proposal MIS halves per light. Validation runs every 500 steps. A run stops dead when prediction / target < 0.05 for 1,000 consecutive steps.
- **Continuation gate (frozen).** Each BMW27 A1 seed must:
  - finish 3,000 steps;
  - reach independent whole relative L1 < 0.95, below the arithmetic per-slot average training field;
  - keep prediction / target in [0.1, 2.0];
  - improve by ≥ 0.02 from step 2,000 to 3,000;
  - end with a last 500-step mean loss ≤ 1.25 × its best 500-step mean.

  Both LR3 A1 seeds must meet the same gate, and each must lie within 0.05 relative L1 of its matched A0 seed when that A0 seed is viable. A pass continues to 128 train / 16 validation items and 24,000 steps. An A0 seed that hit the prospective dead stop is not continued.
- **Render.** Every full model that completes 24,000 steps is rendered under held-out panels 16–19. The comparison uses the unchanged native `frame9`, an independent camera Balance MIS reference, and a matching new MIS oracle.

## Qualification (executed 2026-12-11, `~/rest_mis127/results`)

| Check | BMW27 | LR3 |
|---|---|---|
| Historical trainer / loss / model / WL118D sources equal to the WL118D archive | yes | yes |
| WL118D generator authentication re-read (regenerated vs stored half 0, rel L1 f2 / fhF) | 1.2e-6 / 2.5e-6 | 1.1e-4 / 7.6e-4 |
| Point-light route: requested `mis` maps to historic NEE; 512 slots bitwise equal (P1 ≡ P0) | yes | yes |
| Area PDF Jacobian (solid angle vs dist² / (A cos)), max rel | 3.4e-7 | 1.3e-6 |
| Source encoding 128 vs 1,024 draws on 512 patches: rel L1 / energy ratio | 0.0124 / 0.9975 | 0.0092 / 0.9999 |
| Exact source linearity in emission (targets and source, bitwise) | yes | yes |
| Event / strategy contribution closure | 4.2e-8 | 3.1e-8 |
| Matched NEE / MIS accepted counts; BSDF-hit strategy active only in MIS | yes | yes |

Environment: Mitsuba 3.8.0 / Dr.Jit 1.3.1 `cuda_ad_rgb`, torch 2.3.1+cu121, python from `~/NeuralShaderDemo/external/8dna26/.venv`. Derived fixture XML: BMW27 `b4009211…`, LR3 `ce169caf…`.

**Point-light applicability (measured, focused check).** A point emitter is a delta distribution. A BSDF sample cannot hit it, so the BSDF-hit strategy contributes nothing and the balance weight of the NEE sample is 1. The point-light path through the MIS code is therefore the historical NEE estimator. This was checked bitwise on 512 slots. P1 is omitted as a redundant full training arm. Any point-light variance reduction would need a different mechanism and is a separate research question, not addressed here.

## Implementation freeze (2026-12-12, before any primary evidence)

The 12-11 session left code that was never run. It was reviewed against the protocol, the historical trainer and the evaluator, partly by an independent review subagent that found 4 major and 9 minor defects and no blocker. It was then corrected and tested on the development root. Nothing below changes an estimator, a sample, a seed of an evidence stream, a budget, a split, the recipe or a frozen threshold.

- **Render panels.** The render now uses the protocol's held-out panels 16–19; the draft rendered only 16 and 17. It reports:
  - native approximation (oracle vs physical);
  - generator error (learned vs oracle);
  - their total, for HIGH and the full frame at 1×1 / 4×4 / 16×16;
  - Single / Global / whole table error against the oracle;
  - the readout and factor-apply cost.

  Cached tables and metrics are keyed by checkpoint SHA-256.
- **Rendering order.** Rendering starts only after both training queues end, one scene at a time, so its cost timings are uncontended.
- **Bank production.** Dataset banks come from a process pool of 6 workers. Each bank is a deterministic function of its seed. On a 64-proposal BMW27 whole-table bank the GPU was mostly idle: host tracing and accumulation are the bottleneck. Probe and full datasets share one bank directory, since the first 12 full items are the probe items with the same seeds.
- **Item storage.** Training and validation items are written uncompressed (the historical `gen114a` format). The trainer reads one item per step, so compressed items would add decompression to every step.
- **Checkpoint persistence (`train_resume127`).** Persistence-only text replacements of `train118c`:
  - a resume drops a trailing `steps.jsonl` record cut off by a hard kill;
  - resuming from the final checkpoint writes the result without a step;
  - `model.pt` and `result.json` are written atomically.
- **Orchestrator safeguards.**
  - The gate and decision files are NaN-safe; a non-finite run fails every clause.
  - An evaluation file that cannot be parsed is recomputed.
  - A per-job lock is inherited by the trainer, so a restarted chain cannot start a second writer of a live run.
- **LR3 non-regression, "viable A0" (undefined in the protocol; fixed here before evidence).** A viable A0 seed has completed all 3,000 steps, has finite independent whole metrics, and has independent prediction / target in [0.1, 2.0]. It must be alive but need not be improving. If an LR3 seed's matched A0 is not viable, the 0.05 comparison is not applicable for that seed and is recorded as such. LR3 A1 must still pass its own gate.
- **Full continuation.** It skips an A0 *seed* whose probe hit the prospective dead stop, decided per seed.
- **Pilot physical check.**
  - 8 independent replicas per estimator instead of 4, so the SE has 7 degrees of freedom.
  - Per-replica proposal and strategy accounting is kept.
  - BSDF-only enters the decision only where its own relative SE ≤ 0.12, the protocol's "where precision allows". Otherwise it is reported as unresolved.
  - Concentration statistics are computed on each estimator's replicas, not only on the reference.
- **Closure assert.** The 2e-6 closure assert in `area127` uses float32 device sums. Measured closures are 1e-9 to 4e-8, so the frozen file is unchanged.

### Focused tests (`test127.py`, development root `~/rest_mis127_dev`, dev seeds = frozen + 700,000,000)

All pass (2026-12-12, LabServer69):

- **Full-scale banks (uncontended).** A 64-proposal whole-table bank takes 16.0 s (NEE) and 16.0 s (MIS) on BMW27 (19,951 × 64 slots), and 3.8 / 3.7 s on LR3 (8,131 × 64). A 512-proposal MIS bank takes 128 s on BMW27 and 29 s on LR3. Closure is 1e-9 to 1e-8. Accepted counts of the paired NEE / MIS banks are equal.
- **Reduced dataset through the unchanged `dataset127` code.** The arms share `s`, counts, emitters and `K_star`; their Global targets differ; shapes are (4, N, 64, 3) float32.
- **Trainer.** Init SHA-256 and item order are identical across arms. Resume equivalence was checked three ways: 20 + 20 steps against 40 continuous, resume after a `steps.jsonl` record cut mid-write, and resume from the final checkpoint. In all three the parameters are bitwise equal (max abs diff 0) and the validation history is continuous.
- **Independent evaluation.** Two `eval118d` runs give identical numbers.
- **Synthetic gate.** Eight cases give the predicted outcomes: all-pass, insufficient 2,000 → 3,000 progress, 0.94 below both 0.95 and the average field, energy ratio 2.5, last loss block 2× its best, LR3 regression by 0.06, LR3 A0 dead (comparison not applicable, A0 seed dropped from the full plan), and non-finite. The NaN-safe save works, the per-job lock refuses a second holder, and log trimming drops a cut last line and rejects a cut line elsewhere.
- **Pilot code paths at small budgets.** Expectation check, accounting, the OWN γ* / loss(1) / loss(0) diagnostics and the concentration statistics all run. In the BSDF-hit strategy accounting, MIS > 0 and NEE = 0.
- **Render code path at 64 × 36.** The LOW (e1 + e2) of the learned and oracle readouts agrees to ≤ 1e-5 relative (float32 accumulation order; 2e-7 absolute).
- **Trainer cost on uncompressed items (40 steps, every step logged).** BMW27 takes 0.53 s / step with a peak of 12.8 GB; LR3 takes 0.22 s / step with a peak of 4.5 GB. With the draft's compressed items the figures were 0.82 / 0.38 s. Six concurrent BMW27 bank workers peak at 16.3 GB.
- **Initial scale.** At k = 1 the initial BMW27 prediction is ≈ 60× the development target. LR3 is 0.77×. This is consistent with WL118B, which recorded 157× on the historical point-light BMW27.

## Evidence run (2026-12-12, LabServer69, `~/rest_mis127`)

The frozen chain (`chain69.sh all`) was launched at 18:24 KST from the deployed copy of `6e0ad0be`. All 11 frozen files matched the commit's blob hashes (`~/rest_mis127/FREEZE_6e0ad0be.sha256`). Progress log:

```
18:24:00 PILOT_START bmw
18:42:26 PILOT_DONE bmw passed=False
18:42:26 PILOT_START lr3
18:46:41 PILOT_DONE lr3 passed=True
18:46:41 DECISION TRAINING_INELIGIBLE
```

`decision.json`: `{"stage": "qualification", "outcome": "TRAINING_INELIGIBLE", "tests": {"bmw": "target precision"}}`.

- **Frozen rule.** The protocol's quality gate caps reference noise at 0.35 whole-table split-half L1 for the qualification of predictor precision. The training probes are informative only if physical correctness passes and predictor precision is sufficient. The brief lists "independent target precision is insufficient for attribution" as a stop condition. The orchestrator encodes this as: every scene's pilot must pass the physical check and have whole split-half L1 ≤ 0.35 on both pilot panels, otherwise TRAINING_INELIGIBLE.
- **Not run.** Probe datasets, probe training, the continuation gate, full datasets, full training and the held-out render did not run. No training item, checkpoint or learned rendering exists.
- **Shared GPU.** Another project's jobs (same account, not ReST-GI) used the same RTX 3090 during both pilots. Device memory during the pilot window was 6.0 GB on average and 7.1 GB at most, both jobs included. The pilot process held 1.7–2.6 GB, and mean device utilisation was 9 %. Bank timings are therefore not uncontended: the 64-proposal BMW27 banks took 16.3–18.0 s, against 16.0 s in the uncontended development measurement.

### Estimator correctness: physical integral (panel 0, 2,048 fixed slots, 8 replicas × 1,024 proposals per estimator)

| Scene | Estimator vs Balance MIS | Mean ratio (whole / Single / Global) | z (whole / Single / Global) | Within 5 SE + 3 % | Resolved |
|---|---|---|---|---|---|
| BMW27 | native scene mixture | 0.966 / 0.997 / 0.794 | 0.71 / 0.06 / 1.80 | yes | yes |
| BMW27 | NEE | 0.962 / 0.993 / 0.786 | 0.35 / 0.05 / 2.38 | yes | yes |
| BMW27 | BSDF only | 1.029 / 1.041 / 0.959 | 0.25 / 0.37 / 0.19 | yes | yes |
| LR3 | native scene mixture | 0.998 / 0.996 / 0.999 | 1.25 / 0.94 / 0.65 | yes | yes |
| LR3 | NEE | 0.999 / 0.999 / 1.000 | 1.17 / 0.85 / 0.57 | yes | yes |
| LR3 | BSDF only | 1.008 / 0.951 / 1.028 | 0.45 / 1.85 / 1.62 | yes | yes |

The Balance MIS relative SE (whole / Single / Global) is 0.022 / 0.026 / 0.085 on BMW27 and 4.4e-4 / 1.1e-3 / 5.1e-4 on LR3, so both meet the ≤ 0.12 precision requirement. **Both scenes PASS.**

On BMW27, the replicas are heavy-tailed, so the frozen allowance is wide: it is 27–68 % of the MIS mean for whole / Single, and 48–110 % for Global. The check therefore excludes only large expectation differences there. Both light-sampling estimators (native mixture, NEE) give a Global mean of 0.79 × the MIS mean (z 1.8 and 2.4). BSDF-only gives 0.96.

### Predictor precision (the deciding statistic)

The predictor is two independent 512-proposal Balance MIS whole tables of the same pilot light. The statistic is their relative L1, Σ|A − B| / Σ|B|.

| Scene | Panel | Whole | Single Flight | Global | Rule (whole ≤ 0.35) |
|---|---|---|---|---|---|
| BMW27 | 0 | **0.616** | 0.632 | 0.802 | fail |
| BMW27 | 5 | **0.397** | 0.395 | 0.650 | fail |
| LR3 | 0 | 0.068 | 0.088 | 0.081 | pass |
| LR3 | 5 | 0.066 | 0.088 | 0.079 | pass |

Every BMW27 component is above the cap, so all BMW27 attribution statistics that use this predictor are labelled unresolved.

### Target reliability at the training budget (64 proposals per slot)

The A0 and A1 replicas of one bank share the seed, the probe rays and the accepted counts. Accepted samples per bank are 78.35 M on BMW27 and 32.80 M on LR3. Closure is ≤ 2.2e-8 everywhere. Below, "variance norm" is the per-slot variance over the 4 replicas, summed and divided by the squared energy of the pooled predictor. With 4 heavy-tailed replicas it is itself an uncertain estimate.

| Scene | Panel | Component | Replica L1 NEE / MIS | Variance norm NEE / MIS | Zero slots (64; predictor) | Top-0.1 % slot share NEE / MIS (predictor) |
|---|---|---|---|---|---|---|
| BMW27 | 0 | whole | 0.998 / 1.046 | 17.6 / 1.63 | 0.551; 0.297 | 0.41 / 0.43 (0.30) |
| BMW27 | 0 | Single | 1.009 / 1.069 | 24.2 / 2.08 | 0.743; 0.561 | 0.42 / 0.44 (0.31) |
| BMW27 | 0 | Global | 1.234 / 1.236 | 10.9 / 2.03 | 0.594; 0.328 | 0.62 / 0.62 (0.49) |
| BMW27 | 5 | whole | 0.708 / 0.708 | 15.5 / 4.73 | 0.379; 0.179 | 0.24 / 0.24 (0.18) |
| BMW27 | 5 | Single | 0.699 / 0.704 | 19.1 / 5.27 | 0.625; 0.404 | 0.25 / 0.25 (0.18) |
| BMW27 | 5 | Global | 1.116 / 1.075 | 14.1 / 9.44 | 0.438; 0.210 | 0.34 / 0.34 (0.26) |
| LR3 | 0 | whole | 0.193 / 0.193 | 0.026 / 0.026 | 0.410; 0.380 | 0.007 / 0.007 (0.006) |
| LR3 | 5 | whole | 0.189 / 0.189 | 0.024 / 0.024 | 0.412; 0.381 | 0.006 / 0.006 (0.005) |

- **Extreme sample share.** The largest single-sample contribution divided by the whole-table total, on BMW27:
  - panel 0: NEE 2.0e-2 – 8.7e-2, MIS 3.0e-3 – 5.6e-3;
  - panel 5: NEE 3.5e-3 – 3.2e-2, MIS 4.7e-3 – 1.6e-2.

  On LR3 both arms are 1e-5 – 5e-5.
- **Energy relative to the predictor.** On BMW27 panel 0, NEE gives 0.909 – 1.008 and MIS 0.983 – 1.026. On panel 5, NEE gives 0.965 – 1.065 and MIS 0.980 – 1.045. On LR3 both arms give 0.999 – 1.001.
- **MIS strategy accounting.** The BSDF-hit strategy carries this share of the MIS replica total:
  - BMW27 panel 0: 18.3 – 21.2 %;
  - BMW27 panel 5: 3.7 – 6.5 %;
  - LR3: 0.07 – 0.09 %.

  On LR3 every arm statistic agrees to three digits.
- **Comparison with WL118D (descriptive; point lights, 16 development lights).** The WL118D design is not matched to this one. There, the BMW27 rel L1 of two independent estimates was 0.838 at 64 spp and 0.442 at 1,024 spp, and two 4,096-spp halves gave 0.24 – 0.30. LR3 gave 0.219 and 0.059.

### OWN scale diagnostics (pooled 2 × 512 MIS predictor against each 64-proposal target; range over 2 panels × 4 replicas)

| Scene | Arm | γ* (OWN) | loss(1) / loss(0) (OWN) | Component γ* whole / Single / Global | γ* (independent denominator) | loss(1) / loss(0) (independent denominator) |
|---|---|---|---|---|---|---|
| BMW27 | NEE | 0.059 – 0.071 | 9.5 – 12.7 | 0.062–0.073 / 0.055–0.069 / 0.027–0.066 | 0.59 – 1.61 | 0.95 – 1.00 |
| BMW27 | MIS | 0.059 – 0.079 | 8.8 – 11.3 | 0.062–0.082 / 0.055–0.077 / 0.029–0.066 | 0.71 – 0.86 | 0.96 – 1.00 |
| LR3 | NEE | 0.995 – 0.997 | 0.047 – 0.052 | 0.994–0.997 | 0.996 – 0.998 | 0.047 – 0.052 |
| LR3 | MIS | 0.995 – 0.997 | 0.047 – 0.051 | 0.994–0.997 | 0.996 – 0.998 | 0.047 – 0.052 |

The BMW27 rows are measured but unresolved for attribution, because the predictor is above the precision cap. For comparison, WL118D (point lights, not matched) reported OWN γ* 0.011 / 0.047 and loss(1) / loss(0) 84 / 18 at 64 / 1,024 spp on BMW27.

### Cost (pilot banks; contended GPU, see above)

| Scene | 64-proposal bank NEE / MIS (s) | 512-proposal MIS bank (s) | Pilot wall time |
|---|---|---|---|
| BMW27 (19,951 × 64 slots) | 16.3 – 17.9 / 17.1 – 18.0 | 134.8 – 144.3 | 18.4 min (physical check 3 min) |
| LR3 (8,131 × 64 slots) | 3.5 – 4.1 / 3.9 – 4.7 | 31.0 – 31.2 | 4.3 min |

The four pilot bank folders occupy about 440 MB on disk. Training time, checkpoint storage, inference overhead and the full dataset cost were not measured, because no training ran.

### Camera readouts of the pilot tables (post hoc visualisation, 2026-12-12; no decision reads them)

These readouts were written after the decision to give the reviewer images.
- **Scripts.** `viz127.py` and `viz69.sh` run on LabServer69 at 18:49–19:12 KST, after a one-readout timing probe.
- **What was rendered.** For every scene, pilot panel and camera (BMW27 views 0 / 2 / 3, LR3 sensor 0):
  - the WL118K physical camera Balance MIS reference, two 512-spp halves;
  - the native `frame9` readout (640 × 360, 512 spp, common camera samples) of the stored pilot banks: the pooled predictor, each half, and the first NEE and MIS 64-proposal replicas, each as its Single Flight and its Global table.
- **Inputs.** The frozen `render127.physical` / `render127.frame` functions are imported unchanged. No bank is generated or changed, and the seeds are disjoint from evidence.

| Scene / panel / view | Predictor half A vs B, higher order, 4 × 4 L1 | Physical half A vs B, higher order, 4 × 4 L1 | Predictor readout / physical, higher order |
|---|---|---|---|
| BMW27 0 / 0 | 0.357 | 1.122 | 0.740 |
| BMW27 0 / 2 | 0.277 | 1.562 | 0.978 |
| BMW27 0 / 3 | 0.121 | 0.569 | 0.782 |
| BMW27 5 / 0 | 0.113 | 0.586 | 0.840 |
| BMW27 5 / 2 | 0.431 | 1.364 | 0.790 |
| BMW27 5 / 3 | 0.440 | 1.041 | 1.460 |
| LR3 0 / 0 | 0.005 | 0.064 | 0.979 |
| LR3 5 / 0 | 0.004 | 0.060 | 0.974 |

- **Physical reference on BMW27.** The higher-order term is imprecise at this budget: its two 512-spp halves differ by 0.57–1.56 at 4 × 4 blocks. The predictor-to-physical ratio (0.74–1.46) is therefore descriptive and not a resolved fidelity measurement.
- **Predictor in camera space.** The predictor's camera-space split-half difference is 0.11–0.44 on BMW27, against 0.004–0.005 on LR3.
- **Error maps.** Across every map of this worklog they share one logarithmic absolute scale, with M = 0.437.
- **Visual contrast between the arms.** The 64-proposal NEE and MIS readouts look alike; the NEE readout differs from the predictor somewhat more on the glossy floor reflection in BMW27 view 0.


## Final report

### Implementation Fact

- **Estimator and pipeline changes.** Only the training-target estimator changed. `area127.targets` adds a conditional Balance MIS arm and a matched NEE arm for black area panels, under the WL118J probe event contract (Single Flight = event 2, Global = events 3–96). The arms share seeds, rays and accepted counts. Source encoding (`area127.source`) uses the inherited cosine / solid-angle bin measure with 128 emitter draws per point.
- **Preserved contracts.** The pre-dielectric ECRO generator (735,664 parameters), the VDEN OWN objective (`train118c` BASE OWN, k = 1), the recipe, capacity, patch and angular resolution and the native `frame9` readout are unchanged. No PRD, loss change, clipping, emitter tuning or seed selection was made. The training code was frozen and tested, but it never ran on evidence.
- **Point-light applicability.** A point emitter is a delta light, so Balance MIS reduces to NEE. P1 ≡ P0 bitwise on 512 slots in both scenes, and P1 was omitted.
- **Area-light construction.** Twenty fixed panels per scene (0.2 m, radiance 750, one active per illumination) are part of the geometry in every arm. Split: 0–11 train, 12–15 validation, 16–19 held out. Source encoding 128 vs 1,024 draws: rel L1 0.012 / 0.009; PDF Jacobian ≤ 1.3e-6; linearity is exact.

### Measurement

- **Target variance and reliability.**
  - Both scenes pass the physical integral check.
  - The BMW27 Balance MIS predictor (2 × 512 proposals) has whole-table split-half L1 0.616 / 0.397. That is above the frozen 0.35 cap, so the decision is TRAINING_INELIGIBLE. LR3 has 0.068 / 0.066.
  - At 64 proposals on BMW27, MIS lowers the variance norm against NEE: 10.8× / 3.3× on whole tables, 11.6× / 3.6× on Single Flight, 5.4× / 1.5× on Global (panel 0 / panel 5).
  - On panel 0, MIS lowers the extreme single-sample share by about 10×; on panel 5 the ranges overlap.
  - The replica L1 (0.998 vs 1.046; 0.708 vs 0.708), the zero-slot fraction (0.551; 0.379, identical in both arms) and the top-0.1 % slot share are unchanged.
  - On LR3 the arms are indistinguishable: the BSDF-hit share is below 0.1 %.
- **OWN scale bias.** On BMW27, γ* is 0.059–0.071 (NEE) and 0.059–0.079 (MIS), and loss(1) / loss(0) is 9.5–12.7 and 8.8–11.3. With the predictor's own denominator, γ* is 0.59–1.61 / 0.71–0.86 and the loss ratio is 0.95–1.00. These BMW27 values are unresolved, because the predictor is above the cap. On LR3, γ* is 0.995–0.997 and the loss ratio 0.05 in both arms.
- **Matched training trajectories, independent validation, seed consistency, rendering fidelity.** Not measured: the frozen rule stopped the batch before training.
- **Economics.** On a contended GPU, a BMW27 64-proposal bank takes 16–18 s and a 512-proposal MIS bank 135–144 s. LR3 banks take 3.5–4.7 s and 31 s. Measured by panel-mean bank time, MIS adds 2–5 % over NEE on BMW27 and 8–12 % on LR3. Training cost, storage and inference overhead were not measured.

### Observation

- **No training, so no learning behaviour.** No collapse, recovery, saturation or learning behaviour was observed, because no model was trained.
- **BMW27 64-proposal targets.**
  - More than half of the slots are zero on panel 0 (0.551), against 0.297 for the predictor.
  - The top 0.1 % of slots carry 41–43 % of the energy, against 30 % for the predictor.
  - MIS changes neither number.
- **Physical check, Global component.** Both light-sampling estimators give 0.79 × the Balance MIS mean on BMW27 Global. This is inside the wide frozen allowance (z 1.8 / 2.4).
- **Camera readouts (post hoc).** See the camera-readout section above.
- **Structural artifacts of learned rendering.** None observed; no learned rendering exists.

### Interpretation

- **MIS and training stability.** Not determined. The batch did not reach training.
  - At the estimator level on BMW27, MIS removes much of the second-moment and extreme-sample variance at a matched proposal budget. It does not change the L1-scale noise, the zero support or the slot concentration of the 64-proposal targets.
  - These are the properties WL118C / WL118D linked to the OWN collapse: heavy-tailed targets, with the OWN denominator taken from the same noisy sample. On that reading, the measured target changes do not remove the condition that WL118C attributed the collapse to.
  - The OWN diagnostics in both arms point the same way (γ* ≈ 0.06–0.08), but by protocol they are unresolved.
- **Changed emitter distribution alone.** Not determined. A0 was not trained.
  - The area-panel BMW27 targets remain heavy-tailed under NEE: replica L1 0.71–1.00 at 64 proposals, against 0.84 for the WL118D point lights. Point and area are not matched, so this comparison is descriptive.
- **Whether stabilisation translates into learnability.** Not determined.
- **Where the remaining limitation sits.** The limiting interface measured here is target estimation: the precision of the independent predictor on BMW27 at 1,024 proposals per slot. Optimisation, source encoding and generator capacity were not reached. Source encoding passed its qualification.

### Unresolved Question

- **Evidence gap that prevents an architecture decision.** No independent BMW27 predictor met the frozen precision cap under the area-panel fixture. At 2 × 512 Balance MIS proposals per slot, the whole-table split-half L1 is 0.40–0.62. Two things therefore remain open:
  1. OWN scale bias cannot be separated from predictor noise.
  2. No matched A0 / A1 training evidence exists.
- **Predictor budget.** The proposal budget at which this BMW27 fixture meets 0.35 is unmeasured. WL118D's point-light 4,096-spp halves gave 0.24–0.30, which is descriptive and not matched.
- **Physical check sensitivity on BMW27 Global.** The NEE / native-mixture Global means are 0.79 × MIS, inside an allowance of 48–60 % of the mean. Expectation differences smaller than the allowance are not excluded there.
- **Point lights.** Balance MIS gives no point-light variance reduction (P1 ≡ P0). Any point-light improvement is unsupported and would need a different mechanism.
- **Not yet established.** Effect of the area-emitter distribution on learnability, LR3 behaviour in training under area panels, generalisation to held-out panels, and dynamic-edit behaviour.

### Architecture Verdict

- **Is the unchanged ECRO / OWN architecture trainable on BMW27 under qualified MIS supervision?** Not measured. MIS supervision did not qualify on BMW27 (target precision), and by the frozen rule training was ineligible.
- **Is MIS sufficient to justify a new training baseline?** Not established.
  - The estimator is physically consistent in both scenes.
  - At the training budget on BMW27, it reduces second-moment variance but not the L1 noise, zero support or concentration of the targets.
  - There is no learnability evidence.
  - MIS stays an experimental estimator; it is not canonical and not adopted.
- **Is additional optimisation or architecture work necessary?** This batch does not determine it.

Under the brief's completion condition, this is an **unresolved outcome at the qualification gate**. The exact gap is stated under Unresolved Question. This is not an architecture falsification; a noise-confounded stop is not evidence against the architecture. No successor is authorised.

### Reproducibility

- **Commits.**
  - Protocol `c17262c6`; qualification fix `24dd0fa9`; implementation freeze `6e0ad0be`. All on `ecro_lr3_adapter`, not pushed.
  - The post hoc visualisation and package scripts (`viz127.py`, `viz69.sh`, `package127.py`) were written after the decision. They are committed with this close-out and read no decision input.
- **Environment.** LabServer69 RTX 3090 24 GB, driver 550.54. Mitsuba 3.8.0 / Dr.Jit 1.3.1 `cuda_ad_rgb`, torch 2.3.1+cu121, python `~/NeuralShaderDemo/external/8dna26/.venv`, `RT117_MI_DIR=~/rest_dyn101/external/mi_3.8.0`.
- **Seeds.**
  - Physical check: slots `default_rng(127706 + lr3)`, replicas `1277100000 + 100·estimator + replica + 10000·lr3`.
  - Pilot banks: `1278000000 + 100000·lr3 + 1000·panel + r`, references `+100 + r`.
  - Visualisation: `1297700000 + 10000·lr3 + 100·panel + 10·view` (disjoint from evidence).
- **Commands.**
  - `bash ~/rest_mis127/repo/experiments/ecro_mis127/chain69.sh all` (evidence).
  - `viz69.sh probe` and `viz69.sh all` (post hoc readouts).
  - Locally: `PYTHONUTF8=1 external/8dna26/.venv-cu128/Scripts/python.exe experiments/ecro_mis127/package127.py`.
- **Artifacts.**
  - LabServer69 `~/rest_mis127/results`: qualification, `bmw|lr3/pilot.json`, `physical_integral.json`, pilot banks, `decision.json`, `progress.log`, logs.
  - LabServer69 `~/rest_mis127/viz` (camera readouts).
  - Local gitignored copy `results/mis127`.
  - Reviewer package `evaluation/127/` (index.html, index.pdf, manifest.json).
  - No datasets or checkpoints were produced.
