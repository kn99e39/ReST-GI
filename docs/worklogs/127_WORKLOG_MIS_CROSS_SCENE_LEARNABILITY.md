# Worklog — WL127 MIS-based cross-scene learnability and training stability (2026-12-11 – )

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
