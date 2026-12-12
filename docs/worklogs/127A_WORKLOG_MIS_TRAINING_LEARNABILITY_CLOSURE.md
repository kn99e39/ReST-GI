# Worklog — WL127A MIS training learnability qualification closure (2026-12-12 – )

`ecro_lr3_adapter` · vislab70 (RTX 3090, host GPU 0; RTX 3080 Ti, host GPU 1, by the sharing rule) in the `run70a.sh` container · suffix continuation of WL127

## Question

With an independently qualified evaluation predictor and the original 64-proposal training budget, does Balance MIS enable the unchanged ECRO generator and VDEN OWN objective to learn BMW27 more stably and meaningfully than matched NEE supervision?

This is a suffix batch. It closes WL127's evidence gap and opens no new hypothesis or mechanism. Only the precision of the independent evaluation predictor changes. The training targets stay at 64 proposals per slot.

## Why WL127 was unresolved

WL127 stopped at its frozen qualification gate with TRAINING_INELIGIBLE (see [WL127](127_WORKLOG_MIS_CROSS_SCENE_LEARNABILITY.md)). That verdict is preserved; WL127A does not reinterpret it as a training failure.

- **What failed.** The BMW27 independent predictor (two 512-proposal Balance MIS halves) had a whole-table split-half relative L1 of 0.616 (panel 0) and 0.397 (panel 5), above the 0.35 cap. LR3 had 0.068 / 0.066.
- **What was not run.** No dataset, training run or rendering exists.
- **What is unresolved.** The BMW27 OWN diagnostics (γ* 0.059–0.079 in both arms) cannot be separated from predictor noise.

## Sessions and provenance

- **2026-12-12, this session.**
  - The owner placed the batch on vislab70 ("70번"). The brief named LabServer69.
  - The owner first asked for the RTX 3080 Ti (GPU 1). The unchanged BMW27 trainer peaks at 12.8 GB of allocated memory (WL127 development measurement), so it does not fit in 12 GB.
  - Asked about this, the owner chose the RTX 3090 (GPU 0) and asked that its usage times be agreed with the VisModeling session, which shares the server.
- **Copy and environment.** The vislab70 copy of WL127 and its environment were set up and verified earlier the same day (commit `373b7836`):
  - Host CentOS 7 (glibc 2.17) cannot load Dr.Jit 1.3.1. Jobs therefore run in a detached Ubuntu 22.04 container with only host GPU 0 and the same interpreter, Mitsuba / Dr.Jit install, code and data as LabServer69.
  - The LR3 evidence banks regenerate bitwise. The BMW27 banks agree to rel L1 ≤ 5e-6 (BMW27 is not bitwise across machines).
- **GPU coordination (agreed with the VisModeling session, 2026-12-12).**
  - Phase A (evaluation predictor and diagnostics) runs in the window before their Stage L training starts.
  - Phases B and C (datasets, training, render) need the 3090 almost exclusively (BMW27 trainer ~13–14 GB plus LR3 ~5 GB). They start only on an explicit release, after the owner sets the priority between the two batches.
  - These holds are scheduling only; no rule depends on them.
- **GPU sharing rule (owner, 2026-12-12, after the first agreement).**
  - Whichever project is on the 3090, the other uses the 3080 Ti where it can.
  - A project that needs the 3090 asks, and the other moves to the 3080 Ti where it can.
  - The VisModeling session acknowledged the rule. Their WL123 needs the 3090 no earlier than about 00:30 KST on 2026-12-13. They will announce Stage 0 and Stage L beforehand, and their 3080 Ti work is expected to stay at or below ~4 GB.
  - For WL127A:
    - Phase A fits on either GPU and can move between them by a stop and relaunch, because every stage skips existing atomic outputs.
    - The BMW27 trainer (phases B and C) does not fit in 12 GB.
    - The launcher became `run70a.sh GPU …`, and the host GPU of every launch is logged.

## Frozen design (summary of `experiments/ecro_mis127a/protocol127a.json`)

**Unchanged.** Every WL127 contract except the evaluation predictor budget:
- fixtures, estimators, decomposition;
- generator, recipe, seeds, item order;
- the 64-proposal training targets and their frozen seeds;
- dead stop, continuation gate, full plan and the render code.

The frozen `ecro_mis127` files are imported unchanged. Their SHA-256 hashes are checked against `FREEZE_6e0ad0be.sha256` before any stage runs.

**Evaluation predictor ladder.**
- **Halves.** A predictor half is the accepted-count-weighted pool of 512-proposal-per-slot Balance MIS whole-table chunks: f = Σ f_c n_c / Σ n_c per slot, where f_c is the stored conditional mean over accepted samples and n_c the accepted count.
- **Tiers.** 512 / 2,048 / 4,096 proposals per slot per half, which is 1 / 4 / 8 chunks. 4,096 is the frozen maximum.
- **Seeds.**
  - Chunk 0 of a pilot panel is the WL127 pilot half, read-only.
  - Chunk 0 of a validation panel is the frozen dataset127 validation bank.
  - Chunks 1–7 use the new block 1274000000 + 100000·lr3 + 1000·panel + 100·half + chunk.

  Halves are disjoint, and no predictor seed equals a training, pilot, physical, source, render or development seed.
- **Panels.**
  - BMW27: pilot panels 0, 5 and validation panels 12–15 all go to 4,096. The design is fixed, with no early stop, and every tier is reported.
  - LR3: pilot panels reuse the qualified WL127 halves. Validation panels 12–15 start at 512 and extend through the same ladder only if they are above the cap.
- **Rules (cap 0.35, whole split-half Σ|A − B| / Σ|B|).**
  - **PREDICTOR_QUALIFIED** needs both pilot panels at or below the cap at the final tier; otherwise the outcome is PRECISION_UNRESOLVED.
  - **VALIDATION_QUALIFIED** needs all four validation panels at or below the cap; otherwise the outcome is VALIDATION_PRECISION_UNRESOLVED. Panels 12–15 are the only independent validation directions; the probe and full validation items are brightness-scaled copies of them.
  - **Components.** Single Flight and Global are labelled per panel; a passed whole gate does not qualify them.
  - **Training eligibility** needs both conditions in both scenes.

**OWN diagnostics.**
- The unchanged `pilot127.gamma` is applied to the original WL127 64-proposal pilot replicas against the qualified pooled predictor, and against each half alone.
- Stratified loss accounting covers:
  - sampling-induced zero targets;
  - persistent high-energy slots (top 1 % in both halves);
  - low-energy slots;
  - slot dominance;
  - the target-versus-predictor denominator ratio.

  It is diagnostic only.

**Datasets.** `dataset127a` is `dataset127` except that validation items take half 0 / half 1 of the qualified predictor (f2 / fhF and f2b / fhFb) times the frozen scale.

**Training, gate, full plan.** The `experiment127.train`, `queue`, `gate` and `full_runs` functions are imported unchanged.

**Render.** `render127` is unchanged except that the native oracle tables use the scene's qualified tier: BMW27 4,096 per half, LR3 512. The physical camera reference stays at 2 × 512 spp. It is labelled qualified only where its own HIGH split-half L1 at 4 × 4 is ≤ 0.35.

**Phases.**
- **A:** authenticate, ladder, decision, OWN diagnostics.
- **B:** probe datasets, probe training, gate.
- **C:** full datasets, full training, render.

Each phase is one detached chain, started by an explicit release.

## Freeze, development tests and phase A launch (2026-12-12)

**Freeze.** Commit `3cd682c5` holds the protocol, code, chains and tests; it was not pushed. It was deployed to vislab70 by an LF `git archive`, and the server copy matches `~/rest_mis127a/FREEZE_3cd682c5.sha256`. The dev tests ran on the same file contents, except for:
- `chain70a.sh` and `protocol127a.json`: placement wording and the GPU guard;
- `test127a.py`: the added `othergpu` mode.

**Development tests** (vislab70 3090, dev root `~/rest_mis127a_dev`, dev seeds = frozen + 700,000,000, reduced budgets; not evidence). All 13 modes passed.
- **seeds.** 1,428 frozen seeds are distinct, among them 192 ladder seeds. Pilot chunk 0 is inherited from WL127, and no development seed coincides with an evidence seed.
- **pool.** Accepted-count-weighted pooling matches a direct pooled estimate on synthetic chunks.
- **decision.** This runs the real authentication of the WL127 evidence on vislab70: 11 frozen files and 92 evidence files, with WL127 = TRAINING_INELIGIBLE. The three synthetic phase-A branches each give their predeclared outcome.
- **ladder.** Dev chunk 8, tiers 8 / 16 / 32.
  - The tier-8 statistic of pilot panel 0 reproduces the WL127 dev pilot statistic.
  - BMW27 runs every panel to the top tier, and is unresolved at these tiny budgets, as expected.
  - LR3 exercised the extension path: every panel was above the cap at tier 8 and qualified at tier 32.
- **own.** The strata and γ* run on the dev pilot replicas. BMW27 is labelled unresolved and LR3 resolved, following the predictor status.
- **mini.** Validation items equal the ladder halves × scale exactly, and the two arms pair. Trainer initialisation and item order are equal across arms, and the independent evaluation is reproducible.
  - BMW27 trainer: 0.86–0.88 s / step, peak 12.8 GB allocated.
  - LR3 trainer: 0.36 s / step, peak 4.5 GB.
- **render.** render127a uses the ladder tier for the oracle tables (32 at dev) and completes for both scenes at 64 × 36.
- **throughput.** Three BMW27 512-proposal chunks, run in parallel by 3 workers, took 648 s each (736 s wall). On LabServer69 such a chunk took ~140 s.
  - The chunks are CPU-bound. During the measurement, 11 CPU-only processes of the VisModeling session shared the 16 host cores (load ~14.8).
  - Phase A's duration therefore depends on that load. Phase A's 92 BMW27 chunks (8 validation chunk-0 banks + 84 ladder chunks) need ~6 h at this rate and less once the host is free.

**Phase A launch.** Started 2026-12-12 12:49 UTC (21:49 KST) as container `wl127a-A` on the 3090 with 3 workers.
- Authentication passed (`AUTH ok frozen=11 evidence=92 WL127=TRAINING_INELIGIBLE`).
- At the same time, a non-evidence check of the 3080 Ti (`wl127a-test1`, 2 workers) regenerates the three throughput chunks and compares them with the 3090 output. This makes a later move of phase A possible.
- The VisModeling session agreed to both and expects its first 3090 use no earlier than 00:30–01:00 KST.

**3080 Ti check (non-evidence; ended 13:11 UTC).** The same three dev-seed BMW27 512-proposal chunks were regenerated on the 3080 Ti with 2 workers and compared with the 3090 output.
- **Equal on both GPUs:** accepted counts, seeds, spp and arm (exact); `strategy_rgb` agrees to ≤ 1.8e-5 and `maximum` to ≤ 1.1e-4.
- **Single Flight `f2`:** rel L1 ≤ 1.2e-6.
- **Global `fhF`:** rel L1 2.8e-4, 6.8e-4 and 2.8e-4 for the three chunks.
- **Dev tolerance missed.** The check asserted ≤ 1e-4 on every array and stopped at the first `fhF`. I chose that tolerance for this development check; it is not a protocol rule. It was not changed, and the miss is recorded here.
- **Scale.** For comparison, two independent-seed chunks on the same GPU differ by 0.44 (`f2`) and 0.71 (`fhF`). The cross-device difference is three orders of magnitude below that chunk-level Monte Carlo noise.
- **Reading.** Same-seed BMW27 banks are not bitwise across these two GPUs. The long-path Global component differs most, consistent with float-order differences that change individual long paths.
- **Under the protocol.** The frozen protocol already pools chunks from different devices as they are. If phase A moves, the chunk files present at the move are listed in `results/logs/placement.log`, so the device of every chunk stays traceable.
- **Speed.** Under the same CPU contention, the 3080 Ti took 767 s per chunk with 2 workers.

**Phase A move to the 3080 Ti (2026-12-12).** The VisModeling session asked for the 3090 for its smoke L run (Qwen3-4B LoRA, expected 10–20 GiB), so phase A moved under the owner's sharing rule.
- **Stop.** `wl127a-A` stopped at 13:23:43 UTC with 12 chunk files complete (all on host GPU 0, listed in `results/logs/placement.log`). The three or so chunks in progress were discarded; no partial file remained.
- **Resume.** `wl127a-A1` started at 13:23:54 UTC on host GPU 1 (RTX 3080 Ti) with 2 workers. Authentication passed again, and the ladder resumed from the existing files.
- **Device mix.** Chunks from here on are produced on the 3080 Ti. Following the 3080 Ti check above, chunks from the two devices are pooled as they are.
- **Back to 3 workers.** One minute after the move, the VisModeling session reported that its 3080 Ti use was below 1 GB. `wl127a-A1` was stopped before it had completed a chunk, and `wl127a-A2` was started on the 3080 Ti with 3 workers at 13:24:55 UTC (12 chunk files present, unchanged).

## Phase A result (2026-12-12, vislab70)

**Completion.** The chain ended at 15:35:04 UTC with `DONE:HOLD_BEFORE_TRAINING phase=A gpu=1`.
- Wall time: 2 h 46 min from the first launch, including the move. The BMW27 ladder finished at 15:30:42 UTC, the LR3 ladder took 2.5 min and the OWN diagnostics took 1.8 min.
- Every launch re-authenticated the WL127 evidence (`AUTH ok frozen=11 evidence=92 WL127=TRAINING_INELIGIBLE`).
- Devices: 12 BMW27 chunk files came from host GPU 0 (RTX 3090) and all others from host GPU 1 (RTX 3080 Ti), as listed in `results/logs/placement.log`. They were pooled as they are, as frozen.
- After the end, container `wl127a-A2` was removed and the VisModeling session was told that the 3080 Ti was free.

**Decision** (`results/qualification127a.json`): `eligible: true`.

| Scene | Predictor | Validation | Final tier (proposals per slot per half) |
|---|---|---|---|
| BMW27 | PREDICTOR_QUALIFIED | VALIDATION_QUALIFIED | 4,096 on all six panels (fixed design) |
| LR3 | PREDICTOR_QUALIFIED | VALIDATION_QUALIFIED | 512 on all six panels (no panel above the cap at 512, so none was extended) |

The phase-A outcome is therefore HOLD_BEFORE_TRAINING. Phase B starts only after an explicit release, which depends on GPU time coordinated with VisModeling and on the owner's priority.

### Evaluation predictor ladder (split-half rel L1, half 0 vs half 1; cap 0.35)

BMW27, whole / Single Flight / Global:

| Panel | 512 | 2,048 | 4,096 | Labels at 4,096 (whole / Single / Global) |
|---|---|---|---|---|
| 0 (pilot) | 0.616 / 0.632 / 0.802 | 0.386 / 0.400 / 0.548 | **0.303** / 0.315 / 0.445 | qualified / qualified / unresolved |
| 5 (pilot) | 0.397 / 0.395 / 0.650 | 0.266 / 0.262 / 0.448 | **0.210** / 0.209 / 0.352 | qualified / qualified / unresolved |
| 12 (validation) | 0.430 / 0.428 / 0.706 | 0.270 / 0.268 / 0.456 | **0.208** / 0.208 / 0.353 | qualified / qualified / unresolved |
| 13 (validation) | 0.543 / 0.528 / 0.846 | 0.368 / 0.375 / 0.525 | **0.293** / 0.304 / 0.409 | qualified / qualified / unresolved |
| 14 (validation) | 0.443 / 0.467 / 0.590 | 0.280 / 0.304 / 0.355 | **0.215** / 0.238 / 0.270 | qualified / qualified / qualified |
| 15 (validation) | 0.473 / 0.498 / 0.615 | 0.300 / 0.322 / 0.383 | **0.243** / 0.262 / 0.299 | qualified / qualified / qualified |

At 512, the panel-0 and panel-5 halves reproduce WL127's 0.616 / 0.397: chunk 0 of each pilot half is the WL127 reference bank.

LR3 at 512, whole / Single / Global:

| Panel | 0 | 5 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|
| Split | 0.068 / 0.088 / 0.081 | 0.066 / 0.088 / 0.079 | 0.059 / 0.074 / 0.070 | 0.074 / 0.106 / 0.086 | 0.066 / 0.085 / 0.079 | 0.068 / 0.092 / 0.081 |

All LR3 components are qualified.

**Other ladder statistics (Measurement)**
- **Scaling.** On BMW27, the whole split-half falls by a factor of 0.48–0.54 from 512 to 4,096. An N^-1/2 law predicts 0.354.
  - Panel 0: ×0.63 from 512 to 2,048 (0.5 predicted), then ×0.79 from 2,048 to 4,096 (0.707 predicted).
  - Within one half, the L1 between two 512-proposal chunks stays at 0.61 (panel 0), 0.40 (panel 5) and 0.44–0.56 (validation panels) at every tier.
- **Zero slots (BMW27).** The fraction of slots that are zero in both halves falls from 0.297 to 0.178 (panel 0) and from 0.17–0.18 to 0.115–0.120 (panels 5, 12–15) between 512 and 4,096.
  - 9–18 % of slots are zero at 512 but positive at 4,096. They carry 0.05–0.16 % of the energy.
  - Slots with no accepted sample: 0.047 %.
  - Zero in both halves at 4,096 is recorded as unresolved, not as physically zero.
- **Support and concentration (BMW27, 512 → 4,096).**
  - Support Jaccard rises from 0.83–0.91 to 0.93–0.98.
  - The top-1 % patch share is unchanged with budget (0.27–0.64 by panel).
  - The maximum single-sample share falls by 7–8× on panel 0.
- **Energy.** On BMW27 the signed energy difference between halves at 4,096 is ≤ 0.0062 (whole) and ≤ 0.0102 (Global). On LR3 it is ≤ 0.0005.
- **Generation time.** A 4,096-proposal BMW27 half took 1,998–2,029 s of summed chunk time on panel 0. An LR3 512 half took 31–42 s.

### OWN diagnostics (qualified pooled predictor against the original WL127 64-proposal replicas; ranges over 2 panels × 4 replicas)

| Scene | Arm | γ* (OWN) | loss(1) / loss(0) (OWN) | Component γ* whole / Single / Global | γ* (independent denominator) | loss(1) / loss(0) (independent denominator) |
|---|---|---|---|---|---|---|
| BMW27 | NEE | 0.124 – 0.182 | 3.30 – 6.48 | 0.125–0.188 / 0.124–0.174 / 0.048–0.226 | 0.665 – 2.280 | 0.933 – 0.999 |
| BMW27 | MIS | 0.135 – 0.182 | 3.26 – 4.92 | 0.139–0.188 / 0.128–0.174 / 0.050–0.226 | 0.804 – 1.038 | 0.926 – 0.990 |
| LR3 | NEE | 0.995 – 0.997 | 0.047 – 0.052 | 0.994–0.997 | 0.996 – 0.998 | 0.047 – 0.052 |
| LR3 | MIS | 0.995 – 0.997 | 0.047 – 0.051 | 0.994–0.997 | 0.996 – 0.998 | 0.047 – 0.052 |

Both scenes are labelled **resolved**, because the predictor qualified.

- **Sensitivity (each half alone as predictor).**
  - BMW27: γ* 0.085–0.168, loss ratio 3.5–7.8.
  - LR3: γ* 0.991–0.994, loss ratio 0.050–0.055.
- **Comparison with WL127.** WL127 used the 2 × 512 predictor, which was unresolved. There BMW27 had γ* 0.059–0.079 and a loss ratio of 8.8–12.7.
- **Strata (BMW27, pooled predictor, whole slot).**
  - **Persistent high-energy slots** (top 1 % of positive slots in both halves): 0.6–0.8 % of slots. They hold 62–82 % of loss(1) = Σ w (p − t)² and 31–59 % of loss(0) = Σ w t².
  - **"Other" class:** 13–36 % of loss(1) and 41–68 % of loss(0).
  - **Target zero, predictor positive** (sampling-induced zero targets): 26–37 % of slots, but only 1.3–4.6 % of loss(1).
  - **Low-energy class:** ≤ 0.2 % of loss(1).
  - **Concentration:** 50 % of loss(1) lies in 0.001–0.011 % of slots, and 90 % in 0.06–0.12 % (panel 5 / panel 0, replica nee_0).
- **Strata (LR3).**
  - Low-energy slots: 28 % of slots, 44–46 % of loss(1).
  - "Other": 53–55 % of loss(1).
  - High-energy: ≤ 0.7 %.
  - 50 % of loss(1) lies in 4.3–4.8 % of slots.
- **Denominator check (BMW27, replica nee_0).**
  - Energy-weighted target / predictor ratio, q10 / q50 / q90: 0.43 / 0.86 / 1.19 (panel 0) and 0.71 / 0.96 / 1.14 (panel 5).
  - The share of predictor energy in slots where that ratio is below 0.5 is 0.81–0.82.
  - LR3: q10–q90 0.98–1.02.

### Observation and interpretation (phase A only)

- **Observation.** With the qualified predictor, the BMW27 OWN optimum against a 64-proposal target is still far below 1: γ* 0.12–0.18, and predicting the predictor's own value costs 3.3–6.5× the loss of predicting zero. The bias is concentrated in < 1 % of slots, the persistent high-energy class. With the independent denominator, γ* is 0.67–2.3 and the loss ratio 0.93–1.00. LR3 is unaffected (γ* ≈ 1, loss ratio 0.05).
- **Interpretation (labelled).** This is consistent with the OWN loss at 64 proposals being dominated, on BMW27, by the target's own variance in rare high-energy slots, rather than by predictor noise: qualifying the predictor raised γ* from ~0.07 (WL127) to ~0.15, but it stayed far below 1, so the WL127 values were not only an artefact of the unqualified predictor. Whether training under this recipe learns BMW27 is the phase-B question; these diagnostics do not answer it.
- **Unresolved.** The BMW27 Global component remains above the cap on 4 of 6 panels at the frozen maximum, and no component claim is made for it. The OWN diagnostics have two panels and four replicas per arm.

## Amendment 1 — phase B placement on LabServer69 (execution only; 2026-12-13)

**Why the placement changed.**
- At 00:40 KST, vislab70's 3090 was committed to the VisModeling session's L training until about 08:30 KST.
- Phase B cannot run on the 3080 Ti. The BMW27 trainer peaked at 12,835 MiB allocated in the development test, while the 3080 Ti holds 12,288 MiB in total (11.76 GiB usable).
- The owner then asked for phase B to be placed on LabServer69 by agreement with the TransGI session, which is using that GPU. TransGI agreed to share the 3090. Their data generation used about 5.3 GB at the time, and their chain admits new jobs only when enough GPU memory is free.

**What changed (execution only).**
- **Code and results.** The frozen tree (`~/rest_mis127a/repo`, the `ecro_mis127` symlink and `FREEZE_3cd682c5.sha256`), the complete phase-A results directory and `~/rest_mis127/env70.sh` were copied from vislab70 to the same paths on LabServer69.
  - All 170 files are byte-identical (sha256).
  - The WL127A frozen code checks OK against `FREEZE_3cd682c5.sha256`, and the WL127 frozen code checks OK against `FREEZE_6e0ad0be.sha256`.
  - The WL127 prior results on LabServer69 are the originals that the vislab70 copy was verified against.
- **Launch.** Phase B runs on the LabServer69 host with the unchanged `chain70a.sh B`, without a container. LabServer69 runs Mitsuba 3.8 / Dr.Jit 1.3.1 natively; the interpreter and library paths are those of `env70.sh`, which are the LabServer69 paths.
- **Labels.** `WL127A_HOST_GPU=69`, so the placement log and the GPU log `gpu69_B.csv` identify the machine.
- **Allocator setting.** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set, because the shared total is about 23.5 of 24 GB. It changes PyTorch's memory allocator only, not the computation.

**Scientific impact.** None intended.
- The A0 / A1 pairs, seeds, datasets, trainer, gate and every threshold are unchanged.
- Both arms of every pair train on the same machine.
- The validation predictors are the phase-A pools produced on vislab70, which the protocol already pools across devices as they are. They are used as copied.
- BMW27 training is not bitwise across machines (WL127 setup check). Phase-B numbers are therefore LabServer69 numbers, and they are not compared with any vislab70 training.

**If the job runs out of memory** on the shared GPU, it is relaunched: datasets skip existing files and training resumes from checkpoints. Any relaunch is recorded in `results/logs/placement.log`.
