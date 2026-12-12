# Worklog — WL127A MIS training learnability qualification closure (2026-12-12 – 2026-12-13)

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

## Phase B execution (2026-12-13, LabServer69)

**Launch.** The unchanged `chain70a.sh B` started at 2026-12-12 15:58:15 UTC (00:58 KST) on the LabServer69 host under Amendment 1.
- The probe datasets took 12.6 min (BMW27) and 5.2 min (LR3).
- The two scene queues then trained concurrently on the one 3090, in the frozen order: per seed, A0 then A1.

**Out-of-memory failure and relaunch (execution only).**
- At 03:07:53 KST, `bmw_probe_mis_10203` (the last BMW27 probe) died before its first step with `torch.cuda.OutOfMemoryError` (624 MiB requested).
  - At that moment the TransGI session's jobs held ~17.5 GB of the shared card. The LR3 trainer was also running.
  - The LR3 queue finished at 03:47:44 KST, and then the chain ended with `FAILED:1`.
  - The failed run had written no checkpoint and no step record.
- The relaunch followed the Amendment 1 rule.
  - The wrapper `relaunch69_oom.sh` (repository copy `experiments/ecro_mis127a/relaunch69_oom.sh`, sha256 `e8f00517…`) was deployed outside the frozen tree as `~/rest_mis127a/relaunch69_oom.sh`.
  - It waits until the GPU has at least 14,500 MiB free, then runs the unchanged `chain70a.sh B`.
  - It retries only when a training or evaluation log written during the attempt ends in an out-of-memory error; any other failure ends it.
  - It changes nothing the chain computes. Its notes are in `results/logs/placement.log`.
- **GPU coordination.** The TransGI session could not free 14.5 GB before its data generation ended. It offered to hold its admissions at that point until our trainer had run for 3 minutes; this was accepted, because all 12 BMW27 items occur in a trainer's first 12 steps, so the peak memory is reached within that time. In the event, TransGI stopped that generation early at 04:51 KST.
- **Relaunch.** The relaunch started at 04:51:45 KST with 18,739 MiB free.
  - The dataset stages found every file present (34 s and 9 s).
  - The seven finished runs were skipped through their `result.json`.
  - `bmw_probe_mis_10203` started from step 0 at 04:52:28 KST. It held 13,464 MiB and ran alone at ~0.6 s / step.
- **Completion.** The chain ended at 05:02:02 KST with `DONE:FULL_TRAINING_INELIGIBLE phase=B gpu=69`. The TransGI session was told that the card was free.
- **Scientific impact.** None. A0 and A1 of each pair trained on the same machine with the frozen inputs. The restarted run began from the frozen initialisation and item order: its `init_sha256` `30a8ec2a…` equals that of its A0 pair.

## Phase B result (2026-12-13)

**Decision** (`results/decision.json`): stage `short probes`, outcome **FULL_TRAINING_INELIGIBLE**; `training_gate.json` `passed: false`. Phase C (full datasets, full training, held-out render) is not run.

### Continuation gate, every clause (frozen WL127 rule)

| Scene | Arm | Seed | Status (last step) | Completed 3,000 | Independent error < 0.95 and < average field | Scale in [0.1, 2] | Progress 2,000 → 3,000 ≥ 0.02 | Objective progress | Run |
|---|---|---|---|---|---|---|---|---|---|
| BMW27 | A0 NEE | 10202 | STOP_DEAD_1000 (1,079) | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| BMW27 | A0 NEE | 10203 | STOP_DEAD_1000 (1,077) | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| BMW27 | A1 MIS | 10202 | STOP_DEAD_1000 (1,079) | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| BMW27 | A1 MIS | 10203 | STOP_DEAD_1000 (1,077) | FAIL | FAIL | FAIL | FAIL | pass | FAIL |
| LR3 | A0 NEE | 10202 | completed (3,000) | pass | pass | pass | FAIL (+0.0070) | pass | FAIL |
| LR3 | A0 NEE | 10203 | completed (3,000) | pass | pass | pass | pass (−0.0247) | pass | PASS |
| LR3 | A1 MIS | 10202 | completed (3,000) | pass | pass | pass | FAIL (−0.0071) | pass | FAIL |
| LR3 | A1 MIS | 10203 | completed (3,000) | pass | pass | pass | pass (−0.0241) | pass | PASS |

- **Progress values.** The bracketed value is the change in whole validation relative L1 from step 2,000 to step 3,000; the clause needs a drop of at least 0.02.
- **Objective progress on BMW27.** The clause passes on BMW27 only because the training loss of a dead model stays flat.
- **LR3 non-regression** (frozen definition): passed for both seeds. Both A0 seeds are viable. A1 − A0 whole relative L1 is −0.0127 (seed 10202) and +0.0017 (seed 10203).
- **Why the gate fails.** The gate needs every A1 seed of both scenes to pass. It fails on BMW27 A1 (both seeds) and on LR3 A1 seed 10202.

### Independent validation metrics (final checkpoints; validation = the qualified phase-A predictor halves × the frozen scale, identical for both arms)

| Scene | Arm | Seed | Relative L1 whole / Single / Global | Pred / target (whole) | Noise-corrected relative RMS (whole) |
|---|---|---|---|---|---|
| BMW27 | A0 NEE | 10202 | 1.0000 / 1.0000 / 1.0000 | 1.4e-8 | 1.000 |
| BMW27 | A0 NEE | 10203 | 1.0000 / 1.0000 / 1.0000 | 1.9e-9 | 1.000 |
| BMW27 | A1 MIS | 10202 | 1.0000 / 1.0000 / 1.0000 | 1.8e-8 | 1.000 |
| BMW27 | A1 MIS | 10203 | 1.0000 / 1.0000 / 1.0000 | 4.2e-10 | 1.000 |
| LR3 | A0 NEE | 10202 | 0.0952 / 0.1298 / 0.1104 | 1.02 | 0.104 |
| LR3 | A0 NEE | 10203 | 0.0779 / 0.1295 / 0.0881 | 0.988 | 0.089 |
| LR3 | A1 MIS | 10202 | 0.0825 / 0.1204 / 0.0987 | 1.03 | 0.093 |
| LR3 | A1 MIS | 10203 | 0.0796 / 0.1277 / 0.0908 | 0.987 | 0.091 |

**Reference levels.**
- **Zero output** scores 1.000 in every component.
- **Average-field baseline** (whole relative L1): BMW27 1.446 (A0 items) / 1.474 (A1 items); LR3 0.230.
- **Half-difference level** of the validation target (whole), which is the noise of the comparison, not a floor of the prediction: BMW27 0.119, LR3 0.033.
- **BMW27 vs those levels.** Every BMW27 model sits at the zero-output score, far above the half-difference level. The evaluation precision therefore does not limit this comparison.

### Training trajectories (per-step log of the unchanged trainer; Measurement)

**BMW27, all four runs.**
- **Steps 1–50.** At step 1 the prediction on the training item is 80–87× the target, with γ* 3.2–4.2e-4, a pre-clip gradient norm of 1.7–3.3e4 and OWN losses of ~1.9–3.4e4. The learning rate warms up from 2e-6 (1e-4 at step 50, 2e-4 at step 100, 1e-3 at step 500), and through step 50 the output stays 45–88× too bright.
- **Steps 74–79.** The output falls through 1 at steps 74–77, and its last step at or above 0.05 is step 77 or 79.
- **Step 100.** The output is (6.6–9.2)e-7 of the target, and the gradient norm is (3–7)e-5.
  - Head c: 59–64 % of outputs below 1e-6; head a: 32–53 %; heads Q and P: 34–60 %.
  - γ* (the loss-optimal scale of the current output) is 2.6e3–7.5e3.
- **To the stop.** The output stays dead and is never above 0.0115 after step 100. The transient peaks of 0.007–0.012 come at steps 800–860. At the last logged step (1,075), heads c and a have 81–98 % and 51–99 % of outputs below 1e-6.
- **Stop.** The frozen dead rule stops every run after 1,000 consecutive dead steps, at step 1,077 or 1,079.
- **Validation.** At steps 500 and 1,000 the validation scores are 1.0000 in all three components.

**A0 vs A1 on BMW27.** The two estimator arms of one seed follow the same path:
- step of crossing 1: 77 / 77 (seed 10202) and 74 / 74 (seed 10203);
- pred / target at step 75: 1.69 / 1.64 and 0.416 / 0.408;
- dead shares at step 1,000: within 0.02.

**LR3, all four runs.**
- At step 1 the output is 0.65–0.81× the target (γ* 0.17–0.19).
- At the same point of the warm-up it dips below 0.05 for 7–12 logged steps (steps 70–81; minimum 0.027–0.037).
- It recovers to 0.87–0.90 by step 500 and ends at 0.955–0.988.
- No head saturates: at step 3,000, at most 8 % of head a and 17 % of head P outputs are below 1e-6.
- The A0 and A1 trajectories of one seed agree within 0.02 % in prediction scale through step 100 and then diverge: per-step training-item values differ by up to 0.55, and the final whole validation error differs by ≤ 0.013.

**CPU re-evaluation (post hoc illustration).** `patchmaps127a.py` re-evaluated every final checkpoint on the CPU and reproduces the independent pred / target values: LR3 1.024 / 0.988 / 1.026 / 0.987; BMW27 1.4e-8 / 1.9e-9 / 1.8e-8 / 4.2e-10.

### Cost (Measurement; LabServer69 RTX 3090 shared with the TransGI session and with the other scene's trainer, so contended)

| Item | BMW27 | LR3 |
|---|---|---|
| Probe dataset build (both arms, 12 train + 4 validation items each) | 12.6 min | 5.2 min |
| Probe dataset size on disk, per arm | 2.6 GB | 1.1 GB |
| Training time per run, contended | 1,318–3,344 s; 558 s alone (mis_10203 after the relaunch) | 1,320–3,574 s |
| Peak allocated GPU memory | 12,826 MiB | 4,501 MiB |
| Run directories (checkpoints, logs) | 156 MB | 289 MB |

- **Phase A cost.** Predictor generation is reported in the phase-A section above. A 4,096-proposal BMW27 half took ~2,000 s of summed chunk time.
- **Total.** The WL127A results directory on LabServer69 holds 14 GB.
- **Inference.** Inference cost was not measured; no render was run.

## Reviewer package (evaluation/127A)

- **Builder.** `experiments/ecro_mis127a/package127a.py` (presentation only, written after the decision) builds `evaluation/127A/`. It produces `index.html` and its PDF, six figures, copies of the decision and gate files, the protocol and the placement log, and `manifest.json` with the sha256 of every file.
- **Patch maps.** These come from `patchmaps127a.py`, run on the LabServer69 CPU after the decision. They are not evidence. Each map is a patch-centre splat of one validation light's per-patch outgoing energy for the target, the NEE- and MIS-trained models (seed 10202), and the whole / Single / Global error.
  - The error panels share one absolute scale M = 0.210 (table units, log display over [M·1e-4, M]).
  - Both BMW27 models are black, so the error equals the target.
- **No camera render.** Rendered utility is gated behind phase C, which the frozen gate did not authorise.

## FINAL REPORT

### Implementation Fact

- **Evaluation precision (the only change in the evaluation).** The independent predictor was extended from WL127's 2 × 512 to 2 × 4,096 Balance MIS proposals per slot on BMW27. It uses accepted-count-weighted pooling of disjoint 512-proposal chunks with a new seed block. LR3 stayed at 512.
- **Execution changes.**
  - Phase A ran on vislab70 in a container: 12 chunk files on the 3090, then all others on the 3080 Ti.
  - Phase B ran on the LabServer69 host (Amendment 1, execution only), with one out-of-memory relaunch.
  - Cross-device chunks are pooled as they are, as frozen.
- **Preserved WL127 contracts.**
  - Fixtures, estimators and the event decomposition.
  - The generator (ECRO BASE, 735,664 parameters), the OWN loss, the optimizer and its schedule.
  - Seeds 10202 / 10203, initialisation (equal `init_sha256` across arms), item order and items.
  - The dead rule, the continuation gate (with the WL127 viable-A0 definition), the full plan and the render code.
  - The frozen `ecro_mis127` files are imported unchanged and checked against `FREEZE_6e0ad0be.sha256`.
- **Training targets.** Unchanged: 64 proposals per slot with the frozen WL127 seeds. Only the validation items take the qualified predictor halves, the same for both arms.

### Measurement

- **Predictor convergence and precision (phase A).**
  - BMW27 whole-table split-half at 4,096: 0.303 / 0.210 on the pilot panels and 0.208–0.293 on validation panels 12–15. PREDICTOR_ and VALIDATION_QUALIFIED.
  - Single Flight is qualified on every panel.
  - Global is above the cap on panels 0, 5, 12 and 13 (0.35–0.45) and labelled unresolved.
  - The whole split-half falls by ×0.48–0.54 from 512 to 4,096 (N^-1/2 predicts ×0.35).
  - LR3 qualified at 512 (0.059–0.074).
- **OWN scale diagnostics (phase A).** Against the qualified predictor, BMW27 has γ* 0.124–0.182 (NEE) and 0.135–0.182 (MIS). loss(1) / loss(0) is 3.30–6.48 (NEE) and 3.26–4.92 (MIS). With the independent denominator, γ* is 0.67–2.28 and the loss ratio 0.93–1.00. LR3 has γ* ≈ 0.995 and a loss ratio of 0.05.
- **Matched learning trajectories.** On BMW27, all four runs collapse at steps 74–79 and are stopped at steps 1,077–1,079 (STOP_DEAD_1000), with A0 and A1 following the same path per seed. LR3 trains in all four runs. Numbers are in the phase-B trajectory section.
- **Independent validation.**
  - BMW27: 1.000 in every component for every run, with pred / target ≤ 1.8e-8.
  - LR3: whole 0.078–0.095, Single Flight 0.120–0.130, Global 0.088–0.110; pred / target 0.987–1.03.
  - Against the baselines: LR3 is below zero output (1.000) and below the average field (0.230). On BMW27 the average-field baseline (1.45–1.47) is worse than zero output.
- **Continuation gate.** FAILED (FULL_TRAINING_INELIGIBLE). The failed clauses:
  - BMW27, both arms and seeds: completed, independent error, scale and progress.
  - LR3 seed 10202, both arms: progress. A1 −0.0071 and A0 +0.0070, against −0.02 required.
  - LR3 non-regression passed.
- **Rendered utility.** NOT_RUN (gated).
- **Resource costs.** See the cost table above. BMW27 probe training peaks at 12.8 GB, and all timings are contended.

### Observation

- **Collapse.** Every BMW27 run collapsed to a near-zero output (≤ 1e-6 of the target by step 100) during the learning-rate warm-up. Its output heads stayed saturated: 81–98 % of head c's outputs were below 1e-6 at the last logged step. Small transient excursions (≤ 0.012) did not lead to recovery. There was no recovery and no persistent partial suppression.
- **Seeds.** The two seeds differ in detail but not in outcome. Seed 10203 crosses 1 three steps earlier, and at step 100 it has saturated more of head a (53 vs 32 %) and less of head c (59 vs 64 %).
- **Transport learning.** None on BMW27 in either component. On LR3 both components are learned in all four runs (Single Flight 0.12–0.13, Global 0.09–0.11).
- **A0 vs A1.** No difference on BMW27. On LR3 the differences are small, within ±0.013 whole relative L1.
- **Qualitative structure** (patch maps, post hoc). The LR3 models reproduce the target's spatial structure, with the largest errors at bright direct-lit patches. The BMW27 models output nothing.

### Interpretation (labelled; evidence from two scenes, two seeds, 3,000-step probes)

- **Does MIS reduce the statistical conditions associated with the OWN collapse?** Only partly.
  - At 64 proposals, MIS lowers the second moment and extreme-sample variance of the BMW27 targets by 3–11× (WL127). It does not lower the L1 noise, the zero support or the slot concentration.
  - With a qualified predictor, the OWN optimum stays far below 1 in both arms (γ* ~0.15). MIS narrows the upper range of loss(1) / loss(0) (4.9 vs 6.5) but does not remove the scale suppression.
- **Does MIS improve training stability?** Not at this budget and recipe. Both arms collapse at the same steps with indistinguishable dynamics.
- **Does stability translate into learnability?** Not testable on BMW27, because there was no stable run.
- **Isolation of MIS.**
  - The comparison isolates the estimator. Initialisation, item order, items, scales, emitter panels and validation items are matched, and only the target estimator differs.
  - Evaluation precision is qualified, so the BMW27 result is not an evaluation-precision artefact.
  - The emitter distribution is the same area-emitter panels in both arms. Historical point-light results remain descriptive and are not matched.
- **Mechanism (descriptive, not attributed).** The BMW27 collapse begins from an initial output 80–87× too bright and ends in softplus saturation once the OWN gradient has driven the scale down by about 8 decades within ~50 warm-up steps. LR3 starts at 0.65–0.81× and shows a brief dip at the same point but recovers. This is consistent with the collapse being set by the initial scale mismatch together with the OWN / optimizer dynamics, rather than by the target estimator's variance. No experiment here varied initialisation, scale unit or learning-rate schedule, so this is not an attribution.
- **Outcome class.** This is brief outcome IV ("both A0 and A1 collapse or fail to learn"). It is not outcome V: predictor precision is qualified.

### Unresolved Question

- **Global predictor precision.** On BMW27 the Global component of the predictor is above the cap on 4 of 6 panels, so no Global-specific predictor claim is made. This does not affect the BMW27 training result, which is 1.000 in every component.
- **Statistical breadth.** There are two seeds per arm and 3,000-step probes. The OWN diagnostics have two panels and four replicas per arm.
- **LR3 progress clause.** The 0.02 drop from step 2,000 to 3,000 is missed by seed 10202 in both arms. Whether that is seed noise or a plateau is not resolved with two seeds.
- **Collapse mechanism.** The role of the initial output scale, the scale unit (`kunit 1`) and the warm-up schedule in the collapse was not tested. Neither was whether MIS would matter under a different objective or initialisation. Neither was implemented (not authorised).
- **Out of scope.** Point lights, other scenes, zero-shot generalisation, geometry-edit behaviour and full-length (24,000-step) training are untested. No conclusion about them follows.
- **Larger training budgets.** The effect of a training budget above 64 proposals was not tested (prohibited).

### Architecture Verdict (scoped)

1. **Evaluation predictor qualification:** SUPPORTED for the whole table in both scenes (BMW27 at 4,096, LR3 at 512). Global on BMW27 is INCONCLUSIVE on 4 of 6 panels.
2. **OWN scale suppression after qualification:** SUPPORTED. It persists in both arms on BMW27 (γ* 0.12–0.18); it is absent on LR3.
3. **MIS training stabilisation on BMW27 (unchanged ECRO / OWN recipe, 64 proposals, 3,000-step probe):** NOT_SUPPORTED. 0 of 2 A1 seeds avoid collapse, identical to A0.
4. **BMW27 learnability under this recipe with either estimator:** NOT_SUPPORTED at the tested budget. This does not show that ECRO cannot learn BMW27 under any objective, estimator or initialisation.
5. **LR3 control:** both arms learn (independent whole 0.078–0.095). The frozen gate is CONDITIONAL for A1 (one of two seeds misses the progress clause). LR3 non-regression A1 vs A0 is SUPPORTED.
6. **Full training and rendered utility:** NOT_RUN (gate failed).
7. **Is MIS sufficient for stable and useful learning under the unchanged ECRO / OWN recipe at the tested budget?** No.
8. **MIS status.** MIS remains a qualified physical estimator with measured target-variance reduction (WL118J, WL118K, WL127). No training-baseline utility is demonstrated. It is not adopted for training and not canonical.

No successor, redesign or adoption is implied or authorised.

### Reproducibility

- **Commits** (`ecro_lr3_adapter`, not pushed):
  - WL127 implementation freeze `6e0ad0be` (imported unchanged);
  - WL127A freeze `3cd682c5`;
  - phase-A result `70db7d43`;
  - Amendment 1 `b442dbeb`;
  - this close-out commit, which adds `relaunch69_oom.sh`, `patchmaps127a.py`, `package127a.py` and `evaluation/127A`.
- **Server hashes.** `~/rest_mis127a/FREEZE_3cd682c5.sha256` (vislab70 and LabServer69, identical) and `~/rest_mis127/FREEZE_6e0ad0be.sha256`.
- **Seeds.**
  - Training seeds 10202 / 10203. Initialisation sha256 BMW27 `187e1dd9…` / `30a8ec2a…`, LR3 `7233f28f…` / `f424ba85…`, equal across arms.
  - Predictor chunks: chunk 0 is the WL127 pilot bank or the dataset127 validation bank. Chunks 1–7 use 1274000000 + 100000·lr3 + 1000·panel + 100·half + chunk.
  - OWN replicas: the WL127 pilot replicas (seed 1278000000 + replica).
  - Development seeds: frozen + 700,000,000.
- **Datasets** (sha256 of the sorted per-file sha256 list, train + val):
  - BMW27 NEE `c6096554…`, MIS `0a7fe98d…`;
  - LR3 NEE `b556ba56…`, MIS `fb6f4b1d…`;
  - geometry BMW27 `95e9b74e…`, LR3 `f96c0106…`.
- **Final checkpoints** (`model.pt` sha256):
  - BMW27: nee_10202 `151aeabb…`, nee_10203 `ae332cb3…`, mis_10202 `ca576e46…`, mis_10203 `28b7b663…`;
  - LR3: nee_10202 `eb639471…`, nee_10203 `b3a5d02e…`, mis_10202 `04c95df8…`, mis_10203 `d88ee42e…`.
- **Environment.**
  - Interpreter `~/NeuralShaderDemo/external/8dna26/.venv/bin/python` (torch 2.3.1+cu121) with Mitsuba 3.8.0 / Dr.Jit 1.3.1 (`~/rest_dyn101/external/mi_3.8.0`).
  - Phase A: vislab70 in an Ubuntu 22.04 container (RTX 3090 / RTX 3080 Ti).
  - Phase B: LabServer69 host (RTX 3090, driver 550.54), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Commands.**
  - Phase A: `run70a.sh GPU wl127a-A… chain70a.sh A 3` on vislab70.
  - Phase B: `WL127A_HOST_GPU=69 … chain70a.sh B` on LabServer69, then `relaunch69_oom.sh`.
  - Package: `python experiments/ecro_mis127a/package127a.py`.
- **Artifacts.**
  - Raw results on LabServer69: `~/rest_mis127a/results`, with phase A also on vislab70 at `~/rest_mis127a/results`.
  - Post hoc patch maps: `~/rest_mis127a/results/review`.
  - Local gitignored copy: `results/mis127a`.
  - Reviewer package: `evaluation/127A` (index.html, index.pdf, manifest.json).
  - Raw data is kept on both servers.
