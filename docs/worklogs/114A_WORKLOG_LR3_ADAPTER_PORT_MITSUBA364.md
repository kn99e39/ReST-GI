# Worklog — LR3 Adapter Port to Mitsuba 3.6.4 and Port Qualification (2026-11-26)

**Batch class:** suffix batch WL114A. It directly extends the completed WL114 to remove the execution-stack constraint that left WL114's Living Room 3 learned stages (B–E) NOT_RUN. It introduces no new mechanism or hypothesis. The owner instructed "어댑터 변경 진행해" (proceed with the adapter change) after asking why LR3 was limited locally. WL114's results and verdicts are unchanged.

**Code:** `experiments/ecro_lr3_114a/` (`pt114a.py`, `qual114a.py`).
**Results:** `results/ecro_lr3_114a/qual/`.
**Runtime:** the local RTX 5080 with `C:/Projects/TransGI_Reproduction/.venv` (Mitsuba 3.6.4, Dr.Jit 1.0.5, torch 2.8.0+cu128).

## 1. Why the port, and why the old stack was used

**Why the old stack.** The ECRO line was developed and qualified on Mitsuba 3.5.1 / Dr.Jit 0.4.6, the 8DNA venv used from WL81 to WL101. In WL102 the LR3 adapter `pt102` was written to *inherit* `pt86` so that the estimator stayed identical to the qualified WL86 / WL100 tracer; gates A1 / A2 checked equivalence against `pt86`. That choice avoided a port. It ran on LabServer69 (RTX 3090), where the stack works.

**Why the port is needed.** On the local RTX 5080, Dr.Jit 0.4.6's large compress / scan kernels never return (WL114 §3), and Mitsuba 3.5.1 cannot load LR3: the load stalls in `Mesh::build_pmf`. So `pt102` cannot run locally.

## 2. What was changed

`pt114a.py` is `pt102` plus the `pt86` pieces it inherited (point / spot `Lights`, `bin_of`, `dir_in_bin`, `accum`, point-light `source`), copied statement by statement onto Mitsuba 3.6.4.

Only Dr.Jit 1.x spelling changed:
- `dr.eq` → `==`;
- `dr.cuda.ad.Float64` → `mi.Float64`;
- host-side counting.

`pt86` / `layered81` are no longer imported. `scene86` and `mesh102` are numpy-only and unchanged.

Unchanged:
- the estimator (NEE at every vertex, BSDF sampling, no emission at hit points, no roulette);
- the patch / bin / probe / state-ray / source definitions;
- the seeding and accumulation.

Added, with WL114 semantics:
- the deep event-bucketed suffix estimator (`trace_deep`, `render_deep`, `field_deep`; buckets up to camera event 96; host-index compaction).

The ECRO model / training (`model86`, `train102`) are torch-only and unchanged.

## 3. Port qualification (measured)

**A2 re-run.**
- Setup: ported tracer, D = 6, scene area light, WL102 seeds 102001 / 102002, 2 × 1,024 spp, 16 s.
- WL102's frozen A2 criterion vs Ref-7 **passes**: GI / FULL means within 3 %, RMSE / combined noise 1.002 / 1.036.
- Cross-version equivalence with the ORIGINAL `pt102` result recorded in `experiments/ecro_lr3_102/gate_a2.json` (same seeds):
  - **GI mean within 6–8e-5 of the original**, RMSE / noise 1.002 vs the original's 1.002.
  - DI mean is −0.13 % from the original, with RMSE / noise vs Ref-7 at 1.87 (original 1.09).

**The DI difference is a platform difference of the reference renderer, not a port defect.**
- Stock Mitsuba 3.6.4 (`path` max_depth 2, `direct` MIS, NEE-only, BSDF-only), run locally on the 5080, gives the same DI as the ported tracer.
- The authenticated Ref-7 / Ref-65 were rendered on the RTX 3090 with the identical Mitsuba 3.6.4, scene file (LF hash), seeds and spp.
- Comparing WL114 Stage A's local same-seed 65,536-spp re-render with server Ref-65:
  - the DI difference is −0.136 % (whole frame);
  - **99.96 % of it comes from 208 pixels**: a 10 × 22-pixel wall patch at columns 317–326, rows 94–115, where the local direct light is up to 53 % lower.
- Excluding that patch:
  - ported DI vs Ref-7: +2e-5 (the original `pt102` vs Ref-7: +2–3e-5);
  - ported vs local stock DI: +2e-5 over the whole frame.
- GI and FULL agree between local and server renders (GI +1.2e-4, WL114 §5).
- The cause inside the renderer (e.g. OptiX intersection behaviour at a seam near the emitter on a different GPU architecture) was not isolated.

**Deep estimator.**
- Events 1–6 of the deep pass equal the D = 6 render (rel L1 1.6e-8).
- The 96-event GI (2 × 1,024 spp) vs Ref-65 has mean +2.6e-4 and RMSE / noise 1.004. This is consistent with the tail beyond 64 events (1.2e-4) plus the local-vs-server GI offset (1.2e-4).

**Field / probe.**
- The deep field's f2 / fh equal `field_components` (rel L1 3e-8; counts identical).
- With the scene light, events 7–96 add 40 % of the D6 field HIGH (area-weighted), consistent with the camera-level truncation (−33 / −23 / −19 % GI).
- An earlier smoke with a hand-placed point light outside the scene bounds gave 0.4 %. That was a test-light artefact, not a result.

**Verdict.** The ported adapter reproduces the original WL102 tracer within noise on LR3; the only deviation is the platform-specific DI patch, which is shared by the local stock renderer. The ported adapter is **qualified for local LR3 use**.

## 4. Status

- The adapter port is complete and qualified.
- LR3 Stages B–E of WL114 (full-depth oracle tables, matched D6 / full learned arms, evaluation vs Ref-65) have **not been started**. They need an owner decision; the owner expressed doubt about whether LR3 is needed.
- Applying the WL114 K\* rule to LR3 Stage A's ladder gives **K\* = 96**: paint misses 1.2–1.3e-3 at 48 events. This would be fixed in the protocol before any LR3 learned evidence.

## 5. LR3 learned stages: protocol frozen, start deferred (owner instruction)

**Authorisation and start condition.** The owner authorised running the LR3 learned stages locally. They are to start **only after WL115 has finished, including its worklog**. A detached watcher (`watch114a.sh`) launches `chain114a.sh` once all of the following hold:
- `docs/worklogs/115_*WORKLOG*.md` is committed with a final-report / architecture-verdict section;
- no `ecro_sr115` python process is running;
- the GPU has been below 10 % utilisation for 10 consecutive minutes.

**Protocol.** `protocol/lr3_114a.json`.
- **K\* = 96.**
- WL102 data splits and seeds; a deep field to probe event 95.
- Matched arms with the unchanged train102 recipe: A (D6) and B (full), seed 10202. One predeclared rerun of both arms with seed 10203 if either collapses.
- Evaluation:
  - scene area light;
  - oracle tables from the same deep samples;
  - paired converged readouts;
  - a 4-spp operating point;
  - metrics102 definitions vs Ref-65 / Ref-7.
- The predeclared H1-LR3 verdict rule is in the protocol.

**Development runs** (throwaway, `results/ecro_lr3_114a/dev`, tiny sizes):
- The chain passed end to end.
- Deep-field throughput: 2.7 s per light at 64 spp, to event 96.
- Training: about 0.165 s per step with two arms in parallel.
- A numpy-2 scalar conversion in the copied `encoder_rows` (Mitsuba 3.6 returns 1-element arrays) was fixed. It does not change semantics.

## 6. Execution record of the LR3 learned stages (appended 2026-11-29)

**Start.** The watcher (`watch114a.sh`) stopped logging at 2026-11-27 00:47, before WL115 finished. It never launched the chain. After WL115's final report was committed (`2af5ad6`), the owner instructed the start. `chain114a.sh` was launched manually at 2026-11-27 15:52. It was unchanged from the freeze `f7eca99`: the same command, and the root `results/ecro_lr3_114a/primary`.

**Execution change (GPU utilisation; no scientific change; `fdc7a56`).**
- The frozen data step ran one generator process at about 10–37 % GPU.
- Two helper processes (`gen114a_par.py`) generated, beside it:
  - the val and test splits;
  - the train split in reverse order.
- They used gen114a's own functions and per-item seeds and skipped existing items. The frozen process then skipped the items the helpers had written.
- Data step: 15:52–16:10 (128 train / 16 val / 1 test items). GPU log: `logs/gpu_util.csv`.

**Training.**
- Matched pair A (D6) / B (full, K* = 96), unchanged train102 recipe, 24,000 steps, two arms in parallel.
- Speed about 0.165 s/step, GPU 98–100 %, about 4.2 GB per arm.

| Seed | A (D6) val whole rel L1 | B (full) val whole rel L1 | Note |
|---|---|---|---|
| 10202 | 1.0000 (collapsed) | 1.0000 (collapsed) | Predeclared rerun of both arms |
| 10203 | 1.0000 (collapsed again) | **0.110** | |

**The collapse happens early.**
- A at seed 10202: a loss spike at step 1000 (whole OWN 4.9e5), then a plateau at whole OWN ≈ 0.69 with zero-like outputs. The validation numbers of the two collapsed A runs are identical to 1e-9.
- A at seed 10203 and B at seed 10202: the same plateau from step 1000.
- B at seed 10203 descends normally: 0.17 at step 3000.
- The timing, at the end of the 500-step warm-up and peak learning rate 1e-3, points to an optimisation instability (dead outputs), not a representation limit. This is not investigated further: the frozen protocol does not allow a rescue.

## 7. Results (frozen evaluation; scene area light; converged 2 × 512 spp; `analysis/lr3_metrics.json`, `evaluation/114A/`)

GI vs the qualified full-depth reference Ref-65 (LDR RMSE, full frame):

| Image | LDR RMSE | Note |
|---|---|---|
| Learned B (full depth, seed 10203) | **0.0157** | HDR bias −1.9 % |
| Its own full-depth oracle table | 0.0152 | |
| Learned B vs its own oracle (learned error) | 0.0030 | |
| Local physical render to 96 events | 0.0141 | |
| D6 oracle table | 0.0998 | |
| Ref-7 (6-event reference) | 0.0963 | The truncation |
| Learned A (D6, collapsed) | 0.3376 | Zero-like HIGH |
| Learned B at the 4-spp operating point | 0.1166 | |
| TransGI (WL102), context only, not matched | 0.0775 | |

Region LDR RMSE of B vs Ref-65: rug 0.004, floor 0.010, walls 0.013, paint 0.016, cushions 0.020, sofa 0.025. The oracle F values are within 0.001 of these.

**Frozen H1-LR3 verdict: NOT EVALUABLE (collapse).** The criteria are computed but do not apply: B RMSE ≤ 0.5 × A, |bias| ≤ 5 % and learned error ≤ 1.5 × A + 0.005 would all hold, and no-collapse fails. The matched D6 arm collapsed in both seeds, so the predeclared comparison does not exist.

Descriptive, not a verdict:
- The full-depth arm that trained (B, seed 10203) reproduces its own full-depth oracle on LR3 (learned error 0.003).
- It is close to the 96-event physical render and removes the D6 truncation (0.0998 → 0.0157).
- One trained seed does not establish learnability; the A collapse means the D6-vs-full comparison is untested.

## 8. Status (appended)

- **WL114A LR3 learned stages: completed, verdict NOT EVALUABLE (collapse).**
- Not done, and an owner decision:
  - any investigation of the early-training collapse (warm-up / learning rate / initialisation);
  - any further seed or recipe change.
- Dynamic LR3 edits remain NOT_RUN.
- Nothing is adopted.
- Reproducibility:
  - freeze `f7eca99`;
  - execution helper `fdc7a56`;
  - chain log `results/ecro_lr3_114a/primary/logs/chain_progress.log`;
  - checkpoints `model_A`, `model_B` (seed 10203) and `model_*_s10202`;
  - figures and manifest in `evaluation/114A/`.
