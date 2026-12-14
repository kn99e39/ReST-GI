# Worklog — LR3 ECRO Training Collapse Attribution (2026-11-30)

**Class:** suffix batch WL114B, a dependent follow-up of WL114A. Diagnostic only: no architecture decision, nothing adopted.

**WL114A is unchanged.** Its frozen verdict (NOT EVALUABLE, collapse), protocol, checkpoints and worklog stay as they are. No new LR3 learned evaluation was started.

**Owner instruction (2026-11-29):** "investigate the cause of the collapse; use LabServer69".

## 1. Question

In WL114A, ECRO training on the Living Room 3 (LR3) dataset fell to a zero-like output in three of four arm × seed runs:
- A (D6) at both seeds;
- B (full depth) at seed 10202.

WL114A read the timing (the end of the 500-step warm-up, peak lr 1e-3) as an optimisation instability. It did not investigate further, because the frozen protocol allowed no rescue.

WL114B asks what drives the collapse. It does this by changing one variable at a time in an exact reproduction of the train102 recipe.

## 2. Setup

- **Code:** `experiments/ecro_lr3_114b/diag114b.py` (`ca48188`), `chain114b.sh` (`0df5e2d5`), `summ114b.py`. Protocol: `experiments/ecro_lr3_114b/protocol/wl114b.json`, written before the variant runs.
- **Reproduction:** each run replays the frozen WL114A / train102 loop step by step. That covers seeding and RNG call order, model construction (735,664 parameters), Adam, item order, the OWN loss, the warm-up + cosine schedule and clip 10.
  - Locally (torch 2.7.1), V0 reproduces WL114A A seed 10202 bit-exactly (identical 500-step mean losses).
- **Variants:** exactly one change each.

  | Tag | Change |
  |---|---|
  | V0 | original |
  | VEPS | Adam eps 1e-8 → 1e-16 |
  | VLR | peak lr 1e-3 → 3e-4 |
  | VWU | warm-up 500 → 2,000 steps |
  | VDEN | OWN denominator global floor 0.05 → 0.5 × the item's global target mean |
  | VZERO | cells whose full target is exactly 0 are excluded from the three loss means |

- **Grid:** 6 variants × depth {D6, F (full, K* = 96)} × seeds 10202–10207 = 72 runs.
  - Each run is 2,000 steps on the WL114A dataset (sha256-verified copy).
  - LabServer69 RTX 3090 (torch 2.3.1+cu121).
  - Two concurrent processes, because the GPU was shared with another project's job. About 600 s per run.
  - 2026-11-29 15:52 → 21:44 UTC.
- **Collapse rule:** final validation whole relative L1 ≥ 0.99 (the WL114A rule). Also logged at every step:
  - prediction / target;
  - per-head output and pre-activation statistics;
  - per-module gradient norms;
  - the loss decomposition by target decile and for exactly-zero-target cells.
- **Execution notes (no scientific effect):**
  - The first server chain stopped after the six D6 V0 runs: a bound-lambda bug in the F validation objects. The bug was fixed in `ca48188` and those six runs were kept.
  - A four-process relaunch ran out of memory beside the other job and was relaunched with two processes. The resume skipped finished runs.

## 3. Facts established before the variant runs

**LR3 targets contain many exact zeros.**
- 35 % of (light, patch) pairs and 45 % of (patch, bin) cells have an exactly zero full-depth HIGH target, although their probe counts are valid.
- 2,864 of 8,051 patches are zero in every bin. They are structurally dark.
- Positive targets span 5e-6 (p1) to 7 (max).

**Effect on the OWN loss.** The OWN denominator is the per-patch target mean plus 0.05 × the item's global mean. For a zero-target patch it falls to the global floor alone, so any positive prediction there is weighted heavily.

## 4. Results (2,000 steps, 6 seeds per cell)

| Variant | D6 collapsed | F collapsed | D6 val whole rel L1 | F val whole rel L1 | Min prediction / target, steps 1–1,000 |
|---|---|---|---|---|---|
| V0 original | **3 / 6** | **3 / 6** | 0.27–0.57 if trained | 0.24–0.59 if trained | 7e-15 – 7e-6 |
| VEPS eps 1e-16 | **4 / 6** | **3 / 6** | 0.27–0.29 if trained | 0.26–0.70 if trained | 4e-18 – 4e-5 |
| VLR lr 3e-4 | 0 / 6 | 0 / 6 | 0.62–0.91 | 0.42–0.61 | 5e-4 – 2e-3 |
| VWU warm-up 2,000 | 0 / 6 | 1 / 6 | 0.25–0.29 | 0.23–0.27 (+1 collapsed) | 5e-4 – 3e-3 |
| VDEN floor 0.5 | 0 / 6 | 0 / 6 | 0.230–0.236 | 0.192–0.205 | 3e-2 – 6e-2 |
| VZERO zero cells excluded | 0 / 6 | 0 / 6 | 0.247–0.269 | 0.227–0.242 | 7e-3 – 2.5e-2 |

V0 agrees with WL114A at every overlapping case:
- D6 collapses at 10202 and 10203;
- F collapses at 10202;
- F trains at 10203.

**V0 mechanism** (`living_room_3_ECRO_original_recipe_collapse_timeline.png`):
1. **Plunge (all 12 runs, steps 60–100, lr ≤ 2e-4).**
   - Prediction / target falls from about 1 to 1e-2 – 1e-6.
   - Before the plunge, exactly-zero-target cells carry 76–82 % of the OWN loss: 0.81–0.82 for D6, 0.76–0.77 for F, mean of steps 1–60.
   - The mean pre-clip gradient norm is about 68, so clip 10 binds.
   - All four softplus heads' pre-activations fall (e.g. c −2 → −14). After the plunge the zero-cell loss share is about 0.
2. **Dip phase (steps 100–1,000).** The model sits at a very low output. Gradient norms are mostly small but spike to 1e3 – 3e5. Clip 10 is binding, and the learning rate approaches its 1e-3 peak.
   - **Collapsed runs:** spikes > 1e3 in 5 of 6.
   - **Recovered runs:** spikes > 1e3 in 2 of 6.

   This is an association only.
3. **Outcome.**
   - **Recovered runs:** the output climbs back.
   - **Collapsed runs:** after a final drop at steps 260–830, most c-head outputs stay below 1e-6 (81–99 %). The gradient norm falls to 1e-5 – 1e-10 and never recovers. These are dead softplus heads.

**Single-variable readings** (descriptive; 12 runs per variant):
- **Adam eps (VEPS) does not prevent the collapse** (7 / 12 vs V0 6 / 12). A stalled Adam update below eps is not the cause.
- **Smaller steps (VLR, VWU) prevent the death in 23 of 24 runs.**
  - The plunge still happens, but it bottoms out at 5e-4 – 3e-3 instead of 1e-6 – 1e-15.
  - Gradient spikes are smaller: maximum 6e2 / 9e2.
  - VLR learns more slowly within 2,000 steps (validation 0.42–0.91).
- **Reducing the weight of zero / low-target cells (VZERO, VDEN) removes the deep plunge.**
  - Minimum prediction / target stays at 7e-3 – 6e-2.
  - No collapse in 24 of 24 runs, at the original learning rate and warm-up.
  - Validation at 2,000 steps is the best of the grid: VDEN 0.19–0.24, VZERO 0.23–0.27.
  - VZERO changes only the treatment of the exactly-zero cells, so they alone are enough to drive the plunge to the dangerous depth.

**Attribution (supported within this design):**
- The collapse is a two-stage optimisation failure of the train102 recipe on LR3:
  1. The OWN loss, dominated by the structurally dark exactly-zero-target cells through a near-zero denominator, drives the whole product-of-softplus output down by 2–15 orders of magnitude during the warm-up.
  2. Clipped high-learning-rate updates around the peak then push the heads into the saturated softplus region, where the gradient vanishes.
- Whether a run dies or recovers depends on the seed.
- Either removing the zero-cell weighting or using smaller steps prevents the death. Adam eps does not.
- This is not a representation limit.

## 5. Limits

- **Short runs.** 2,000 steps only.
  - The cosine phase after warm-up is compressed: 1,500 steps instead of 23,500. The learning rate in steps 500–2,000 is therefore lower than in a full WL114A run, so V0's death count is if anything an underestimate.
  - A later death in a 24,000-step run cannot be excluded for any variant.
- **Validation is not comparable as quality.**
  - Values at 2,000 steps are early-training readings, not converged quality.
  - VDEN and VZERO change the loss weighting, so their validation numbers are not a like-for-like fidelity comparison.
- **Scope.** One dataset (LR3) and one model. Six seeds per cell, so the counts are descriptive.
- **No combination was tested.** No variant is proposed as a recipe.

## 6. Status

- **WL114B: completed.** The collapse is attributed to an optimisation interaction (described above). It is not a representation limit.
- WL114A's verdict NOT EVALUABLE is preserved.
- Not done, and an owner decision:
  - any recipe change for LR3 learned training;
  - any rerun of the matched D6 / full comparison.
- Nothing is adopted.

**Artifacts.**
- `evaluation/114B/`: two figures, `wl114b_summary.json`, manifest.
- Raw logs: `results/ecro_lr3_114b/server/` (72 `result_*.json`, `steps_*.jsonl`, `logs/`), also on LabServer69 under `~/rest_wl114b/results`.
