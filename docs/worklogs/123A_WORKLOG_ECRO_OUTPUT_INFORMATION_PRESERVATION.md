# Worklog — WL123A ECRO Output Information Preservation (2026-12-08)

Suffix batch of WL123, owner brief of 2026-12-08 ("WL123A — ECRO Output Information Preservation"). Branch `ecro_dielectric` (worktree
`d01`). Machine: the local RTX 5080 (owner placement, 2026-12-08). Code `experiments/ecro_oi123a/` (imports `experiments/ecro_si123/`,
`ecro_d01b/`, `ecro_d01/` unchanged); raw outputs `results/oi123a/` (gitignored); reviewer package `evaluation/123A/`. WL123
(`docs/worklogs/123_WORKLOG_ECRO_SOURCE_INFORMATION_PRESERVATION.md`) is not modified.

Regime labels used below. **Stage A** = protocol `experiments/ecro_oi123a/protocol/oi123a.json` (freeze 10fb0fc9). **dev** =
development workloads (training C2 lights 0 / 1, development seeds); never evidence. Every metric is the WL119B Stage D / WL123 debiased
block metric (relative L2 against the exact probe, two independent camera seeds, launch-jackknife SE; three-state verdict at tolerance
0.05).

## 1 Question and scope

WL123 ended with the frozen outcome STOP_OUTPUT_DOMINANT: with the exact source, the ECRO output chain (the object's outgoing "sender"
table read by the room, and the 25 cm room patch readout) was itself inadequate on every gated ROI where the source loss was material
(sphere floor caustic HIGH 0.426 with the exact input; lens through-focal 0.608). WL123A asks whether the existing ECRO output chain can
preserve and deliver the required sub-cell transport information with a bounded, ECRO-compatible change (refinement first; an additive
sub-cell component only if refinement is insufficient), without replacing the representation.

- Preserved: ECRO identity, ER / material-local response ownership, the geometry-dependent coupling contract, LOW / HIGH ownership and R1
  counting, source linearity, checkpoints and training assets, WL119–WL123 code and verdicts (imported unchanged), main / production.
- Changed (experiment-local only): the resolution of the output tables where loss is attributed (sender and / or room readout).
- Not done: new architecture, dependency-aware execution, ray-traced HIGH, HIGH to LOW moves, bypass fields, per-ray state, multiple
  functional families, main merge, adoption, successor.

## 2 Implementation Fact

### 2.1 Stage A — output-chain attribution with the exact source (tracer123a, jobs123a, analyze123a)

- `tracer123a.Ctx` subclasses the unchanged WL123 Stage B tracer. Only the sender re-draw at the first entry of a class-1 probe walk
  into the object is generalised: `SND = (mode, level, m)` with mode SA (uniform point in the level-l object cell x direction uniform
  in the m = k x k sub-bin of the ECRO bin), S (point only) or A (direction only). Class-2 reads use the existing tracer_b probe modes at
  any (level, m). Class-1 room reads use the existing `pt1` (exact point) or `S1` at an L x L sub-cell of the 25 cm patch.
- Arms (combined HIGH arm = class-1 arm (readout r, sender s) + class-2 arm (sender s)): readout r in {pt, R1, R2, R4, R8}; sender s in
  {x (exact), SA<l>m<m> for l in 1, 2, 4, 8 and m in 1, 4, 16, 64, S<l>, A<m>}. Class 2: every sender spec. Class 1: readout ladder x {x,
  SA1m1}; full sender ladder at the exact readout on the gated through-lens view (L VTLL), a subset elsewhere; (R8, s) and (R4, s) for
  selected refined senders; (R1, SA4m16 / SA8m16 / SA8m64). Reference: c1_pt_x + c2_pt (the exact WL123 probes). WL123's ECRO output
  chain E.X = (R1, SA1m1); WL123's Stage A output arm A.X = (R1, x).
- Workloads: the WL123 held-out plan unchanged (S 16 lights x ZC / V0, O 8 x V0, L 25: VTLL 20 lights, V0 16); two camera seeds per
  view; new camera / probe seed bases 72 / 73. The confirmation set (S144–S159, the moved lens) is reserved for later stages.
- Frozen rules (analyze123a.RULES): adequate = verdict ADEQUATE and eps + SE <= 0.05; out_loss = (R1, SA1m1) HIGH INADEQUATE; an arm with
  pooled sender-entry exhaustion > 1e-3 cannot count as adequate; outcome A_NOT_EVALUABLE / A_NO_OUTPUT_LOSS / A_REFINEMENT_FEASIBLE
  (every gated out_loss ROI has an adequate finite combination) / A_PARTIAL / A_REFINEMENT_INSUFFICIENT.
- Focused tests (test123a, dev workloads S0 ZC and L1 VTLL): TA1 reduction to the WL123 probes (1e-5 of the image maximum), TA2 sender
  address (cell / sub-bin), TA3 room sub-cell address, TA4 cell measure, TA5 scale, TA6 superposition, TA7 exact-spec re-draw vs exact
  walk.

### 2.2 Stage A development exposure and pre-freeze changes (disclosed in oi123a_dev_notes.json)

- Dev (training lights, dev seeds; not evidence): S0 ZC floor caustic HIGH e_out 0.262 (sender alone 0.261, readout alone 0.003);
  L1 VTLL through-focal NOT_EVALUABLE (one small part).
- Changes before the freeze, made after dev data or the code review: TA1 tolerance (atomic float accumulation order), TA6 with zero-
  radiance light spheres (the lights are physical spheres), TA2 float32 boundary ties not counted (15 / 241,440 diagnostic mismatches,
  all within 3.4e-5 of an edge), the (R1, refined sender) combinations added, the exhaustion and missing-data rules, chain exit on error.

### 2.3 Stage A Amendment 1 (5542b315; execution only)

The first chain stopped at the focused tests: TA5 (scale) rebuilt the lens scene with doubled radiance, and lens scene rebuilds are not
path-reproducible in this Dr.Jit / Mitsuba build (~4e-5 relative; the same instance reproduces to 1e-11). Amendment 1 scales the emitter
radiance in place on the same scene instance; code paths of every arm, rules and outputs unchanged. The failed test record is kept as
`results/oi123a/primary/A/testsA_freeze_failed.json`.

## 3 Stage A Measurement (frozen outcome A_PARTIAL)

Run: 152 / 152 probe passes, focused tests 74 / 74, exact-probe contract ok on every gated ROI (energy 0.9993–0.9998), pooled sender-
entry exhaustion max 2.7e-4. Record `results/oi123a/primary/A/stageA.json`.

| gated ROI (HIGH) | e_out (R1, SA1m1) | readout alone (R1, x) | sender alone (pt, SA1m1) | sender spatial S1 / angular A1 | adequate finite combination |
|---|---|---|---|---|---|
| sphere ZC floor caustic | 0.425 | 0.000 | 0.425 | 0.406 / 0.131 | only (R1 or R8, SA8m64): 0.049 ± 0.001 |
| lens VTLL through-focal | 0.607 | 0.414 | 0.508 | 0.094 / 0.473 | none; best (R8, SA8m64) 0.057 INADEQUATE |

- Sphere floor caustic, class-2 single-factor ladders: S1 / S2 / S4 / S8 = 0.448 / 0.253 / 0.121 / 0.048; A1 / A4 / A16 / A64 = 0.144 /
  0.059 / 0.021 / 0.007; joint SA8m64 0.053.
- Lens through-focal, single-factor: readout R2 / R4 / R8 = 0.176 / 0.088 / 0.037 (R8 adequate with the exact sender); sender at the
  exact readout SA8m64 0.032 (adequate), SA4m64 0.039, A64 0.026.
- Receivers (gated) e_out 0.019 / 0.013; opaque ROIs <= 0.005.
- Uniform adequate state: sender 4096x the ECRO object table (sphere 25.2 M, lens 56.6 M entries vs 6,144 / 13,824); room 64x.

Observation: on the sphere the loss is entirely the sender table and is mainly spatial; on the lens both the readout and the sender carry
loss, the sender part mainly angular, and the two finite errors add so that the finest tested uniform pair still misses the tolerance.
By the frozen rule the outcome is A_PARTIAL (out_loss: both ROIs; feasible: the sphere floor caustic only), which enters Stage B.

## 4 Stage B design (candidate R, frozen before any Stage B evidence)

- Candidate R = selective two-tier refinement of the existing ECRO output tables (no global resolution increase): an ECRO slot (level-1
  cell x 64 bins) or a 25 cm room patch is flagged from the light-traced direct-source flux through the dielectric (exits per ECRO slot;
  first room hit per patch; exact oracle selection input), keeping the smallest set that holds Q = 0.999 of the squared flux density
  (object (f / A_cell)^2 A_cell, room (f / area)^2 area). Flagged slots read a fine tier, all others the ECRO tier.
- Fine tiers, chosen from the Stage A ladders by minimising the predicted eps_S(l)^2 + eps_A(m)^2 at l^2 m = 4096 with one extrapolation
  step: sphere SA16m16 (predicted 0.028), lens SA4m256 (0.012), room R16 (~0.016). Control sel0 = SA8m64 / R8 with the same masks;
  uni = the fine tiers everywhere (selection-loss control); selS / selR / uniS / uniR split sender and readout.
- State: the fine angular sub-bins are taken in the fine cell's frame and straddle ECRO bins, so the storable table is every fine entry
  whose domain meets a flagged slot (counted on a direction grid per fine cell; TB7 checks coverage), not one 4096 block per flagged
  slot. Cost rule: per dielectric family, the median over workloads of selective / uniform-fine total output state <= 0.25.
- Outcome (first match): B_NOT_EVALUABLE / B_REGRESSION / B_SUFFICIENT (sel adequate on both loss ROIs and the cost rule holds -> Stage D)
  / B_COSTLY / B_PARTIAL / B_INSUFFICIENT.
- A code review before the freeze changed the state count (realised fine entries), the lens slot weight (area-normalised), the cost
  median (one value per workload), added TB6 / TB7 and aligned the outcome text with the code; the realised-table direction grid gained
  rows towards the fine-frame pole after the development TB7 found sliver misses there. All of this precedes the primary Stage B run and
  is listed in `protocol/oi123a_b.json`.
