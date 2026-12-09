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

## 5 Stage B Measurement (frozen outcome B_PARTIAL; freeze 4db98195)

Run: 152 / 152 probe passes on the local RTX 5080 (2026-12-08 18:44–21:30), focused tests 35 / 35, exact-probe contract ok on every gated
and control ROI, no missing workload, read exhaustion max 3.5e-5 (c2_ref), sender-entry exhaustion <= 5e-9. Record
`results/oi123a/primary/B/stageB.json`.

| ROI (HIGH) | ECRO | candidate R (sel) | sel0 (SA8m64 / R8, same masks) | uniform fine (uni) | sender part sel / uni (selS / uniS) | readout part sel (selR) |
|---|---|---|---|---|---|---|
| sphere ZC floor caustic (loss ROI) | 0.425 | 0.096 INADEQUATE | 0.106 | 0.033 ADEQUATE | 0.096 / 0.033 | 0.001 |
| lens VTLL through-focal (loss ROI) | 0.608 | 0.027 ADEQUATE | 0.058 | 0.025 ADEQUATE | 0.019 / 0.017 | 0.011 |
| sphere ZC receiver (descriptive) | 0.276 | 0.099 | 0.101 | 0.017 | 0.099 / 0.017 | 0.002 |
| lens VTLL annulus (descriptive) | 0.129 | 0.063 | 0.065 | 0.002 | 0.063 / 0.000 | 0.000 |
| lens VTLL object (descriptive) | 0.569 | 0.049 | 0.091 | 0.048 | 0.036 / 0.034 | 0.035 |

(SE <= 0.005 everywhere in this table.)

- State: median selective / uniform-fine output state 0.101 (sphere, 16 workloads) and 0.081 (lens, 25); the cost rule (<= 0.25) holds.
  Selective state is still about 300x the ECRO output tables (median sel / base 329 sphere, 297 lens). Flagged fractions: 8.0 % / 7.4 %
  of the object slots, 0.7 % / 18.8 % of the room patches; realised / nominal fine entries 1.29 / 1.08.
- By the frozen rule the outcome is B_PARTIAL: candidate R is adequate on the lens through-focal ROI and not on the sphere floor caustic.

Observation: on the sphere the readout part is resolved (selR 0.001) and the remaining loss is the sender table. The fine tier applied to
every slot (uni / uniS 0.033) is adequate; the same tier on the flagged slots only (selS 0.096) is not, and the coarser tier on the same
masks (sel0 0.106) is close to sel. The remaining sphere loss therefore sits in slots outside the flux mask, not in the tier choice. The
same pattern holds on the descriptive sphere receiver and lens annulus ROIs.

## 6 Stage C design (candidate F, frozen 3bbd1a61 before any Stage C evidence)

- Entry (the designer's reading of the brief's Stage C condition, disclosed in `protocol/oi123a_c.json`): B is insufficient on the sphere,
  the loss is spread over many sender slots (only the all-slot fine tier recovers it), and the Stage A class-2 spatial ladder decreases
  about as h (S1 / S2 / S4 / S8 = 0.448 / 0.253 / 0.121 / 0.048), the behaviour of a piecewise-constant approximation of a field smooth on
  the sub-cell scale. Its first-order part is the smallest functional form with that content. This is an inference from convergence rates,
  not a measurement of the sub-slot field; the oracle arms are its test.
- Candidate F = one additive first-order term on every existing ECRO output entry, no selection, no resolution change: L_F(z) = L_base +
  (z - mu_V)^T Sigma_V^-1 E_V[(u - mu_V) L], the least-squares linear fit in the slot's own sub-slot coordinates (sender: 2 point + 2
  direction coordinates of the level-1 slot; room readout: the 2 patch coordinates) on the slot's valid set V (WL119B validity rule).
  mu_V, Sigma_V are geometry-only per-slot moments (jittered 12^4 grid; exact box moments for fully valid slots; no term if the valid
  fraction < 0.05 or min eigenvalue < 0.05 / 12). The term is zero-mean on V (the ECRO average is untouched), source-linear, and read by
  the same consumers as the ECRO tables (class-2 camera reads, the class-1 walk's entry into the object with the walk continuing from the
  weighted re-draw, the class-1 room readout).
- Oracle realisation: the exact table probe with the weight w = 1 + (u - mu_V)^T Sigma_V^-1 (r - mu_V) on the drawn sample, r the read's
  coordinates. Ablations of the same family (descriptive): FS (sender term only, exact readout), FR (readout term only, exact sender), Fsp /
  Fang (spatial / angular sender dimensions only). Controls on the same reads: the Stage B candidate R (sel) and the uniform fine tier
  (uni).
- State: object 5x and room 3x the ECRO tables (3 + 12 / 3 + 6 floats per entry), plus 14 geometry-only floats per object slot for the
  moments (shared by every scene with the same object shape).
- Non-negativity (the form does not guarantee it): per dielectric family, three parts — object sender under the class-2 counting
  (probe events >= 2) and under the class-1 counting (the object's own delta run to a source included), and the room readout with the F
  sender. For each, the pooled negative integral fraction of L_F over the valid sets (N_NN = 512 draws per slot / patch) minus a
  permuted-value noise floor must be <= 0.01.
- Outcome (first match): C_NOT_EVALUABLE / C_REGRESSION / C_SUFFICIENT (F adequate on both loss ROIs and the non-negativity rule holds
  for both families -> Stage D with F) / C_NONNEG_FAIL / C_PARTIAL / C_INSUFFICIENT.
- Pre-freeze changes (all in `protocol/oi123a_c_dev_notes.json`): an independent code review found that the first-draft weight 1 + 12
  sum (u - 1/2)(r - 1/2) is not zero-mean on partially valid slots (validity rejection; about +25 % for a constant field on the sphere's
  grazing ring) and that the non-negativity input lacked the class-1 convention and the room readout; both were fixed (valid-set
  moments; three-part rule), tests TC1 (iii) / TC6 / TC7 were added, and a second review found no blocking issue. The second development
  pass (development seeds, not evidence) showed the object class-1 part above the non-negativity threshold (excess 0.043 sphere, 0.039
  lens) and the sphere floor caustic with F at 0.171 (ECRO 0.259); the threshold and rules were not changed.

## 7 Stage C Measurement (frozen outcome C_INSUFFICIENT; freeze 3bbd1a61)

Run: 152 / 152 probe passes and 41 non-negativity jobs on the local RTX 5080 (2026-12-09 03:32–05:37; median 185 s per probe pass),
focused tests 37 / 37 on development data before any evidence, exact-probe contract ok, no missing workload, read exhaustion max 3.5e-5,
no sender-entry exhaustion. Record `results/oi123a/primary/C/stageC.json`.

| ROI (HIGH) | ECRO | F | F sender only (FS) | F readout only (FR) | F spatial dims (Fsp) | F angular dims (Fang) | R (sel) | uniform fine |
|---|---|---|---|---|---|---|---|---|
| sphere ZC floor caustic (loss ROI) | 0.425 | 0.226 INADEQUATE | 0.226 | 0.001 | 0.239 | 0.407 | 0.098 | 0.035 |
| lens VTLL through-focal (loss ROI) | 0.607 | 0.267 INADEQUATE | 0.240 | 0.165 | 0.485 | 0.293 | 0.027 | 0.025 |
| sphere ZC receiver (descriptive) | 0.276 | 0.133 | 0.133 | 0.000 | 0.141 | 0.264 | 0.099 | 0.018 |
| lens VTLL annulus (descriptive) | 0.129 | 0.048 | 0.052 | 0.004 | 0.114 | 0.059 | 0.064 | 0.003 |
| lens VTLL object (descriptive) | 0.568 | 0.297 | 0.249 | 0.233 | 0.473 | 0.316 | 0.049 | 0.048 |

(SE <= 0.002 on the loss ROIs. FS / FR make the other table exact; Fsp / Fang keep the F readout term.)

- Paired contrasts on the loss ROIs: gain over ECRO 0.199 ± 0.001 (sphere), 0.340 ± 0.002 (lens); F minus R −0.128 ± 0.001 / −0.240 ±
  0.002 (F worse than R on the same reads).
- Controls (sphere / lens receivers, opaque floor) adequate for every arm; no regression.
- Non-negativity (luminance; pooled over 16 sphere / 25 lens workloads): object sender, class-2 counting: negative fraction 0.0080 /
  0.0021 (excess over the floor 0.0075 / 0.0020, holds); object sender, class-1 counting: 0.0456 / 0.0361 (excess 0.0435 / 0.0350,
  **fails**); room readout: excess 0.0002 / 0.0000 (holds). No slot lacked a term (valid fraction >= 0.63; 1,100 / 2,048 sphere and
  1,779 / 4,608 lens slots are partially valid).
- State: F stores 5x the ECRO object table and 3x the room table (median 4.56x total), plus 14 geometry-only floats per object slot for
  the valid-set moments (8.2x total with them). Oracle probe cost per arm (median per pass, not a deployed runtime): c1_F 23.2 s vs
  c1_base 20.1 s; c2_F 16.7 s includes the one-time moment table (about 10–16 s per scene).
- By the frozen rule the outcome is C_INSUFFICIENT (F adequate on no loss ROI). The non-negativity rule would also have failed.

Observation: the first-order term removes about half of the ECRO error on both loss ROIs. On the sphere the gain comes from the spatial
sender coordinates, on the lens mainly from the angular ones and from the readout term, matching the Stage A attribution. It stays well
above the selective refinement R and the uniform fine tiers. The rendered F images carry visible per-read signed-weight noise; the
debiased metric removes that variance, so the residual reported here is bias. The class-1 sender convention, which includes the
object's own delta run to a source, holds the sharpest structure and is where the linear term most often goes negative.

## 8 Answers to the brief's questions (oracle level: exact source, exact local transport)

- **What caused the WL123 output loss?** Sphere floor caustic: the object sender table only (readout part 0.000), mainly its spatial
  resolution (S1 0.406, A1 0.131). Lens through-focal: the room readout (0.414) and the sender (0.508, mainly angular), adding up.
- **Could existing ECRO refinement resolve it?** Lens: yes at oracle level — selective two-tier refinement R reaches 0.027 with a
  median 0.08 of the uniform fine output state (about 300x the ECRO output tables). Sphere: not with the tested selection — R leaves
  0.096; the same fine tier on every slot reaches 0.033 (about 4096x the ECRO sender table).
- **Did a functional extension add utility?** No measurable utility over refinement: F (5x / 3x state) halves the ECRO error but is
  worse than R on both loss ROIs and its class-1 sender part fails non-negativity.
- **Did the added information reach the intermediate transport?** Yes in the oracle: R and F both act through the class-1 entry re-draw
  (the walk continues from the refined / weighted sender sample) and through the readout; the sender-only and readout-only arms show
  each part's effect separately (Stage B selS / selR, Stage C FS / FR).
- **How much of ECRO's learned / execution assets can be preserved?** Unmeasured. Every arm used exact tables; Stage D (practical source,
  EXC realisations, checkpoint / generator preservation) was not reached. Learned integration is unverified.
- **Actual added cost?** Measured as output state only: R about 300x the ECRO output tables (lens adequate), uniform fine tiers 4096x
  sender / 64x room (both adequate), F 4.6x (8.2x with moments; not adequate). Runtime of a deployed candidate is unmeasured; the oracle
  probe timings are not deployment costs.
- **Minor integration issue or representation-level redesign?** Not decided by this evidence (see §9).

## 9 Architecture Verdict and completion class

Verdict at oracle level: no bounded modification tested here resolves both loss ROIs. The lens through-focal loss is resolved by
selective output refinement at about 300x the ECRO output state; the sphere floor caustic needs the fine sender tier outside the
light-flux mask, and the one functional candidate does not reach tolerance. Nothing is adopted; ECRO's canonical architecture is
unchanged.

Completion class (brief): **D** — the batch question cannot be answered yes or no from this evidence, and the gaps are specific:
(i) for the sphere, which sender slots need the fine tier is not identified by the light-traced direct-flux mask (selection loss
0.063); whether any ECRO-available selection reaches tolerance at bounded state is unmeasured; (ii) for every candidate, practical
source acquisition, EXC transmission and learned / checkpoint-preserving integration are unmeasured; (iii) whether about 300x output
state (the only adequate selective configuration) counts as a practical trade-off is a decision the evidence does not make. The facts
that bear on class C are recorded above: the only configurations adequate on the sphere are uniform fine sender tiers (4096x).

## 10 Reproducibility

- Code: `experiments/ecro_oi123a/` at the freezes 10fb0fc9 (+ amendment 5542b315), 4db98195, 3bbd1a61; protocols
  `protocol/oi123a.json`, `oi123a_b.json`, `oi123a_c.json` (code hashes; `make_protocol*.py check` passes) with development notes.
- Chains: `chain123a.sh`, `chainB123a.sh`, `chainC123a.sh` (each: hash check, focused tests on development data, probe jobs, analysis),
  NPAR 4 on the local RTX 5080, Mitsuba / Dr.Jit 0.4.6 and torch 2.8 cu128 in `external/8dna26/.venv-cu128`.
- Seeds: listed in the job docstrings (bases: Stage A cam 72 / probe 73; Stage B cam 82 / probe 83 / mask 84; Stage C cam 92 / probe
  93 / nonneg 94); development passes use the SI123A_DEV prefix.
- Raw data: `results/oi123a/primary` and `results/oi123a/dev` in worktree d01 (gitignored), kept.
- Reviewer package: `evaluation/123A/` (index.html, index.pdf, manifest.json with sha256; figures from figA / figB / figC123a.py with
  one residual scale 1.9812, package123a.py).

## 11 Unresolved questions

- Which ECRO-available information identifies the sphere sender slots whose fine tier matters (they lie outside the direct-flux mask)?
- Do R's lens gains survive practical source acquisition and finite EXC realisations, and can a learned ECRO generator produce the
  refined tables while keeping its checkpoint?
- What runtime does a refined (or functional) output table add in a deployed ECRO execution?
