# Worklog — WL129A Persistent Spatial Carrier and Relation Addressing Qualification (2026-12-14)

`ecro_lr3_adapter` · LabServer69 (RTX 3090, shared with the TransGI session) · suffix batch of WL129

## Question

WL129 left two contracts of the B1 object-local persistent carrier open:

- the numerical correctness of surface addressing and rigid correspondence (C1 round trip; posed barycentric test);
- the dynamic validity of conservative relation invalidation (C7: changed relation records outside every dependency set).

WL129A asks whether those failures are reproducible, what causes them, and whether one isolated, minimally changed candidate
(B1-Q) closes them under explicitly separated criteria. Seven items are judged separately:

1. persistent identity;
2. surface addressing;
3. rigid correspondence;
4. receiver-label stability;
5. conservative relation validity;
6. selective invalidation utility;
7. cross-process reproducibility.

There is no aggregate score.

**Not in scope** (brief):
- another APF candidate, or any change to A1;
- changes to the 25 cm support, the patch count, the angular bins or the ray budget;
- Angular Stratification or Adaptive Relation Sampling;
- padding tuned to observed misses, threshold relaxation, or ignoring changed labels;
- using the full-rebuild difference as a predictor;
- approximate stale reuse, or a production relation-update subsystem;
- generator or OWN changes, H1 / H2 implementation, dielectric work;
- dynamic repartitioning, scaling or non-rigid support;
- reopening BMW27 static fidelity;
- starting the next batch.

No successor is authorised.

## Sessions and provenance

- **Brief.** The owner's WL129A brief of 2026-12-14. It was classed as a suffix of WL129: a dependent evidence-gap follow-up
  under preserved architectural contracts.
- **Placement.** The owner chose LabServer69.
  - **Coordination with TransGI.** At the owner's question, the TransGI session was asked how to share the GPU.
  - **TransGI's reply.** ReST-GI has priority. New TransGI stage-B jobs wait on `/tmp/transgi_admit.lock`.
  - **How the lock was used.** The primary chain held that lock for its whole duration: 01:35–02:04 KST. TransGI jobs that
    were already running continued.
  - **Not coordinated.** The earlier small diagnosis and probe jobs (≤ 4.3 GB) ran alongside TransGI without explicit
    coordination.
- **Design.** [ADAPTIVE_SPATIAL_CARRIER_WL129.md](../plans/ADAPTIVE_SPATIAL_CARRIER_WL129.md) §6.
- **Protocol.** `experiments/ecro_cq129a/protocol/cq129a.json` (`cq129a_v1`), frozen in `cb933bb0` before the primary run.
- **Code.** `experiments/ecro_cq129a/`.
- **Arms.**
  - B1-Historical: WL129's `Ctx129(kind='B1')`, unchanged.
  - B1-Q: the candidate.
  - B0: identity control only.
  - A1: archived, NOT_RUN.

## Pre-freeze diagnosis (development evidence; not used for any verdict)

The WL129 failures were reproduced and attributed with diagnosis scripts:
- `diagI_129a.py`, `diagI_exact129a.py`: the C1 round trip;
- `diagII_129a.py`: the posed barycentric excess;
- `diagIII_129a.py`: per-record comparison of origin, direction, t, primitive, hit, normals, side, patch, bin and validity;
- `diagC_129a.py`: a census of coincident surfaces.

Their outputs are kept in `results/cq129a/diag/` and are copied as `diag_*` into the reviewer package.

### Surface addressing: BMW27's 18 round-trip disagreements

- **Where they lie.** All 18 points lie on float64 clip pieces of the two large `Floor__00__Floor` triangles (edges 16–24 m).
- **What those pieces are.** Each piece has an area between ~1e-30 and ~1e-16 m², and its vertices sit within ~1e-15 m of a
  25 cm cell plane.
- **Exact re-clip.** An exact rational re-clip of those triangles has no counterpart for any of the 18 pieces. The float
  clipper produced 4,734 fans on one triangle where the exact clip gives 4,728.
- **Effect on ownership.** The lookup still returns a patch of the same object and face class. Ownership and measure are
  unchanged (the pieces carry no measurable area). The disagreements are clip-artifact slivers, not addressing ambiguity.
- **Scope.** LR3, H1, H2 and H3 have no disagreement.

### Rigid correspondence: the posed barycentric excess

**Moved objects.** The WL129 excess (up to 1.8e-3 on LR3 and 9.4e-4 on BMW27) occurs at moved steps.
- The renderer's float32 posed vertices differ from the exactly posed vertices by their own rounding r. The displacement of
  every violating vertex is at most 1.0000000x r.
- Against the exactly posed float64 triangle the excess is ≤ 1e-11, and 0 in the object frame.
- A barycentric excess is not a distance. It grows without bound on thin triangles, for example the BMW27 wheel roundel:
  aspect 562, height 12 µm.

**Stationary objects.** The four stationary BMW27 violators (1.1e-5) lie on a needle triangle in
`lightsInterior__00__HeadlightChrome`: height 58 nm on 37.6 mm edges, aspect 6.5e5. There the float64 barycentric
computation itself is ill-conditioned.

### Receiver-label instability: the WL129 uncovered records

LR3 (vase 898, sofa 1 / 431 / 439) and BMW27 wheel (3 / 3):
- **LR3.** Every uncovered record is a ray that meets two coincident primitives of different objects at the same float64
  distance (Δt ≤ 1e-12 m). The two primitives have the same orientation and n·n′ = 1: `Walls` and `WhitePaint_0001`; the
  floor and `WhitePaint_0002–0004`. After the OptiX acceleration structure is rebuilt for the edit, the tracer reports the
  other primitive.
- **BMW27.** The three records are the same kind of tie inside one object: back-to-back coincident triangles of opposite
  orientation, so the side (`front`) flips.
- **Unchanged fields.** Origin, direction, bin and validity are unchanged in every case.
- **Consequence for the rule.** These records are outside every geometric dependency set. The WL129 frozen rule also missed
  them, even though it reads the full rebuild. They are label instability, not missed dependencies.

**Census of coincident primitives** (T0, DELTA = 2 ulp32 of the scene diagonal):

| case | coincident pairs | triangles in pairs | notes |
|---|---:|---:|---|
| BMW27 | 7,544 | 10,112 | 32 object pairs (roundels, reflectors, car shell, interior) |
| LR3 | 91 | 80 | 4 object pairs |
| H1 | 38 | 28 | floor–stool, floor–pillar (opposite orientation) |
| H2 | 26 | 20 | floor–slab (opposite orientation) |
| H3 | 0 | 0 | — |
| R1 (fixture, eval T0) | 46 | 48 | built-in boundary cases |

Connected components have at most 46 members (LR3) and 32 (BMW27).

### Fixes made before the freeze

The candidate design follows from the diagnosis (plan §6). An independent reviewer subagent read the pre-freeze code. Every
finding was fixed before the freeze:

| # | finding | fix |
|---|---|---|
| 1 | the canonical primitive of a back-to-back pair could be the non-facing triangle | facing-first key |
| 2 | partnership is not transitive | candidates over coincidence components |
| 3 | the final-T0 check compared per-evaluation diagnostic flag bits | canonical record + persistent bit 2 |
| 4 | the detection grid was not padded | padding by DELTA |
| 5 | return-to-T0 was skipped at a near-identity pose | descriptive `end_vs_T0` instead |
| 6 | item IV read an H repeat | Q repeats only |
| 7 | the residual margin ignored the ray–plane denominator | margin with the denominator; disagreements outside the margin counted |
| 8 | the step-0 pair hash was missing | added |
| 9 | item VI counted identity-pose steps in T0 mode | excluded |
| 10 | an empty-selection crash | guarded |
| 11 | the fixture docstring was wrong | corrected |

One more change was made during development. The float64 Ericson closest point gave a false 6.4e-6 m on the R1 needle, so
screened vertices are evaluated in exact rational arithmetic in a fork pool of 8 workers.

### Development smokes (`devQ_129a.py`, probe chains)

These preceded the freeze and are not evidence. They exercised every case once:
- WL129 failures reproduced;
- B1-Q coverage 1 and reconstruction exact;
- CSA reference disagreement 0;
- correspondence 0 failures.

The probes also gave the timing estimate for the primary run.

## Frozen design (summary; the protocol is authoritative)

### B1-Q

The tables, the lookup and the relation statement are bitwise B1. The only change is coincident-surface canonical addressing
(CSA) of the receiver, used only on a tie or a residual. Everything else keeps the historical address and end point bit for
bit.
- **Coincidence tables.** Coplanar triangle pairs within DELTA with a positive overlap. They are detected on the renderer's
  float32 posed vertices and updated incrementally under edits.
- **Candidates.** The members of the reported primitive's component whose triangle contains the ray's plane hit within
  EPS_X = DELTA.
- **Canonical primitive.** The smallest key: the global id, plus 2^31 if the triangle does not face the ray.
- **Residual flag.** A persistent flag, set when the reported primitive fails its own float64 test.

### Record

(hit, bin on hit records, segment). The bin of a non-hit record is computed from patch 0's frame in WL129. It is not part of
the relation and is canonicalised.

### Legit invalidation rule

The rule reads only the stored state and the mover poses. A record is invalid if:
- its sender is on a mover; or
- its stored receiver is on a mover; or
- its stored segment meets the previous or the current mover box, padded by 1 mm; or
- it carries the residual flag.

The WL129 frozen rule, which reads the full rebuild, is reported only as a reference.

### Modes

- **Consecutive.** T_prev → T_cur on the reconstructed chain state: what an incremental system holds.
- **T0.** T0 → T_cur on the T0 state.

### Cases

- The five WL129 cases: H1, H2, H3, LR3 and BMW27 smooth NoGlass. That is 28 edit steps, with the edits unchanged.
- R1, a synthetic numerical-boundary fixture (`fixQ129a.py`, 4 steps):
  - a floor diagonal through cell corners;
  - paint coplanar with a wall, same orientation, another object;
  - a back-to-back sheet inside one object;
  - a contact crate;
  - a mover carrying a needle triangle.

R1 enters every verdict and can make one fail. It is never the only evidence for SUPPORTED.

### Criteria (frozen)

- **I.** N, ids and areas identical, and frame transport error ≤ 1e-6, at every step. Every return-to-T0 evaluation is
  record-exact.
- **II.**
  - Every round-trip disagreement is a piece with no exact counterpart, looked up to the same object and class.
  - The lookup GPU/CPU agreement is 1 (1,048,576 rays at T0 and 262,144 per step).
  - CSA GPU = CPU float64 reference outside a 1e-12 m·(1 + |t|) / |den| margin, and the canonical address equals the CPU
    lookup.
- **III.**
  - The original test (barycentric excess ≤ 1e-5) is reported as measured.
  - Replacement (a): the distance to the exactly posed triangle is ≤ 64·eps64·s.
  - Replacement (b): the distance to the renderer's float32 triangle is ≤ r + 64·eps64·s.
  - Both hold for every piece vertex at every pose. Exact rational evaluation decides wherever the float64 screen is not
    conclusive.
- **IV.** For B1-Q:
  - zero changes outside the dependency set, on every step and mode;
  - zero residual flags;
  - every repeat bitwise.
- **V.** For B1-Q:
  - legit-rule coverage exactly 1;
  - the reconstructed state record-exact and operator-numeric equal to the full rebuild, on every step in both modes;
  - incremental pairs equal to full detection;
  - no residual flag of the full rebuild outside the invalidated set.
- **VI.** The invalidated fraction is ≤ 0.25 on every moved step in both modes.
- **VII.** Table, pair and B1-Q record hashes are identical across 3 independent processes, acceleration-structure rebuilds
  and scene reloads.

## Execution (2026-12-14, LabServer69)

- **Chain.** `chain129a.sh`, detached. It holds the TransGI admission lock and runs three lanes in parallel:
  - bmw;
  - lr3;
  - H1, H2, H3, R1.

  Each lane runs `eval129a.py` and then `repro129a.py` three times per case. The analysis runs at the end.
- **Run time.** RUNNING from 01:35:33 KST; the last stage (analysis) finished at 02:04:34. All 25 stage statuses are DONE and
  none failed. The 20 deployed files match the freeze manifest `FREEZE_cb933bb0.sha256` (sha256).
- **Chain status defect (execution reporting only; disclosed, not amended).** The chain's final line counts failed stages
  with `fail=$(grep -l FAILED … | wc -l)` under `set -Eeuo pipefail`.
  - With zero failures grep exits 1. The pipeline then fails and errexit ends the shell silently. As a result
    `chain129a.status` was never updated from `RUNNING` to `DONE failed_steps=0`.
  - The GPU sampler had already been stopped, and the lock was released when the shell exited.
  - Every stage status and output was checked directly. No result, verdict or stage depends on that line. The frozen
    script is kept as it was.
- **Resources (descriptive).**
  - GPU utilisation over 175 samples at 10 s: mean 13 %, median 0 %, peak 7.6 GB. This includes concurrent TransGI jobs.
  - The workload is CPU-bound: coincidence detection, exact rational correspondence and the CPU CSA reference.
  - All timings are contended.

## Results (`results/cq129a/primary/`; frozen mapping in `analysis.json`)

### A. Reproduction of the WL129 failures (B1-Historical)

Every WL129 case reproduces:
- relation change counts, per-step lookups and posed barycentric maxima are equal to WL129;
- the round-trip disagreements are 18 on BMW27 and 0 elsewhere;
- the frozen-rule uncovered records are:
  - LR3 vase: 898;
  - LR3 sofa: 1 / 431 / 439;
  - BMW27 wheel: 3 / 3 / 0.

One difference: WL129's T0 GPU lookup counted 770,965 hits against 770,969 here. Both have agreement 1, so it is recorded
as `gpu_lookup_T0_both_agree_1`.

### I. Persistent identity — SUPPORTED

- **Every step of every case.** N, the patch ids and the areas are bitwise identical, and the frame transport error is 0.
- **Return to T0.** Every return to a bitwise identity pose (LR3 sofa, H1 stool, H2 ×2, H3, R1) is record-exact for both
  arms, and B1-Q's residual flag is equal too.
- **Near-identity ends.** Edits that end at a near-identity pose (deviation 3e-17 to 2e-16) are also record-exact
  (descriptive).
- **Final T0.** The final T0 after all edits equals T0 for H and for Q, with every Q flag bit equal.
- **B0 control.** A rebuild shifts the ids of stationary patches on most steps: BMW27 2,505–9,379, LR3 3,691–7,143, H2 0–126.
  This is the identity B1 removes.

### II. Surface addressing — SUPPORTED (replacement criterion); original C1 not passed as written

| case | round-trip points | disagreements | exact-clip artifacts | same object & class | lookup agree T0 (H / Q) | CSA tie records (all poses) | CSA disagreement (canonical / address) |
|---|---:|---:|---:|---:|---|---:|---|
| BMW27 | 3,501,963 | 18 | 18 | 18 | 1 / 1 | 374,888 | 0 / 0 |
| LR3 | 2,835,156 | 0 | 0 | — | 1 / 1 | 213,644 | 0 / 0 |
| H1 | 9,624 | 0 | 0 | — | 1 / 1 | 0 | — |
| H2 | 12,180 | 0 | 0 | — | 1 / 1 | 0 | — |
| H3 | 10,992 | 0 | 0 | — | 1 / 1 | 0 | — |
| R1 | 23,913 | 0 | 0 | — | 1 / 1 | 102,089 | 0 / 0 |

- **Step lookups.** Agreement is 1 for both arms at every step, and the explicit-vs-historical disagreement is 0.
- **CSA reference.** No disagreement on candidate count, canonical primitive or residual flag, inside or outside the margin.
- **Original C1.** WL129's C1 (round-trip agreement = 1) still fails on BMW27 with 18 disagreements. It is not declared
  passed.

### III. Rigid correspondence — SUPPORTED (replacement criterion); original barycentric test fails as written

| case | original max barycentric excess | vertices > 1e-5 per step | replacement (a) max ratio | replacement (b) max ratio | exact evaluations | float64-screen fails (exact pass) |
|---|---:|---|---:|---:|---:|---:|
| BMW27 | 9.41e-4 | 4,707 / 5,924 / 4 | 0.0216 | 0.9999992 | 478,247 | 328 |
| LR3 | 1.77e-3 | up to 38,032 | 0.0314 | 0.9999998 | 2,415,284 | 80,780 |
| H1 | 3.1e-7 | 0 | 0.0170 | 0.9999997 | 1,629 | 0 |
| H2 | 2.6e-7 | 0 | 0.0109 | 0.9999995 | 2,149 | 0 |
| H3 | 7.9e-8 | 0 | 0.0090 | 0.9999994 | 867 | 0 |
| R1 | 0.210 | 7 / 6 / 5 / 0 | 0.0145 | 0.9999996 | 1,398 | 10 |

- **Replacement criteria.** No vertex fails (a) or (b) anywhere.
- **Criterion (b) is tight by construction.** Where a piece vertex is a triangle vertex, its distance to the float32 triangle
  equals that vertex's rounding r. So the maxima are 1 − O(1e-6), and only the 64·eps64·s term separates them from the limit.
  (b) is a consistency check against the renderer's representation. (a) is the correspondence statement.
- **Float64 screen.** It reported 80,780 false failures on LR3 (needle and thin triangles); the exact evaluation decided all
  of them as passes.
- **Original test.** The original posed barycentric test fails on LR3, BMW27 and R1, and is not declared passed.

### IV. Receiver-label stability — SUPPORTED (B1-Q); B1-Historical fails as in WL129

- **B1-Q.** Zero changed records outside the dependency set on every step of every case, against both the previous full
  state and T0. Zero residual flags at every pose. Every same-process repeat is bitwise.
- **B1-Historical, unexplained changes.**
  - LR3 vs previous: 898, 898, 1, 432, 60, 439.
  - LR3 vs T0: 898, 1, 431, 439.
  - BMW27: 3 / 0 / 3 vs previous; 3 / 3 / 0 vs T0.
  - Every one is a coincident tie (pre-freeze mechanism above).
- **Ties at every pose.** BMW27 93,722; LR3 21,351–21,375; R1 20,401–20,444. CSA resolves every one to the same canonical
  primitive.
- **R1.** B1-Historical shows no unexplained change on R1 under its 4 steps: the tracer happened to resolve R1's ties the
  same way after each rebuild. R1 therefore tests B1-Q's addressing but does not reproduce the historical instability.

### V. Conservative relation validity — SUPPORTED (B1-Q); B1-Historical CONTRACT_FAILED as in WL129

B1-Q, all 32 steps (28 WL129 + 4 R1), both modes:
- **Coverage.** Legit-rule coverage is exactly 1.
- **Reconstruction.** The reconstructed state is record-exact, and operator-numeric equal to the full rebuild (relative L1
  0). The two equalities are checked separately.
- **Coincidence tables.** The incremental coincidence pairs equal full detection at every step.
- **Residuals.** No residual of the full rebuild lies outside the invalidated set.
- **Fallback.** No full-invalidation fallback was used.

B1-Historical under the same legit rule:
- **Coverage.** The uncovered records equal the unexplained changes above. The reconstructed state then differs from the full
  rebuild in exactly those records: LR3 up to 898, BMW27 3.
- **Operator effect.** Operator relative L1 up to 1.2e-4 (LR3) and 5.1e-7 (BMW27).

### VI. Selective invalidation utility — SUPPORTED (B1-Q)

| case | max invalidated fraction (consec. / T0) | max changed fraction | median changed / invalidated | median partial / full recompute time |
|---|---|---:|---:|---:|
| BMW27 | 0.034 / 0.034 | 0.010 | 0.26 / 0.16 | 0.12 / 0.11 |
| LR3 | 0.167 / 0.166 | 0.061 | 0.36 / 0.25 | 0.13 / 0.11 |
| H1 | 0.046 / 0.046 | 0.037 | 0.73 / 0.60 | 0.20 / 0.21 |
| H2 | 0.079 / 0.079 | 0.048 | 0.34 / 0.04 | 0.25 / 0.21 |
| H3 | 0.071 / 0.071 | 0.071 | 0.98 / 0.98 | 0.34 / 0.33 |
| R1 | 0.024 / 0.022 | 0.018 | 0.73 / 0.76 | 0.13 / 0.13 |

- **Bound.** Every moved step is under the 0.25 bound. The largest value is the LR3 sofa at 0.167.
- **Conservative over-invalidation.** It ranges from about 1× (H3) to about 4–6× (BMW27).
- **Times.** They are descriptive. The B1-Q relation statement itself is about 3× the historical one: BMW27 full rebuild
  0.9–1.0 s vs 0.3 s.
- **Coincidence update cost.** The incremental coincidence update is CPU numpy. It takes up to 12.1 s on BMW27, against
  41 s for full detection, which exceeds the GPU relation rebuild itself. It is measured, not optimised.

### VII. Cross-process reproducibility — SUPPORTED

For all 6 cases × 3 independent processes, the following equal the evaluation process:
- the table + pair hash, the step-0 pair hash, the reload pair hash;
- the B1-Q and B1-Historical record hashes at T0, at step 0 of the first edit, back at T0, and at T0 after a fresh scene
  load;
- every B1-Q flag bit at T0, back at T0 and after reload.

Under CSA this holds even with 93,722 ties per pose on BMW27.

### B1-Q vs B1-Historical at T0 (descriptive)

| case | records that differ | share | H miss → Q hit | different object | different patch, same object | operator relative L1 |
|---|---:|---:|---:|---:|---:|---:|
| BMW27 | 85,560 | 0.84 % | 2,044 | 76,331 | 7,185 | 0.0021 |
| LR3 | 5,143 | 0.12 % | 0 | 4,716 | 427 | 0.0004 |
| R1 | 12,392 | 0.67 % | 5,191 | 7,201 | 0 | 0.0041 |
| H1, H2, H3 | 0 | 0 | — | — | — | 0 |

B1-Q's relation equals B1-Historical's except on tie records:
- **Different object or patch.** On those records it takes the canonical primitive instead of the one the tracer reported.
- **H miss → Q hit.** The historical record is a non-hit and the B1-Q record a hit. This occurs on BMW27 and R1. Its
  per-record mechanism was not isolated in this batch.

B1-Q is therefore a different (deterministic) relation, not a bitwise re-statement of B1.

## Reviewer package (`evaluation/129A`)

The package holds `index.html`, `index.pdf` and `manifest.json`. The manifest lists the sha256 of every file and the
provenance of every copied result. It also contains copies of `analysis.json`, `eval_<case>.json`, `repro_<case>_<k>.json`,
the protocol, and the pre-freeze diagnosis files (`diag_*`).

Figures:
- uncovered changed records by step, B1-Historical vs B1-Q, both modes;
- B1-Q invalidated vs changed fraction with the 0.25 bound;
- posed correspondence: the original criterion and both replacement criteria;
- B1-Q vs B1-Historical record differences at T0 by class;
- the LR3 vase label-flip mechanism (pre-freeze);
- the BMW27 round-trip slivers (pre-freeze);
- update timings (descriptive).

The package is presentation only; no decision reads it.

## FINAL REPORT

### Implementation Fact

- **B1-Q** (`b1q129a.py`, `coincide129a.py`) adds coincident-surface canonical receiver addressing to the unchanged B1
  carrier. Tables, lookup, support, patch count, 64 bins × κ 8, 512 rays per patch and the ray offsets are bitwise B1.
- **Invalidation rule.** The legit rule uses only stored state and mover poses.
- **Not implemented.** No relation-update subsystem, no generator, OWN, A1, H1 / H2 or partitioning change.
- **Freeze.** Protocol `cq129a_v1` and every evaluation script were frozen in `cb933bb0` before the primary run. There were
  no amendments.

### Measurement

- **Primary run.** All 6 cases (28 WL129 steps + 4 R1 steps), both arms, both invalidation modes and 3 independent repro
  processes per case completed without a failed stage.
- **Analysis.** The frozen analysis gives I–VII all SUPPORTED, and no failure is listed for any item.
- **Original criteria, measured as written.**
  - Original C1 round trip: BMW27 has 18 disagreements.
  - Original posed barycentric test: maxima 1.77e-3 (LR3), 9.41e-4 (BMW27) and 0.210 (R1).
- **B1-Historical.** It reproduces WL129: uncovered / unexplained changes of 898, 1, 431, 439 (LR3) and 3 / 3 (BMW27).

### Observation

- **Where the WL129 failures come from.** Every one is a numerical-boundary effect: float clip slivers of zero area; float32
  vertex rounding on thin and needle triangles; and coincident primitives that tie at the same ray distance. None is a
  missed geometric dependency.
- **Effect of CSA.** CSA removes the label dependence on the tracer's choice. Ties are frequent at every pose: up to 93,722
  records on BMW27.
- **Residual flags.** None arose at any pose in any case.
- **Cost of B1-Q.** Its relation differs from B1-Historical on 0.12–0.84 % of records at T0. Its relation statement costs
  about 3× the historical one. Maintaining the coincidence tables on the CPU dominates its update time on BMW27.
- **Tightness of criterion (b).** Replacement criterion (b) is tight by construction at triangle vertices: the maximum ratio
  is 0.9999992–0.9999998.

### Interpretation

- **Original WL129 contract.** It is **not closed as written**. The original C1 round trip and the original posed barycentric
  criterion both fail and are not declared passed. Separately justified replacement criteria (II and III) hold: unique
  ownership and measure for addressing; exact physical correspondence for rigid motion.
- **B1-Q as a spatial research baseline.** I, II, III, IV and VII are SUPPORTED, so B1-Q is **qualified as a spatial research
  baseline** under the replacement criteria. This holds for the 5 WL129 cases and R1.
- **Selective validity.** It is **qualified separately**: V SUPPORTED, with record-exact and operator-numeric equivalence to
  the full rebuild in both modes. VI is SUPPORTED as a separate utility item.
- **Production adoption** remains **pending**.

### Unresolved Question

- **H miss → Q hit.** The per-record mechanism of the BMW27 and R1 records that are non-hits in B1-Historical and hits in
  B1-Q was not isolated.
- **Generality of the coincidence model.** Whether a positive-overlap coplanar test within 2 ulp32 of the scene diagonal
  captures every tie class in other assets was not tested. Examples: non-coplanar near-coincident surfaces, curved
  interpenetration, instanced geometry.
- **R1 and the historical instability.** R1 did not make B1-Historical unstable under its 4 steps, so the fixture's power to
  expose that failure is not demonstrated.
- **Cost.** The cost of CSA at scale was not studied (out of scope). The incremental coincidence update is CPU-bound.
- **Effect on downstream transport.** The effect of B1-Q's different relation on any transport result was not measured.

### Architecture Verdict (frozen mapping; `results/cq129a/primary/analysis.json`)

| item | verdict |
|---|---|
| I persistent identity | SUPPORTED |
| II surface addressing | SUPPORTED (replacement criterion; original C1 not passed as written) |
| III rigid correspondence | SUPPORTED (replacement criterion; original barycentric test fails as written) |
| IV receiver-label stability | SUPPORTED |
| V conservative relation validity | SUPPORTED |
| VI selective invalidation utility | SUPPORTED |
| VII cross-process reproducibility | SUPPORTED |
| original WL129 contract closed | no (not closed as written) |
| B1-Q qualified as a spatial research baseline | yes |
| selective validity qualified | yes (separately) |
| production adoption | pending |

No successor is authorised. The owner-approved spatial-carrier direction is recorded in `docs/RESEARCH_ROADMAP.md` as
direction only, not as an authorised batch.

### Reproducibility

- **Branch.** `ecro_lr3_adapter`.
- **Commits.**
  - Freeze: `cb933bb0`.
  - Close-out: this commit (`package129a.py`, this worklog, `evaluation/129A`, living-document updates).
- **Environment (LabServer69).**
  - Mitsuba 3.8.0 / Dr.Jit 1.3.1 in `~/NeuralShaderDemo/external/8dna26/.venv`.
  - Runner `~/rest_cq129a/run129a.sh NAME SCRIPT ARGS` (OMP 4).
  - Deployed repository copy `~/rest_cq129a/repo`; freeze manifest `~/rest_cq129a/FREEZE_cb933bb0.sha256`.
  - RTX 3090, shared with TransGI under its admission lock.
- **Seeds and constants.** All in `cq129a.json` `constants`:
  - round trip 129031;
  - lookup 129010 (T0) and 129020 + step;
  - operator probe 129201.
- **Commands.**
  - Chain: `setsid nohup ./chain129a.sh > logs/chain129a.out 2>&1 < /dev/null &`.
  - Evaluation: `eval129a.py OUTDIR CASE`.
  - Reproducibility: `repro129a.py OUT.json CASE`.
  - Analysis: `analyze129a.py RESULTS_DIR WL129_RESULTS_DIR OUT.json`.
  - Package (local): `PYTHONUTF8=1 external/8dna26/.venv-cu128/Scripts/python.exe experiments/ecro_cq129a/package129a.py
    results/cq129a evaluation/129A`.
- **Artifacts.**
  - Raw outputs on LabServer69: `~/rest_cq129a/results/` (`primary/`, `probe*/`, `diag/`).
  - Local mirror: `results/cq129a/` (gitignored), with `primary/`, `diag/` and `logs/`.
  - Reviewer package: `evaluation/129A/` (manifest with sha256).
