# Worklog — WL121 Relationship-centric Transport Representation: Rapid Feasibility (2026-12-07)

- **Batch class:** regular numbered batch (AGENTS.md numbering policy). It tests a new representation hypothesis: relations
  (correspondence + weight + distributional response) instead of a discretised cell table. Research id RC121. Lineage XDT / WL119A /
  WL119B / WL120 → WL121.
- **Branch / worktree:** `ecro_dielectric`, `.claude/worktrees/d01`. Nothing merged and nothing pushed by this batch.
- **Protocol:** `experiments/ecro_rc121/protocol/rc121.json` (sha256 `877e1ab8…c7c09e50`), produced by `make_protocol121.py` from the
  frozen tree. It holds rule texts, constants, budgets, seeds, light sets, development exposure, pre-freeze changes and the sha256 of
  every code file. Append-only amendments: `rc121_amendment1.json` (`ce96ce24…`) and `rc121_amendment2.json` (`c1912e76…`).
- **Freeze commit:** `8ae2b7e5` (protocol and implementation, before any held-out evidence). **Amendment 1:** `d4895e90` (execution
  only). **Amendment 2:** `de8243ae` (ROI existence rule, before any LZ held-out evidence). Post-run presentation-only changes and
  post-run descriptive measurements: §2.7.
- **Primary run:** LabServer69 `~/rest_rc121/primary`, one detached chain, 2026-12-07 15:29:52 to 18:06:48 (server clock), three
  starts (§2.6), DONE, 19 of 19 contract tests pass on every start.
- **Reviewer package:** `evaluation/121/` (index.html / index.pdf with one figure per page, manifest with sha256, review copies of the
  decision files, protocol and amendments, chain log, raw-results sha256 list).
- Every number below is **[WL121 primary]** unless it is marked otherwise. Earlier batches' numbers quoted for context carry their own
  label. No earlier evidence, protocol or verdict was changed.

## 1 Question and scope

**Completion question (owner brief).** Can one relationship-centric representation (correspondences, weights and distributional
responses) express both concentrated transport (glass-sphere caustic, lens focus, through-lens reads) and distributed transport
(diffuse control) with a better quality-versus-cost trade-off than ECRO's discretised grid, when source information is accounted for?

**Brief questions.**
- Q1: Does the representation differ materially from the cell table?
- Q2: Does it express concentrated transport more efficiently?
- Q3: Does the same principle handle distributed transport?
- Q4: Does an advantage remain with constructible source information?
- Q5: Does it avoid relocating the bottleneck?
- Q6: Is a larger investigation justified?

**Scope.**
- **Estimand family.** First-object transport only: light → object (every smooth-dielectric branch R, TT, TRT, TR²T, … with exact
  Fresnel factors, or one Lambert reflection) → first room hit. The estimand is the 1 cm disk average of the resulting irradiance on
  the room faces.
- **Scene.** The WL119A / WL119B room (open-front box) with three objects:
  - S: glass sphere, radius 0.30 m, IOR 1.5.
  - LZ: the WL119B biconvex lens, IOR 1.5.
  - O: opaque Lambert sphere, albedo 0.5 (distributed control).
- **Exclusions (brief).** No HF field, no classifier, no broad sweep, no generator training, no ECRO integration, no LOW/HIGH change, no
  historical regression, no successor.
- **Not covered.** Rough dielectrics, conductors, subsurface media, higher-order (multi-event) transport, dynamic edits and reuse.

## 2 Implementation Fact

### 2.1 Formulation and how it differs from ECRO / EXC / OCQ

**Source information.** All arms consume the same source rays of a light, as a list of (surface point, direction, flux).
- **Practical source `p`.** ECRO's own rule: 16 fixed uniform points per object patch at layout E, × 64 iid NEE samples of the area
  light per point. That is 32,768 rays for the sphere and 73,728 for the lens.
- **Dense constructible source `d`.** 2^20 uniform-area surface points over the whole object, one light-cone sample each.

Neither regime uses a field after the object or external higher-order tracing. G bins the rays into input cells (object patch ×
incident-direction bin). C and O keep each ray's within-cell coordinates dz = (du, dw): a tangent-plane offset and a small-angle
direction offset.

**Input levels (layout121).**

| Level | Patches | Direction bins | Used for |
|---|---|---|---|
| E | ECRO's (sphere 8×4; lens L72) | 64 | dielectric |
| S | SPR (sphere 32×16; lens 1,152) | 64 | dielectric |
| F | SPR | 256 (each ECRO bin split 2×2) | dielectric, primary |
| E1 | E patches | one window over all directions | opaque control |
| S1 | S patches | one window over all directions | opaque control, primary |

A Lambert response does not depend on the incident direction, so the opaque control uses one direction window per patch.

**Arms (rep121).** Nothing is fitted to a held-out light.
- **REF.** Exact first-object transport of two independent dense ray sets (halves A/B, 2^26 rays in all).
- **G_<lv>_<r>_<s>** (ECRO-compatible). A linear cell table from input cell to room cell at room level r. The levels are 1 / 2 / 4 / 8,
  that is 25 / 12.5 / 6.25 / 3.125 cm. The table is built by cell-uniform exact transport, applied to the binned source and read
  piecewise constant.
- **Gfit_<s>.** A ridge map from the ECRO-binned (level E) source to level-8 room cells, fitted on 1,536 dictionary lights. λ is
  selected on dictionary validation lights: S 1e-4, LZ 1e-2, O 1e-3.
- **Gstar_<r>** (diagnostic). The reference's own room-cell average: the information limit of a room grid at that level.
- **C_<lv>_<s>** (candidate). A relation cloud with one parent relation per (input cell, branch group, room face):
  - a shared affine landing map J, from a weighted least-squares fit of the landing point on dz;
  - a response of K = 4 Gaussian components (w_k, μ_k, Σ_k), fitted by weighted EM on the affine residuals.

  At application, each source ray emits K Gaussian footprints. Footprint k has flux φ·w_k, mean μ_k + J·dz and covariance
  Σ_k + J S Jᵀ + σ_min² I, where S is the ray's share of its source stratum.
- **C1** (ablation). The same relations with one Gaussian.
- **Cb_<lv>_p.** C fed only the binned source: one pseudo-ray per cell at dz = 0 with the cell-uniform covariance. It isolates the
  missing input information.
- **O_<s>.** The exact correspondence per source ray, with no stored relation: the exact landing of every branch plus a
  finite-difference Jacobian. Dielectric only.

**How this differs from ECRO, EXC and OCQ.**
- **ECRO and EXC** (WL114C / WL119A) carry transport through cell-indexed vectors and tables. Information below a cell is lost on both
  the input side (binned s[N, 64]) and the output side (room or exit cells).
- **OCQ** (WL120) stored per-ray optical correspondences of the dielectric and the exit state.
- **C** stores neither per-ray correspondences nor room cells. Its persistent state is a per-cell local model: an affine
  correspondence plus a distributional residual. It is evaluated on unbinned source rays.

**Estimands, regions and reads (eval121).**
- **Query points.** 256 held-out query points per ROI per light, with continuous positions read through the 1 cm disk field.
- **S ROIs.**
  - floor_caustic: a disc of radius 0.15 m about the floor point of the light → centre line;
  - floor_near, floor_far, walls, ceiling.
- **LZ ROIs.**
  - focal: a disc of radius 0.10 m about the chief-ray floor point;
  - annulus: 0.10–0.30 m about the same point;
  - floor_rest, walls, ceiling.
- **Through-object camera reads** (128²): read_V0 through the sphere (WL119A V0) and read_VTL through the lens. The VTL camera is
  placed relative to the light (§2.4). A read uses only the pixels whose ray passes through the object, and their exit rays.
- **Concentrated estimands:** S floor_caustic, S read_V0, LZ focal, LZ annulus, LZ read_VTL.
- **Distributed control:** O ceiling, floor_far, floor_near, walls.
- **Light sets.**
  - held-out: 32 WL119A C2 lights [128:160];
  - development: C2 [96:128] plus the fixture light, development exposure only;
  - fixture light: renders, descriptive.

**Metric.** Debiased relative L2 error ε = sqrt(max(Σ(a − r)² − v_r − v_a, 0) / (Σr² − v_r)), pooled over lights. v_r and v_a are
the noise terms of the reference halves and of two independent arm realisations (constructions A/B with independent seeds). The 95 %
interval is a cluster bootstrap over lights (2,000 resamples, crc32 seeds). The three-state label uses TOL 0.05:
- ADEQUATE if hi ≤ TOL;
- INADEQUATE if lo > TOL;
- PRECISION_LIMITED otherwise.

Paired differences d = ε(C) − ε(best G) use the same resamples.

### 2.2 Decision rules (frozen; `verdicts121.py`, protocol `rules`)

- **H_MATERIAL (Q1).** MATERIAL iff, on every concentrated estimand at the primary input level, both C − G(best room level) and C − Cb
  have dhi < 0.
- **H_CONC (Q2), per source regime.**
  - SUPPORTED: every concentrated estimand is a WIN (dhi < 0 against the best G of that regime, Gfit included) and C's persistent
    bytes ≤ the best G's bytes on every estimand.
  - CONDITIONAL: no LOSS, and either all WIN with the storage condition failing, or ≥ 3 WIN.
  - NOT_SUPPORTED: otherwise.
- **H_DIST (Q3).** C_S1_p − best practical G_O on the four control estimands.
  - SUPPORTED iff every estimand has dhi ≤ 0.02 or C is ADEQUATE.
  - NOT_SUPPORTED iff some estimand has dlo > 0.02 and C is not ADEQUATE there.
  - INCONCLUSIVE otherwise.
- **H_SRC (Q4).**
  - SUPPORTED: H_CONC practical is SUPPORTED or CONDITIONAL.
  - CONDITIONAL: only H_CONC dense is.
  - NOT_SUPPORTED: neither.
- **H_RELOC (Q5).**
  - AVOIDED iff there is a practical advantage and C's per-source state (its ray list) ≤ the best G's per-source state on every
    concentrated estimand.
  - PARTIAL iff the advantage holds but C's per-source state is larger somewhere.
  - NOT_APPLICABLE iff there is no practical advantage.
- **ARCHITECTURE (Q6).**
  - STOPPED_INCONSISTENT iff a contract test failed.
  - JUSTIFIED iff conc is SUPPORTED/CONDITIONAL, dist is not NOT_SUPPORTED, src is SUPPORTED and reloc is AVOIDED/PARTIAL.
  - NOT_JUSTIFIED iff conc and src are both NOT_SUPPORTED.
  - CONDITIONAL otherwise.
- **Contract tests (test121).**
  - T1 zero input;
  - T2 superposition;
  - T3 non-negativity / PSD;
  - T4 concentrated calibration: a 64-ray near-axis bundle, median Mahalanobis of the exact landing against the mixture response ≤ 4,
    median spread < 1 cm, population calibration of fresh cell-uniform exits in [0.5, 4], energy conservation;
  - T5 distributed Lambert weight against the exact cell;
  - T6 determinism and unchanged state;
  - T7 lens reference: the numpy tracer against the engine.

### 2.3 Development exposure and decisions taken before the freeze

Development used only the development lights. Changes made before the freeze, as listed in the protocol:
1. The primary C became the K = 4 mixture fitted by weighted EM. K = 1 was kept as ablation C1, because K = 1 was poor on the diffuse
   development control.
2. The LZ through-lens read camera follows the light (`read_camera`). It is identical to WL119B's VTL at the fixture light.
3. The dense regime was named `_d` (a constructible NEE set, not an oracle field), and H_SRC became three-state.
4. The object job evaluates one input level at a time, because LZ ran out of GPU memory with all levels resident.
5. Deterministic torch algorithms plus host CDF sampling, because T6 failed on the order of CUDA atomic accumulation. This costs about
   +26–47 % construction time.
6. Analytic 2×2 eigendecomposition, Cholesky and inverse, because cuSOLVER batched eigh failed at 3.8 M matrices.
7. The C_bin splat gets the same total sample budget as C, because its Monte-Carlo noise exceeded its error.
8. Bootstrap seeds via crc32, because Python's str hash is randomised per process.
9. T4 was revised twice:
   - a 2 mm single-ray criterion was replaced by a single-ray Mahalanobis criterion;
   - that was replaced by a 64-ray near-axis bundle plus population calibration. The relations are calibrated (median Mahalanobis
     1.09 / 0.93), while a single lens ray reached 14.1.

**Development observation preserved for disclosure.** On the two development lens lights inspected before the freeze, C tied or lost
against G. On the held-out lights it wins (§3.2). Two lights are too few to say whether that development pattern was noise or a
regime difference.

### 2.4 Freeze, amendments and execution

**Freeze.** `8ae2b7e5` holds the protocol plus all code. The code is deployed to LabServer69 with LF line endings. The chain
(`chain121.sh`) runs:
1. tests;
2. G_fit S / LZ / O;
3. held-out S / LZ / O;
4. fixture S / LZ / O;
5. bench, analyze, figs.

Atomic per-light outputs make a restart skip completed work.

**Amendment 1** (`d4895e90`, execution only). The first start's G_fit LZ final ridge refit ran out of GPU memory: one 4,608 × 36,864
solve. Before any held-out evidence, the final refit was changed to column chunks of 4,096 right-hand sides. The system and the λ
selection are identical; a CPU check gave a maximum relative difference of 0. `gfit_S.npz` from the frozen code was kept. LZ and O
use the amended refit.

**Amendment 2** (`de8243ae`). The held-out LZ job stopped at light 11 with an empty focal ROI. This happened after held-out S had
completed and before any LZ evidence.
- **Cause.** For 10 of 32 held-out lights (indices 5, 11, 15, 16, 19, 21, 25, 28, 30, 31), the floor point of the light → lens-centre
  line lies outside the floor, so the lens concentration falls on a wall.
- **Change.** Floor-disc ROIs (floor_caustic, focal, annulus) are evaluated only for lights whose floor point lies on the floor
  (`eval121.roi_applies`).
- **Effect.** LZ focal and annulus are pooled over 22 lights; every other ROI and every read uses all 32. For S, the rule holds for all
  32 lights, so held-out S, produced before the amendment, is identical under it.
- Estimands, arms, seeds, budgets, rules and thresholds are unchanged.

**Execution record (server clock).**
- 15:29 start.
- 16:07 G_fit LZ out of memory; Amendment 1.
- 16:09 restart.
- 16:43 held-out LZ stop; Amendment 2.
- 16:45 restart.
- 17:23 held-out done.
- 17:55 fixture done.
- 18:06:48 DONE.

Timings: held-out S about 21 min, LZ about 31 min. The raw outputs (116 files, sha256 list in the package) stay on LabServer69 at
`~/rest_rc121/primary/run`.

### 2.5 Construction (deterministic mode, construction A)

| Object / level | Time | Relations (K = 4) | Relation bytes | Notes |
|---|---|---|---|---|
| S E | 65 s | 102k | 3.4 MB | — |
| S S | 111 s | 1.19 M | 40.2 MB | — |
| S F | 132 s | 4.09 M | 139.0 MB | — |
| LZ E | 109 s | 179k | 6.1 MB | — |
| LZ S | 176 s | 2.09 M | 71.4 MB | — |
| LZ F | 236 s | 6.99 M | 240.3 MB | — |
| O E1 | 4 s | 575 | 19 KB | — |
| O S1 | 3 s | 8,012 | 0.27 MB | — |

Every construction builds G and C from the same samples. The weighted share of samples described by an affine relation
(rel_fit_full) is 0.97–0.99. G_F_8 as a sparse table is 1.62 GB (S) and 1.78 GB (LZ); dense it would be 19.3 GB and 43.5 GB.

### 2.6 Code map (`experiments/ecro_rc121`)

| File | Role |
|---|---|
| `geom121.py` | Analytic float64 geometry and exact first-object transport (torch). Imports WL119A / WL119B fixtures unchanged. |
| `layout121.py` | Patch layouts, ECRO bins, input cells and within-cell coordinates (`LY_choice`: host CDF sampling). |
| `rep121.py` | Sources, REF, G, C / C1 / Cb (EM mixture, analytic 2×2 algebra), O, splat, disk field, camera reads. |
| `eval121.py` | Workloads, light sets, ROIs (`roi_applies`), query points, `read_camera`, debiased metric, bootstrap. |
| `jobs121.py` | `object_job` (per light, then one input level at a time) and `fit_job` (G_fit; chunked refit since Amendment 1). |
| `test121.py` | Contract tests T1–T7. |
| `bench121.py` | Application, query and state costs. |
| `analyze121.py` | Table aggregation and state bytes. |
| `verdicts121.py` | Frozen rules. |
| `fig121.py` | Figures (presentation). |
| `make_protocol121.py` | Protocol writer, checker and append-only amendments. |
| `chain121.sh` | Detached chain. |

### 2.7 After the primary run (presentation and descriptive only; no decision reads these)

- **`fig121.py` fixes.**
  - render layout overlap;
  - the render arms now show the finest practical G (G_prim_8_p);
  - zero-valued bars are labelled "0 (difference below the noise)";
  - the nine-panel error-bar figure is split into a concentrated figure and a distributed-control figure, with larger text;
  - renders are also read from the post-run directory.

  Figures were regenerated from the frozen outputs.
- **`post121_render.py`.** The frozen fixture view V0 sits outside the room's open front (z = 3.3), and `geom121.room_hit` assumes ray
  origins inside the room. So the opaque control's V0 render lost every room pixel, and S's V0 render shows only through-sphere
  pixels. The evidence is unaffected: read_V0 uses only through-sphere pixels, whose exit rays start inside the room. The script
  re-runs the frozen fixture O job with one extra view, V0in (V0's direction moved just inside the front: origin (0, 0.78, 1.45),
  fov 70). All 255 arm values equal the frozen fixture job's (maximum difference 0). Output: `~/rest_rc121/primary/post/obj/`.
- **`post121_cost.py`.** Wall time of the evaluation path the evidence used, at the fixture light with the practical source and
  construction A, alone on the GPU, median of 5 synchronised repeats:
  - C: footprints + Monte-Carlo splat into the evaluation histogram + disk field;
  - G: bin + sparse apply + paint + field.

  It was added because the bench's exact mixture query (§3.6) is not the path that produced the evidence.
- **`package121.py`.** Builds the reviewer package. Edge is called with its own temporary profile, and the script waits for the PDF
  file: with another Edge instance running, the headless launcher returns before the PDF is written.

## 3 Measurement

### 3.1 Run integrity and contract tests

| Test | Result |
|---|---|
| Overall | 19 / 19 pass on every start (`tests.json`). |
| T2 superposition | G relative 2.6e-16 / 1.8e-16 / 3.5e-16; splat totals 1.9e-5 / 4.5e-5 / 3.2e-6 (S / LZ / O). |
| T3 | Minimum weight ≥ 2.4e-12; minimum covariance eigenvalue ≥ −2.2e-16. |
| T4 S | Median Mahalanobis 1.49 (q90 4.16), median landing offset 5.4 mm, spread 0.44 cm, calibration 1.09, energy deviation 2e-16. |
| T4 LZ | 1.73 (q90 8.79), 5.1 mm, 0.51 cm, 0.93. |
| T5 O | Lambert weight 0.4667 vs exact cell 0.4687 (relative 0.004). |
| T6 | Deterministic and unchanged on all objects. |
| T7 lens | Flux z = −1.35, centroid z = −0.81 / −0.18. |

No stop rule fired.

### 3.2 Concentrated estimands (H_CONC)

**Practical source.** C_F_p against the best practical G (by ε). Bytes are persistent operator bytes; per-source state is ray list
vs binned state.

| Estimand | n lights | C_F_p ε [95 %] | State | Best G | ε(G) | d = C − G [95 %] | Bytes C / G | Per-source state C / G |
|---|---|---|---|---|---|---|---|---|
| S floor_caustic | 32 | 0.127 [0.118, 0.136] | INADEQUATE | Gfit_p | 0.349 | −0.221 [−0.267, −0.181] | 139 MB / 302 MB | 403 KB / 156 KB |
| S read_V0 | 32 | 0.115 [0.081, 0.145] | INADEQUATE | G_F_8_p | 0.348 | −0.233 [−0.283, −0.188] | 139 MB / 1.62 GB | 403 KB / 672 KB |
| LZ focal | 22 | 0.039 [0.037, 0.044] | ADEQUATE | Gfit_p | 0.094 | −0.055 [−0.064, −0.043] | 240 MB / 679 MB | 1.05 MB / 166 KB |
| LZ annulus | 22 | 0.080 | INADEQUATE | Gfit_p | 0.259 | −0.179 [−0.203, −0.140] | 240 MB / 679 MB | 1.05 MB / 166 KB |
| LZ read_VTL | 32 | 0.046 [0.029, 0.062] | PRECISION_LIMITED | Gfit_p | 0.131 | −0.085 [−0.091, −0.025] | 240 MB / 679 MB | 1.05 MB / 166 KB |

**Dense source.** C_F_d against the best dense G, which is Gfit_d everywhere.

| Estimand | C_F_d ε | State | Gfit_d ε | d [95 %] |
|---|---|---|---|---|
| S floor_caustic | 0.023 | ADEQUATE | 0.154 | −0.131 [−0.144, −0.120] |
| S read_V0 | 0.024 | ADEQUATE | 0.165 | −0.142 [−0.173, −0.115] |
| LZ focal | 0.017 | ADEQUATE | 0.075 | −0.057 [−0.068, −0.047] |
| LZ annulus | 0.043 | PRECISION_LIMITED | 0.227 | −0.184 [−0.200, −0.144] |
| LZ read_VTL | 0.024 | ADEQUATE | 0.099 | −0.075 [−0.082, −0.029] |

**All arms on the concentrated estimands** (ε, practical unless marked).

| Estimand | O_p | O_d | C_F_p | C1_F_p | Cb_F_p | C_S_p | C_E_p | G_F_1_p | G_F_4_p | G_F_8_p | Gfit_p | Gstar_4 | Gstar_8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S floor_caustic | 0.127 | 0.017 | 0.127 | 0.127 | 0.338 | 0.131 | 0.200 | 0.824 | 0.465 | 0.375 | 0.349 | 0.329 | 0.124 |
| S read_V0 | 0.117 | 0.017 | 0.115 | 0.116 | 0.286 | 0.113 | 0.183 | 0.860 | 0.446 | 0.348 | 0.446 | 0.340 | 0.132 |
| LZ focal | 0.039 | 0.012 | 0.039 | 0.039 | 0.271 | 0.058 | 0.084 | 0.676 | 0.326 | 0.302 | 0.094 | 0.104 | 0.037 |
| LZ annulus | 0.072 | 0.023 | 0.080 | 0.081 | 0.422 | 0.119 | 0.142 | 0.823 | 0.507 | 0.437 | 0.259 | 0.387 | 0.136 |
| LZ read_VTL | 0.040 | 0.013 | 0.046 | 0.046 | 0.283 | 0.076 | 0.095 | 0.569 | 0.337 | 0.313 | 0.131 | 0.152 | 0.057 |

**Attribution at equal input cells (H_MATERIAL).** Paired d [95 %] at each input level.

| Estimand | Level | C − best G (level 8) | C − Cb | C − O |
|---|---|---|---|---|
| S floor_caustic | E | −0.453 [−0.470, −0.437] | −0.481 [−0.510, −0.456] | +0.074 [0.055, 0.092] |
| S floor_caustic | S | −0.471 [−0.502, −0.444] | −0.471 [−0.503, −0.441] | +0.005 [0.001, 0.008] |
| S floor_caustic | F | −0.248 [−0.276, −0.224] | −0.211 [−0.238, −0.189] | +0.001 [−0.001, 0.002] |
| S read_V0 | F | −0.233 [−0.284, −0.189] | −0.170 [−0.239, −0.111] | −0.002 [−0.006, 0.003] |
| LZ focal | E | −0.506 [−0.536, −0.479] | −0.534 [−0.564, −0.498] | +0.045 [0.038, 0.051] |
| LZ focal | F | −0.263 [−0.303, −0.227] | −0.232 [−0.268, −0.200] | +0.000 [−0.002, 0.001] |
| LZ annulus | F | −0.356 [−0.378, −0.265] | −0.342 [−0.367, −0.241] | +0.008 [0.001, 0.011] |
| LZ read_VTL | F | −0.267 [−0.327, −0.187] | −0.237 [−0.275, −0.148] | +0.006 [−0.000, 0.011] |

C − G and C − Cb are negative with dhi < 0 at every level (E / S / F) on all five estimands. The full table is in
`verdicts.json → attribution`.

### 3.3 Distributed control (H_DIST)

**Primary comparison.** C_S1_p against the best practical G_O (Gfit_p on every ROI). All 32 lights.

| Estimand | C_S1_p ε | State | Gfit_p ε | d [95 %] |
|---|---|---|---|---|
| O ceiling | 0.135 | INADEQUATE | 0.048 | +0.087 [0.080, 0.095] |
| O floor_far | 0.146 | INADEQUATE | 0.080 | +0.066 [0.050, 0.080] |
| O floor_near | 0.159 | INADEQUATE | 0.159 | −0.001 [−0.032, 0.039] |
| O walls | 0.165 | INADEQUATE | 0.044 | +0.121 [0.112, 0.131] |

Persistent operator size: C 273 KB, Gfit 4.7 MB. Per-source state: C 403 KB, G 148 KB.

**Other arms on the control.**

| Estimand | C1_S1_p | Cb_S1_p | C_S1_d | C1_S1_d | G_S1_8_p | G_S1_8_d | G_E1_1_p | Gstar_8 |
|---|---|---|---|---|---|---|---|---|
| ceiling | 0.159 | 0.135 | 0.133 | 0.185 | 0.076 | 0.017 | 0.146 | 0.000 |
| floor_far | 0.268 | 0.149 | 0.106 | 0.257 | 0.103 | 0.000 | 0.182 | 0.000 |
| floor_near | 0.418 | 0.168 | 0.054 | 0.390 | 0.176 | 0.035 | 0.463 | 0.000 |
| walls | 0.277 | 0.165 | 0.160 | 0.285 | 0.057 | 0.000 | 0.104 | 0.000 |

A value of 0.000 means the debiased difference lies below the noise.

### 3.4 Non-concentrated dielectric ROIs (descriptive; no rule reads them)

| Estimand | O_p | O_d | C_F_p | C_F_d | Gfit_p | Gfit_d | G_F_8_d | Gstar_8 |
|---|---|---|---|---|---|---|---|---|
| S floor_near | 0.555 | 0.028 | 0.574 | 0.094 | 8.83 | 1.115 | 0.762 | 0.067 |
| S floor_far | 0.642 | 0.028 | 0.595 | 0.137 | 0.344 | 0.058 | 0.402 | 0.044 |
| S walls | 0.864 | 0.086 | 0.694 | 0.145 | 0.274 | 0.057 | 0.149 | 0.000 |
| S ceiling | 0.350 | 0.044 | 0.355 | 0.100 | 0.290 | 0.056 | 0.141 | 0.000 |
| LZ floor_rest | 0.231 | 0.061 | 0.254 | 0.111 | 0.600 | 0.315 | 0.252 | 0.037 |
| LZ walls | 0.393 | 0.112 | 0.404 | 0.238 | 0.087 | 0.078 | 0.254 | 0.024 |
| LZ ceiling | 0.453 | 0.082 | 0.430 | 0.311 | 0.115 | 0.091 | 0.337 | 0.029 |

### 3.5 Per-source state and source acquisition (H_RELOC)

**Per-source state.**

| Object | C (ray list) | G (binned state plus room state) |
|---|---|---|
| S | 403 KB | 156 KB (Gfit) / 672 KB (G_F_8) |
| LZ | 1.05 MB | 166 KB |
| O | 403 KB | 148 KB |

**Other per-source costs.**
- Footprint state generated per application: 9.8 MB (S), 21.4 MB (LZ), 5.6 MB (O).
- Source acquisition: 2.3 ms (S, 32,768 NEE rays, 12,606 non-zero) and 3.2 ms (LZ, 73,728 rays).

### 3.6 Application and query cost (bench, construction A, fixture light)

| Object | C footprint generation | Footprints | O apply | G_F_8 apply | G_F_1 apply | G query per 2^20 points | C exact mixture query per 2^20 points |
|---|---|---|---|---|---|---|---|
| S | 7.1 ms | 391k | 0.30 s | 72 ms | 11 ms | 0.015 s | 360 s |
| LZ | 13.4 ms | 854k | 0.43 s | 80 ms | 13 ms | 0.015 s | 793 s |
| O | 5.1 ms | 226k | — | 2.1 ms (G_S1_8) | — | 0.015 s | 192 s |

The C exact query is brute force with a 4σ box prefilter, at 7.4k / 14.4k / 24.2k box hits per query.

**Post-run descriptive measurement of the evidence path** (`post121_cost.py`, median of 5).

| Object | C footprints | C splat (samples) | C disk field | G_8 apply + paint | G disk field |
|---|---|---|---|---|---|
| S | 7.0 ms | 109 ms (25.0 M) | 12.2 ms | 82 ms | 12.2 ms |
| LZ | 13.3 ms | 238 ms (54.7 M) | 12.2 ms | 90 ms | 12.2 ms |
| O | 5.1 ms | 67 ms (14.4 M) | 12.3 ms | 2.9 ms (G_S1_8) | 12.3 ms |

The evidence evaluated C by a Monte-Carlo splat of NFP_P = 64 samples per footprint into the 3.125/16 cm evaluation histogram, and the
disk field read the result. The splat noise is part of v_a and is removed by the debiased metric.

### 3.7 Matched-exposure renders (fixture light = development light; descriptive)

Whole-image relative L2 error against REF:

| View | G_E_1_p | G_F_8_p | Gfit_p | Cb_F_p | C_F_p | O_p |
|---|---|---|---|---|---|---|
| S VCS (floor caustic zoom) | 0.892 | 0.488 | 0.551 | 0.456 | 0.132 | 0.122 |
| S VCC (ceiling zoom) | 0.363 | 0.313 | 0.230 | 0.367 | 0.291 | 0.300 |
| S V0 (through-sphere pixels only) | 0.945 | 0.476 | 0.872 | 0.436 | 0.124 | 0.120 |
| LZ VCL (focal floor zoom) | 0.801 | 0.407 | 0.211 | 0.381 | 0.057 | 0.053 |
| LZ VTL (through lens) | 0.757 | 0.361 | 0.055 | 0.332 | 0.040 | 0.033 |

In S VCC (ceiling, a non-concentrated ROI), C_F_p and O_p show the same blotchy practical-source structure. C_F_p also shows a thin
horizontal line along the ceiling–wall edge.

For the opaque control (O V0in, post-run view), the arms are G_E1_1_p, G_S1_8_p, Gfit_p, Cb_S1_p and C_S1_p:
- errors 0.111, 0.144, 0.052, 0.202 and 0.199;
- C and Cb show a ring-shaped systematic residual: too bright on the back wall's middle band, too dark near the ceiling and the outer
  walls.

All renders are in the package.

### 3.8 Caveats

- **First-object transport only.** No higher-order or composed transport. One room, one IOR, two dielectric shapes and one Lambert
  sphere.
- **Light count and pooling.** 32 held-out lights, 22 for the LZ floor-disc ROIs (Amendment 2). Pooled ε weights bright lights more.
- **S read_V0 uses a fixed camera, while LZ read_VTL follows the light.** The read estimands of the two objects are not the same
  construction.
- **Gfit's λ** was selected on dictionary validation lights. The validation minimum is interior to the λ grid for every object
  (validation error S 0.117, LZ 0.138, O 0.103). Gfit_p is badly extrapolated on S floor_near (8.83).
- **"Best G"** is the best G by ε among the cell tables and Gfit of a regime. Its bytes and per-source state are those of that arm.
- **Absolute thresholds.** At the practical budget, C is ADEQUATE on one of five concentrated estimands (LZ focal) and
  PRECISION_LIMITED on one (LZ read_VTL).
- **T4 history.** T4 was revised twice before the freeze (§2.3). A single lens ray is poorly calibrated (Mahalanobis 14.1) while the
  population is calibrated.
- **Development lens pattern.** The development lens outcome (tie or loss on two lights) differs from the held-out outcome.
- **V0 render.** The V0 render defect (§2.7) affects presentation only.

## 4 Observation

1. **C wins every concentrated estimand under both sources, with less storage.** On all five concentrated estimands C has lower
   error than every G arm under both source regimes: dhi < 0 everywhere. It also has smaller persistent storage than the best G: S
   139 MB against 302 MB–1.62 GB, LZ 240 MB against 679 MB.
2. **At F, C equals the exact per-ray correspondence O.** C − O is between −0.002 and +0.008 at level F, with every interval
   including or touching 0. K = 1 gives the same as K = 4 on these estimands.
3. **With the practical source, C and O share one error level.** Their common error (0.039–0.127) falls to 0.012–0.024 with the
   dense source. On the sphere the practical C error (0.127) is close to Gstar_8 (0.124), the information limit of a perfect 3.125 cm
   room grid.
4. **The relations fed the binned source lose the advantage.** Cb (0.27–0.42) is about as bad as G. G_F_8 (0.30–0.44) stays far
   above its own room-cell limit Gstar_8 (0.04–0.14).
5. **On the opaque control, C is worse than Gfit on three of four ROIs** (by +0.066 to +0.121), and the dense source does not remove
   this. G_S1_8_d reaches ≤ 0.035. K = 4 is much better than K = 1 there (floor_near 0.159 vs 0.418). Cb_S1 ≈ C_S1.
6. **On non-concentrated dielectric ROIs both O_p and C_F_p are poor** (0.23–0.86). With the dense source, C_F_d (0.09–0.31) stays
   above O_d (0.03–0.11) on every one of these ROIs.
7. **C's per-source state is larger than G's on every concentrated estimand** except S read_V0 (G_F_8): 2.6× for S against Gfit and
   6.3× for LZ. The exact mixture query costs 360–793 s per 2^20 points against 0.015 s for G. The Monte-Carlo splat path that
   produced the evidence costs 1.4× G's apply-plus-field for S (0.13 s against 0.094 s) and 2.6× for LZ (0.26 s against 0.10 s). For the
   opaque control it is 5.6× (0.084 s against 0.015 s).

## 5 Interpretation

- **Concentrated transport.** The measured concentrated-transport advantage comes from consuming the source's sub-cell coordinates
  through a local correspondence. A finer output grid alone does not give it. Removing the sub-cell input (Cb) removes the advantage,
  and the cell table is limited on its input side, not by room-cell resolution: G_F_8 is far above Gstar_8, while C reaches or passes
  Gstar_8.
- **Compression and the source noise floor.** At level F, storing the correspondence as a per-cell affine relation with a Gaussian
  residual costs nothing measurable against the exact per-ray correspondence on concentrated estimands. One Gaussian suffices there.
  The remaining practical-source error is the source's own Monte-Carlo content: ECRO's 16 × 64 NEE rays per patch. The representation
  does not limit it there.
- **Distributed transport.** The same principle does not express the Lambert response at the quality of a cell table: the error
  persists with the dense source and with the binned source. This indicates a limit of the response family (a few Gaussians per
  relation for a wide cosine lobe on several faces), not of the source information. The same family also loses accuracy on the
  broad non-concentrated parts of the dielectric responses (C_F_d > O_d).
- **Bottleneck.** C moves part of the cost into the per-source state, since it carries the ray list instead of a binned vector. Exact
  point evaluation of the mixture field is expensive. The evaluation route that produced the evidence (Monte-Carlo splat) costs
  1.4–2.6× G's apply on the dielectrics (§3.6). These are sub-second times on this GPU, measured post hoc.
- **What these results do not establish.** They concern first-object transport for one room and two smooth dielectrics plus one
  Lambert control. They say nothing about composition with external higher-order transport, reuse under edits, or other materials.

## 6 Unresolved Question

- Whether a response family other than the K-Gaussian mixture (for example a cosine-lobe or cell-backed component) would carry the
  distributed and broad parts at grid quality. Only K = 1 and K = 4 were measured.
- Whether the practical-source floor (S 0.127 / 0.115) can be lowered at a budget comparable to ECRO's. Only two regimes were
  measured: 16 × 64 per patch and 2^20.
- How C's ray-list input would enter ECRO's binned source interface s[N, 64]. With the binned interface (Cb) the advantage disappears.
- What exact point evaluation of the relation field costs with a spatial index, instead of the measured brute-force query.
- How the relation representation behaves for higher-order (multi-event) transport, rigid or non-rigid edits, other room geometries,
  rough dielectrics, conductors and media. None of these was tested.
- Why the development lens lights tied or lost while the held-out lights win. Only 2 development lights were inspected.

## 7 Architecture Verdict

**Frozen labels** (`verdicts.json`):

| Rule | Label |
|---|---|
| tests_ok | true |
| H_MATERIAL | MATERIAL |
| H_CONC_practical | SUPPORTED |
| H_CONC_dense | SUPPORTED |
| H_DIST | NOT_SUPPORTED |
| H_SRC | SUPPORTED |
| H_RELOC | PARTIAL |
| ARCHITECTURE | CONDITIONAL |

ARCHITECTURE is CONDITIONAL by the frozen rule because H_DIST is NOT_SUPPORTED.

### Answers to the brief's questions

- **Q1 (differs materially?): yes.** At the same input cells, C − G and C − Cb are negative with dhi < 0 at every input level on all
  five concentrated estimands (MATERIAL). The difference is the use of within-cell source coordinates through a stored local
  correspondence.
- **Q2 (concentrated more efficiently?): SUPPORTED under both source regimes.**
  - Lower error on every concentrated estimand.
  - Smaller persistent operator: 0.46× / 0.35× of Gfit (S / LZ), 0.09× of G_F_8 (S).
  - In absolute terms at ECRO's practical budget, only LZ focal is ADEQUATE and LZ read_VTL PRECISION_LIMITED. The sphere caustic and
    through-sphere read stay INADEQUATE (0.13 / 0.12), at the exact-correspondence level.
- **Q3 (distributed with the same principle?): NOT_SUPPORTED.** On the opaque control, C is worse than Gfit by +0.066 to +0.121 on
  ceiling, floor_far and walls, and ties on floor_near. The dense source does not close the gap.
- **Q4 (advantage with constructible source information?): SUPPORTED.**
  - The advantage holds at ECRO's own NEE budget, with identical rays given to G and C.
  - It requires the per-ray source coordinates. The binned source interface loses it (Cb).
- **Q5 (avoids relocating the bottleneck?): PARTIAL.**
  - No room grid, no oracle field and no external tracing are needed at application.
  - The per-source state is larger: 2.6× S and 6.3× LZ against the best G.
  - Exact point evaluation is costly (§3.6).
  - The practical error is bounded by the source's Monte-Carlo content.
- **Q6 (larger investigation justified?): CONDITIONAL** (frozen rule). The concentrated advantage is supported with constructible
  source information. The same principle does not carry distributed transport.

### ECRO compatibility and material coverage (implications only; nothing executed)

- **Input.** C needs the per-ray source list (surface point, direction, flux) instead of the binned vector s[N, 64]. The binned
  interface reproduces G-level error (Cb).
- **Output.** C produces a field on room faces. In this batch it was read through a 1 cm disk average of a fine histogram. Whether its
  output enters ECRO's room cells or the LOW/HIGH split was not examined.
- **Material coverage.** Measured: smooth dielectric sphere and lens (concentrated parts) and a Lambert sphere (distributed, not
  supported). Not measured: rough dielectrics, glossy conductors, participating media.

### Owner decision boundary

The batch stops here. No successor, integration or adoption is authorised by this result. Any further step is the owner's decision.

## 8 Reproducibility

- **Code.**
  - Frozen tree `8ae2b7e5`;
  - Amendment 1 `d4895e90` (`jobs121.py`, `make_protocol121.py`);
  - Amendment 2 `de8243ae` (`eval121.py`, `jobs121.py`);
  - `make_protocol121.py check` verifies the protocol and the amendments against the code tree (result: code matches protocol). It does
    not check the presentation file `fig121.py`, which differs from its frozen presentation hash (`5854e210…`) by the post-run fixes
    in §2.7.

  Post-run files (`fig121.py` changes, `post121_render.py`, `post121_cost.py`, `package121.py`) are in the close-out commit.
- **Server.** LabServer69 (RTX 3090 24 GB).
  - Primary run root `~/rest_rc121/primary`: `run/` holds the chain outputs; `post/` holds the V0in render job and the cost
    measurement.
  - Commands: `bash chain121.sh <root>`; `python post121_render.py O <root>/post/obj`; `python post121_cost.py <root>/post/cost.json`.
  - Environment: torch with deterministic algorithms (`CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- **Raw data.** Kept on LabServer69 and not deleted. The sha256 list of the 116 raw files is
  `evaluation/121/raw_results_sha256_labserver69.txt`.
- **Local copies** (gitignored): `results/rc121/primary` holds the decision files, figures, logs and the post-run npz.
- **Reviewer package.** `python experiments/ecro_rc121/package121.py results/rc121/primary <outcome.txt>` writes `evaluation/121`.
  The PDF is printed by Edge headless, one figure per page.
