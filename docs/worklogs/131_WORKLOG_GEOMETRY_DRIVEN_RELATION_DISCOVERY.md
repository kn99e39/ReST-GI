# Worklog — WL131 Geometry-driven Relation Discovery and Relation-local Adaptive Quadrature (2026-12-14)

## 2026-12-14 KST · Scope and classification

The owner pasted a brief titled "ReST-GI — Geometry-driven Relation Discovery and Relation-local Adaptive Quadrature".

**Classification: regular numbered batch.** It opens a new coupling mechanism: geometry-driven discovery of relation
records, decoupled from fixed angular sampling, plus relation-local adaptive quadrature. It is not an evidence-gap
follow-up of WL129A or WL130.

**Owner direction (recorded as given, not as implemented).** "Develop and evaluate a geometry-driven coupling architecture
that decouples relation discovery from fixed angular sampling. Preserve the persistent spatial carrier established in
WL129A and establish a geometry infrastructure compatible with both scalar ECRO and H2 Functional Transport."

**Setup.**
- Branch `ecro_lr3_adapter`.
- Code: `experiments/ecro_gr131/`.
- Design document: `docs/plans/GEOMETRY_DRIVEN_RELATION_ARCHITECTURE_WL131.md` (candidate design, not adopted).
- Protocol: `experiments/ecro_gr131/protocol/gr131.json` (`gr131_v1`) plus `gr131_amendment1.json`.
- Raw results: LabServer69 `~/rest_gr131/` and local `results/gr131/` (gitignored).
- Reviewer package: `evaluation/131/`.
- Placement: LabServer69 only (owner decision); Mitsuba 3.8.0, Dr.Jit 1.3.1, torch 2.3.1+cu121, RTX 3090.

**Preserved unchanged.** The WL126, WL126D, WL128, WL129, WL129A and WL130 verdicts, their code and their results. WL131
imports the WL129A B1-Q carrier, the WL129 R-Control offsets and the WL126D H2 consumer without modification. Amendment 1
adds an isolated subclass instead of editing `b1q129a`.

## Arms and hypotheses (as frozen)

| arm | meaning |
|---|---|
| R0 | native relation (WL86 / B1-Q `u_state` offsets, 64 bins × 8) |
| R1_SA / R1_A | WL129 R-Control offsets: spatial + angular strata (primary) / angular strata only (secondary) |
| R2 | independently qualified dense coupling (reference) |
| R3 | geometry-driven discovery (per-object canonical BVH, conservative plane and facing culls, cap of 1024 records per receiver) + key-density allocation |
| R4 | R3 at K/2 as a pilot, then K/2 rays: a defensive R3 part plus relation-local footprint techniques, balance heuristic |

All arms use the same 64 equal-solid-angle bins, the same patches and the same budget of 512 relation rays per receiver
patch. Ladder budgets: 512 / 256 / 128. Eight arm seeds (1310001–1310008).

- **GR-H1** (primary): R3 vs R1_SA at 512.
- **GR-H2** (primary): R4 vs R3 at 512.
- **GR-H3** (required): R3 / R4 banks through the frozen WL126D H2 consumer, non-inferior to R1_SA.
- **GR-H4** (required): persistent relation lifecycle under rigid edits; the selective state equals a fresh rebuild
  bitwise.
- **GR-H5**: coupling economics at equal fidelity (time rule).
- **GR-H6**: optical interface feasibility (analysis plus one measurement; no dielectric transport).

Cases:
- B1-Q cases H1, H2, H3, LR3, BMW27 and R1;
- WL126 fixtures N5, N7, E2_T0 and E2_T1;
- seven WL126D views.

The real scenes are BMW27 and LR3.

## Chronology

| time | event |
|---|---|
| 12:09 KST | protocol `gr131_v1` frozen (`d3b5fbba`) |
| 03:06Z–03:12Z (server clock) | original primary chain. Its deploy manifest records the content of commit `d3b5fbba`. **It stopped at the frozen completeness gate** (C6, LR3). No later stage ran. |
| 12:14 KST | `analyze131.py` committed before any primary evidence (`902d931b`) |
| 12:18 KST | figures and package builder committed, presentation only (`fd165fe8`) |
| afternoon | diagnosis, owner decisions, Amendment 1 items 1 and 2, qualification |
| 15:16 KST | Amendment 1 committed and frozen (`8a7c89e6`) |
| 06:14Z–08:06Z | amended primary chain on LabServer69, 0 failed stages |

The chain status timestamps use the server clock (UTC). The commit times use local KST.

## 1. Original run: C6 stop (preserved)

The frozen completeness gate requires every native hit ray to lie inside some discovery record. On LR3, **69 native hit
rays were outside every record**. The chain stopped at `STOPPED gate complete 2026-12-14T03:12:20Z`, as the protocol
requires. The original run root (`~/rest_gr131/results/primary`), its logs (`logs_stopped_v1`) and the failing gate
output are kept unchanged.

**Owner decision.** Do not terminate WL131 and do not exclude the 69 rays. Find the root cause, decide whether it is a
general or an adapter defect, apply a minimal isolated correction, qualify it, record it as an append-only Amendment 1,
freeze and commit it, and rerun with C6 unweakened. The discovery hypothesis, quadrature policy, budgets and downstream
criteria stay unchanged.

## 2. Diagnosis and Amendment 1 item 1 (B1-QP)

- **Cause.** The fault lies in the B1-Q native relation that WL131 consumes, not in discovery.
  - On a coincident-surface tie, B1-Q looks up the canonical address through a 25 cm cell hash of the reconstructed
    float32 end point `o + w t_c`.
  - LR3 object 7 has a +z face exactly on a cell boundary. The reconstructed point lands 3·10⁻⁸ m below it, in the
    neighbouring cell.
  - That cell holds another surface of the same object and face class, 1.7–18 cm lower, and B1-Q addresses that
    surface's patch. That patch contains neither the primitive nor the end point.
- **Extent.** A whole-bank ownership audit found **599 wrong canonical addresses at T0, all in LR3**. BMW27, R1 and the
  synthetic cases have none. 69 of the 599 are the C6 failures; the other 530 are wrong but happen to fall inside a
  record.
- **Classification.** A carrier-adapter defect in the B1-Q canonical lookup, exposed by WL131's stricter completeness
  test. The historical renderer path is unaffected, because the renderer's hit point lies exactly on the plane.
- **Correction (B1-QP).**
  - The canonical address becomes the patch that owns the B1 piece containing the canonical end point.
  - That piece is cut from the canonical primitive, on the canonical side, and is the nearest by float64 point-triangle
    distance. Equal distances resolve to the smaller patch id.
  - It is implemented as the isolated subclass `b1qp131.CtxQP`. Everything else is unchanged.
- **Qualification.**
  - Ownership is exact on all cases.
  - The change is minimal: 5,982 changed records, all on canonical ties.
  - The C2 counts and distance tests are in `gr131_amendment1.json` under `qualification.results`.

## 3. Amendment 1 item 2 (persistent relation state)

The B1-QP qualification found **lifecycle (C8) mismatches** between the selective state and a fresh rebuild on LR3 and
BMW27. The mismatches are identical under the unchanged B1-Q (the Q control), so they predate the correction. They sit in
two fields only.

- **Miss-ray bin.** `_csa_receiver` bins every ray in the frame of patch `max(hit, 0)`, so a miss is binned in patch 0's
  frame. In LR3 patch 0 belongs to the vase. After a vase rotation every stored miss bin differs from a fresh one.
- **Flags bit 1** ("canonical primitive differs from the reported one"). Among coincident triangles, the reported
  primitive changes when the scene BVH is rebuilt for a new pose. The canonical hit, t and end point do not change.

**Consumers verified before the change.**
- The bin is read only where hit ≥ 0, by:
  - `e1_and_keys` / `DenseB1.keyed`;
  - the lifecycle change test;
  - the C2 bin check on hits;
  - `csa131`.
- The invalidation rule reads hit, segment and bit 2 (residual). R4 planning reads hit and t.
- The functional coupling (h2sub) uses `render126d.trace_bank` / `adapt131.trace86`, not `relation_q`.
- Bit 1 is read only by the CSA `canon_differs` count and the C2 raw `flags_equal` check.

**Change (owner option 2).**
- Persistent fields:
  - hit;
  - bin, with the sentinel 255 where hit < 0;
  - t;
  - flags & 0b1101 (bit 0 coincident, bit 2 residual, bit 3 tie);
  - segment.
- Diagnostic fields, kept per ray outside the persistent state: `raw_hbin` and `diag_bit1`.
- `compare()` reports raw diagnostic differences separately from persistent-state equality.
- Every persistent field must still be bitwise equal. The original raw mismatch records are kept, and their sha256
  prefixes are in the amendment.

**Qualification (seed 1319901).**
- Canonical properties P1–P6 pass in 6/6 cases:
  - P1: sentinel if and only if miss;
  - P2: hit bins in range and equal to raw;
  - P3: flags = raw with bit 1 cleared, bits 0 / 2 / 3 equal;
  - P4: diagnostics equal raw;
  - P5: hit / t / segment equal;
  - P6: `compare()` detects every one-ray mutation of a persistent field.
- Lifecycle: 24 steps over 9 edits, persistent state exact; return to T0 exact.
- The raw diagnostic counts equal the old raw mismatches. Example, LR3 vase step 0 (R3 / pass 1 / pass 2): raw miss bins
  1,082,002 / 556,149 / 556,646; bit 1: 794 / 423 / 507.

## 4. Amended primary run (LabServer69, `primaryA1`)

- **Deploy.**
  - `repoA1` = a copy of the repo plus `git archive 8a7c89e6` of `experiments/ecro_gr131`. The 31 files are
    hash-identical; see `results/primaryA1/deploy_manifest.txt`.
  - The v1 repo was restored to its manifest (20 files OK).
- **Chain.** One detached chain, PID 1585742, holding `/tmp/transgi_admit.lock` from 06:14:02Z to 08:06:00Z. 0 failed
  stages.
- **Uncontended window.** TransGI paused at the owner's request before the economics stages.
  - The B1 static stages ran in an uncontended window, 06:32:10Z–06:55:42Z.
  - The GPU process log of that window lists only WL131 processes, and their spans match the six B1 stages exactly.
  - The WL126 fixture, h2sub, lifecycle and CSA stages ran after the window. Their wall-clock times are descriptive only.

### 4.1 Gates

- **Completeness (C6, unweakened).**
  - 0 uncovered native hit rays in every case. LR3: 2,528,632 hit rays, 0 uncovered (v1: 69).
  - C2: `relation_q` = `state_rays_q` record for record. LR3: 4,122,112 of 4,122,112 equal in hit, bin-on-hit and flags.
- **Contracts (H1, LR3, BMW27; 32 contract seeds).**
  - C5: rays identical under a field change; linearity max relative error 3.3·10⁻¹⁶–7.8·10⁻¹⁶.
  - C4a: the weight-sum check passes. R1_SA and R1_A are identical in C4a by construction: the weight sum depends only
    on b / u₂, which both arms stratify the same way.
  - C4b pooled relative bias at 512 is within |z| ≤ 4.24. The largest is R1_A diffuse on LR3 (z = 4.24), a comparator.
    R3 stays within |z| ≤ 1.06 and R4 within |z| ≤ 1.65.
- **Pair explosion: not triggered.**
  - BMW27: records for 5.1 % of all receiver × patch pairs, the cap reached in 91.5 % of receivers, peak GPU 7.1 GB
    (< 12 GB).
  - LR3: 9 % of pairs, 2.0 GB.

### 4.2 Static error (seed-mean total L1 of the primary field, 512 rays; ± SE over 8 seeds)

| case | R0 | R1_SA | R1_A | R3 | R4 | R3 missing share (R1_SA) | dense precision |
|---|---|---|---|---|---|---|---|
| H1 | 0.1189 | 0.0909 ± 0.0004 | 0.0933 | 0.0953 ± 0.0002 | 0.1353 | 0.604 (0.572) | 0.016 |
| H2 | 0.1173 | 0.0879 ± 0.0005 | 0.0907 | 0.0959 ± 0.0003 | 0.1394 | 0.583 (0.557) | 0.016 |
| H3 | 0.1293 | 0.0973 ± 0.0002 | 0.0993 | 0.1006 ± 0.0002 | 0.1462 | 0.579 (0.548) | 0.017 |
| LR3 | 0.1594 | 0.1177 ± 0.0004 | 0.1216 | 0.1530 ± 0.0007 | 0.2061 | 0.734 (0.623) | 0.021 |
| BMW27 | 0.2437 | 0.2069 ± 0.0008 | 0.2101 | 0.2668 ± 0.0015 | 0.3038 | 0.622 (0.572) | 0.033 |
| R1 | 0.1198 | 0.0877 ± 0.0002 | 0.0888 | 0.0942 ± 0.0002 | 0.1421 | 0.778 (0.706) | 0.016 |
| E2_T0 | 0.9128 | 0.9434 ± 0.0846 | 0.8215 | 0.6482 ± 0.0434 | 0.8042 | 0.387 (0.641) | 0.016 |
| E2_T1 | 0.7574 | 0.7336 ± 0.0382 | 0.7562 | 0.5354 ± 0.0341 | 0.5636 | 0.210 (0.328) | 0.014 |
| N5 | 0.3887 | 0.2523 ± 0.0067 | 0.2818 | 0.2075 ± 0.0088 | 0.2856 | 0.147 (0.183) | 0.005 |
| N7 | 0.1366 | 0.1350 ± 0.0086 | 0.1690 | 0.1183 ± 0.0078 | 0.1794 | 0.069 (0.065) | 0.002 |

The full ladder (256 and 128 rays) and the within-key, signed and expectation columns are in
`evaluation/131/analysis.json` and figure 1.

### 4.3 Verdicts (frozen mappings, `analyze131.py`)

**GR-H1: NOT_SUPPORTED.**
- R3 improves on R1_SA in 3 of 10 qualified cases (E2_T0, E2_T1, N5) and regresses in 2 (BMW27 +29 %, LR3 +30 %). The
  other five are neutral. No real scene improves.
- Attribution (descriptive): on every B1-Q case R3 has a **higher** missing share than R1_SA (LR3 0.734 vs 0.623, BMW27
  0.622 vs 0.572). On the WL126 E2 and N5 fixtures it is lower (E2_T0 0.387 vs 0.641).

**GR-H2: NOT_SUPPORTED.**
- R4 regresses against R3 in 9 of 10 cases, from +14 % (BMW27) to +52 % (N7). E2_T1 is neutral.
- R4 technique statistics on BMW27: 10,684 observed, 295,550 refuted and 485,416 unobserved candidates; about 65 k
  technique rays.

**GR-H3: SUPPORTED.**
- The R3 and R4 banks run through the unchanged WL126D consumer. R3 is non-inferior to R1_SA in 14/14 view × sender
  units, and R4 is too. No whole-scene H2 superiority is claimed.
- On the E2_T1 SS units every bank has an error of about 1.6–8.7: dense R2 5.5–5.8, R0 1.6–2.0. These units pass
  non-inferiority but say nothing about quality.

**GR-H4: SUPPORTED.**
- 32/32 steps are exact in every persistent field, the return to T0 is exact and the T0 repeat is equal.
- Raw diagnostics (outside the persistent state, reported per step; values for R3 / pass 1 / pass 2):
  - LR3 vase_rotate step 0: 1,082,455 / 556,080 / 557,061 raw miss-bin differences; 808 / 429 / 501 bit-1
    differences.
  - LR3 sofa_consecutive steps 1–2: bit 1 up to 351 / 196 / 218.
  - BMW27 wheel_lift: bit 1 2–3.
  - No raw bin differs on a hit ray.

**GR-H5: NOT_SUPPORTED for R3 and R4.** The candidate is cheaper in 0 of 6 timed cases.

| case | K_eq R3 | R3 time at 512 (s) | R1_SA time at K_eq (s) | K_eq R4 | R4 time at 512 (s) | R1_SA time at K_eq (s) |
|---|---|---|---|---|---|---|
| BMW27 | 307 | 3.47 | 0.080 | 238 | 6.98 | 0.062 |
| H1 | 468 | 1.26 | 0.060 | 240 | 4.88 | 0.031 |
| H2 | 438 | 1.28 | 0.046 | 226 | 4.74 | 0.024 |
| H3 | 482 | 1.21 | 0.020 | 248 | 4.65 | 0.010 |
| LR3 | 323 | 2.27 | 0.071 | 199 | 4.35 | 0.044 |
| R1 | 451 | 2.29 | 0.547 | 221 | 6.22 | 0.268 |

- K_eq is the R1_SA budget with the same error as the candidate at 512. It is below 512 in every B1-Q case, so the
  candidate matches fewer R1_SA rays than it spends.
- Breakdown on BMW27: trace 0.13 s, allocation 1.12 s (R4: 4.62 s), discovery 0.24 s, hierarchy refit 1.98 s.
  Allocation is CPU-dominant in every case (R3 0.95–1.12 s, R4 3.0–5.1 s).
- The WL126 fixtures are counts only and are excluded from the time rule. Their K_eq values are extrapolated (E2_T0:
  2,165 for R3).
- **Disclosure.** The protocol text defines "ray saving = 512 / K_eq". `analyze131.py` stores K_eq / 512 under the key
  `saving`. The field is descriptive and is not read by the verdict rule, which uses only the time comparison.

**GR-H6** (per item; no transport claim).
- **K1, port → identity (analysis): FEASIBLE_WITH_CONDITIONS.** B1-Q keeps per-side patches (PSIDE) and the KFRONT /
  KBACK side split, so a (boundary patch, side) pair maps onto one WL131 receiver / sender identity. The medium is not
  part of that identity: an optical port needs a (patch, side) → medium table owned by the H2 side.
- **K2, same-cell beam witness (measured): FEASIBLE_WITH_CONDITIONS.** WL131 banks keep joint endpoints. The unchanged
  consumer separates two beams in one port cell through the functional projections (receiver min 0.986, sender min
  0.982; n = 14), but not through the pointwise path (0 for both).
- **K3, internal chord (analysis): FEASIBLE_WITH_CONDITIONS.** The WL130 convex chord C_int is object-local and invariant
  under the object's rigid motion. It is not relation state. The WL131 lifecycle covers only free-space flights, so
  C_int must be carried by the object pose, outside the relation records.
- **K4, transmission and culls (analysis): FEASIBLE_WITH_CONDITIONS.** Both discovery culls are front-hemisphere: the
  plane cull uses the receiver's normal and the facing cull the sender's. Transmission is not reachable from a
  front-side receiver. The back side has to be registered as its own receiver with the opposite normal, which the
  per-side patches allow.

### 4.4 Further measurements (descriptive)

- **Lifecycle.**
  - Fraction of receivers rediscovered in the selective update: 0.51–0.98 (LR3 0.51–0.68, BMW27 0.72, synthetic cases
    0.94–0.98).
  - Retraced R3 ray fraction: 0.6 %–31 %.
  - Selective vs fresh wall clock: BMW27 81–85 s vs 109 s; LR3 20–28 s vs 32 s; the synthetic cases about equal.
  - These stages ran in one CPU-bound process: about 1 of 16 cores busy and GPU utilisation about 1.8 %, for about
    40 min in total (LR3 13 min, BMW27 18 min). The times are not an optimised cost.
- **CSA (canonical vs historical address, quadrature arms).**
  - E1 relative L1 between the two addressings ≤ 1.2·10⁻³.
  - 0.04–1.3 % of rays change in any field.
  - On BMW27 the changes are near-coincident ties: 1,907 of 262,144 rays for R0, 0 residual.
- **H2 substitution recovery.** Where it is meaningful, R3 recovers 0.17–0.60 of the R1_SA → R2 gap on the WL126D views.
  It recovers nothing on N7_W0 FF (−0.01).

## 5. Open questions (no recommendation)

- Why does R3's key-density allocation raise the missing share on the B1-Q carrier but lower it on the WL86 E2 and N5
  fixtures? Possible factors are the 25 cm patch parallax in the footprint and the records covering most pairs in
  closed rooms. Neither is isolated.
- Most of R4's techniques on BMW27 are refuted or unobserved. Two causes are possible, and neither is isolated:
  - the pilot sees no radiance (by design, C5);
  - the footprint itself.
- The lifecycle and allocation costs are CPU-bound single-process measurements. An optimised GPU cost is unmeasured.
- On the E2_T1 SS units, the dense R2 and every sampled bank except R0 have errors of about 4–9, above R0's 1.6–2.0.
  The cause, whether in the consumer or the fixture, was not studied here.
- GR-H6 K1, K3 and K4 are analyses. No dielectric transport is implemented or measured.

## 6. Reproducibility

- Commits:
  - freeze `d3b5fbba`;
  - analysis `902d931b`;
  - figures `fd165fe8`;
  - Amendment 1 `8a7c89e6`;
  - close-out: this worklog and the figure-layout and package changes (presentation only).
- Server run roots: the original stopped run `~/rest_gr131/results/primary`, and the amended run
  `~/rest_gr131/results/primaryA1` (repo `~/rest_gr131/repoA1`).
- Local copies: `results/gr131/runA1/`, `results/gr131/qualA1/` and `results/gr131/diag/`.
- Seeds:
  - arms 1310001–1310008;
  - contracts 1319001–1319032;
  - lifecycle 1310101;
  - witness 1310777;
  - qualification 1319901.

  The remaining seeds are listed in `gr131.json`.
- Analysis: `analyze131.py` on the run root reproduces `analysis131.json`.
- Package: run `figs131.py`, then `package131.py`. The output goes to `evaluation/131/` (index.html, index.pdf, and
  manifest.json with hashes).
- Nothing is pushed.
