# Worklog — ECRO Representation-aware Reconstruction, Phase 1: Transport-conditioned Cold-frame Reconstruction (WL112, 2026-11-30)

Branch `Denoise_Reconstructor`. The worklog number follows this branch. The owner decided on 2026-11-30 to keep the
branch-local rule: `ecro_lr3_adapter` has its own unrelated WL112–WL115. Cite this batch as "WL112
(Denoise_Reconstructor)" wherever the two could be confused.

## Authorisation and scope

- **Source.** Owner brief of 2026-11-30: "ECRO Representation-aware Reconstruction, Phase 1 — Transport-conditioned
  Cold-frame Reconstruction".
  - This is a new architecture hypothesis, not WL111B.
  - The owner approved a strategic direction for the Denoising Track: ECRO representation-aware reconstruction.
- **Question.** Does ECRO's transport representation give incremental, practically useful information for low-spp
  cold-frame reconstruction, beyond radiance, geometry and generic path information? The brief splits this into three
  questions:
  1. Does generic transport information help?
  2. Does ECRO-native information add to generic information?
  3. Does the addition survive online acquisition cost and end-to-end evaluation?
- **May change.** Experiment-local read-only instrumentation, descriptors and their encoding, the denoiser input
  interface, matched training, denoiser-local GPU execution, and evaluation.
- **Frozen.** ECRO checkpoint and tables, response semantics, LOW = E1 + E2, HIGH = learned readout, sampling,
  update semantics, renderer computation, R3 / S111 / S111A checkpoints, CT-AK's spatial operator, and every
  historical verdict.
- **Not authorised.** C1, temporal history, table modification or smoothing, renderer optimisation, capacity sweeps,
  post hoc seed or ROI selection, adoption, and a successor batch.
- **Host.** LabServer70 RTX 3080 Ti, as assigned by the owner in WL111A. Guarded steps use
  `guard_r111a --idle-file`. The owner revoked the earlier one-process-at-a-time instruction on 2026-11-30; see the
  execution record.

## Sources read

- **Worklogs:** WL105–WL109B, WL111, WL111A and its WL110 correction.
- **Frozen code:**
  - `ecro_dyn101/rt101.py` (runtime, frame program, `render_hq`);
  - `ecro_material100/pt100.py` (`trace`, `sss_walk`, `direct`, the probe-mode field targets);
  - `ecro86/pt86.py` (`patch_bin`, `bin_of`, camera);
  - `ecro86/model86.py` (factors, apply);
  - `ecro86/protocol/ecro86.json` (representation sizes);
  - `ecro_material100/train100.py` (table targets).
- **WL111 / WL111A code:** `engine_r111.py` (camera-argument frame and guide programs), `data_r111.py` /
  `train_r111.py` (ladder and training-input synthesis), `recon_r111.py` / `recon_r111a.py` (CompactNet /
  FullResNet, à-trous operator), and the evaluation code.

## Stage A — Representation information contract

### What the frozen ECRO frame computes per camera sample

`engine_r111._frame_prog` runs the `rt101` statements: `pt100.Ctx.trace` in mode `ecro` with kmax = 2.

**Vertex 1** (camera hit, all per sample):
- intersection `si1` (position, shading normal, distance);
- shape id;
- `patch_bin` gives the patch `pid1` and the bin `bn1` of the view direction in the patch frame;
- material id and the frozen ER closure;
- for the sphere, the SSS entry-to-first-exit walk: per-collision NEE source `qs` and exit (`ep`, `ew`, `eb`);
- direct NEE `d`, plus the ballistic-through-sphere term;
- E1 = thr·(d + qs). The ballistic term counts as event 2.

**Continuation.** Closure importance sampling of `wo` (pdf and weight) gives the throughput `thr`, or the SSS exit
replaces it.

**Vertex 2:**
- `si2`, `pid2`, `bn2` (bin of the direction back toward vertex 1);
- **HIGH sample = thr · B[pid2, bn2]**;
- E2 = thr·(direct + SSS at vertex 2).

**Image.** Per-pixel scatter-add of the 9 per-sample components (e1, e2, hl × RGB). The pixel is the mean over
jittered samples. No other per-pixel quantity is written.

**The table B.** It has shape [N = 1,270 patches, NB = 64 bins, 3]. The patches form a 25 cm grid on the room
surfaces, 20 cm on the panel, 3 × 3 per box face and 8 × 4 on the sphere. The bins are 4 cos-rings × 16 azimuths in
the patch frame.

- **What B is.** The table holds the learned outgoing radiance of 2..5 scattering events per patch and outgoing bin.
  - The generator is `model86`. Training targets are the probe-mode `f2` + `fh` (`train100` loss on a + b).
  - B is therefore ECRO's own estimate of the **indirect outgoing radiance L_ind(p, ω)**: everything except the first
    event at p.
- **How B is produced.** Per transport state, by `respond(source())`.
  - Inputs: the geometry-only factors c, a, Q, P (R = 16 channels, global rank 24) and the source field s, the direct
    irradiance per patch and incident bin.
  - Internal quantities of `apply`: the channel activations u = c·s; Bq = a·u, the learned once-scattered outgoing
    radiance, used only to form E1 through the state rays; u1, yg; and B = a·(u1 + yg).

### Inventory

| # | Quantity | Meaning, units | Owner | Available | Det./sample | Before aggregation | Relation to LOW / HIGH | Coordinates / identity | Lifetime | Cost to expose | Generic PT equivalent | ECRO-specific |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| I1 | LOW mean (E1 + E2), HIGH mean | radiance | pixel | frame | sample mean | aggregated | the observations | image | per frame | 0 (existing) | yes | decomposition only |
| I2 | sub-4 coverage (9 shape ids), normal, depth | geometry fractions / averages | pixel, sub-samples | guide pass (extra geometry rays, already timed) | deterministic | n/a | boundaries of both | shape ids are scene identities | camera / geometry | existing | yes | no |
| G1 | per-pixel sample 2nd moment of LOW and HIGH | radiance² | pixel (from samples) | inside the frame, before the scatter | sample | per-sample values exist before scatter | noise level of each component; Cov(LOW, HIGH) is shared-sample (WL103) | image | per frame | extra scatters of squares, no rays | yes (classic denoiser feature) | no |
| G2 | continuation validity fraction | fraction of samples reaching vertex 2 | pixel | inside the frame | sample | yes | HIGH / E2 support | — | per frame | 1 scatter | yes | no |
| G3 | vertex-2 geometry (distance, normal, shape) | geometry | sample | inside the frame | sample | yes | where E2 / HIGH were read | world | per frame | scatters | yes (path features) | no |
| G4 | throughput thr, BSDF pdf at vertex 1 | — | sample | inside the frame | sample | yes | HIGH = thr·B; E2 = thr·(…) | — | per frame | scatters | yes | no |
| E1 | **primary-vertex response readout R1 = B[pid(x), bin(ω_cam)]**, averaged over the pixel's sub-samples | radiance (learned indirect outgoing toward the camera) | surface patch × outgoing bin, read at the pixel | guide pass: a table lookup at the sub-sample hits the pass already traces | deterministic | n/a (no samples) | a noise-free prediction of E[E2 + HIGH] at the patch level (events 2..5 at vertex 1 ≈ camera events 2..5; the ECRO estimator's E2 + HIGH covers camera events 2..6) | patch / bin addresses are storage; the **value** is physical radiance | per transport revision and camera (B changes on any geometry or light edit) | 1 gather × 3 per sub-sample, no rays | no: needs a radiance cache; a plain PT has none | **yes**: ECRO's own learned transport state |
| E2 | primary-vertex single-scatter readout Rq = Bq[pid, bin] | radiance (learned once-scattered, i.e. direct, outgoing) | patch × bin | needs Bq, internal to `apply`. A read-only replica of `apply`'s first two einsums per transport update gives it, plus a guide-pass lookup | deterministic | n/a | an intended prior of E1, but **Bq is not supervised** (only B is), so its fidelity is unknown | as E1 | per transport revision | per-update einsum (N × NB × 3 × R) + lookup | no | yes |
| E3 | channel activations u = c·s, u1 + yg | R = 16 latent per patch / colour | patch | transport update | deterministic | n/a | generate B through a | latent basis is arbitrary (not invariant) | per revision | read-only | no | yes, but basis-dependent |
| E4 | vertex-2 table value B[pid2, bn2] (without thr) | radiance | sample | inside the frame | sample | yes | HIGH sample / thr | patch / bin | per frame | scatter | no (needs the table) | yes, but HIGH already carries it |
| E5 | patch / bin identity (pid, bn) | discrete addresses | surface element | frame / guide pass | deterministic | — | where the table is constant | **storage addresses**: arbitrary labels, not continuous coordinates | layout constant | 0 | no | implementation detail |

### Classification and plausibility against the measured errors

- **Measured deficits (WL111A, cold frames, 4 spp).** CT-AK's excess over R3 is mainly systematic and sits at
  boundaries.
  - LOW material-boundary bias is the dominant term. S111A brought it to 0.985–1.09× R3.
  - HIGH silhouette error stays at 1.27–1.34× R3.
  - Variance equals R3's.
  - Contact-region bias is mostly the transport's own (+10 % near over-brightness, WL110 corrected), not a
    reconstruction defect.
- **Why E1 is plausible.** E1 gives a deterministic, noise-free, view-dependent prediction of the indirect level
  (E2 + HIGH) on each side of a boundary, without new rays.
  - At silhouettes, the sub-pixel average of E1 states how the expected indirect radiance mixes between the sphere and
    what lies behind it. This is the information the predictor lacks when it must decide, from 4 noisy samples,
    whether a HIGH difference across an edge is real.
  - At box and material boundaries, E1 jumps where the indirect level really changes between surfaces. That is a
    radiance boundary, not a geometry guide.
- **E1's limits.**
  - It is piecewise constant over 25 cm patches. Its patch seams are representation discretisation, not radiance
    edges.
  - It predicts nothing about the direct E1-component of LOW, which carries much of the LOW boundary error.
- **E2 (Rq)** would cover direct light, but is an unsupervised latent. It is admitted only if Stage B shows fidelity.
- **E3** is basis-dependent and **E5** is storage. Neither is a candidate.
- **E4** is redundant with the HIGH observation.
- **G1–G4** are generic path information, available to any path tracer. G1 (per-component sample second moment) is
  the standard and strongest conventional feature that the current inputs lack.

### Information-flow and ownership contract (read-only)

```
transport update (frozen, per revision):  geometry ─► factors c,a,Q,P ;  light ─► source s ─► B = respond(s)   [Bq internal]
frame (frozen, per sample):  camera ray ─► v1 (pid1,bn1, E1, E2-ballistic) ─► sample ─► v2 (pid2,bn2) ─► HL = thr·B[pid2,bn2]
                             └─ per-sample values ─► [read-only tap: Σ, Σ² per pixel]  ─► LOW, HIGH means (unchanged) + G1
guide pass (existing rays):  sub-sample primary hits ─► cover / normal / depth (unchanged)
                             └─ [read-only tap: patch_bin + gather B] ─► R1 = mean over sub-samples of B[pid, bin(ω_cam)]
reconstruction:  LOW, HIGH, guides (+ G1) (+ R1) ─► predictor ─► 3 × 5×5 à-trous kernels ─► LOW', HIGH'
```

- **Taps are read-only.**
  - The frame tap adds scatters after `trace` returns. It consumes no random numbers, and the radiance buffers are
    produced by the same statements.
  - The guide tap adds a lookup into the current B. Bd is already a frame input, so no new transport state is
    involved.
- **Lifetime.**
  - G1 belongs to the frame.
  - R1 belongs to (camera, transport revision) and is recomputed exactly when the guides are. A geometry or light edit
    changes B and invalidates R1.
- **Not in any runtime descriptor:** references, targets, extra rays beyond the existing guide pass.
EOF
echo ok
## Instrumentation tests (2026-11-30 02:15–02:18)

The tests ran on LabServer70 RTX 3080 Ti, through `test_r112.py` (commit ca35845). Output is in
`results/ecro_rep112/tests/tests.json`. All 7 tests pass.

- **T1 frame equivalence.** `frame_inst` radiance equals `Engine.frame` bitwise: V0 / H1 / Q00 at 1 / 4 / 8 spp, and
  the 64-spp `blocks`.
- **T2 determinism.** Repeated frame, m2 and R1 are bitwise equal.
- **T3 guide equivalence.** The guides from `readout` (sub 4 and 8) equal `Engine.guides` bitwise.
- **T4 camera cycling.** Sequence V0 → H1 → Q00 → K1 → V0 → H1.
  - Every return equals its first capture: R1 and cover.
  - Every capture equals a fresh `Engine.guides` of its own camera.
  - R1 differs between cameras.
- **T5 edit.** Going cfg0 → cfg1 changes B and R1. Going back to cfg0 restores B, R1 and a seeded frame bitwise.
- **T6 G1.** At 1 spp the second moment equals the squared mean. At 4 spp the variance is ≥ 0.
- **T7 lookup.** R1 at pixel centres equals a host recomputation, B[patch_bin of the hit], on a ≥ 95 % exact sample.
  The rest are float32 vs float64 ray differences at patch borders.

## Stage B (1): information analysis, development views only (02:18–02:21)

`info_r112.py` covers Q00–Q07 without the empty Q05, against the WL111A development references (64 × 1024 spp).
No training is involved. The table gives means over the 7 views, on luminance.

| Descriptor vs reference | ROI | corr | slope | rel. RMS err | explained var. |
|---|---|---|---|---|---|
| R1 vs E2 + HIGH | primary | **0.980** | 1.04 | 8.4 % | 0.96 |
| R1 vs E2 + HIGH | material boundary | 0.985 | 1.03 | 6.3 % | 0.97 |
| R1 vs E2 + HIGH | silhouette | 0.934 | 1.11 | 17.9 % | 0.87 |
| R1 vs E2 + HIGH | SSS interior | 0.880 | 0.96 | 19.3 % | 0.76 |
| R1 vs E2 + HIGH | contact | 0.479 | 0.91 | 31.9 % | −0.32 |
| R1 vs HIGH alone | primary | 0.887 | 0.54 | 87 % | 0.65 |
| Rq vs E1 | primary | **0.945** | 1.07 | 24.5 % | 0.89 |
| Rq vs E1 | material boundary | 0.931 | 1.03 | 23.5 % | 0.86 |
| Rq vs E1 | contact | −0.08 | — | — | — |
| R1 through the patch-permuted table vs E2 + HIGH | primary | 0.162 | — | 62.9 % | −2.8 |

**Boundary jumps.** The pixel's value minus the mean of its four neighbours, correlated against the reference's
E2 + HIGH jump:

| ROI | R1 | permuted table |
|---|---|---|
| material boundary | **0.944** | 0.055 |
| silhouette | **0.580** | −0.047 |

**Reading.**
- The primary-vertex readout of ECRO's own table predicts the expected indirect component of a pixel: 96 % of its
  spatial variance, slope ≈ 1.
  - It reproduces real indirect jumps at material boundaries, and to a lesser degree at silhouettes.
  - The patch-permuted control loses this almost completely. The signal is in the patch-to-value correspondence, not
    in the channel layout or the patch structure.
- R1 is a prediction of E2 + HIGH, not of HIGH alone (slope 0.54).
- **Unexpected finding.** Bq is never directly supervised, yet its readout predicts LOW's direct component E1 with
  corr 0.945 and slope 1.07. At material boundaries the corr is 0.93.
  - Bq is the operator's internal once-scattered outgoing radiance. It reads the representation's own direct-light
    state, which is directly relevant to WL111A's dominant LOW boundary deficit.
  - It fails at the contact disk (shadowed direct light below patch resolution) and is weaker in the SSS interior.
- These are information statements only. Whether a reconstructor can use them beyond the generic control is the
  Stage B (2) question.

**Mechanism framing (decided before any training).** One mechanism: the primary-vertex representation readout. It is
ECRO's own patch × bin prediction of the visible point's outgoing radiance toward the camera. It comes in two
decomposition-aligned parts:
- Rq, the learned once-scattered part, aligned with E1;
- R1, the learned events-2..5 part, aligned with E2 + HIGH.

Development compares two variants against matched controls:

| arm | inputs |
|---|---|
| C1 | G1 + R1 |
| C2 | G1 + R1 + Rq |
| A | image-space control |
| B | generic: G1, the per-pixel sample std of LOW / HIGH from the same samples |
| D | G1 + R1 / Rq read through patch-permuted tables |

All arms use one 28-channel interface (20 WL111 + 8 descriptor slots, absent slots zero) on the S111A backbone. They
share seeds, initial weights and data stream.

- Development seeds: 41,800,001 / 41,800,002.
- Development evaluation: `devB_r112.py` on Q00–Q07, 32 cold frames per (view, spp) at 1 / 2 / 4 / 8 spp.

## Training data recapture (02:23–02:47)

- **Equivalence with WL111.** `ladder_r112.py` re-rendered all 48 WL105 training and validation views through the frame
  tap, using WL111's own ladder seeds (12 levels × 2 replicates). The means equal WL111's stored fp16 ladder bitwise
  in every level and replicate of all 48 views: max diff 0. The guides equal WL111's sub-4 guides.
  - The radiance observations of every matched arm are therefore exactly WL111 / WL111A's training observations.
  - G1 (per-level sample std) comes from those same samples.
  - The WL111 ladder was captured on the RTX 3090, so the equality also holds across devices.
- **Readouts.** `rq_r112.py` stored R1, Rq and the patch-permuted R1p, Rqp per view. The permutation (seed 41,990,001)
  is fixed within each shape id.

## Stage B (2): matched development training and evaluation (02:55–06:01)

- **Arms.** A, B, C1, C2 and D were each trained with development seeds 41,800,001 (dev0) and 41,800,002 (dev1).
  - The training contract is WL111A's: 20k steps, about 18 min each on the RTX 3080 Ti.
  - Within a seed, every arm shares initial weights and the data stream.
- **Evaluation.** `devB_r112.py` covers Q00–Q07 without Q05, with 32 cold frames per (view, spp).

**Debiased MSE ratio** (geometric mean over the 7 development views), primary ROI:

| spp | seed | B / A | C1 / B | **C2 / B** | D / B | C2 / D |
|---|---|---|---|---|---|---|
| 1 | dev0 / dev1 | 1.05 / 1.11 | 0.93 / 0.85 | 0.86 / 0.85 | 0.89 / 0.94 | 0.98 / 0.91 |
| 2 | dev0 / dev1 | 1.03 / 1.06 | 0.95 / 0.88 | 0.87 / 0.87 | 0.88 / 0.97 | 0.99 / 0.90 |
| **4** | dev0 / dev1 | 1.04 / 1.03 | 0.96 / 0.89 | **0.878 / 0.880** | **0.859** / 0.983 | 1.02 / 0.90 |
| 8 | dev0 / dev1 | 1.05 / 1.02 | 0.97 / 0.90 | 0.90 / 0.89 | 0.85 / 0.98 | 1.05 / 0.90 |

- **Per-view range.** C2 / B at 4 spp is 0.76–0.93 (dev0) and 0.81–0.96 (dev1). Every view improves.
- **C2 / B at 4 spp, by ROI and component (dev0 / dev1):**

  | | total | LOW | HIGH |
  |---|---|---|---|
  | material boundary | 0.80 / 0.80 | 0.81 / 0.83 | 0.74 / 0.80 |
  | silhouette | 0.87 / 0.94 | | 0.998 / 0.906 |
  | SSS interior | 1.03 / 0.96 | | |
  | contact | 0.82 / 1.14 | | |

- **Bias / variance at 4 spp** (relative bias RMS / relative std over 32 frames, primary):

  | | R3 | B | C2 | D |
  |---|---|---|---|---|
  | dev0 | 0.86 / 1.28 % | 1.06 / 1.25 % | 1.00 / 1.15 % | 0.94 / 1.19 % |
  | dev1 | | 0.98 / 1.26 % | 0.97 / 1.14 % | 1.05 / 1.18 % |

- **Against R3 at 4 spp** (MSE ratio): C2 0.994 / 0.958, S111A 1.13 / 1.12, B 1.13 / 1.09.

**Development reading.**
1. **Generic G1 does not help.** B / A is 1.02–1.11 at every spp in both seeds.
2. **C2 improves on B by about 12 % at 4 spp in both seeds.** Every development view improves. The gain is largest at
   material boundaries (0.80, in both LOW and HIGH) and silhouettes.
3. **The gain is mainly variance.** Relative std falls by 8–10 %, while bias RMS falls only 0–6 %. So the readout
   mostly helps the reconstructor average noise more aggressively where it can trust the predicted level, rather than
   remove systematic error.
4. **C1 (R1 only) is inconsistent.** Its 4-spp ratio is 0.96 / 0.89. Rq, which aligns with LOW's direct E1, carries
   part of the effect.
5. **Attribution is not settled in development.** In dev0, the patch-permuted control D improves on B as much as C2
   does (0.859). In dev1 it does not (0.983, C2 / D 0.895). The permuted readout still carries the patch structure and
   each shape's set of values, which can act as a boundary and level cue. Two seeds cannot separate this. It is the
   decisive attribution test of the final evidence.

## Stage C declaration (2026-11-30, before final training)

The final protocol is `experiments/ecro_rep112/protocol/rep112.json`. It is frozen by the commit that adds this section.

- **Selected representation-information contract.**
  - **What it is.** The primary-vertex representation readout: ECRO's own patch × bin prediction of the visible point's
    outgoing radiance toward the camera. It has two decomposition-aligned parts:
    - Rq = Bq[pid, bin], the learned once-scattered part, aligned with E1;
    - R1 = B[pid, bin], the learned events-2..5 part, aligned with E2 + HIGH.
  - **How it is acquired.** One guide pass with the existing sub-4 rays; the table lookups are the trace's own
    vertex-1 statements.
  - **Lifetime.** Camera × transport revision. Bq is formed from the factors and source that the transport update
    already computes.
- **Mechanism (C2).** The readouts (log1p) enter the predictor through descriptor slots of a common 28-channel
  interface, together with G1. The à-trous operator and execution are unchanged.
- **Why it is not another geometry guide.** The values are radiance predictions of the current transport state, not
  geometry. Their jumps follow real indirect and direct radiance jumps, and they change with light and geometry edits
  at fixed geometry. Information analysis: corr 0.98 / 0.945, permuted 0.16.
- **Expected effect.** Material-boundary and silhouette error, LOW and HIGH. Mostly a variance reduction (development).
  No contact or SSS-interior gain is expected.
- **Matched controls.** All four arms are trained in three triplets: f0 / f1 / f2, seeds 41,900,011–13.
  - A: image-space.
  - B: + G1, generic.
  - D: G1 + the same readouts through patch-permuted tables. This is a semantic control that keeps channels, patch
    structure and per-shape value sets.
- **Remaining confounds.**
  - D keeps the patch structure, so the semantic test is strict. A D-level gain would attribute the effect to
    structure, not values.
  - Seed sensitivity: two development seeds disagreed on D.
  - One scene family.
  - The 25 cm patch discretisation.
  - Variance-dominant gains.
- **Primary criterion.** In each of the 3 triplets, on the qualifying sealed views M1–M10 (at least 8 required),
  using a paired two-level bootstrap:
  - C2 / B debiased MSE ratio at 4 spp ≤ 0.90 with upper95 < 1.0, **and**
  - C2 / D upper95 < 1.0 (semantic attribution).
- **Further rules:**
  - generic B / A ≤ 0.90 (reported, and used in the verdict mapping);
  - localized: a ROI or component that passes both rules in all triplets;
  - WL111 routes vs R3 at 4 spp, unchanged;
  - frontier vs B, bracketed;
  - contract C;
  - the verdict mapping as in the protocol.
- **Cost futility** (from the development probe). Stop before quality evidence if any of the following holds at 4 spp
  on the timing device:

  | quantity | limit | development value |
  |---|---|---|
  | static overhead over R0 | > 3.5 ms | ≈ 2.4 ms |
  | changing-guide + descriptor subsystem | > 6.0 ms | 4.34 ms |
  | descriptor acquisition increment over B | > 1.5 ms | 0.71 ms |

- **Development cost probe** (dev0 weights, RTX 3080 Ti, 12 rounds, 4 spp):

  | item | value |
  |---|---|
  | frame tap | 0.0 ms |
  | readout over plain sub-4 guides | +0.51 ms |
  | Bq in the update | +0.20 ms |
  | reconstruction graph (A / B / C2) | 2.33–2.38 ms |
  | edited E2E R0 / R3 / S111A / A / B / C2 | 23.8 / 37.2 / 26.9 / 27.1 / 27.0 / 27.8 ms |

- **Tests** (`test_r112.py`, 9 / 9 pass):
  - T8: the single-pass R1 + Rq readout equals separate passes bitwise; the `keep_bq` update equals the plain update
    (B) and the Bq replica, bitwise.
  - T9: graph and eager are identical for every development arm. A constant field is preserved to within 5.4e-7.

## Stage D and final evidence: execution record (2026-11-30)

Times are the LabServer70 clock, which runs about 13 min behind the workstation clock.

- **Training (12:54–16:31).** `chainF`, 12 runs: f0 / f1 / f2 × A, B, C2, D.
  - Seeds 41,900,011–13. 20k steps each, 945–982 s per run. Every run ended with rc 0 and no OOM retry.
  - Within each triplet, the four arms share initial weights and data stream. Final weights; nothing was selected.
- **Smoke (16:31–16:37).** Timing and quality smoke passed.
- **Final timing (16:37–16:41).** One process, guarded, exclusive. Cost futility did not trigger (table below).
- **Quality, first attempt (16:41–16:44): crash before any evidence.**
  - `ref_path` built the V0 edited-state reference path as `Path / name + ".npz"`. Operator precedence makes that a
    TypeError.
  - It failed in `state_stats` before the first quality record. No quality file existed. The smoke run had not
    exercised the V0 edited states.
  - Fix: a one-line parenthesisation in commit ef8797df. No protocol, metric or other code change. Restarted at 16:45.
- **Quality, parallel execution (owner decision, 17:20–17:55).**
  - The single process was CPU-bound: per-arm numpy metrics, GPU at 1–14 %, about 2 of 16 cores busy, 46 s per
    (key, spp) cell.
  - At the owner's request, 52 cells were kept. The process was stopped between cells, and the remaining 30 keys were
    split into two disjoint `--only` lists. Two workers ran concurrently on the RTX 3080 Ti
    (`lab70/par_r112.sh`, commit 237fee13).
  - Each worker computes the per-arm metric records in a 6-thread pool. The metric statements are unchanged.
  - Each worker's first replicate was also computed sequentially and asserted identical; both passed.
  - Each record stores its worker and thread count (52 single / 102 w1 / 105 w2).
  - Cells then took about 18 s per worker.
  - The owner also revoked the earlier "one process at a time on the 3080 Ti" instruction. It is not a WL112
    constraint. Timing exclusivity remains a measurement requirement.
- **Analysis (17:55–18:03).** `analyzeF_r112.py`.
- **Integrity.**
  - 259 / 259 items with 8 replicates, 2,072 unique seeds, one device (RTX 3080 Ti).
  - Graph = eager (max rel L1 0.0).
  - Camera identity asserted for every reference.
- **Seed-overlap audit** (`seeds_r112.py`, CPU only):
  - no duplicate among 203,531 WL112 launch values;
  - no overlap with the 1,174 / 1,482 seed values recorded by WL111 / WL111A, and no family-range intersection;
  - the training ladder reused from WL111 by design never reaches a WL112 evaluation, reference or development seed;
  - recorded quality seeds equal the frozen layout (2,072 = 2,072);
  - the torch, numpy and Python RNG seeds are distinct within their domains.
- **Qualification.**
  - All 10 decision views qualify (reference SE / minimum RMSE 0.046–0.086).
  - All 9 edited states qualify (total change 0.043–0.655), so an edited claim is allowed.

**Cost futility, final timing at 4 spp:**

| quantity | value | limit |
|---|---|---|
| static overhead over R0 | 2.31 ms | 3.5 ms |
| changing subsystem | 4.35 ms | 6.0 ms |
| descriptor increment | 0.76 ms | 1.5 ms |

## Final result (protocol `rep112.json`, frozen at 0eda8a08): **NOT_SUPPORTED**

Verdict inputs:
- satisfied: decision views 10 / 10, integrity, camera identity, timing exclusivity;
- every triplet-wide criterion false: mechanism, generic, semantic attribution, static route, frontier vs B,
  contract C;
- no common localized pass.

**Matched comparisons at 4 spp.** Values are the GM debiased MSE ratio over M1–M10, with paired two-level bootstrap
95 % intervals over views and replicate seeds:

| triplet | C2 / B (mechanism) | B / A (generic) | C2 / A | C2 / D (semantic) | D / B | mechanism |
|---|---|---|---|---|---|---|
| f0 | 0.993 [0.86, 1.20] | 0.969 [0.92, 1.02] | 0.962 [0.82, 1.18] | 1.095 [0.97, 1.30] | 0.907 [0.85, 0.96] | no |
| f1 | **0.798 [0.74, 0.87]** | 1.045 [0.98, 1.12] | 0.834 [0.75, 0.92] | 0.923 [0.86, 0.995] | 0.865 [0.81, 0.91] | **yes** |
| f2 | 0.973 [0.93, 1.03] | 0.814 [0.74, 0.88] | 0.792 [0.73, 0.85] | 0.907 [0.83, 0.97] | 1.073 [0.99, 1.17] | no |

- **Development effect reproduces in one of three triplets.** Only f1 reproduces the development C2 / B (0.878 / 0.880).
  - In f1, C2 passes both the ≤ 0.90 criterion and semantic attribution, at every spp (0.79–0.83).
  - f0 and f2 are near 1.
- **Arm differences are as large as training-seed differences.** Matched-arm ratios swing across triplets by as much as
  the effect under test:
  - B / A runs 0.81–1.05;
  - D / B runs 0.86–1.07;
  - mean primary RMSE at 4 spp per arm: A 0.0157–0.0169, B 0.0151–0.0161, C2 0.0145–0.0157, D 0.0147–0.0158.

  Each triplet's interval covers views and replicate seeds only, not training seeds. The disagreement between triplets
  is the training-seed variance the interval cannot show.
- **Patterns common to all three triplets (descriptive only; no common localized pass):**
  - C2 / B is below 1 at silhouettes (0.81 / 0.85 / 0.91).
  - C2 / B is below 1 at material boundaries (0.83 / 0.71 / 0.93).
  - C2 / B is below 1 in the HIGH primary component (0.97 / 0.82 / 0.88).
  - `comp:high_primary` passes the localized rule in f1 and f2 only.
  - In f0 and f2, C2 / B rises with spp: 0.95 → 1.08 and 0.93 → 1.03 from 1 to 12 spp. The readout helps most where
    noise is largest.
- **C2 / B on edited states:** 1.03 / 0.88 / 1.05, so no edited gain outside f1. Historical views: 0.97 / 0.81 / 0.90.
- **Against R3 (WL111 routes, unchanged).** No arm of any triplet passes a static route. R3 at 4 spp
  (21.4 ms static) is still the lowest-error point at 4 spp. Mean primary RMSE: R3 0.0138 vs best C2 0.0145.
  - At about R3's time (8 spp, time ratio 1.09), the learned arms reach RMSE ratios of C2 0.86–0.93, B 0.90–0.96 and
    A 0.93–1.02. The image-space arm A lands in the same band, so this is not a representation effect.
  - Historical route B passes for f1_C2 and f2_C2 at 6 spp, and edited route B for f0_B. Neither is a criterion of
    this protocol.
- **Frontier vs B.** C2 at 4 spp against B at 6 spp: 1.28 / 1.01 / 1.23. It fails everywhere: two extra spp of B are
  worth more than the descriptor.
- **Contract C** fails in every triplet:
  - material-boundary RMSE vs R3 is 1.18 / 1.11 / 1.17 (upper95 > 1.05);
  - f0 has a +1.6 % material-boundary signed bias;
  - silhouette gradient ratio 0.89–0.94.

## Interpretation and limits

1. **ECRO-native information is not established as an incremental reconstruction input.**
   - The mechanism criterion fails in two of three triplets.
   - The semantic control is not separated from C2 consistently: C2 / D upper95 is < 1 in f1 and f2, but C2 is worse
     than D in f0.
   - The development reading (about 12 % in both development seeds) was optimistic. Two seeds could not show the
     training-seed variance.
2. **Generic G1 is also not established** (B / A in f2 only).
3. **What the evidence does support.** The primary-vertex readout pushes the reconstructor toward lower error at
   silhouettes, material boundaries and HIGH more often than not. That is consistent with the Stage A contract, but it
   is a direction, not a measured effect at the frozen criterion.
4. **Methodological finding that binds future reconstruction batches.**
   - With this training contract (20k steps, one network per arm), arm-to-arm differences of about 10 % sit inside the
     spread from training seeds.
   - A mechanism of that size cannot be decided from per-triplet intervals over views and frames.
   - It needs inference at the level of training seeds: more triplets with a triplet-level interval, or a training
     contract with a lower seed spread.
   - WL111A's r0 / r1 spread pointed the same way.
5. **Limits.**
   - One scene family and one ECRO checkpoint.
   - The 25 cm patch discretisation of the readout.
   - Cold frames only.
   - D keeps the patch structure, so attribution against it is strict.
   - No temporal history, by design.

Nothing is adopted. No successor, tuning or rescue is authorised. WL111 / WL111A and every historical verdict are
unchanged.

**Reviewer package.** `evaluation/112/` (README, `manifest112.json` with the hashes of 296 evidence files and of every
generated file, `tables.md`, figures, frozen JSON copies). Raw evidence:
`LabServer70:~/rest_sss101a/results/ecro_rep112/final/`.
