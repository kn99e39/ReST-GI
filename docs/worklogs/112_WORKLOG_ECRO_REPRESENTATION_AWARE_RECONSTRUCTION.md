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
- **Host.** LabServer70 RTX 3080 Ti, as assigned by the owner in WL111A. One process at a time. Guarded steps use
  `guard_r111a --idle-file`.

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