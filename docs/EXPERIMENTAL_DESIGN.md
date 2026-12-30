# ReST-GI — Experimental Design and Evidence Protocol

**Revision:** 2026-12-30. The design is organised around the three claims that the owner wants the paper to be able to make. This is a prospective plan. It is not a result, an implementation order or approval to change the architecture. Numbers marked *development* were measured while the method was still changing; they decided this design and are not evidence. Thresholds marked *proposed* bind only after the owner has accepted them and before the first confirmatory run.

The same text is kept in the development repository (`docs/EXPERIMENTAL_DESIGN.md`) and in the manuscript repository; a change goes into both. The development repository stays authoritative for the implementation and the run status: [Architecture](Architecture.md), [roadmap](RESEARCH_ROADMAP.md), [baseline policy](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md), [dataset registry](datasets/EXTERNAL_BENCHMARK_REGISTRY.md), [external run paths](../experiments/external_baselines/README.md).

## 1. The three claims and what decides them

| Claim | What it says, made testable | Decided by |
|---|---|---|
| **C1 Expressiveness.** Functional composition improves on the limits of what existing neural GI can represent. | At equal memory and equal time, a state that keeps position and direction, composed through response and coupling, leaves less error in non-diffuse and contact transport than (a) our own pipeline with a poorer state and (b) methods that shade from a learned representation directly. The error meant is the one that stays when noise is gone. | E5 (inside our pipeline), E4a (against other methods) |
| **C2 Reuse.** A learned representation can be reused after the geometry has changed. | After a rigid edit the frozen weights, response operators and still-valid factors give the light of the present scene from the first frame on, as well as weights trained anew for that arrangement, without that training. | E1, E2, E3 |
| **C3 Trade-off.** These structural advantages lead to a better trade-off of quality against time. | The error-time curve lies below those of the baselines on common workloads, **and** the gain disappears when the structure of C1 or C2 is taken away. | E9 (cause), E4b (against other methods) |

C1 and C2 are about the structure, C3 is about its effect. C3 therefore needs both halves: a better curve alone could come from engineering or from the image filter, and a better structure alone does not make a useful method.

### 1.1 What is known and shapes the design (*development*)

| Observation | Consequence |
|---|---|
| Dining Room at rest: NRC's cache, averaged over 400 frames, is 1.9 % off path tracing in 8 x 8 blocks. Ours without noise is 5.5 % off (three frames of a motion; our state is made anew for every pose, so rest makes no difference to it). | **C1 cannot be claimed against NRC from this scene.** NRC traces the first bounces and asks its cache later; its limit is noise and adaptation, not what it can represent. C1 is aimed at methods that shade from the learned representation directly. |
| Dining Room in motion, blocks of 64 x 64 pixels, where noise has averaged out: NRC with 64 samples 2.9 % off, ours without noise 1.2 %. | Against NRC the case is made after an edit (C2) and at equal time (C3). |
| Dining Room, 4 samples: 39.5 dB in 18.4 ms with our Reconstructor, against 39.0 dB in 22.1 ms for NRC with 64 samples and the OptiX denoiser. With the OptiX denoiser on both (an earlier build) ours had 36.0 dB and NRC 39.0. | Today's lead rests on a filter trained on the scene. **C3 has to hold with the filter held equal** (Section 4.3). |
| Spaceship: 98 % of the image is direct light. The learned state gives 0.2 dB for 13 ms. | A scene without indirect light cannot support C1 or C3. Scenes are admitted by what their light is made of (E0). |
| Learned factors save 8 to 17 % of a frame. A selective recomposition of the state could save at most 8 of 18 ms in the Dining Room and is not built. | C2 is a claim about validity without retraining. Saved frame time is reported beside it, never as its proof. |
| Trained on one arrangement, the generator is 46 to 65 % off on the moved car of BMW27; on 1,500 placements 5 to 8 %. Beyond its training range the present generator fails (35 to 52 %). | Reuse has a range. E3 measures inside, at the edge and outside of it, and the claim names the range. |
| In the mesh scenes the responses of opaque surfaces are compiled from the scene's materials. What is learned there is the light of the higher orders (the generator). | "Learned representation" in C2 means the generator's weights and factors. Reuse of compiled operators is shown apart. If the paper says that responses are learned, the learned response of E6 becomes a condition. |
| TransGI and NeLT also move objects without retraining. | Reuse by itself is not new. C2 has to show reuse where the transport *between* objects changes, from the first frame on. |
| Price, partition, relation and filter were tuned on frames 0, 16 and 32 of one motion of the Dining Room. | Confirmatory runs use a camera and motions that no development has seen (Section 2.2). |

### 1.2 Two levels for each axis (*proposed*)

Below the minimum the sentence is not written. The target is what the paper aims for. Section 1.3 says which number, region and image each ratio is taken from; times are from the edit to the finished image, everything included, on the RTX 5080.

| Axis | Minimum | Target | Decided by |
|---|---|---|---|
| Rendering quality (C1) | At equal time at most 1.10 times the error of the best other neural method | Where TransGI is known to stop (reflections between glossy objects, contacts): at most half its error, 0.9 to 1.1 of the reference's brightness | E4b, E4a |
| Whole frame (C3) | 95th percentile at most 33 ms at the image size of the decision | Median 10 to 20 ms at that size. Every time is given with its image size, and 1920 x 1080 is shown beside it | E4b |
| Against NRC and ReSTIR PT (C2, C3) | Clearly ahead on one axis that is named **before** the runs. Named here: the light right after an edit, on stationary receivers, in blocks of 64 pixels, at most half the error of each | Equal-time quality from 12 to 33 ms, and flicker | E3, E4b |
| Reuse (C2) | Without retraining at most 1.10 times the error of weights trained anew for the arrangement, from the first frame on | The complete frame in at most 0.7 of the time of Full, in at least two dynamic scenes, with the share of the learned layers named | E3, E2 |
| Representation (C1) | At the same bytes and the same time at most 0.8 times the error of the best scalar state in the non-diffuse group | At most half, also with learned inputs, and at most 0.8 times that of the monolithic network | E5 |
| Generalisation (C2) | Placements that were never trained, all objects moved at once, inside the range: at most 1.10 times the error at rest | The error stays within 1.25 as the moves grow, up to one object length and 180 degrees, also outside of the range | E3, E8 |

Separating response from coupling is not new by itself and is not a minimum for the representation. Saved frame time is the target of reuse and not its minimum, because in opaque scenes most of what is saved today comes from relations, which are not learned.

Three conditions hold at both levels:

- **Filter.** A lead counts only if it is there without any filter and with equal privilege (Section 4.3).
- **Cause.** Reaching every row above does not show that the structure is the reason. C3 needs E9: one factor with an effect for the minimum, both for the target.
- **Scene.** Only scenes that E0 admits count. *Development*: light scattered twice or more makes 23 % of the Dining Room's image and 1 % of the Spaceship's.

### 1.3 Which number decides each axis (*proposed*)

**The error E** is the relative squared error in linear light, E = sum (X - R)^2 / sum R^2 over the pixels of the named region. Values above the 99.9th percentile of the reference are clipped in both images; the unclipped number is printed beside it. All ratios of errors in 1.2 are ratios of E or of its two variants:

- **E_frame**: one image as a viewer gets it, noise included.
- **E_stay**: what is left without noise, from the products of independent images (Section 3.2).
- **E_64**: E of the means of blocks of 64 x 64 pixels, for light that is lost, leaked or late over an area.

E is squared. A ratio of 1.10 is 1.05 in relative L2 and about 0.4 dB; 1.25 is 1.12 and 1 dB; 0.8 is 0.89 and 1 dB; 0.5 is 0.71 and 3 dB.

| Axis | Level | Number that decides | Region | Image | Compared with |
|---|---|---|---|---|---|
| Rendering quality | minimum | E_frame, ratio at most 1.10; PSNR at most 0.4 dB lower, SSIM at most 0.002 lower | whole image | one frame in motion, at equal time | best other neural method |
| | target | E_stay, ratio at most 0.5; brightness of the region, 0.9 to 1.1 of the reference | non-diffuse group (3.3) | noise averaged out | TransGI |
| Whole frame | both | milliseconds: 95th percentile (minimum), median (target) | – | from the edit to the finished image | fixed values |
| NRC, ReSTIR PT | minimum | E_64, ratio at most 0.5 | stationary receivers | first frame after a single edit, at equal time | each of the two |
| | target | E_frame at least 10 % lower at every time from 12 to 33 ms, with PSNR, SSIM and FLIP not behind; flicker (3.2) lower | whole image; for flicker the pixels whose reference stands still | frames in motion; film | each of the two |
| Reuse | minimum | E_stay, ratio at most 1.10 | region of change, and stationary receivers: both have to pass | first frame after the edit | R, weights trained anew for the arrangement |
| | target | milliseconds of the complete frame, ratio at most 0.7, while E_frame grows by at most 5 % | whole image for E_frame | frames in motion | Full |
| Representation | both | E_stay, ratio at most 0.8 (minimum), 0.5 (target); in the diffuse rest at most 1.05 | non-diffuse group | noise averaged out | best scalar state of the same bytes, and of the same time |
| Generalisation | both | E_stay, ratio at most 1.10 (minimum), 1.25 for large moves (target) | moved object, and stationary receivers: both have to pass | held-out placements | the same method and region at rest |

**How a ratio is formed.** Geometric mean over the frames or placements and the trained seeds of one scene, with its 95 % interval. A "not worse than" (1.05, 1.10, 1.25) holds if the upper end of the interval is below the value. A "better than" (0.8, 0.7, 0.5) holds if the ratio is below the value and the upper end of the interval below 1. Every admitted scene has to pass by itself; scenes are never averaged.

**What does not decide.** Median pixel, FLIP outside of the row above, mean absolute error and relative L2 are reported, so that the results can be set beside other papers. A lead in one of them does not replace the deciding number.

### 1.4 Which wording the outcome allows

| Outcome | What may be written |
|---|---|
| E5 and E4a hold | C1 as stated, naming the class of methods and the kinds of transport |
| E5 holds, E4a does not | "A functional state keeps more of the transport than a scalar one at equal cost." No sentence about other methods |
| E5 holds with exact inputs only, not with learned ones | A statement on capacity, not on the method |
| E3 holds inside the trained range only | C2 "for placements within the range covered by training" |
| E3 holds, E2 saves less than 10 % of a frame | C2 without any claim on speed |
| E4b holds, E9 does not | A system result. The words "due to" and "structural" are not used |
| E9 holds, E4b does not | An internal trade-off. No superiority over other methods |
| E4b holds only with the filters as each method ships them | Said in the same sentence, with the numbers under the common filter beside it |

### 1.5 Phases

- **By 2027-01-08, the decision:** E0, E9, the core of E3, and E5 in one scene, all on scenes that run today (S4 and S2), with NRC and path tracing as the external references (Section 6).
- **After the decision:** E4a with TransGI, E4b with ReSTIR PT Enhanced, the glossy pair S3, further scenes, ablations and supplement.
- Dielectrics and subsurface scattering stay part of the representation's scope. They enter the paper's claims only if their full scenes pass E0. Deformation, scaling, topology changes and material edits are outside of the claims.

## 2. Workloads

All numerical fixture parameters below are proposed protocol starting points, not observed results. Before confirmatory runs, freeze the scene asset/version hashes, physical units, object transforms/pivots, camera matrices, light parameters, BSDF definitions, image size, test edits, training split, random seeds, integrator/path conventions and per-method adapter version. Small physical-reference-only qualification may refine a fixture **before** sealing the evaluation set; keep the original pilot and reasons. Do not select final scenes/edits by which method performs best.

### 2.1 Scenes

| ID | Scene and edit | Carries | State on 2026-12-30 |
|---|---|---|---|
| S4 (P0) | **XB-DR-DNR**, the Dining Room of the DNR release; tableware, painting and lamps move | C2, C3 | Runs in our renderer. NRC and path tracing run in one program that agrees with Mitsuba (light 0.999 to 1.000). |
| S2 (P0) | **XB-LR3-TRANSGI-CONV**, Living Room 3 without glass; sofa, table and small objects move and turn | C1, C2, C3 | Runs in our renderer. The generator has to be trained again on the present form factors. TransGI's reproduction covers the scene. Not yet exported to the NRC program. |
| S3 (P0 for C1) | Two glossy objects close to each other, one moves; diffuse walls, one mesh area light; roughness 0.1 / 0.3 / 0.6 | C1 | To be built. The one scene made for C1; construction in Section 2.3. |
| S9 (P1) | BMW27 without glass; the car moves and turns | C2 | Runs in our renderer; the hardest case for the range of the generator. Little of its image is learned light, so it does not carry C1 or C3. |
| S8 (P1) | Spaceship with its canopy of rough glass; the ship rises and turns | Control for C3, optics | Runs in our renderer and in the NRC program. 98 % direct light: no gain from the structure is expected, and none may be claimed. |
| S8b (P1) | The Spaceship inside a ring of coloured pillars, for more indirect light | C3, beside S8 | Chosen by the owner from path-traced images alone, before any method was run on it. Always shown together with S8. Not run yet. |
| S5 (P1) | **XB-VA-RESTIRPT**, Veach Ajar with its moving door; an opaque adaptation as a separate, named scene | C3 | Native sequence runs with the ReSTIR PT of 2022. Not in our renderer. |
| S6, S10 (conditional) | Matched optical and medium fixtures; Lego (SSS) | C1 for optics and media | Lego runs, but its state reaches 21 dB on the model where path tracing at 27 ms has 25. It carries no claim until that is repaired. |
| S7 (optional) | A larger acquired scene | Scale (E8) | Only if the budget allows. |

A scene carries C1 or C3 only if E0 admits it. A scene that fails E0 stays in the paper as a control or is left out with the reason, whatever the results on it are.

### 2.2 What development has not seen

- For every scene two motions and one camera are drawn once from a stated random seed, inside the ranges given in the manifest, and sealed with the asset hashes. They are used only for confirmatory runs. The motion and camera used so far are labelled development.
- Twelve frames, evenly spaced over each motion, are scored in place of three.
- Everything trained on a scene (generator, Reconstructor, TransGI, DNR) discloses its training views and placements. The sealed camera and motions are not among them.
- Settings of every method are chosen on the development motion with the same effort: the same number of tried settings, listed in the supplement.

### 2.3 Edits and the controlled scene

**Final pulse/sequence expansion:** displacement ratios 0.05/0.1/0.25/0.5/1, rotation angles 5/15/45/90 degrees, one to several moved objects, contact approach without intersections, different distances to lights/receivers, and motion sequences. These are candidate levels, not a compulsory Cartesian sweep. Use a small predeclared representative subset for each E-question, freeze factors not being varied, and retain near-contact/large-change/far-field cases. Fixed-camera isolated edit is primary; camera-only or light-only changes are separately labeled optional diagnostic regimes, not combined with the geometry-edit comparison.

Placements for E3 are grouped by how far they lie from the training placements: *inside* the range, at its *edge*, and *outside* of it (at least half an object length or 90 degrees beyond).

**S3 construction (freeze before runs).** A room of 4 x 4 x 3 m, z up, with the wall towards the camera left open; Lambertian walls of albedo 0.7, one of them coloured; a rough plastic floor (GGX, roughness 0.3, IOR 1.5; map each renderer's microfacet parameter explicitly); one mesh area light of 0.8 x 0.8 m facing down; no environment and no media. Two closed glossy meshes of about 0.6 m stand 0.1 to 0.3 m apart in front of a stationary wall, one with a visible texture or colour so that its reflection in the other can be recognised. One of them moves past the other without touching it. Camera and light intensity are chosen once from path-traced images alone. The same room without the glossy pair and with a diffuse block serves as the diffuse control.

## 3. Experimental setup, reference and metrics

### 3.1 Physical reference and support alignment

- Use independent qualified high-spp physical path tracing or analytic fixtures. A physical reference defines truth, not a runtime baseline. Low-budget/incomplete PT (including standard PT baseline) measures cost-quality separately.
- Use scene-identical geometry, BSDF/phase-function semantics (IOR, roughness convention, two-sidedness, textures), light units/emission, camera/projection, pixel filter, visibility, and linear HDR color space. Verify renderer conversion with geometry/object ID, direct/LOW and representative high-spp render checks; if material/path semantics remain mismatched, label results native-only/incomparable instead of combining numbers. Do not force a shared numerical depth if path counter conventions differ: align actual path families or compare full target integrals.
- Record actual training Target, reference integrator and runtime depth/Russian roulette; depth-matched reference for mechanism error; high-depth/RR reference for truncation and final physical error. Check convergence and estimate reference uncertainty from independent replicas. Every depth and seed setting is prospective; do not assume six-event correctness or count a camera event twice. Audit emission/environment hits, NEE/MIS, optical interface/medium events and path termination before asserting HIGH ownership.
- Two independent reference replicas R1,R2 (and optional separate pilot/normalization reference). Use them for unbiased numerator estimation only if independent sampling and same target. Reuse matched random draws between internal Full/Selective for equivalence checks where appropriate; reference and method samples used for unbiased cross-products must be independent.

### 3.2 Quality metrics and purpose

| Metric | Definition / use |
|---|---|
| Primary linear-HDR normalized squared error (global relative L2 squared) | For evaluation support M, sum_{p,c in M} (X-R)^2 / max(sum R^2, epsilon). Report normalized MSE and optionally its square-root relative L2, explicitly distinguished. Primary for physical fidelity, HIGH, quality matching and F/S vs reference. Use a fixed high-precision, independent reference normalizer for noise-corrected numerator or label residual denominator uncertainty. Predeclare epsilon/dark-support policy; do not use per-method exposure or tune denominator. This is not per-pixel relMSE; report conventional per-pixel MRSE separately if needed for a baseline's paper. |
| Reference-noise-corrected squared numerator | mean[(X-R1)(X-R2)] estimates squared error of a fixed X against true reference. For stochastic X this includes its variance after expectation. With independent X1,X2,R1,R2, mean[(X1-R1)(X2-R2)] estimates squared bias; paired variance from mean[(X1-X2)^2]/2 for identical distributions. Use independent repeats matched by edit history and seed protocol. For native online methods independent trajectories must be replayed; a single deterministic output is not enough for unbiased bias separation. Report signed raw corrected estimate and uncertainty even if negative, not sqrt of a clamped estimate as a measured zero. |
| Signed change | Delta X = edited X − before X vs Delta R; signed image and absolute/normalized difference with fixed reference scale. Captures missed/incorrect changes, distinguishes static bias. Use reference noise estimates of the difference. |
| Flux / energy / response | Correct integration measure, flux ratio or absolute energy error; angular/spatial peak shape and direction, nonnegativity; separate cause from full-frame quality. |
| FLIP | Secondary, perceptual display-space metric with identical fixed HDR-to-display mapping/exposure and settings; not primary physics/error gate. |
| Temporal and efficiency | Per-frame error, time traces, time-integrated error or time-to-predeclared quality, p50/p95 latency, update and peak memory; for transient errors include first edited frame and sustained motion. |
| Noise and what stays without it | Every error is split into the part that stays (bias squared, by the products of independent images above) and variance. C1 is judged by what stays; C2 and C3 by the whole error of one frame. For methods that learn online the independent images are whole replayed trajectories. |
| Quality as shown | PSNR (sRGB curve, white at 1), SSIM and FLIP, always together and beside the linear metric. A lead in one of them alone is not reported as a lead. |
| Errors over areas | Relative L2 of the means of blocks of 8 and 64 pixels. Large blocks show lost, leaked or late light that a noisy image hides. |
| Flicker | Over a film at the sealed motion, for pixels whose reference does not change: rms of x_t - (x_(t-1) + x_(t+1)) / 2. Each method runs as it would in use, with its own temporal reuse. |

Finite-sample effects near zero: report uncorrected, corrected and uncertainty; do not convert negative corrected squared estimates to relative improvements or claim zero true bias. Define minimum practically detectable absolute error/tolerance during qualification and freeze before confirmatory evaluation. Use spatial block bootstrap (predeclare block size and units, e.g. 8x8 in a pilot) for image uncertainty and independent scene/trajectory/seed units for aggregate inferences; neighboring pixels/frames are not independent subjects. Initial smoke may use a single checkpoint; final principal learned comparisons aim for three independent seeds where feasible, report actual N, training time and missing repeats, avoid pooled pseudo-replication.

### 3.3 Regions and rendering layers

- Entire image; stationary receiver mask: stable IDs/surface correspondence visible at both times, without candidate-dependent visibility/artefact decisions; separate disoccluded/newly visible pixels.
- Change region: fixed stationary receiver pixels where physical reference change magnitude exceeds a threshold based on independent pre/post difference noise (e.g. 3 standard deviations plus absolute floor). Freeze independent masks before candidate comparison; retain all stationary-region results, mask area and reference-only eligibility/exclusion. Do not select the mask by Scalar or Stale errors. If no significant change region exists, report workload as nondiagnostic, not evidence of success.
- **Kinds of transport** (E0, from the reference alone): masks of pixels in which at least half of the light of order n >= 2 passes a glossy response, comes through a dielectric or a medium, or lies within a stated distance of a contact; and the diffuse rest. C1 is judged on the first group, with the diffuse rest as a control that must not get worse.
- Controlled glossy/contact masks predeclared by material/geometry/physical reference; historical Loss ROI must be audited as originally defined and, if candidate-selected, re-evaluated under a method-independent mask. Never relabel historical results as obtained with the new mask.
- Raw LOW, raw HIGH and combined linear HDR Frame for CoFLO and reference where equivalent event decomposition is feasible. External methods are compared on common full-frame and stationary/change masks; report HIGH-only cross-method metrics only when their matched path support can actually be exposed. Otherwise report unavailable, not zero. A LOW-only arm is crucial to identify when accurate physical contributions hide a wrong learned HIGH.

## 4. Arms, baselines and what is held equal

### 4.1 Arms inside our pipeline

All arms use the same renderer, camera, sampling, partition and hardware. "Exists" means that a setting of today's code gives the arm.

| Arm | Contract | State |
|---|---|---|
| **Ours** | The method as published: functional state, composition, reuse. | exists |
| **State ladder** | What a patch may hold of the light, from poor to rich: (0) its flux alone; (1) one number for each direction bin; (2) several per bin; (3) the directions that are worth it (ours); (4) every direction. At each rung also the number of places on a patch and the patch size. Rungs 0 and 1 are the *scalar* states. | direction exists (forms of `price`); a run that forces one rung on all patches needs a switch |
| **Exact inputs** | The incident state is taken from traced light instead of from the generator, then composed as usual. Separates what the state can hold from what was learned. | needs a loader |
| **Monolithic** | The same network, data, steps and lattice, but it gives the outgoing light of all orders n >= 2 directly: no response operator, no explicit single flight. The control for *composition*. | **new code and training, needs the owner's approval** |
| **Composition alone** | Response and coupling repeated without learned light, at the time of ours and until converged. Shows what learning adds. | exists |
| **Full (F)** | After an edit everything that ours keeps is made again, by the cheapest way that reaches the same image error. Never a compilation repeated at every frame. Same weights, same samples. | exists except for the surface response, which has no cheap direct way: report that part separately |
| **Selective (S)** | Reuse as in the method. Reported by layer: weights; response operators; learned factors; and, apart from these because it is not learned, the relation and the standing light. | exists |
| **Retrained (R)** | The generator trained anew for one edited arrangement, with the same steps. The internal *neural full recompute* and the measure of what reuse costs in quality. | exists (training scripts) |
| **Stale** | Present geometry and direct light, higher orders from before the edit. | needs a switch |
| **Low only** | Direct light and explicit first orders, no learned light. | exists |
| **Reference** | Independent path tracing (Section 3.1). | exists for S2, S4, S8 |

### 4.2 Other methods

| Priority | Method | Class | Used for | Scenes | State on 2026-12-30 |
|---|---|---|---|---|---|
| P0 | NRC (SDK v0.15) | cache asked at later path vertices, learns online | C2, C3 | S4, S2, S8 | Runs headless on the RTX 5080 in S4 and S8, agrees with Mitsuba. The SDK, not the code of the paper: name it so. |
| P0 | Path tracing, with the common denoiser | no learning | C3, the bar every method has to pass | all | Same program as NRC. In S8 it is ahead of NRC at equal time. |
| P1 | TransGI | shades from the learned representation | C1, C2 | S2, S3 | Reproduction complete. About 2.5 h of training a scene. No transparent objects. |
| P1 | ReSTIR PT Enhanced | reuse of paths over pixels and frames | C3 | S4, S5 | The first author's code in Falcor 9.0 builds, not run yet. Its duplication maps are off by default: run with the paper's settings and with the defaults. The importer drops two material parameters of S4, which have to be matched first. |
| P1 | NeLT | shades from the learned representation | C1, C2 | a scene that it supports | Reproduction complete, scene support narrow. |
| P2 | DNR | shades from a network over scene parameters | C1, C2 | S4 | Released model runs. Its parameter ranges differ from our motions. |
| P2 | 8DNA | learned asset transport | C1 for assets | S6 | Runs. Only within the materials that both support. |
| Context | RNA, DDGI, NIRC, ReSTIR PT (2022), RenderFormer | | related work, or numbers if qualified | | not needed for a claim |

A method that shades from its learned representation shows the limit of that representation in the image. That is the class C1 is about. NRC is compared in E4a as well and reported whatever the outcome, but C1 does not name it unless it is beaten there.

Use native data/training/setup; report whether edit is within known native support, priors, observation/data and asset/scene training privileges. When valid Native Reuse is supported, measure it; when representation is invalidated, only the native rebuild/retrain/refit lifecycle qualifies as Neural Full Recompute. Do not force invalidation to manufacture a cost disadvantage. Missing source, unsupported material, unqualified reproduction, unequal reference/renderer or unavailable timing are named exclusions, not zeroes. P0/P1 are evaluation priorities not an order to block internal work waiting for every baseline.

### 4.3 The image filter

Our Reconstructor is trained on the scene, the OptiX denoiser is not. To keep the filter from deciding C3, every external comparison is shown in three columns:

1. **Raw:** no filter on either side.
2. **Common filter:** the OptiX denoiser on both sides, on the same card and driver, with guides of the same kind and their cost counted. (Its network comes with the driver: the same file came out up to 2.4 dB apart on two machines.)
3. **Equal privilege:** each method with a filter trained for it on the same scene, by the same script, number of views and steps. For NRC and path tracing that is our Reconstructor trained on their images.

What each method ships with is shown in addition where it differs from these. The verdict on C3 needs columns 1 and 3. Column 2 is always printed beside them.

### 4.4 Time and resources

- The common comparison hardware is the local RTX 5080, because the NRC SDK requires Windows. Measure CoFLO and all comparisons in that table on the same physical GPU, with OS/API/renderer/driver, precision, memory limits, clocks/thermal conditions and concurrency disclosed. A6000 is the intended broader lab performance target where comparators run; do not divide or normalize raw times measured on different GPUs to claim equal-time superiority. If NRC uses Windows/D3D12 while CoFLO uses WSL/CUDA, identify integration/renderer differences, qualify matched common scene and use per-pipeline PT/control timings to contextualize; distinguish system comparison from algorithm-only timing. Do not claim exact original-paper reproduction based on SDK or compatibility smoke.
- Image size: for the decision the size at which a scene's references and networks exist (512 x 512 in S4, 640 x 360 in S2 and S8); for the paper the external comparison also at 1920 x 1080, with networks trained for it. F/S same resolution, spp, seed policy, sampling and reconstruction. Equal-time external budgets may vary spp/native samples/update/quality settings, but resolution, reference and target integrals remain matched. Include native recommended quality regimes; use a predeclared small set of budgets and report actual times (aim ±5% for direct equal-time pairs; else show bracketing points/curves, no fabricated interpolation). Equal-error comparison uses common predefined metric/region and failure to reach quality is explicit. Log any time-budget settings, warm history and what they include.
- Record stage costs: geometry/BVH prep or refit; dependency discovery/invalidation; relation updates/ray tracing; source acquire/project; generator per component (token/state/factors/aggregation); operator application/solver; internal optical/medium work where applicable; camera/readout; reconstruction; sync/transfers and other unavoidable overhead. Record counts/bytes and actual skipped work as well as time. Aggregate instrumented exclusive/critical-path GPU stage timings carefully (parallel stages do not sum to wall time); separately measure authentic complete edit-to-valid-GI latency without injected per-stage barriers. Include CPU and data transfer when blocking the frame.
- Time initial training/target generation, scene prep, asset preprocessing, model loading and native refit/retraining separately; online training belongs in per-frame end-to-end budget. Do not sum training-free/native pretrain into an arbitrary one-frame cost. Report amortization with stated number of edits/queries, peak device/host memory and persistent bytes per component.
- Warm static regime (proposed 50 warm-up, 200 timed frames) excludes initialization from steady-state but reports it separately. Single-edit tests restore old state and replay each edit with identical starting history; repeat first edited frame timing and capture readiness/sync to valid current image. Continuous sequence uses fixed motion path, compare the same positions/time indices and distinguish latency from throughput; report p50/p95 and per-edit/per-frame distributions; no warm-up through target edit before first-edit measurement. Record instrumentation overhead.
- External lifecycle table: method/config, training and target generation, scene/asset prep, peak memory, static/inference frame ms, first-edit/update-to-valid ms, continuous p50/p95, native online adaptation and reconstruction. All raw timings and command/config provenance retained.
- Settings of a method that are chosen by hand (price, tolerance of the kept factors, partition, NRC's threshold and iterations) are fixed for all scenes, or the difference is reported as such.
- Every frame of ours shows the light of the present poses. No arm may gain time by indirect light that arrives some frames late, unless the method does so by design (NRC, temporal reuse); then its lag is measured (E3).

## 5. Experiments

Each experiment names its question, the comparison, what is measured, the proposed threshold and what would refute the claim. Thresholds on errors are ratios of E as defined in Section 1.3, with its regions and its rule for intervals: E_stay in E5, E4a and E3, E_frame in E2, E9 and E4b, unless another number is named.

### E0 — Which scenes can carry which claim (P0, before everything else)

**Question.** Is there enough of the light in question for the scene to say anything?

Path tracing alone, by order and by kind of transport (Section 3.3), on every scene: share of the image's light of order n = 1, n = 2 and n >= 3; share that is glossy, optical or near a contact; change on stationary receivers through each edit. Then, in our renderer, how far the image moves when the learned light is left out.

**Admission (proposed).** For C1 and C3: at least 20 % of the light of order n >= 2, and leaving out the learned light raises the error of the noise-free image by at least 25 %. For C1 in addition: the non-diffuse group covers at least 5 % of the image. For C2: the reference changes on stationary receivers by more than three times its own noise. The admitted list is sealed before any arm is scored.

### E5 — Does a functional state hold more at the same cost? (C1, inside our pipeline)

**Comparison.** The state ladder in S3 and S2: rungs 0 to 4, each at three patch sizes, so that a scalar state may spend on finer patches what ours spends on directions. First with exact inputs, then with a generator trained for each rung with equal data and steps. Beside them the monolithic arm and composition alone.

**Measured.** Error that stays without noise, in the non-diffuse group and in the diffuse rest; persistent bytes; time to compose and apply the state. Two plots: error against bytes, error against time.

**Holds if (proposed).** Minimum: in the non-diffuse group the error of ours is at most 0.8 times that of the best scalar state of the same bytes, and of the best of the same time; in the diffuse rest it is at most 1.05 times as large. Target: at most half, with at least half of the gain left with learned inputs, and at most 0.8 times the error of the monolithic arm.

**Refuted if** a scalar state on finer patches is as good at the same bytes and time; or the gain exists with exact inputs only; or the monolithic network is as good, which would say that composition adds nothing to learning.

### E4a — Do existing methods stop where ours does not? (C1, against other methods)

**Comparison.** Ours, TransGI, NeLT where it runs, and NRC, in S3 and S2, before and after an edit. Each converged: training finished, caches settled, noise averaged out.

**Measured.** Error that stays, by kind of transport; brightness and shape of the reflection of one object in the other, as a ratio to the reference; blocks of 64 pixels. The roughness series 0.1 / 0.3 / 0.6 shows from where on a method fails.

**Holds if (proposed).** In the non-diffuse group the error of ours is lower than that of every method that shades from its learned representation, in both scenes, with an interval that excludes equality; target at most half, with 0.9 to 1.1 of the reference's brightness. In the diffuse rest at most 1.1 times theirs. NRC is reported beside them and not part of the condition.

**Refuted if** the difference is explained by resolution (repeat with the other method at twice its memory) or by unequal training.

### E1 — What of the learned representation is still valid after an edit? (C2, measurement)

1. *Identity.* A point of a moved object keeps patch, coordinates and basis. An edit of the whole scene, lights and camera together, leaves the image unchanged.
2. *Layers.* For each edit: which weights, response operators, learned factors, relation entries and state values still hold, by how much the others have changed, and which of the changes physics asks for and which the architecture causes. Shares are weighted by the work that they stand for, not counted by patches.
3. *Bound.* The reuse that would be possible if the new values were known. A bound is never reported as a speed-up.

The rule that decides what is kept may use only what is known before the skipped work is done.

### E3 — Is the reused representation as good as a new one? (C2, the main experiment)

**Comparison.** For each placement: ours (weights as trained), R (trained anew for this arrangement), Stale, low only, and the reference. NRC and TransGI with their own way of following an edit. Placements inside, at the edge of and outside the training range, four each, in S4, S2 and S9; three trained seeds.

**Measured.** Error on stationary receivers, on the moved object and in the region of change; signed change against the reference; error over the frames 0, 1, 2, 4, 8, 16, 32 after a single edit and along a motion, with the number of frames until a method is within 10 % of its own settled error; cost of R.

**Holds if (proposed).** Inside the range: error of ours at most 1.10 times that of R, and at most 1.10 times its own error at rest; the first frame after the edit is as good as the settled one (ratio at most 1.05); Stale is at least twice as far off in the region of change, else the edit does not test anything. At the edge at most 1.25 times R. Outside: reported by the size of the move; the claim names the range unless 1.25 holds there too (the target).

**Refuted if** R is clearly better inside the range, which would say that the weights fit arrangements and not transport; or if the light of moved objects is right only because little of it is seen.

### E2 — What does reuse save? (C2, cost)

**Comparison.** F and S over the same motions and samples in S4, S2 and S9, with one object and with all objects moving, by layer (Section 4.1).

**Measured.** Time from the edit to the finished image, median and 95th percentile; work skipped; error of S against F and of both against the reference. Two tables that are never added up: learned parts (operators, factors), and relation with standing light. Beside them what reuse of the *weights* avoids: the training of R in minutes, and the native rebuild or adaptation of the other methods.

**Holds if (proposed).** S raises the error by at most 5 % of that of F, misses no required update, and the saving of the learned layers has an interval above zero. A claim on speed in the paper asks for at least 30 % of the complete time against F, all layers together, with the share of the learned layers named.

### E9 — Is it the structure that improves the trade-off? (C3, cause)

**Comparison.** Two factors, each on or off, everything else equal: the state (ours or the best scalar state of E5) and the update (S or F). Four arms in S4 and S2, after the decision also in S3, and in S8 as a control that should show nothing. Without any image filter, then with the common one. Each arm gets the samples that fit the same time, for 8, 12, 16, 20, 25 and 33 ms, in motion.

| | everything made again (F) | reuse (S) |
|---|---|---|
| **scalar state** | A: neither | B: reuse alone |
| **functional state** | C: expressiveness alone | D: ours |

**Measured.** Error at equal time and time at equal error, for every arm; the effect of each factor and whether the two help each other.

**Holds if (proposed).** D reaches the error of A in at most 0.7 times its time in every admitted scene; each of the two factors has an effect whose interval excludes zero in at least one admitted scene and makes none worse by more than 5 %; and in S8 no such effect appears. One factor with an effect is the minimum for C3, which then names that factor alone.

**Refuted if** B is as good as D (then expressiveness does not pay for its time) or C is as good as D (then reuse does not matter for the frame). *Development* numbers make this a real risk: in S4 states that held far fewer directions changed the image by no more than 1 %. The effect of the state is therefore expected in S2 and S3, not in S4.

### E4b — Is the trade-off better than that of other methods? (C3, against others)

**Comparison.** Error-time curves in motion in S4, S2, S8 and S8b, later S5: ours with 1 to 16 samples, NRC with 1 to 128, path tracing with 1 to 128, ReSTIR PT Enhanced with its paper's settings and with more initial samples. Three columns of filters (Section 4.3).

**Measured.** All quality measures, median and 95th percentile of the time, flicker, memory, preparation. Preparation is a column of its own: ours needs a generator and a filter for each scene, NRC and path tracing need none. A plot of total cost against the number of frames shows from when on the preparation has paid for itself.

**Holds if (proposed).** Between 12 and 33 ms the curve of ours lies below all others in every admitted scene, at least two of them, raw and with equal privilege, by at least 10 % of the error; the 95th percentile of its time and its flicker are no worse than those of the best other method. S8 is printed beside them whatever it shows.

**Refuted if** the lead is there only with a filter trained for ours alone.

### E6 — Ablations and settings (P1)

Only parts that the final method has: number of directions (price), number of places, patch size and the angle at which curved surfaces are cut, segments a link, tolerance of the kept factors, size of the generator, learned response against the compiled physical one, the image filter. One factor at a time, in S2 and S4, also with light and objects turned, with the partition of every setting shown. What counts as insensitive is fixed beforehand. The response is tested by itself on held-out incident light, by peak, shape and energy.

### E7 — Which paths are counted (P1)

For each scene: depth of the training targets, of the reference and of every method; who owns which order; light lost by ending paths, separated from errors of the representation. Every order is checked against a reference of the same orders.

### E8 — Range and scale (P2)

Placements that were not trained, combinations of objects that were not trained, and numbers of patches, objects and pixels (512 x 512 up to 1920 x 1080), with failures and memory limits reported. New assets and new scenes are not claimed.

## 6. Order of work and the decision of 2027-01-08

### 6.1 Order

| Step | Depends on | Cost, from earlier runs where there are any |
|---|---|---|
| 1. Owner accepts or changes the thresholds; seeds, sealed motions and cameras, manifests | – | a day |
| 2. References for the sealed motions of S4, S2 and S8, two independent sets | 1 | not estimated yet: time one frame first |
| 3. E0; list of admitted scenes sealed | 2 | hours |
| 4. Generators for S2 and S4 on the final partition and form factors, three seeds each | final partition; 1 | S2: light of 1,500 placements 17 min and 12 to 13 min a training on an RTX 3090 |
| 5. E9 and the ladder of E5 with exact inputs in S2 | 3, 4; switches for ladder and Stale | GPU hours |
| 6. E3 with R at four placements inside the range, S2 | 4 | 4 placements x 3 seeds x 13 min, and their light |
| 7. E4b in S4, raw and equal privilege, NRC and path tracing | 2; a filter trained on NRC's and on path-traced images | a filter: 800 views in 4 to 20 min and 12 to 15 min of training |
| 8. Export of S2 to the NRC program | – | not estimated |
| After the decision: S3, monolithic arm, TransGI in S3 (about 2.5 h of training), ReSTIR PT Enhanced in S4 (materials first), S9, S5, E6 to E8 | | |

Steps 1 to 7 are the decision packet. If time is short, step 8 and E5 with learned inputs move behind it; E9 and equal privilege in E4b do not, since they decide C3.

### 6.2 What the owner decides on that day

This is the authors' own decision whether to go on with SIGGRAPH 2027, not a claim of acceptance.

| Evidence | Go on as planned | Narrow the claim | Stop or postpone |
|---|---|---|---|
| E9 (cause) | Both factors have an effect, each in S4 or S2 | One has: C3 names that one alone | Neither: C3 is a system result at best |
| E4b (others) | Ahead raw and with equal privilege | Ahead in one of the two | Ahead with our own filter only |
| E3 (reuse) | Within 1.10 of R inside the range | Within 1.25 | Worse |
| E5 (exact inputs) | At most half the error of the best scalar state | At most 0.8 | More: C1 falls |
| Runs | Qualified and repeated | One scene missing: evidence gap, named | An unqualified run is no evidence for or against |

A threshold is not moved after its result has been seen. If it was wrong, that is written down and the run counts as development.

## 7. Reporting and reproducibility

Each final run record: experiment ID; scene/version hashes, camera/edit/seed/split; code/branch/commit and checkpoint hash; physical measure/estimator, depth/renderer, preprocessing, training budget and quality settings; GPU/OS/API/driver and timings accounting; raw HDR, masks, uncertainty, memory and phase timings, count/bytes reused/recomputed; metric implementation and config; failure/incomparability, exclusions and deviations. Preserve historical runs. Confirmatory protocol must be sealed before results and revisions logged, keeping pilots and failed outcomes. No fixed GPU time cap is imposed here; cost decisions belong to approved experiment scope. Do not confuse diagnostic results, smoke, native baseline outputs and confirmed paper evidence.

**Manuscript mapping:** experimental setup (Sections 2 to 4, E0); expressiveness (E5, E4a); reuse after an edit (E1, E3, E2); trade-off and its cause (E9, E4b); ablations, path accounting and range (E6 to E8); limitations. The main paper holds one figure or table for each claim: error against bytes and time for C1, error after an edit beside weights trained anew for C2, and the error-time curves with the four arms of E9 for C3. Detailed controls and profiles may go into the supplement. Never replace observed values by prospective placeholders, and never move evidence that a claim needs out of the paper merely to meet the page budget.
