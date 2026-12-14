# Worklog — WL130A Camera-visible Optical Appearance and RGB Transport (2026-12-14)

## 2026-12-14 KST · Scope and classification

The owner pasted a brief titled "ReST-GI — WL130A Camera-visible Optical Appearance & RGB Transport Rendering Closure
before BMW27 Glass Validation".

**Classification: suffix batch of WL130.** It extends the completed WL130 mechanism (medium-aware atom state, learned
interface response, internal chord coupling, repeated composition) to the camera side and to RGB evaluation. The
architecture contracts are preserved and no new learned mechanism is introduced.

**Owner direction (recorded as given).** "Extend the existing WL130 medium-aware composable H2 transport mechanism to
support camera-visible dielectric appearance and RGB optical transport. Preserve WL130's internal optical response,
medium-aware state, geometry coupling and repeated composition mechanisms wherever physically applicable."

**Owner-approved priorities (recorded as given).**
1. Complete camera-visible optical appearance and RGB validation before BMW27 Glass.
2. Continue quality development alongside gradual representation and execution-cost reduction.

**Setup.**
- Branch `ecro_lr3_adapter`; base `1509889c` (WL130 close-out).
- Code: `experiments/ecro_cam130a/`. WL130, WL128 and D01 modules are imported unchanged. Any wrapping of an imported
  function is local to the WL130A process and is listed in the protocol.
- Raw results: `results/cam130a/` (gitignored). Reviewer material: `evaluation/130A/`.
- Placement: the owner's local RTX 5080 (owner choice "로컬 5080 (Recommended)", 2026-12-14).

**Preserved.** WL130 checkpoints (`results/mch130/stageT/C2_{SMOOTH,ROUGH}_seed{13001,13002}.pt`), protocol and verdicts are
used frozen and are not retrained. The WL130 frame and its verdicts stay as historical evidence.

## 2026-12-14 KST · Stage A — audit of the existing camera-visible path (code, before any fix)

The WL130 frame is `frame = N + OPT1 + OPT2 (+ BOUNCE)`. The audit found the mechanisms below.

**1. Directly visible emitters are black.**
- `N` is `tracer_d01.Ctx.render_b`, which follows pt86 rules. Its loop deactivates a lane when the hit is an emitter
  (`active &= si.is_valid() & dr.eq(em, None) & ...`), and the loop has no emission term. A camera ray that hits the
  emitter therefore contributes 0.
- `OPT` (`render128.opt_readout`) reads receiver maps only at room hits. Camera rays that hit the emitter contribute 0.
- `tracer_d01` defines an `EMITVIS` bucket ("emitter visibility, not GI") only in its Q decomposition. No frame
  includes it.
- Origin: the pt86 / ECRO86 estimator was written for point and spot lights, which are not visible.

**2. The dielectric object is dark and has no camera-visible transmission.**
- `render_b` skips NEE at delta vertices and ends a path at a transmission (`bs.wo.z > 1e-6`). On a smooth sphere only
  the sampled reflection branch survives (probability F, weight 1). An emitter reached by that reflection gives
  nothing, because emission at hits is not counted.
- On the rough sphere, NEE runs at the first vertex. The emitter's glossy reflection is therefore present in `N`, but
  every transmitted continuation ends.
- `opt_readout` gives 0 for camera rays whose first hit is the domain. Second-vertex cosine rays that hit the domain
  are also dropped.
- Consequence: camera-visible transmission, refraction, internal reflection and the refracted background are missing
  from every WL130 arm. The specular reflection of the emitter is missing on smooth interfaces. Only the sampled
  reflection of the room survives.

**3. RGB.**
- The response interface `interact(d, n_out, inside, gen)` returns scalar weights, so the interface response carries
  no colour.
- RGB enters in three places: the RGB flux of each atom (`L` of the emitter, the room albedo), the per-channel Beer
  attenuation in `C_int`, and the per-face albedo of the receivers.
- The WL130 fixtures used one white light and one tinted fixture (PRISM). WL130 reported no per-channel or chromaticity
  measure.

**4. Fixture and scene support.**
- `optics128.Domain` supports per-channel `sigma_a`. `sphere_domain()` builds clear spheres only.
- Mitsuba references use `volpath` with a homogeneous interior medium for tinted domains (WL128 prism precedent).
- Room albedo is constant per face in every module: `scene128.FACE_RGB`, `couple130.RoomState` and `face_rgb`, and
  `render128.rho_of`.
- Lights are single emitter spheres. Emitter blocking uses one sphere in `geom121.room_hit`, and light atoms are
  unoccluded.

**5. Learned response facts relevant to a camera readout.**
- SMOOTH: the learned part is the energy split per (cos_i, side). The mirror and Snell directions and the TIR
  condition come from the analytic prior.
- ROUGH: the network also samples a branch-conditional Student-t facet slope, with up to 8 resampling attempts. It
  exposes no explicit density. Camera-side NEE or MIS through the learned rough response is therefore not available
  under the current contract. A camera-side readout can only use the forward sampler as an adjoint, which assumes
  reciprocity.

## 2026-12-14 KST · Correction design, development calibration and protocol freeze

**Correction (implemented in `experiments/ecro_cam130a/`, before primary evidence).** Every camera sample is owned by its
first hit.
- Room first hit: `N_room` (the pt86 paths whose camera vertex is a room surface) plus the WL130 room-first optical
  readout `OPT_room` from the arm's own receiver maps (FIX + BOUNCE). This part is the WL130 frame restricted to room
  pixels and is required to stay bit-identical there (preservation check).
- Emitter first hit: `EMIT = L`, the emitter radiance (exact).
- Optical-domain first hit: `CAM`, a camera-side optical excursion through the interface response. It replaces `N_obj`.
  `N = N_room + N_obj` holds exactly because both come from one sampling pass (`walk130a.render_n_split`, focused test
  `nsplit`).
- The excursion follows the `compose130` structure from the camera. Each exterior exit is flushed and continued: an
  emitter gives `L`; a room point `x` gives the native pt86 radiance from `x` (`walk130a.walk_pt86`) plus the arm's
  optical receiver radiance at `x` (`rho(x)/pi E(x)` plus one cosine bounce); a miss gives 0. Exits are tagged R, T0,
  T1, T2+ (number of internal reflections before the exit) and by kind (emit, native, fix, bounce).
- Smooth interfaces: the response is evaluated in the light direction on one analytic Fresnel chain shared by every arm
  (entry reflection, entry transmission, interior reflections, exit transmission, masked under TIR). The chain stops
  when the physical Fresnel x Beer throughput falls below 1e-9; this rule does not depend on the arm, so the shared chain
  equals one chain per arm (resource check).
- Rough interfaces: the forward sampler of the response is used adjointly (called with the camera direction). The
  learned rough response exposes no density, so camera-side NEE / MIS through it is not available; this is recorded as
  a contract gap, not worked around.
- Beer attenuation is applied per channel on every interior chord. The interface response stays colourless; RGB enters
  through the light flux, Beer and the room albedo.

**Arms.**
- B0: independent reference. Mitsuba 3.5.1 `path` (clear) / `volpath` (tinted), max depth 64, no RR. Plus the tagged
  component reference QD (`walk130a.qd_camera`, MIS path tracing with Beer, buckets emit / room / R / T0 / T1 / T2+).
- B1_s: original WL130 frame `N_room + N_obj + OPT_room(C2_s)`. B1_phys: the same with the oracle maps.
- B2: corrected physical readout (physical response, oracle receivers).
- B3_s: corrected learned readout (WL130 learned response run s, its own receiver maps), both runs.
- B4: attribution control (learned run-1 camera excursion with the oracle receivers).

**Scenes** (16, `scene130a.catalogue`): Stage A WL130 fixtures in the plain room (SPH, RSPH, SLAB, PRISM); checkerboard
room with a visible emitter (B_SPH, B_RSPH); RGB set C1 (red / green / blue lights), C2 (tinted smooth sphere), C3
(coloured checkerboard), C4 (tinted rough sphere); edits E1 colour, E2 move, E3 two-light mix (L1, L2, MIX), E4 absorption.
Textures, several emitters and tinted interiors are process-local wrappers in `scene130a.py`; the originals are kept
and restored.

**Metrics** (`eval130a.py`): regions EMIT / OBJ / REFR / CAUSTIC / SURR and silhouette rings; noise-corrected bias at
4 x 4 pooling from two independent halves; per-channel energy ratio, signed bias and noise; chromaticity L1 on lit cells
(>= 5 % of the region 99th percentile) against the reference half-vs-half floor; gradient-correspondence ratio on REFR;
ring steps; absorption `sigma_eff` against the T0 chord length; E3 superposition; edit comparison against the stale
frame. Verdict rules V1-V15 and the central rule are in the protocol (`verdict_rules`).

**Development calibration (non-evidence, dev seeds, reduced resolution and samples; `results/cam130a/dev/`).**
- Focused tests pass: `nsplit` (N_room + N_obj = render_b, max difference <= 1.5e-7 on the four WL130 fixtures),
  `opt_regression` (room-first readout = render128.opt_readout, 1e-16), `texture` (checker = Mitsuba reflectance,
  <= 2.4e-8), `multilight` (one-light wrapper = original), `qd` (QD / Mitsuba 0.9996-1.0002).
- Defects found and fixed during development: the multi-light room hit computed u, v before blocking; the absorption
  fit looked up dev scenes in the wrong catalogue; the smooth chain truncation depended on the arm set (shared chain
  differed by 0.0019 from per-arm chains; now arm-independent, difference ~1e-16); the N identity rule was absolute
  (now relative 1e-6).
- Independent pre-freeze code review (subagent, given the code, not the conclusions). No transport, ownership or
  wrapper defect was found. It found five places where `verdict130a.py` departed from the written rules, all fixed
  before the freeze:
  1. Unqualified scene-views were skipped. They now make the reading verdict INCONCLUSIVE, and a missing named
     scene-view is a failed check.
  2. Two ratio rules were scaled at the 2x tier: the V6 correspondence ratio and V12 "0.25 x B1". They are no longer
     scaled.
  3. V7 read one seed only and did not check the receiver maps. It now reads both seeds and requires that each
     learned arm's receiver maps differ from the oracle maps (`maps.json` `map_relL1_vs_B0`).
  4. The V15 exactness limit was absolute. It is now relative to the image maximum.
  5. PARTIALLY_SUPPORTED did not require a failing item. The central rule text and code now agree.
- Risks the review raised, also handled before the freeze:
  - The V5 learned-excursion check used relL1, which includes Monte Carlo noise. It now uses the noise-corrected bias.
  - The chromaticity floor counted reference noise only. It now includes the arm's own half-vs-half noise, and the
    lit-cell mask is arm-independent.
  - Several None and empty-mask guards were added.
  - A degenerate smooth interior chord used to abort the whole render. It now ends that lane as reported truncated
    weight, the same rule as the rough path.
  - The native continuation starts 0.1 mm (was 0.01 mm) along the exit direction, so float32 OptiX does not re-hit the
    convex source domain at grazing exits. The torch / Dr.Jit exit-class agreement is reported in the verdict file
    and is not gated.
  - V10 now requires every focused test to pass.
  - The review noted that the V11 pure-room equality holds by construction. The protocol now says it is a wiring check.
- Full-scale probe (dev lights and seeds, view V0, 512², the primary sample counts):
  - Seconds per view: rough sphere Q 73, QD 87, camera side 244; tinted sphere Q (volpath) 716, QD 87, camera side 36.
  - Maps: one light takes 60–127 s per kind.
  - Calibration numbers, not evidence: Q vs QD on OBJ, ratio 1.000–1.005. Physical and learned OBJ energy ratio
    0.991–1.000.
  - Rough learned internal-reflection component 0.86 of QD (physical 1.00). Room-first CAUSTIC bias about 0.05–0.07 in
    every arm, including the original WL130 frame.
- The first dev absorption pair was invalid by construction: the tinted dev scene used another room and light colour.
  A matched dev scene (`DEV_TSPHW`, tinted sphere, same room and white light as `DEV_SPH`) was added; on it the
  reference fit recovers sigma_a within 0.6 % per channel (dev small). The primary pairs were matched from the start.
- The `qd` focused test now has a pass rule (QD / Mitsuba total within 0.5 %, bucket closure <= 1e-4, unclassified
  share <= 1e-6), so that V10 can read it.
- Final dev verification (`results/cam130a/dev/small3`): every stage runs; V10 SUPPORTED; exit-class agreement
  >= 0.99993. The dev verdict reads only the dev scenes, so the named primary scenes count as missing; this is expected
  and carries no evidence.
- Estimated primary chain: about 4.5 h.
- `package130a.py` (reviewer package, presentation only) was written before the freeze and tested on dev runs. No gate
  or verdict reads it.

**Freeze.** Protocol `cam130a_v1` (`experiments/ecro_cam130a/protocol/protocol130a.json`) and the code are committed
before any primary evidence. The primary chain is `run130a.sh`. It runs detached on the local RTX 5080 and executes,
in order: tests, maps of every scene, renders of every scene, resource, analysis, verdict.

## 2026-12-14 KST · Primary run (protocol `cam130a_v1`, freeze `d350c4fe`)

**Execution.**
- `run130a.sh` ran detached on the local RTX 5080 from 10:40 to 14:58 KST, with every step at rc = 0. The order was
  tests, maps for 16 scenes, renders for 16 scenes x 2 views, resource, analysis, verdict.
- The Claude session restarted twice during the run. The chain was not affected.
- Raw results are in `results/cam130a/` (gitignored). The step log is `chain.log`.
- During the second view of C4_RTSPH (13:03–13:50) every renderer stage was 2.8–4.7x slower than in its first view.
  Examples: Q 1968 s vs 710 s; QD 409 s vs 87 s. The cause was not identified (GPU clock or contention).
- Per-scene render seconds are therefore not clean cost measurements. Cost is read only from the separate resource
  stage.

**Focused tests** (`tests/tests.json`): nsplit, opt_regression, texture, multilight and qd all pass. qd: the
QD / Mitsuba total is 0.9996–1.0002 on B_SPH, C2_TSPH and B_RSPH.

**Reference qualification.**
- Every one of the 32 scene-views is qualified (Q vs QD on OBJ and WHOLE). No stop condition was triggered.
- Stage A scenes reuse the WL128 Q images. The re-rendered N equals the WL128 N to <= 1.2e-8 relative.

**Verdicts** (`verdict130a.json`, frozen rules).

| Item | Verdict |
|---|---|
| V1 emitter | SUPPORTED |
| V2 smooth reflection | SUPPORTED |
| V3 smooth transmission | SUPPORTED |
| V4 internal reflection | SUPPORTED |
| V5 rough | CONDITIONALLY_SUPPORTED |
| V6 refracted background | NOT_SUPPORTED |
| V7 learned consumption | SUPPORTED |
| V8 RGB source | NOT_SUPPORTED |
| V9 tinted absorption | SUPPORTED |
| V10 ownership | SUPPORTED |
| V11 external preservation | SUPPORTED |
| V12 complete appearance | SUPPORTED |
| V13 colour-edit reuse | SUPPORTED |
| V14 geometry-edit reuse | SUPPORTED |
| V15 economics (reported separately) | CONDITIONALLY_SUPPORTED |
| **Central** | **PARTIALLY_SUPPORTED** |

**Measurements.** All values are noise-corrected bias at 4 x 4 pooling, or energy ratio arm / reference, for both
views. "Learned" means B3, both runs.

- **Emitter.** EMIT bias is 0.0000–0.0001 in every scene-view for B2 and B3. In the original WL130 frame (B1) it is 1.0:
  the emitter is black.
- **Camera-visible dielectric.**
  - Original WL130 frame (B1): OBJ bias 0.62–0.95, OBJ energy ratio 0.06–0.21.
  - Corrected arms: OBJ bias 0.0047–0.0156 for the learned arm and 0.0000–0.0125 for the physical arm. The learned OBJ
    energy ratio is 0.983–1.007 per channel.
  - WHOLE-frame bias is 0.54–0.75 for B1 and 0.0016–0.0072 for the learned arm.
- **Components vs the tagged reference QD** (OBJ, channel-mean ratio).
  - Smooth scenes: R 0.980–0.997, T0 0.985–0.998, IR 0.971–1.002, for both the physical and the learned arm.
  - Rough scenes, learned arm: R 0.985–0.994, T0 1.004–1.012, IR 0.822–0.863. Physical: IR 0.978–1.004.
  - The rough-IR deficit of the learned arm is the source of every V5 failure at the 1x limit (C4_RTSPH IR
    |ratio - 1| up to 0.21 per channel).
- **Refracted background** (REFR, smooth scenes).
  - Learned REFR bias is 0.0023–0.0137.
  - The correspondence ratio is 0.999–1.006 on every sphere scene. It is 0.918 on A_SLAB V1 and 0.946 on A_PRISM V1;
    the rule is >= 0.95. These two views fail V6.
  - The physical arm has the same ratios on those two views (0.918 / 0.946), so this V6 failure is not specific to the
    learned response.
  - For the original WL130 frame the ratio is 0.43 / 1.00 on those views; its OBJ region is nearly black there.
- **RGB.**
  - OBJ chromaticity L1 of the learned arm is at or below its floor in every scene-view (e.g. C1_RGB 0.0151–0.0168 vs
    floor 0.0212–0.0229).
  - The OBJ per-channel energy ratio is 0.986–0.992 on C1_RGB.
  - V8 fails only on C1_RGB CAUSTIC chromaticity: 0.030–0.031 vs floor 0.010–0.011, both views. The same value
    appears in every arm, including the original WL130 frame (0.0304 / 0.0309) and its oracle-map variant (0.0307 /
    0.0310). The CAUSTIC region is produced by the unchanged WL130 room-first receiver readout.
  - CAUSTIC bias is 0.045–0.065 in every arm, including B1.
- **Absorption vs path length.** On the three pairs (C2_TSPH, C4_RTSPH and E4_TSPH2 against their clear twins), the
  sigma_eff relative error per channel is:
  - reference QD: 0.006–0.025;
  - physical: -0.002 to 0.010;
  - learned: -0.002 to 0.018.
  Each fit uses 479–480 cells.
- **Superposition** (E3).
  - Reference linearity bias: 0.0000 / 0.0002.
  - Learned arm, superposed vs direct: WHOLE 0.0005–0.0012, OBJ 0.0000–0.0022, CAUSTIC 0.0042–0.0057.
- **Frozen-weight edits** (bias on the changed region, learned arm).

| Edit (V0 / V1) | Region | After-edit | Stale before-edit frame | Before-edit, same region |
|---|---|---|---|---|
| Colour (E1) | changed object | 0.0068 / 0.0094 | 0.62 / 0.58 | 0.0074 / 0.0106 |
| Colour (E1) | changed receivers | 0.0113 / 0.0154 | 0.60 / 0.54 | 0.0108 / 0.0148 |
| Move (E2) | changed object | 0.0062 / 0.0083 | 0.61 / 0.57 | 0.0083 / 0.0112 |
| Move (E2) | changed receivers | 0.0429 / 0.0402 | 0.51 / 0.52 | 0.0419 / 0.0452 |
| Two-light mix (E3) | changed object | 0.0075 / 0.0091 | 0.21 / 0.31 | 0.0074 / 0.0106 |
| Two-light mix (E3) | changed receivers | 0.0108 / 0.0126 | 0.37 / 0.32 | 0.0108 / 0.0148 |
| Absorption (E4) | changed object | 0.0055 / 0.0067 | 0.59 / 0.62 | 0.0059 / 0.0072 |
| Absorption (E4) | changed receivers | 0.0285 / 0.0264 | 0.18 / 0.17 | 0.0280 / 0.0270 |

The physical arm gives the same values to within 0.0003. The changed receivers of E2 and E4 carry the same room-first
residual as the before-edit frame.

- **Learned attribution and consumption.**
  - The learned response is invoked in every scene-view, both runs, both halves. Network hashes are unchanged.
  - The learned receiver maps differ from the oracle maps (`map_relL1_vs_B0` > 0).
  - Smooth scenes: the learned camera excursion with oracle receivers (B4) differs from the physical one by OBJ bias
    0.0000–0.0001. The learned arm equals the physical arm to the reported digits in almost every smooth metric.
  - Rough scenes: B4 - B2 OBJ bias is 0.005–0.013.
- **External preservation.** On pure-room pixels the corrected learned frame equals the original WL130 frame exactly
  (difference 0.0) in all 32 scene-views. This is a wiring check.
- **Economics** (resource stage, 512², 32 spp).
  - The shared smooth chain equals per-arm chains to <= 2.7e-15 (max abs) and is 2.10x faster (4.66 s -> 2.22 s, all
    four arms).
  - Camera side, learned / physical: 1.46x (B_SPH) and 3.95x (B_RSPH). The rough learned sampler issues 3.4x more
    response invocations (15.6 M vs 4.6 M).
  - V15 is CONDITIONALLY_SUPPORTED because 3.95 > 3.

**Post hoc diagnostic** (after the verdict; labelled; changes nothing).
- The verdict file reports the exit-class agreement between torch ownership and the Dr.Jit native continuation as
  0.60–0.90 on A_PRISM and A_SLAB. It is >= 0.99993 elsewhere.
- `diag130a.py` and `diag130a_w.py` (results in `results/cam130a/diag/`) show what the disagreeing exits are. Every one
  of them (A_SLAB 2,901, A_PRISM 13,539 at 128², 4 spp) is a total-internal-reflection lane that the chain records
  with zero transmitted weight. Its direction is tangent to the face.
- The throughput-weighted disagreement is 0.0 on A_SLAB, A_PRISM and B_SPH. The low agreement is therefore a counting
  artefact of zero-weight lanes and does not change any image. The zero-weight lanes still cost continuation work.

## 2026-12-14 KST · Close-out

**Implementation fact.**
- The corrected frame is `N_room + OPT_room + EMIT + CAM`, with first-hit ownership per camera sample.
- CAM runs the camera-side excursion through the WL130 interface response. It uses one shared analytic chain on smooth
  interfaces and the forward sampler adjointly on rough ones. Beer is applied per channel. Exterior exits are continued
  by a native pt86 walk plus the arm's own receiver readout.
- No network was trained or changed. The WL130 room-first readout, relation, partitioning and Q/P tail code were
  imported unchanged; only process-local scene wrappers were added (textures, several emitters, tinted interiors).

**Observation.**
- On smooth interfaces the learned arm and the physical arm agree to the reported digits in almost every metric. The
  learned smooth response is an energy split, and it reproduces Fresnel closely enough that the learned camera
  excursion differs from the physical one by OBJ bias <= 1e-4.
- The learned contribution that is measurable at the camera on smooth scenes comes from the learned receiver maps.
- On rough interfaces the learned response is measurably different. Internal-reflection component 0.82–0.86 of QD
  (physical 0.98–1.00); transmission 1.004–1.012; camera side 3.95x the physical cost.
- The two failing rules (V6, V8) give the same numbers for the physical control (V6) and for every arm including the
  original WL130 frame (V8).
- Zero-weight TIR lanes are recorded as exits and continued. They lower the reported exit-class agreement and use
  continuation work, but carry no radiance (post hoc diagnostic).

**Interpretation** (bounded to these 16 scenes, 2 views, one room, convex homogeneous fixtures):
- The camera-visible failure of the WL130 frame (black emitter; dark, non-transmitting glass) is removed by the
  ownership correction. In the corrected frame the learned response reaches the camera through a valid excursion.
- V6 and V8 do not locate a defect in the learned response:
  - V6 is shared with the physical camera chain on the slab and prism second view.
  - V8 sits in the room-first receiver readout, which WL130A did not change.
- A positive learned verdict on smooth interfaces carries little information beyond the physical control, because
  the two are numerically equal there.

**Unresolved questions.**
- Why the slab and prism V1 correspondence ratio is 0.918 / 0.946 for both physical and learned arms (REFR 4,053 /
  913 px). The truncated chain weight on A_SLAB V1 is larger than on V0 (about 18 vs 0.03–0.07 summed units); its role
  was not tested.
- The origin of the C1 CAUSTIC chromaticity error (0.030 vs floor 0.011) in the room-first readout, which predates
  WL130A.
- The source of the rough learned internal-reflection deficit (0.82–0.86), and whether adjoint use of a sampler
  without a density contributes.
- Why C4_RTSPH V1 ran 2.8–4.7x slower than V0 on the same GPU.

**Architecture verdict** (frozen rules, `verdict130a.json`): central PARTIALLY_SUPPORTED.
- SUPPORTED: V1–V4, V7, V9–V14.
- CONDITIONALLY_SUPPORTED: V5 and V15 (V15 is reported separately).
- NOT_SUPPORTED: V6 and V8.
- No stop condition; every scene-view is reference-qualified.

**Reproducibility.**
- Branch `ecro_lr3_adapter`; base `1509889c`; freeze `d350c4fe` (protocol `cam130a_v1`).
- Chain: `experiments/ecro_cam130a/run130a.sh`. Environment: `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba
  3.5.1 cuda_ad_rgb), local RTX 5080.
- Raw results: `results/cam130a/` (gitignored), including scenes, tests, resource, analysis.json, verdict130a.json and
  the post hoc diag/ folder.
- Reviewer package: `evaluation/130A/` (index.html, index.pdf, manifest.json with sha256), built by `package130a.py`
  after the run.
- Post hoc diagnostics: `diag130a.py`, `diag130a_w.py`.
- Nothing is adopted or merged, and nothing is pushed. No successor is authorised.
