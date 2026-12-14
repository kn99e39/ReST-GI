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
