# Worklog — WL128 Object-local Boundary-to-Boundary Functional Optical Transport (2026-12-13)

## 2026-12-13 KST · Scope and classification

WL128 is a regular numbered batch under the owner's brief "ReST-GI — WL128 Object-local Boundary-to-Boundary
Functional Optical Transport". It opens an independent architecture question: whether dielectric internal optical
transport — cross-boundary transmission and repeated internal reflection — can be represented as a physically credible,
reusable, learned functional response that is compatible with H2, without replacing learned HIGH with explicit physical
transport. It introduces a new mechanism (an object-local optical domain with a learned boundary-to-boundary branch
response), so the numbering policy classifies it as regular, not as a suffix of WL126D.

- Working branch `ecro_lr3_adapter`, base `2b6da7c4`.
- Code: `experiments/ecro_opt128/`. Raw results: `results/opt128/` (gitignored). Reviewer material: `evaluation/128/`.
- Living design document: `docs/plans/INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md` (new, experimental candidate contract).
- Placement: the owner's local RTX 5080 (owner instruction 「5080 써」, 2026-12-13). The card is shared with the owner's
  interactive use; timings are labelled contended where that applies.
- Owner-approved development priority, recorded as given: **internal optical transport precedes general H2
  representation/runtime optimisation.** The seven tracks stay distinct: (1) H2 functional transport viability,
  (2) internal optical transport, (3) production external geometry coupling, (4) mesh-space partitioning, (5) scene-wide
  H2 transfer and coverage, (6) representation/runtime economics, (7) denoiser requalification and final reconstruction.
  WL128 works only on track 2. The Denoising Track's completed integration status is unchanged.

Preserved without rewrite: native ECRO as historical baseline and fallback; the WL126D implementation, protocols,
checkpoints and verdict (CONDITIONALLY SUPPORTED, component level, dense coupling) with its stated limitations; the H2
functional source / outgoing / incident abstraction; the native patch partition, relation rays and their budget; native
LOW and the Q/P global tail. Out of scope by the brief: H2 compression, Q/P redesign, H1/FSR9 work, denoiser changes,
participating media, nonrigid transport, production adoption and any successor.

## 2026-12-13 KST · Historical implementation and evidence inventory

Sources: four read-only inventories made for this batch (dielectric line WL119–WL120; WL121–WL124; ECRO core at 2b6da7c4 / WL126D; BMW27 WL118B–WL127A). Tags: (code) = verified in code by the inventory; (worklog claim) = worklog or plan statement, not re-derived; (doc) = central design document; (data) = read from stored result files or computed read-only by the inventory; (inference) = the inventory's own reading, neither stated nor measured. Paths are relative to `experiments/` unless they start with `external/`.

- **1 · Supported internal and external dielectric paths**
  - Native ECRO / H2 (WL126D tracers): no dielectric, rough-dielectric, delta-transmission or null BSDF; shading is a frozen reflection-only ER closure; the WL126D protocol lists "internal dielectric transport" as not done (code).
  - pt86: NEE (next-event estimation) only, opaque `ray_test` shadow rays, no emission at hits, a back-face hit ends the path (`ecro86/pt86.py:226, 244-251`) (code).
  - Mesh pipeline pt114a (LR3 / BMW27, not imported by WL126D) continues paths on Null (thindielectric) and GlossyTransmission (roughdielectric) samples (`ecro_lr3_114a/pt114a.py:250-254`) (code); WL118B's "a transmission ends the path" holds only where the next hit has no patch on its side, e.g. a back face of index-closed lightsInterior2 (code; effect inference).
  - pt114a flips the frame so `wi.z > 0`: rough / smooth dielectric transmission always behaves as air→glass, with no TIR (total internal reflection), wrong exit refraction and ×0.4759 (= 1/1.45²) per crossing; thindielectric transmission is Null (weight 1) (code; data: Mitsuba 3.9.1 probe).
  - pt114a NEE and the WL118J / WL118K / WL127 MIS (multiple importance sampling) emitter-hit term exclude any light-side dielectric crossing, so no WL118B–WL127A ECRO target contains glass caustics or light entering the lamp through the cover (code).
  - BMW27 lamp: covers and windows are zero-thickness sheets (no glass interior), the lid is an open refracting sheet, lightsInterior2 is index-closed but positionally non-manifold (42–45 non-manifold edges, 30 duplicate and 32 degenerate faces per PLY); no media are declared (data).
  - Experiment-local `render_b` (WL119A, `ecro_d01/tracer_d01.py:359-394`) applies pt86 rules to Mitsuba 3.5.1 dielectrics: keeps opaque transport, glass as occluder, external specular reflection followed by NEE; loses every transmission, internal reflection / TIR, exit through another patch, light-side-delta families, emitter seen through glass and rough transmission (code).
  - Complete estimator Q (`ecro_d01/tracer_d01.py:308-356`, `ecro_d01b/tracer_b.py`): NEE at non-delta vertices + BSDF sampling, balance MIS, emitter hits after a delta vertex at weight 1, MAXD 64, no Russian roulette, requires area lights (code); Q vs Mitsuba `path` ≤ 0.70 % (WL119A), ≤ 0.875 % on 156/156 ROIs (WL119B) (worklog claim).
  - Shares under Q: F2 (one entering run) 0.94 of the S floor caustic, 0.90 of the lens focal spot; F3t (TIR) 0.70 of the LZ_V0 object ROI, 0.225 of the slab object; F4c (controlled re-entry) 0.84 / 0.90 of through-lens ROIs; F5 0.957 of the rough object; WL119A B/P: S receiver 0.964, floor caustic 0.055, camera-seen glass 0.084, rough caustic 0.062 (worklog claim).
  - WL121 analytic first-object tracer `diel_split` (`ecro_rc121/geom121.py:171-194`): branches R and T R^k T for k ≤ 7 (KMAX 8), with TIR and exit at another face; the remainder `resid` is not deposited; no room→object input, re-entry or event after the room hit (code).
  - WL119–WL120 fixtures are lossless surface BSDFs with no interior medium; WL121–WL123B dielectrics are smooth, IOR 1.5 (code); TIR exists only on the slab (side faces) and the lens (rim / caps), sphere TIR share 0 (worklog claim).
  - No learned dielectric operator was trained in WL119A–WL120 (worklog claim); WL123C reports dielectric NOT_EVALUATED, with no qualified trained dielectric checkpoint (code).
- **2 · Optical correspondence mechanisms that exist**
  - EXC (WL119A `tracer_d01.build_exc`): backward Monte Carlo delta chains in an isolated smooth sphere → dense T[(patch, bin), (patch, bin)], binned on both sides, 4096 samples / slot, 8x4 sphere only, 16.8 MB; continuous positions are lost (code).
  - `chain_chunks` / `chain_set` (WL119B, `ecro_d01b/tracer_b.py:920-1015`): the same chains for sphere or lens at any grid level, with per-sample continuous light-side point and direction (xe, we), τ and flags (transmission first, internal reflection, TIR, still inside); WL123 `job_exc` aggregates them into an EXC operator at m1 / m16 (code).
  - OCQ `enumerate_branches` (WL120, `ecro_oc120/corr120.py:55-107`): deterministic branches R and T R^k T (k < 32, truncation τ < 1e-6), pre-image external ray, exact exit point, unpolarised Fresnel τ, TIR flag, resid / lost; Mitsuba `fresnel / reflect / refract`, traced in-scene; convex and smooth only, no re-entry handling (code).
  - OCQ CorrMap m0 / m1 (per-slot pre-image and τ, plus a central-difference Jacobian; canonical frame, rigid queries), class-2 read `tracer120.ocq_reads` and light-side push `e1_120.push` (the dielectric's first-event E1) (code).
  - WL121 relation cloud C (affine landing map + 4 Gaussians per object input cell, branch group and room face, applied per source ray) and WL122 Legendre operator T = K G⁻¹ (all Fresnel branches summed into one block) (code).
  - Native ECRO has none: Bq is per-patch block-diagonal; the only cross-patch terms are the free-space flight and Q/P (code).
- **3 · Paths lost by the current relation and state contracts**
  - Bins: 64 (4 rings uniform in cos θ x 16 azimuth) on the patch-centre front hemisphere; no back hemisphere and no interior-side port (code); H2 contract §4.2 defers internal responses that connect separate boundary patches (doc).
  - Relation rays start at the receiver, gather the hit sender's Bq and return hit = −1 on a back face; the native source s (16 points / patch) uses opaque shadow rays (code).
  - In the D01 ECRO-form operator (`model_d01`) glass outer patches are ordinary front-side senders / receivers, s uses NEE with glass as occluder, and no state ray crosses the glass; transmission fits only inside per-patch factors (c, a) or the Q/P tail (code, structural).
  - ECRO's 8 state rays continued through the correspondence (C8) give bin error 1.10 / 1.40, vs Cpush_D E1 errors 0.012 / 0.042 (sphere, patch / bin), 0.026 / 0.033 (lens) and opaque-control gather 0.09 / 0.34 (worklog claim).
  - H2 cohort receivers are Lambert only, and `rows_from_T` is valid only because of that (code).
- **4 · Attributed causes of earlier failures**

| WL | Outcome | Attributed mechanism (tag) |
|---|---|---|
| 119 | XDT light-side-delta share 17–55 % of stationary receivers, absent from NEE-only estimators | missing paths (estimator coverage), consistent with pt86 / `render_b` code; "angular sharpness" withdrawn → table MC noise; R0 address mismatch (worklog claim) |
| 119A | glass tables INADEQUATE (0.28 coarse, ~0.10 SPR / 4x4); factorization fails (S full 0.114, EXC 0.099, SPR 0.225); source encoding NOT SUPPORTED (0.52) | spatial resolution on the object + residual, angular vs probe semantics not isolated (worklog claim) |
| 119B | H_OUT SUPPORTED (layouts 2,048–524,288 states INADEQUATE, best 0.147); H_EXC SUPPORTED (0.446); H_SRC NOT_SUPPORTED; H_OWN CONDITIONAL; H_FAC / H_OPT INCONCLUSIVE (128 training lights pass, 32 held-out fail) | output side: spatial, angular and interaction all material; EXC cell-uniform approximation (binned on both sides: code); local decoders 0.973; 0.833 / 0.881 of throughput exits via another coarse cell (worklog claim) |
| 120 | exact correspondence + exact external field ADEQUATE on 94/94 class-2 rows; 25 cm cells: floor caustic 0.099, ceiling 0.547 (3.125 cm needed); Phase-1 `demonstrated = false` | binning of the glass exit field; requirement moves to the external field at pre-image hits (direct, dielectric-direct) (worklog claim) |
| 121 | concentrated estimands SUPPORTED, Lambert NOT_SUPPORTED, ARCHITECTURE CONDITIONAL | source side: practical source Monte-Carlo content (16 points × 64 NEE per patch; S caustic 0.127); Gaussian response family for broad parts (worklog claim) |
| 122 | every rung INADEQUATE (best S 0.29, LZ 0.16); negative flux up to 5.9 %; Stage B STOP | B1 deficit unattributed (worklog claim); T sums all Fresnel branches into one block (code) |
| 123 | STOP_OUTPUT_DOMINANT: exact source still 0.608 (lens focal) / 0.426 (sphere caustic); source loss 10–13 % of chain error | output side: binned glass sender SA1m1 (+0.194; re-draw in code) + 25 cm room readout (worklog claim) |
| 123A | A_PARTIAL, B_PARTIAL, C_INSUFFICIENT; only SA8m64 (4096× state) adequate on the sphere | sphere: sender, spatial (S1 0.406 / A1 0.131); lens: readout 0.414 + sender, angular (0.473) (worklog claim); Stage B flux mask used the direct component while sphere HIGH is class-2 reflected G_R (inference) |
| 123B | A_STOP; sphere B 0.425, S 0.492, A 0.437, SA 0.501, R 0.425; lens B 0.607, S 0.614, A 0.665, R 0.663, SAR 0.706 (data) | none written |
| 118B–127A (BMW27) | training collapses; headlight crop −70.82 % native vs +0.28 % continuous HIGH (118E); 78.4–80.3 % of headlight-view HIGH target energy has a Null event-1 sample (data) | optimisation / loss / noise; table spatial / address resolution on chrome behind a Null cover; none isolates dielectric internal transport (inference); WL127 / 127A collapse with no dielectric geometry (code) |

- **5 · LOW / HIGH accounting of dielectric boundary interactions (R0 vs R1)**
  - Camera event k = k-th camera vertex; LOW = e1 + e2, HIGH = events ≥ 3, with D = 6 for pt86 / E2 and events 3..24 for the SSS CAR target (code).
  - R0 (the current ECRO contract): every surface interaction is one event, so entry refraction, each internal reflection / TIR and exit refraction each consume one (code); under D = 6 interior bounces would consume the HIGH budget (inference).
  - R1 `merge1 = is_delta & on_obj & prev_obj_delta` (`ecro_d01/tracer_d01.py:323-326`): a run of consecutive delta interactions on the object is one event, addressed at its first vertex; external reflection is a one-vertex run; re-entry after another vertex is a new event; direct exit→re-entry with no intervening vertex is merged (code).
  - Diagnostics: R1x merges any consecutive on-object interaction (needed for rough); R1n never counts index-matched interfaces; RdtT / RdtA count no dielectric delta, "never a candidate" (code; R1n / RdtA merge logic not re-read line by line).
  - Event-2 address class: 1 non-dielectric, 2 dielectric outer surface from outside, 3 from inside = table miss (code).
  - R0 class-3 share of HIGH 0.78–0.998 on glass-seen ROIs (23/86 smooth rows INADEQUATE); R1 86/86 ADEQUATE (max 5.5e-7); rough under R1 class 3 0.955, R1x 20/20; R1 null shift moves 0.33 of index-matched object-ROI radiance LOW→HIGH, R1n restores it at ~12x LOW block noise (worklog claim).
  - S_V0 floor caustic LOW / HIGH: R0 0.024 / 0.976, R1 0.768 / 0.233; the direct refractive caustic is R1-LOW (74 %) and comes only from BSDF-sampled emitter hits after delta (worklog claim; mechanism code); deployable LOW noise 34 % at 1 spp vs 8.4 % opaque control (worklog claim).
  - Class-2 HIGH = glass exit radiance from light with ≥ 1 external event before entering (0.854 of HIGH at the floor caustic; worklog claim); the WL123 binned-input walk excludes direct G_S there because the read's own delta run is probe event 1 (code).
  - EXC chains carry no event counter (object-owned excursion); WL121 / WL122 have no LOW / HIGH split (code); R1 / R1x / R1n are not adopted, R0 remains the contract (worklog claim).
- **6 · SSS / nonlocal response mechanisms (index-matched medium, not a refracting boundary)**
  - SSS sphere: homogeneous medium behind an invisible boundary, no refraction or Fresnel; `sss_walk` takes exponential free flights, isotropic phase, NEE with a Beer factor at every collision, ≤ 128 collisions, and returns exit point, direction and weight; native s, relation rays and WL125B acquisition treat the sphere as an opaque occluder (code).
  - The entry → first-exit excursion is one event at the entry vertex k, zero-collision pass-through included; a shadow ray crossing the sphere adds an event k+1 (`ecro_material100/pt100.py:121-136`) (code).
  - The H2 SSS cohort source is all 32 sphere patches: the only existing object-local nonlocal source→exit operator, learned through external one-sided ports (code).
  - SSS CAR = dense 4x4 `a_sub` + CAR-16 children; WL124 owns camera event 3 (single) and events 4–24 (global tail) (code); WL123C H1 / H2 NOT_SUPPORTED (0/4, 0/2); WL124 learned held-point error 5.66–13.77 % vs 2.91–6.89 % for physical fits (worklog claim).
- **7 · Existing code named for reuse (as the inventories describe it)**
  - `ecro_rc121/geom121.py`: float64 torch convex Body (balls + y-cylinder, face index), `fresnel` / `interact` (Snell, Fresnel, TIR), `diel_split`, `room_hit`, `deposit`, `cone_sample` light-sphere NEE, `camera_rays`; torch deterministic algorithms (code).
  - `ecro_d01/tracer_d01.py`: `render_b`, `Ctx.camera` (LOW / HIGH by rule), `_walk_with_thr` (Q with R0 / R1 / R1x counters), `build_table`, `build_exc`, `scatter_add` (Dr.Jit 0.4.6 lazy-scatter workaround); `D01_LOOP_RECORD=0` on the local 5080; fixtures in `ecro_d01/common_d01.py` (`L` = slab) (code).
  - `ecro_oc120/corr120.py` (`enumerate_branches`, `choose_branch`, `CorrMap`, `rigid`) with `stageB120.sphere_np` and contract tests T1–T12 (code), which passed in WL120 (energy Στ + resid + lost = 1 to 1e-7) (worklog claim).
  - `ecro_d01b/tracer_b.py` (`chain_chunks`, `camera_b` family buckets, `floor_photons`), `ecro_d01b/lens_analytic_b.py` (independent numpy exact lens), `tracer_xdt.tests()` (Snell, R + T = 1, TIR at 0.7297 rad, 1/η²) (code).
  - H2 lattice (`ecro_dft126/ports126.py:40-48`): local441 = 3x3 spatial x 7x7 angular per bin; WL125B source = 7x7 spatial x 3x3 within-bin hat moments; receiver incident P4L [n, 64·441] or scalar P1 (code).
  - WL122–WL124 ran in `external/8dna26/.venv-cu128` (Mitsuba 3.5.1, Dr.Jit 0.4.6; worklog claim), the WL126D interpreter (code); mesh scenes need Mitsuba ≥ 3.6 (code).
- **Not established by the inventory**
  - BMW27: energy through rough-dielectric crossings beyond event 1; caustics through glass, isolation of dielectric internal paths, TIR, mesh / normal / medium qualification of the lamp; an isolated causal dielectric effect (WL118K removes all 8 dielectric shapes at once); reconciliation of the WL118H +8° ROI shares with the cam-4 crop.
  - Causes left open: angular vs probe semantics in the WL119A residual; the WL122 B1 deficit; the WL124 learned-vs-physical gap; the share of WL121's face-restricted splat renormalisation in edge / ring residuals.
  - Unresolved or unverified: OCQ on the lens (WL120 INCONCLUSIVE); H_FAC / H_OPT (WL119B INCONCLUSIVE, unconverged at 80k); R1 on non-convex self re-entry (inference only); the R1n / RdtA merge code line by line.
  - WL120 contract gap: the class-2 read needs r's complete outgoing radiance, while ECRO HIGH at a receiver stores only events ≥ 3 (worklog claim).
  - No historical fixture covers absorption, interior media, several dielectric objects or non-Lambertian receivers at pre-image hits.

**The missing physical path mechanism, as WL128 uses it.** In the native ECRO estimand (pt86 rules; `render_b` on the
WL128 fixtures) a dielectric object is an occluder: NEE through it is blocked, a transmission ends the path and emitter
hits are not counted. So no light → optical object → receiver path family exists in native LOW or HIGH, whatever the
number of internal reflections. WL128 supplies exactly this disjoint family — light → optical-domain excursion (external
reflection, or entry, k internal reflections and exit) → Lambert room receiver — as a separately owned optical component,
and leaves the native estimand unchanged.

## 2026-12-13 KST · Design, development and pre-freeze review

### Implemented contract

The contract is written out in `docs/plans/INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md` §2–§7; the frozen numbers are in
`experiments/ecro_opt128/protocol/protocol128.json`. In short:

- **Optical domain.** A convex dielectric object in object-local coordinates (planes and balls; face = constraint;
  local normal at the hit point), interior glass η 1.5 with optional Beer absorption, smooth (Fresnel / Snell / TIR) or
  rough (GGX α, VNDF splitting estimator) interfaces, placed by a rigid transform. The domain identity hash excludes the
  placement.
- **Fixtures.** SLAB (D01 slab, yawed), PRISM (new right isosceles prism, tinted σ_a (0.4, 1.2, 3.0) m⁻¹, TIR at the
  hypotenuse for the fixed light), SPH (D01 sphere), RSPH (D01 rough sphere, α 0.10). Room, camera and light geometry are
  the D01 room, imported unchanged through `ecro_rc121/geom121.py`.
- **Exact oracle B0.** Per light atom every exit branch: external reflection R (b = 0) and T Rᵏ T (b = 1 + k, k ≤ 63),
  with an exit / trapped / absorbed / masked ledger closed to 1e-9; flown exactly to the room receivers (5 faces,
  0.78 cm bins). Families R, TT, TRT, TRkT plus a TIR tag.
- **Learned response C3.** One MLP per fixture and training run (4 × 384, SiLU, Fourier features) maps an exterior
  incident boundary atom (object-local point, normal, incident and refracted direction) to KB = 24 transmitted branches,
  each with exit point (snapped to the boundary), exit direction and RGB throughput; position / angular spreads for the
  rough sphere. External reflection is analytic. Training uses only object-local exact-physics targets (area-uniform
  boundary points, cosine directions): no light and no scene, so the fixed light and the three held lights are all held
  source configurations. Linear in source flux by construction; parameters frozen after training.
- **Arms** (all on the same light atoms and receivers): B0 oracle; C0 oracle truncated to the 24 learned branches
  (physical capacity of C3, paired with B0's random stream); B0a / B0af oracle fed by the H2 source state SRC (7 × 3) or
  the finer SRCF (7 × 7); B2 / B2f explicit two-sided composition through an interior lattice state (INT 3 × 7 / INTF
  5 × 11) with exact object-local chords, Neumann orders to a 1e-6 remainder or 64 orders; B3 / B3f ordinary compiled
  response (exact exits projected onto the OUT 3 × 7 / OUTF 5 × 11 outgoing state); B4 / B4f correspondence-aware
  physical table (exact branches at SRC / SRCF lattice nodes, interpolated within the nearest node's exit face);
  C1 scalar (patch, bin) → (patch, bin) table; C4 / C4a reflection + direct transmission only (correspondence-only
  control); C3 learned (exact atoms; primary learned arm); C3a / C3af learned fed by SRC / SRCF; C2a / C2af the same,
  output projected onto OUT (ordinary learned functional response); C3h exact TT + learned k ≥ 1 (hybrid diagnostic).
  B1 (native) carries no optical family by construction; its rendered counterpart is the native image N of Stage D.
- **Ownership in rendering.** frame(arm) = N + OPT(arm), where N is the native ECRO estimand (`tracer_d01.render_b`,
  pt86 rules) and OPT is the arm's receiver maps read out at camera vertex x1 (OPT1) and at a cosine-sampled second
  receiver x2 (OPT2). The reference Q is Mitsuba 3.5.1 `path` (volpath for the tinted prism), max depth 64, no Russian
  roulette. Paths outside the evaluated scope (room light entering the domain, optical transport after ≥ 2 diffuse
  bounces, the camera-seen domain surface) stay in the residual Q − N − OPT(B0), which must be non-negative within noise.
  Event labels are reported under R0 (every interface interaction is an event) and R1 (one excursion is one event); no
  physical path is collapsed.
- **Rigid edit (Stage E).** PRISM: yaw 25° + translation (0.35, 0, −0.25) m; SPH and RSPH: D01 moved placement. Reused
  unchanged: domain identity, learned parameters (checkpoint and parameter hashes checked before and after), the C1
  table (sha checked). Updated: world/local mapping, the light atoms, external flight. Stale control: the before-edit
  receiver maps left in place.

### Stages, gates and verdict mapping (frozen)

- **Stage A** (gate G_A): all analytic tests (Fresnel, slab closed form, sphere Debye, prism TIR, closure,
  reciprocity, GGX passivity / smooth limit, ports, lattices, rigid invariance, null optics) and, per fixture, oracle vs
  an independent Mitsuba light tracer (2²⁶ photons each): |flux| ≤ 0.5 %, family ≤ 1 %, bias 3.125 cm ≤ 0.02,
  bias 25 cm ≤ 0.01, closure ≤ 1e-9. A failure stops the chain.
- **Stage B** (gate G_B, per fixture; 2²² atoms per half, two halves): fixed light FIX, held lights H1–H3 (seed
  1280101) and the beam pair. Pass at the four lights = the B2 and B2f composition ledgers close (input = exit +
  absorbed + masked + lost + truncated within 1e-9 of the channel-summed input; the trapped remainder at 64 orders is
  reported), and C0 flux within 1 % and bias 3.125 cm ≤ 0.01. B2f agreement with the oracle (flux within 1 %, families
  with share ≥ 5 % within 5 %) and the lattice-composition spatial fidelity are reported and feed V2 / V4 / V5; they do
  not gate the learned stage (see development).
- **Stage C** (gate G_C, per fixture; seeds 12801 / 12802; 100,000 steps): validity (held validation branches with mean
  throughput ≥ 0.02: mean throughput within 5 %, throughput-weighted position spread ratio in [0.8, 1.25], exit-face agreement ≥ 0.95 for
  k ≤ 1, rough spread ratios in [0.8, 1.25], linear-source contract) and accuracy (C3 flux within 3 % and bias 3.125 cm
  ≤ 0.10 at the four lights), both seeds. Scoped comparisons (beyond C4, ordinary vs correspondence-aware, scalar vs
  functional, seed spread) are verdict inputs.
- **Stage D** (gate G_D, per fixture with G_C; views V0 / V1, 512², Q 2 × 4096 spp, N 2 × 1024 spp): ROI = pure
  receiver pixels away from the emitter where the oracle optical component is ≥ 10 % of N + OPT(B0); recovery
  R = (b_N − b_arm) / (b_N − b_B0) on the 4 × 4-pooled ROI. Pass = R ≥ 0.8 for C3 on every qualified view (≥ 500 ROI
  pixels) and seed, and the ownership check on every view.
- **Stage E** (gate G_E, per edit; requires G_C and G_D of the unmoved fixture): frozen hashes, unchanged domain identity
  and C1 table, C3 changed-region error ≤ 0.5 × the stale oracle's, and T1 bias 3.125 cm ≤ 1.5 × max(T0 bias, 0.02); the
  moved scene is then rendered as in Stage D, including the stale arms.
- **Verdicts.** V1–V13 and the central verdict are computed mechanically by `verdict128.py` from the stage JSON files,
  using the rules in `protocol128.json` `verdict_rules` (frozen together).

### Development findings that shaped the design (before freeze)

Development runs used the dev lights only (`OPT128_DEV=1`, dev protocol `results/opt128/dev/protocol128_dev.json`:
2²⁰ atoms per half, 3,000 training steps, Stage D 128² with one view). Their numbers are calibration, not evidence, and
are not reported as results. The decisions they caused are listed here so they can be checked against the freeze.

- **G_B redefined.** The first draft gated the spatial bias of the lattice composition B2. On SLAB, B2f keeps energy
  and families (flux −0.3 %, TRkT −8.8 % at a 2.6 % share) but spreads caustics over lattice cells (bias 3.125 cm
  0.4–0.7). The second draft gated B2f energy / family agreement with the oracle, plus the physical capacity C0 of the
  learned output contract. Dev pipeline 4 then stopped PRISM at one held light (H1). There B2f gave flux +2.1 % and moved
  flux from TRT to TT (TT +26 %, TRT −20 %), while FIX, H2 and H3 agreed within 0.8 % / 3.6 %. The pattern fits the
  lattice state resampling a direction within its angular bin across the prism's TIR critical angle. That is a
  representation limit of the explicit composition, not an accounting error, and the learned response never uses the
  lattice composition. The final gate is therefore:
  - the composition's own energy ledger, added for this purpose: input = exit + absorbed + masked + lost + truncated.
    It closes to 1e-16 on the channel sum on PRISM, SLAB and RSPH. The resampling draws by channel-summed flux, so
    single channels close only in expectation, at 1e-4 on the tinted prism;
  - the C0 capacity.

  B2f agreement with the oracle moved unchanged into the V2 rule, and its spatial fidelity is a V4 / V5 input.
- **KB 8 → 24.** With 8 learned branches, 3.3 % (SLAB) and 3 % (RSPH) of the training-distribution flux lay beyond the
  last branch, which used up the 3 % flux tolerance of G_C. With KB = 24 it is 0.20 % (SLAB), 0.19 % (RSPH) and ≤ 0.16 % (PRISM, SPH).
- **SRCF arms added.** The H2 source state SRC (7 × 3) loses about 0.6 relative L1 on the SPH caustic. A finer source
  SRCF (7 × 7; arms B0af / C3af / C2af) separates the source-resolution question from the learned response. The primary
  learned arm stays C3 (fed by exact atoms).
- **C0 paired with B0.** For RSPH, C0 first drew its own rough-interface samples. Its bias against B0 was then
  dominated by sampling noise (0.018 at H3 > 0.01). C0 now replays B0's random stream. Branches are drawn in order, so
  C0 differs from B0 only by the truncated branches: dev RSPH C0 bias ≈ 0.001 at all four lights, and C0 − B0 L1
  equals |flux_rel| (0.0018).
- **Bugs fixed during development:**
  - camera rays that started outside the room;
  - degenerate face-edge nodes in the correspondence table (−8 % flux);
  - B4f never dispatched;
  - the sphere beam pair not lying in the same source cell;
  - a Mitsuba seed overflow;
  - VRAM thrashing in the 1,024-spp single-pass reference (now chunked by 128 spp).
- **Throughput (no semantic change).** `geom121` (imported for the D01 room) turns on
  `torch.use_deterministic_algorithms(True)`. That makes every `index_add` / `index_put` a sort-based kernel, which took
  48 % of CUDA time. `optics128` turns it off again. Accumulation order then varies at the 1e-16 relative level, so
  repeated runs agree to float64 round-off rather than bit for bit. Batched float64 `x @ M` products of 3-vectors were
  replaced by elementwise `vdot` / `mat3`. SLAB B0 + B3f went from 28.6 s to 7.5 s per 2¹⁸ atoms, and training from 83
  to 7.9 ms per step. All 85 Stage A tests still pass.
- **GPU memory (no semantic change).** In dev pipeline 3, RSPH Stage BC peaked at 18.6 GB, above the 16 GB of the RTX 5080.
  On Windows the excess spills into shared system memory. The projected learned arms C2a / C2af took ~40 s per config,
  against ~10 s for C3a. The cause was the 16-point lattice splat of the rough exits (M = 8 footprint samples per
  branch): 3.8 GiB per 2¹⁸ atoms. Two changes:
  - `encode` now splats in chunks of 2¹⁹ rows. The result is identical to round-off (relative 3e-15 on 2²¹ rows).
  - The evaluation batch is 2¹⁸ atoms instead of 2²⁰. This changes only how the random stream is partitioned.

  With both changes, every arm stays below 2.1 GiB per batch.

  Measured on the free GPU at the dev size (2²⁰ atoms per half), the SLAB Stage C arms of one config take about 50 s
  in total. Before the fix, inside the chain, they took 660 s. Dev pipeline 3 was stopped in SLAB Stage C (16:02 KST)
  and restarted as dev pipeline 4 with the corrected code.
- **Non-collapse statistic.** The validity check compares the spread of predicted and target exit positions. It was
  first computed without weights over every validation sample, including samples where the branch carries no flux. The
  loss weights positions by throughput, so predictions at those samples are unconstrained. On dev SLAB this doubled the
  predicted spread even for the best-fitted branch (0.28 vs 0.145 for TT). The spread is now throughput-weighted, like the
  position and angle errors next to it. Changed before the freeze, on dev data only.
- **Stage A family tolerance vs photon count.** An early dev Stage A (2²² photons) failed SLAB on the TRT family
  (−1.56 % against the 1 % tolerance). Re-run with the current code, two Mitsuba seeds give −1.56 % and −0.03 %. The
  seed-to-seed difference is 1.5 %, so that miss is photon noise. The primary Stage A uses 2²⁶ photons, 16× more. The
  tolerance was not changed.
- **Clean exit.** Mitsuba / Dr.Jit 3.5 segfaults in `jit_shutdown()` (rc 139) after a Stage D process has written all of
  its outputs. The stage driver now flushes its output and leaves with `os._exit`, so the exit code reports the stage
  outcome.
- **Render pass size.** At 512² one 128-spp Mitsuba wavefront pass (the 256² setting) filled the 16 GB card (15.7 GB)
  and did not finish a 256-spp test frame in 10 min. Q and N passes now keep a constant path count per pass (128 / 64 spp
  at 256², 32 / 16 spp at 512²). Pass splitting changes only the seed partition. Measured at 512²: Q 9.8 s per 128 spp
  for PRISM (volpath) and 1.0 s for SPH; N 0.9 s per 64 spp.
- **Full-scale training unit.** Dev lights only, one run per fixture, the primary Stage C budget (100,000 steps; 2²²
  smooth / 2²⁰ rough training atoms), 2²⁰ evaluation atoms per half. Training took 7.4 / 7.9 / 7.4 min (PRISM / RSPH /
  SLAB), peak 8.2 GB. Validity passed on all three. C3 bias 3.125 cm at FIX / H1–H3:
  - PRISM 0.06–0.07, flux within 0.04 %;
  - SLAB 0.02–0.03, flux −0.3 to −0.4 %;
  - RSPH 0.091 / 0.095 / 0.091 / 0.096 at H1–H3 and 0.104 at FIX, flux within 0.25 %. This sits at the 0.10 accuracy
    tolerance.

  The tolerance was not changed: whether RSPH passes G_C is an outcome of the primary run.
- **Interruption.** The PC rebooted at 14:56 KST, not by this session, while dev pipeline 2 was in SLAB Stage C. Dev
  pipeline 3 was restarted with the current code.

### Verification before the primary run and freeze

- Stage A tests: 85 / 85 pass with the final code (19.5 s).
- Dev pipelines 4 and 5 (`results/opt128/dev/pipeline4`, `pipeline5`) ran every stage end to end on the current code
  path: B → C → D → E → moved D for PRISM and SPH; B → C → D for SLAB and RSPH; E and moved D for RSPH. Dev numbers are
  not evidence.
- The verdict and reviewer-package scripts were run on the dev outputs. An absent stage file is labelled INCONCLUSIVE,
  never negative. The package renders all figures (35-page PDF); the ROI outline orientation and a legend overlap were
  fixed.
- Estimated primary duration on the RTX 5080:
  - Stage A: about 12 min;
  - Stage BC: about 4 h (Stage B about 70 min, training 8 × 7.5 min, learned-arm evaluation about 100 min);
  - Stage D with the moved scenes: about 1 h (the PRISM volpath reference about 11 min per view);
  - Stage E: about 10 min.

  About 5.5 h in total.
- After `chain DONE` the chain runs `verdict128.py` and `package128.py` itself, so the evidence is complete even
  without this session.


## 2026-12-13 KST · Amendment 1: execution fix before any primary evidence

Freeze commit `51c2f049`. The first primary start (17:48:08 KST) stopped after 6 s, inside the Stage A analytic tests,
before any test result or oracle / Mitsuba comparison was written. `t_lattice` → `ports128.sample_cells` →
`Lattice.density` gathered the full `[n, per, C]` node block for up to 2²³ samples, an 18.8 GiB allocation. The stage
process caps torch at 85 % of the card (`common128.GPU_MEM_FRACTION`, added during development to prevent the shared
memory spill), so the allocation raised `OutOfMemoryError`. The stand-alone test runs had no cap and passed by spilling
into shared memory.

Fix: `Lattice.density` gathers only the 16 stencil nodes of each sample. The arithmetic is identical: the three
`lattice_resample_mass` test values agree with the earlier runs to every printed digit (3.006e-3, 3.497e-4, 7.949e-3).
All 85 tests pass under the stage's memory cap, with a peak of 1.2 GB. No protocol value, gate, verdict rule, fixture,
seed or arm changed. The protocol file is unchanged, so its sha256 matches the freeze. `sample_cells` is used only by
this test. The outputs of the stopped start are kept in `results/opt128/attempt0_stageA_oom/`. The chain was restarted
from Stage A.


## 2026-12-13 KST · Primary run (protocol `opt128_v1`, frozen; local RTX 5080)

Execution facts:

- Code: freeze commit `51c2f049` plus Amendment 1 `de2c46ad` (run head `de2c46ad`). Protocol sha256
  `93c614c5e0d806c89c7b9ee83f503979518e7a89bfb241e639e69c2712b1ba6c`, unchanged since the freeze.
- Chain: `experiments/ecro_opt128/run128.sh`, started 17:49:41 KST, `chain DONE` 22:13:13 KST (4 h 24 min). It was
  launched detached and wrote `results/opt128/verdicts.json` and `evaluation/128/` itself.
- Run root: `results/opt128/` (`stageA`, `stageBC/<fixture>`, `stageD/<fixture>[_moved]`, `stageE/<fixture>_moved`,
  `logs/`, `chain.status`).
- Seeds 12801 and 12802. Lights FIX / H1 / H2 / H3, two views per fixture. Nothing was tuned after a result.
- Stage return codes:

  | Stage | rc = 0 | rc = 3 |
  |---|---|---|
  | A | all fixtures | — |
  | BC | SLAB, SPH, RSPH | PRISM (G_C) |
  | D | SLAB, SPH, RSPH, SPH_moved, RSPH_moved | PRISM (no learned arm qualified) |
  | E | SPH, RSPH | PRISM (prerequisites) |

### Gates

- **G_A: pass.** 85 / 85 analytic tests pass. On all four fixtures the oracle agrees with the Mitsuba light tracer:
  flux within 0.06 %, families within 0.21 %.
- **G_B: pass on every fixture.**
  - The B2 / B2f ledgers close on the channel sum to ≤ 2.4e-16.
  - The truncated share is ≤ 0.29 % (SLAB, SPH) and ≤ 6e-6 (PRISM, RSPH).
  - C0 capacity holds.
  - B2f-vs-oracle agreement (descriptive, feeds V2) fails only on PRISM at FIX and H1:
    - TRT −21.1 % at FIX and +19.0 % at H1;
    - TRkT +10.3 % at FIX.
- **G_C**, both seeds; C3 bias_3.125 per light (FIX / H1 / H2 / H3):

  | Fixture | Result | C3 bias_3.125 | Flux |
  |---|---|---|---|
  | SLAB | pass | 0.021–0.045 | within 0.4 % |
  | SPH | pass | 0.001 | within 1e-4 |
  | RSPH | pass | 0.072–0.095 | within 0.4 % |
  | PRISM | **fail on validity** (accuracy passes) | 0.054–0.093 | within 0.08 % |

  - On PRISM every other validity item passes: tau within 0.4 %, std ratio ≈ 1.0, face agreement 0.966–0.993 for
    k = 0–3. The failing item is the learned contract's superposition: 4.38e-5 (seed 12801) and 3.66e-5 (seed 12802),
    against the frozen ≤ 1e-9.
  - Consequence under the frozen rules: no PRISM learned arm is rendered in Stage D, and E PRISM is not run.
- **G_D**, primary learned arm C3, both seeds, both views; qualified ROI ≥ 3,425 px everywhere:

  | Fixture | Result | C3 R |
  |---|---|---|
  | SLAB | pass | 0.9999–1.001 |
  | SPH | pass | 1.000 |
  | RSPH | pass | 1.004–1.007 |
  | PRISM | fail (no qualified learned arm) | — |

  PRISM physical arms (descriptive):

  | Arm | R |
  |---|---|
  | B0af | 0.90–0.94 |
  | B3f | 0.91 |
  | B4f | 0.89–0.93 |
  | B2f | 0.86–0.90 |
  | B0a | 0.68–0.73 |
  | C1 | 0.38–0.41 |
  | C4a | 0.24–0.30 |

  The PRISM Q reference took about 630 s per view.
- **G_E: pass on SPH and RSPH; PRISM not run (prerequisites).**
  - Checkpoint sha256, parameter hash, domain identity and the C1 table are unchanged before, during and after the edit.
  - The rigid edit moves the object by (−0.45, 0, +0.25) m. It changes 61 / 88 receiver cells, and the stale oracle's
    changed-region rel L1 is 2.57 / 2.50.
  - Moved-scene Stage D, C3 R and the stale control of the same seed:

    | Fixture | C3 R | Stale R |
    |---|---|---|
    | SPH | 1.000 | 0.020 |
    | RSPH | 1.005–1.012 | 0.014 |

### Scoped verdicts (frozen rules, `results/opt128/verdicts.json`)

| Item | Label | Measured basis |
|---|---|---|
| V1 two-sided boundary contract | SUPPORTED | 85 / 85 tests; G_A on all four fixtures |
| V2 object-local internal geometry coupling | CONDITIONALLY_SUPPORTED | 12 rigid tests pass; ledgers close on all four; B2f agrees with the oracle on 3 / 4 fixtures (PRISM fails at FIX, H1) |
| V3 cross-boundary correspondence | NOT_SUPPORTED | (a) SLAB held branch 2: face agreement 0.936 / 0.939 < 0.95 (position 0.79 / 0.82 cm, angle 1.10 / 1.15° pass); PRISM and SPH pass. (b) receiver placement: SPH passes; SLAB H1 TRkT displacement 8.7–9.3 cm, spread 0.64–0.65; PRISM FIX TRkT 2.2–2.5 cm; RSPH TRT 6.2–9.9 cm, TRkT 2.0–4.0 cm (spread 0.96–1.04) |
| V4 repeated internal interaction composition | NOT_SUPPORTED | qualifying: PRISM (TRT + TRkT 75 % at FIX), RSPH (14 %). PRISM: B2f fails (above); C3 family flux within 0.8 % but TRkT family bias_3.125 0.13–0.26 > 0.15. RSPH: B2f passes (≤ 0.7 %); C3 TRT family bias_3.125 0.32–0.33, TRkT 0.20–0.22 > 0.15 |
| V5 effective compiled response | SUPPORTED | C3 (both seeds) bias_3.125 ≤ 0.10 and ≤ B2f at every light on every fixture; B4f misses on all smooth fixtures |
| V6 H2 compatibility | NOT_SUPPORTED | (a) learned excess over the same-interface physical capacity ≤ 0.10 on every G_C fixture; (b) SRC 7×3 interface fails everywhere (B0a bias_3.125 0.15–0.87); SRCF 7×7 passes only on SLAB (0.03–0.09); SPH 0.30–0.41, RSPH 0.20–0.27, PRISM 0.05–0.43 |
| V7 ordinary vs correspondence | CONDITIONALLY_SUPPORTED | correspondence-aware lower in 48 / 60 comparisons: learned C2/C3 pairs on SPH, RSPH and SLAB 7×7 all lower; SLAB 7×3 4 / 8; physical B3f vs B4f lower on SPH 4 / 4, but 0 / 4 on SLAB and PRISM |
| V8 actual learned response | NOT_SUPPORTED | G_C fails on PRISM; RSPH seed 12801 misses beyond_C4 at H2 (C3 flux −0.39 % vs the required ≤ |C4| / 3 = 0.30 %; bias_3.125 0.088 vs 0.5 × C4 0.437 passes); SLAB and SPH pass |
| V9 event ownership | SUPPORTED | null-optics tests, ledger closure, ownership check on all 12 rendered views |
| V10 rendered optical contribution | SUPPORTED | G_D on every G_C fixture (SLAB, SPH, RSPH); PRISM NOT_TESTED |
| V11 whole-frame utility | INCONCLUSIVE | the receiver-region difference native − B0 is ≤ 2 noise on all 12 entries (R_recv 0.993–1.000, not resolvable) |
| V12 rigid-motion reuse | CONDITIONALLY_SUPPORTED | G_E pass on SPH and RSPH; PRISM not run |
| V13 intrinsic response economics | SUPPORTED | learned 2.29–2.37 MB vs B4f 2.0–5.5 GB; C3 config evaluation 7.4 s vs B0 14.2 s (SLAB FIX); training 7.4–9.6 min per seed; timings taken inside the chain on a possibly shared GPU (context, not an uncontended benchmark) |
| **central** | **NOT_SUPPORTED** | rule: V8 NOT_SUPPORTED on a qualified workload; physical-only partial evidence flag true (V2, V5) |

### Post hoc diagnostic: the PRISM superposition value (labelled; not evidence for a gate change)

Scripts: `experiments/ecro_opt128/posthoc/sup_diag*.py`; outputs: `results/opt128/posthoc_prism_superposition/`, run after G_C was recorded, with the frozen
checkpoints.

- PRISM has 53,241 lit atoms at the contract light. The contract compares the full batch with two halves of 26,620 /
  26,621 rows.
- With identical inputs, the network output differs between those batch sizes by up to 4.6e-5 in `w`, 3.8e-6 in `p`
  and 3.8e-6 in `tau`. The features and the first Linear layer are bit-identical; the difference first appears in the
  later 384 × 384 layers.
- A rerun of the same batch shape is bit-identical, as is base vs base (3.8e-17).
- 99 % of the map difference lies in family TRT, where small direction changes move flux across bins.
- Control: the same frozen network evaluated in zero-padded fixed 4,096-row blocks, so that every row passes through
  the same GEMM shape. The contract then gives superposition 6.5e-17 / 7.0e-17 and homogeneity 3.8e-17 / 4.5e-17.
- SLAB at the same light is bit-identical between batch sizes (superposition 4e-17), and SPH gives 1.7e-16.
- Interpretation:
  - The measured superposition defect is float32 kernel selection by row count, not a non-linearity of the learned
    response in the source flux.
  - The frozen test confounds the two, and its 1e-9 threshold presumed bit-identical evaluation across batch shapes.
- The frozen G_C outcome and every verdict depending on it stand. No amendment was made. Re-evaluating PRISM under a
  shape-invariant contract would be a protocol change and is the owner's decision.

### Open questions (facts, no direction)

- Whether the PRISM learned arms would pass G_D and G_E is unmeasured; they were not rendered under the frozen rules.
- The PRISM lattice composition (B2f) misses the oracle at FIX and H1. This is the TIR critical-angle resampling effect
  recorded in development; it was not attributed further.
- The C3 family-level spatial error (TRT / TRkT bias_3.125 0.13–0.33 on PRISM and RSPH) coexists with total
  bias_3.125 ≤ 0.10 and rendered R ≈ 1.0. Which share of the rendered ROI the failing families carry was not isolated.
- The receiver-region (whole-frame) effect is below 2 noise in every view (V11); a resolvable test was not designed.

### Reproducibility and reviewer package

- Commits: freeze `51c2f049`, Amendment 1 `de2c46ad`; this close-out commit adds results documents only.
- Command:

  ```
  PowerShell Start-Process -WindowStyle Hidden 'C:\Program Files\Git\bin\bash.exe' experiments/ecro_opt128/run128.sh
  ```

  The script uses `external/8dna26/.venv-cu128` (torch 2.8.0+cu128, CUDA 12.8, mitsuba 3.5.1). It runs stages A, BC,
  D and E, then `verdict128.py` and `package128.py`.
- Checkpoints: `results/opt128/stageBC/<fixture>/C3_seed{12801,12802}.pt`. The sha256 values are in each
  `stageBC.json`.
- Reviewer package: `evaluation/128/` contains `index.html`, a 63-page `index.pdf` with one figure per page, and
  `manifest.json` with sha256 hashes. One absolute error scale is used, M = 60 W m⁻² sr⁻¹ (log on [M·1e-5, M]). The
  package was generated by the frozen `package128.py` inside the chain; the post hoc diagnostic above is not part of
  it.
- Raw data stays local in `results/opt128/` (gitignored).

Nothing is adopted or merged, and no successor is authorised.
