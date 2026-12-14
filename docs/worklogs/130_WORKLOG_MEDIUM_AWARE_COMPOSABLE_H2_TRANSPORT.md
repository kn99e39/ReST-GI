# Worklog — WL130 Medium-aware Composable H2 Transport (2026-12-14)

## 2026-12-14 KST · Scope and classification

The owner pasted a brief titled "ReST-GI — WL129 Medium-aware Composable H2 Transport — Unified Functional Response for
Exterior and Interior Propagation". The owner numbered it 130 (「이거 130으로 진행하렴」), because 129 is already the
adaptive-patch-fitting batch. It is a regular numbered batch: it tests a new architecture hypothesis, not a closing step
for WL128's evidence gap.

**Hypothesis.** The WL126D H2–ECRO functional response and its geometry coupling can be generalized into one common
composable architecture. That architecture would carry learned exterior and interior optical transport, including
repeated internal reflection, without an object-level compiled optical MLP.

**Owner-approved design direction (recorded as given).** "Extend the existing H2–ECRO functional response and geometry
coupling to support internal optical transport. Do not select an independent object-level optical MLP as the primary
development architecture."

**Setup.**
- Branch `ecro_lr3_adapter`; base `cb933bb0`.
- Code: `experiments/ecro_mch130/`. WL128 modules are imported unchanged from `experiments/ecro_opt128/`. The WL126D modules
  are imported unchanged for the opaque regression.
- Raw results: `results/mch130/` (gitignored). Reviewer material: `evaluation/130/`.
- Placement: the owner's local RTX 5080, for both development and primary runs (owner choice "로컬 5080", 2026-12-14).

**Preserved.** WL126D and WL128 implementations, protocols, checkpoints and verdicts are preserved. WL128 stays at central
NOT_SUPPORTED, and its C3 result stays as historical evidence and as a comparison arm.

**Tracks kept separate.**
- H2 functional transport.
- Unified internal optical transport (this batch).
- Production external geometry coupling.
- Mesh-space partitioning.
- Scene-wide coverage and transfer.
- Representation/runtime economics.
- Denoiser requalification.

**Out of scope.**
- BMW27 Glass. It stays a downstream validation objective; its training is not authorised.
- Relation-budget, patch or Q/P changes.
- Compression or runtime work.
- The denoiser, H1/FSR9 and participating media.
- Adoption or merge.

## 2026-12-14 KST · Design and development (before freeze)

### Reuse inventory

**From WL126D**
- The H2 functional-state abstraction: source → response → outgoing → coupling → incident.
- The opaque Sender, wrapped behind the common response interface (`opaque130.OpaqueK`).
- The receiver projection, used unchanged for the opaque regression.

**From WL128**
- Fixtures and convex domain geometry: SLAB, PRISM, SPH, RSPH.
- Exact Fresnel/Snell/TIR and GGX-VNDF physics.
- Port frames and lattices.
- Exact receiver flight, family tagging and metrics.
- Rendering readout and Mitsuba references.
- The C1 scalar table and the C3 checkpoints, used as comparison arms.

**New in WL130**
- One boundary-response interface for every arm.
- Medium-aware boundary addressing.
- A learned interface response that is used inside an actual repeated composition.
- Internal chord coupling as a geometry-only operator.
- An order-separated composer with a ledger.
- The BOUNCE family: source → opaque → dielectric → receivers.

### Implemented contract

**Response interface.** Every boundary response implements `interact(d, n_out, inside, gen) -> (w_r, wt_r, w_t, wt_t, tir)`
(`response130.py`):
- **PhysK**: exact WL128 physics (control C0 = B4).
- **LearnK** (C2):
  - one material network per material (SMOOTH is shared by SLAB, PRISM and SPH; ROUGH serves RSPH);
  - 21 features: incidence cosine, side, cos_t, TIR flag, sin θ, Fourier octaves;
  - MLP 3 × 64 with SiLU;
  - passive by construction (total + split logits); under smooth TIR the transmitted share is forced to 0;
  - rough branches sample an elliptical bivariate Student-t facet-slope lobe, with mirror/Snell about the sampled facet
    as the known kinematic prior;
  - evaluation is batch-invariant over fixed 4,096-row blocks, which removes WL128's float32 batch-shape effect.
- **PriorK** (C4): a structural-prior control with constant τ_R = F0 (1 under TIR) and a singular lobe.
- **OpaqueK**: the WL126D sender.

**Medium-aware state.** A state is z = (boundary, side, medium, x, ω). Its representation depends on the boundary's
response type:
- **Dielectric (singular-response) ports** carry the concentrated atom state for every incident field: emitter light,
  gathered opaque room light, and all dielectric outputs. Each atom has exactly one continuation per order, so the support
  does not grow.
- **Opaque ports** carry H2 moments. The room's outgoing state is the scalar H2 cell state (Lambert radiance per
  3.125 cm cell, `couple130.RoomState`).
- **The gather coupling** converts the opaque state into dielectric incident atoms.

**Coupling.**
- C_int: an analytic convex chord with Beer attenuation. It is geometry-only, object-local and rigid-invariant.
- C_ext: exact flight to the room receivers.
- No complete optical path is hidden in coupling. Every boundary event goes through the response interface.

**Composition** (`compose130.py`).
- Orders are separated up to 64 and reported in nine groups: R, k = 0..6, ≥ 7.
- Per-order outputs: receiver order maps at 3.125 cm, and a histogram of the exterior exit (patch, bin).
- A ledger tracks input = Σ exit + absorbed + masked + lost + trapped.

**Arms**

| Arm | What it is |
|---|---|
| B0 | WL128 oracle (per-hit exact BOUNCE irradiance) |
| B1 | Zero (native ECRO has no dielectric path) |
| B2 | WL128 explicit lattice composition (OUTF) |
| B3 | Existing H2 moment state SRC 7×3 → OUT 3×7 |
| B4d | Fine moments SRCF 7×7 → OUTF 5×11 |
| B4 | Selected state with PhysK (= C0) |
| B4m | Selected state, but with the gathered component projected onto SRC moments |
| C1 | WL128 scalar table |
| C2 | Learned response on the B4 contract, two seeds |
| C3 | WL128 historical learned response, two seeds |
| C4 | Prior control |

**Linearity procedure.** It was declared in `tests130.py` before any primary evidence. It separates four things:
- mathematical source-linearity on fixed streams (float64, rtol 1e-12);
- float32 network batch-shape effects (isolated by fixed-block evaluation and reported as a diagnostic);
- stochastic variation (halves noise);
- receiver accumulation order (1e-12).

### Development findings that shaped the design (non-evidence; development lights 1280001, reduced counts)

These are labelled **development** results. They are calibration only, not primary evidence.

**1. Source information (witnesses, near-critical PRISM and SPH).**
- **PRISM, angular resolution.** The angular witness loss is 0.45 / 0.35 / 0.24 / 0.17 at 3 / 7 / 11 / 15 angular nodes.
- **SPH, spatial resolution.** The spatial witness loss is 0.18–0.22 / 0.08 / 0.05 at 7 / 13 / 17 nodes.
- **Lumped decoding.** It roughly doubles the witness loss.
- **Conclusion.** Finer moments reduce the concentrated-field loss slowly. They do not remove it.

**2. Moment-only composition.** At 2^19 atoms per half under the development light (bias_3.125 vs B0):

| Fixture | B3 | B4d | B2 |
|---|---|---|---|
| SLAB | 0.21 | 0.105 | 0.077 |
| PRISM | 0.44 | 0.23 | 0.18 |
| SPH | 1.10 | 0.89 | 0.61 |
| RSPH | 0.94 | 0.69 | 0.44 |

The B3 per-order receiver error grows with order (PRISM 0.40 → 1.5).

**3. Distributed light also needs the atom state at dielectric ports.**
- When the gathered BOUNCE field was projected onto SRC moments, B4m on PRISM reached bias_3.125 0.054, while direct atoms
  were exact.
- The reason: a smooth dielectric maps incident angle onto receiver position. A distributed field arriving from a few
  bright room regions is therefore still angularly concentrated at the port.
- This fixed the state rule above. B4m stays as the control.

**4. Selected state with physical response.**
- B4 = B0 exactly (bias 0, exit state 0) on all four fixtures, for both the light and the BOUNCE source.
- BOUNCE flux differs from B0 by 0.3–1.0 %. This is the opaque cell-state discretization.
- Ledger closure is ~1e-16.

**5. Learned interface (6,000 steps).**
- **Smooth interface MAE:** about 8e-4 for K_ee / K_ie and about 2–3e-4 for K_ii / K_ei.
  - Near-critical MAE is 9e-4; the C4 prior gives 0.19 there.
  - Passivity holds and TIR transmission is zero.
- **Rough interface:**
  - K_ee MAE is 2.9e-3. The development target noise is comparable at M = 1,024.
  - Lobe q50 MAE is 0.4° (target 8.4°) and q90 MAE is 2.3° (target 23.7°).
  - The first lobe was a Gaussian in gnomonic coordinates; it gave RSPH C2 bias_3.125 0.176. The Student-t facet-slope
    lobe replaced it and gave 0.031.

**6. Repeated learned composition (development light; C2 is one development seed, C3 is WL128 seed 12801).**

| Fixture | C2 | C3 | C4 | C2 per-order flux |
|---|---|---|---|---|
| SLAB | 0.0006 | 0.026 | 0.020 | — |
| PRISM | 0.0009 | 0.070 | 0.079 | within 0.5 % per order group |
| SPH | 0.0006 | 0.0009 | 0.129 | within 1.3 % per order group |
| RSPH | 0.0165 | 0.110 | 0.464 | drifts −10 to −20 % for orders k ≥ 3 (shares 0.7–3 %) |

All values except the last column are bias_3.125.

**7. Opaque regression (WL126D FLOOR group, both arms, both seeds).**
- Wrapped b / y and T given the same state are bitwise identical.
- End-to-end e / T differ by ≤ 4.8e-7 / 5.6e-9. This is the size of WL126D's own same-path rerun spread (non-deterministic
  CUDA sparse products).
- Stored metrics are reproduced within 1.9e-7 relative, and hashes are unchanged.
- Only FLOOR covers the opaque cohort.

**8. Development pipeline pipe1, full chain with development counts.** It surfaced three pre-freeze corrections.
- **BOUNCE gate scale.** At 3.125 cm the BOUNCE comparison of B4 against B0 is precision-limited: two independent
  estimators give halves noise 0.20, against L1 0.20, at 2^19 atoms per half. The noise-corrected bias estimator then
  returned values from 0 to 0.025. At 6.25 cm it still returned 0.036 (L1 0.122, noise 0.117, RSPH). The G_B
  BOUNCE / MIX rule therefore uses flux and bias_25.0, where the moment controls are resolved: BOUNCE bias_25 is
  B2 0.069 and B4m 0.038 against B4 0.0. Finer scales are reported together with their noise.
- **Learned rough exit-transmission defect.** In development, G_T failed for ROUGH on K_ei lobe q50: MAE 9.4° against
  a 14° target. Split by incidence:
  - The error sat in the macro-TIR range (cos_i < 0.745). There transmission comes only from tilted facets, with
    throughput 0.3–5 %.
  - The cause was LearnK. When a sampled facet had facet-level TIR, the transmitted direction fell back to the macro
    Snell direction, which under TIR is the tangent. The learned samples collapsed onto the tangent (q50 0°) and the mean
    direction was off by up to 10°.
  - Correction: a bounded implementation fix. The facet is resampled up to 8 times until it can produce the branch, so
    the branch is conditioned on a valid facet, as in the physical VNDF estimator.
  - Effect on the same network, without retraining: the mean-direction error is ≤ 1.8° at every incidence, and q50
    matches physics except at cos_i 0.05 (τ_T 0.003).
- **Stage C prerequisite.** Stage C now requires G_T only for the fixture's own material, both seeds. Before, a failure of
  the rough material blocked the smooth fixtures, which do not use it.

**9. Development pipeline pipe2: full chain after the corrections; Stage E forced in development only.**
- **Gates.**
  - G_A passes.
  - G_B passes on all four fixtures, including the PRISM near-critical beams TIR_P / TIR_M.
  - G_T passes for both materials and both seeds.
  - G_C passes on SLAB and SPH.
- **PRISM G_C failure.** Seed 13001 at H1, order group k = 3 (share 1.45 %): C2 flux is +6.0 % relative to B4; seed 13002
  gives −2.2 %. The halves noise of that group difference is below 1e-4, so the deviation is systematic. The smooth
  composition does not make random branch choices that differ between arms. A cause near the critical angle is plausible
  but not isolated. The rule was made noise-aware before freeze (tolerance + 2 × halves noise of the group flux difference),
  because the rough compositions do branch stochastically; the PRISM development failure persists under it.
- **RSPH G_C failure.** C2's interior families TRT / TRkT have fam_bias3 0.13–0.15 against the 0.15 rule. WL128 C3 has
  0.30, C4 0.46, and C2 overall bias_3.125 is 0.012–0.037. One configuration per seed crosses 0.15.
- **Thresholds.** Neither threshold was changed after these development results. Both come from WL128 (fam 0.15) or from the
  smooth-interface precision (order flux 0.05).
- **Stage D.** Stage D renders the learned arms where G_C passes. Recovery R is ≈ 1.00 for C2 in both frames on the
  qualified development views (SLAB). At development resolution (128²) the PRISM / SPH / RSPH ROIs are below
  min_roi_px 500. WL128's 512² ROIs are 3,404–16,887 px.
- **Stage E (forced).** It runs for all four edits. The parameters stay frozen (hashes equal) and every item passes.
  SLAB_moved is inside the room.

**10. Tests.** 192 / 192 pass. The rigid exit-state comparison now uses tolerance 1e-12 (float64 accumulation order) instead
of 0, as the declared procedure requires.

**11. Reviewer package and resource accounting.**
- `package130.py` was written by a subagent from the WL128 package template and tested on the development root.
- Pre-freeze follow-ups from that review:
  - Stage E now records the before / after identity of the WL128 C3 checkpoints and the C1 table.
  - B2 is recorded as family-level only; it writes through the WL128 sink and has no per-order record.
  - The resource micro-benchmarks moved out of Stage T into a separate stage R. R runs alone after every other stage, so the
    timings are uncontended.
  - verdict130 flushes stdout before its hard exit.

### Full-scale probe (development lights, primary counts; non-evidence)

`results/mch130/dev/probe/`, local RTX 5080, single process.

**Stage T at primary scale (30,000 steps × 2 seeds × 2 materials):**
- 774 s in total; peak 3.6 GB.
- G_T passes for both materials and both seeds.

**One configuration at 2^22 atoms per half:**

| Config | Arms | Time | Peak | bias_3.125 vs B0 | Per learned arm |
|---|---|---|---|---|---|
| PRISM light | B arms | 149 s | 2.7 GB | B4 0, B3 0.438, B2 0.175 | — |
| PRISM light | C arms | 174 s | — | C2 0.0001 / 0.0001, C3 0.070 / 0.071, C4 0.080 | 36 s |
| PRISM MIX | C arms | 207 s | — | C2 = B4 = 0.0075 (opaque cell state, now resolved) | — |
| RSPH light | C arms | 144 s | — | C2 0.026 / 0.028, C3 0.094 / 0.098, C4 0.46 | 43 s |
| RSPH MIX | C arms | 229 s | — | C2 0.018, C3 0.053 | — |

**GPU use.** Utilization during Stage B / C was 17–32 %, so the stages are host-bound. Peak memory is ≤ 3.6 GB per process.

**Chain.** The primary chain therefore runs these groups as concurrent processes:

[A | T] → [B ×4] → [C ×4] → [D ×4] → [E ×4] → [moved D ×4] → R (alone) → verdict → package

Per-stage seconds recorded inside B–E are contended. Resource accounting uses stage R.

**Estimate.** About 3 h end to end:
- A ‖ T ≈ 40 min
- B ≈ 30 min
- C ≈ 40 min
- D ≈ 10 min
- E ≈ 15 min
- moved-scene D ≈ 30 min (new PRISM_moved / SLAB_moved references)
- the rest ≈ 5 min

### Freeze

The protocol `mch130_v1` (`experiments/ecro_mch130/protocol/protocol130.json`) is frozen together with `stage130.py`,
`verdict130.py` and every module they import, before any primary evidence. Changes made in development before the freeze
(sections 8–11 above):
- BOUNCE G_B scale set to 25 cm.
- Facet resampling in LearnK.
- Per-material Stage C prerequisite.
- Noise-aware per-order flux rule.
- Stage E historical identity record.
- Stage R split out of Stage T.

No threshold was changed after a development failure:
- fam_bias3 0.15 comes from WL128.
- Order flux 0.05 / 0.15 and the remaining thresholds were declared before the development runs.

## 2026-12-14 KST · Amendment 1 — Stage D execution fix (non-scientific)

**What happened.**
- The primary chain (`run130.sh`, launched 03:32 KST on the local RTX 5080) completed Stages A, T, B and C.
- Every gate passed: G_A, G_T, G_B and G_C on all four fixtures. These results are recorded below with the full results; they are not changed by this amendment.
- Stage D started at 07:14 with four concurrent processes.
- By 08:05 (51 min later), no Stage D view had completed, and no Stage D output file had been written. WL128 rendered each Stage D view in about 1.5 min with a single process.

**Two execution defects were found.**

1. **Reference reuse never triggered.**
   - Rule: the frozen protocol (`stageD.reference_reuse`) reuses the WL128 Q / N reference halves wherever the placement, light, view and resolution are identical.
   - Defect: the code compared WL128's JSON-loaded placement (lists) with the in-memory `Placement.ident()` (tuples). The comparison was therefore always false, and the references were being re-rendered.
   - Check: in JSON form the placements are identical for SLAB, PRISM, SPH, RSPH, SPH_moved and RSPH_moved, and all of these WL128 npz files hold Q0, Q1, N0 and N1 at 512².
   - Fix: compare in JSON form (`stage130.py`, one line).

2. **Concurrent rendering stalled.**
   - Observation: four concurrent Mitsuba / Dr.Jit rendering processes made almost no progress. A stack dump showed every process still in its first view's reference or native render after about 50 min.
   - This rendering step had not been run at full scale before the freeze. The development runs rendered at 128 px.

**Action.**
- The agent stopped its own chain and the Stage D processes, by PID. Stages A–C outputs are untouched.
- The continuation chain `run130_a1.sh` reruns Stage D and moved-scene D one fixture at a time.
- Stage E keeps four concurrent processes.
- R, verdict and package follow as in `run130.sh`.

**Scope.**
- No protocol value, gate, threshold, arm, seed or metric was changed.
- No Stage D, E or moved-scene result had been produced or seen before the change.
- The fix makes the execution follow the frozen reuse rule.
- PRISM_moved and SLAB_moved have no WL128 reference. They are rendered here with `seed_q` / `seed_n`, as the protocol states.

Chain log: `results/mch130/chain.log`, which records the stop and the continuation.

## 2026-12-14 KST · Primary results (protocol `mch130_v1` + Amendment 1)

### Execution

| Part | Chain | Time (KST) |
|---|---|---|
| A, T, B, C | `run130.sh`, local RTX 5080 | 03:32–07:14 |
| D, E, moved-scene D, R, verdict, package | `run130_a1.sh` (Amendment 1) | 08:08–08:59 |

- Verdicts were computed by the frozen `verdict130.py`. The protocol sha256 (`11b3260f…`) is unchanged.
- Code head at verdict time: `3abed71b`.
- Peak GPU memory per process: ≤ 3.9 GB (Stage B / C), 5.5 GB (Stage A).
- All reviewer artifacts are in `evaluation/130/`: 47 figures, `index.html`, `index.pdf` (57 pages; every figure page was
  checked to keep its caption) and `manifest.json` with sha256. The error scale is one absolute M = 0.475 W m⁻² sr⁻¹ for
  every error map.

### Gates (all frozen; every gate passed)

| Gate | SLAB | PRISM | SPH | RSPH |
|---|---|---|---|---|
| G_A (tests 192 / 192, opaque regression, BOUNCE reference) | pass | pass | pass | pass |
| G_T (material network used, seeds 13001 / 13002) | SMOOTH, pass ×2 | SMOOTH, pass ×2 | SMOOTH, pass ×2 | ROUGH, pass ×2 |
| G_B | pass | pass (incl. TIR_P / TIR_M) | pass | pass |
| G_C (C2, both seeds) | pass | pass | pass | pass |
| G_D (V0 / V1, frame and frame + BOUNCE) | pass | pass | pass | pass |
| G_E (frozen-weight rigid edit) | pass | pass | pass | pass |
| G_D, moved scene | pass | pass | pass | pass |

### Measurements

**Stage A.**
- Opaque regression (WL126D FLOOR group):
  - b / y and T given e are bitwise;
  - end-to-end |T| differs by ≤ 5.6e-9, against a rerun control of 4.7e-9;
  - parameters and digests are unchanged;
  - metric relative difference ≤ 1.5e-7.
- BOUNCE reference (gather vs forward): |flux| ≤ 0.003 and bias_25 ≤ 0.0051 on every fixture.

**Stage T** (interface MAE against the exact physics; held-out grid).

| Material | Blocks | MAE (both seeds) | Prior C4 MAE | Other |
|---|---|---|---|---|
| SMOOTH | K_ee / K_ie | 4.0–6.1e-5 | 0.161 | max 3.4e-3 |
| SMOOTH | K_ii / K_ei | 1.1–1.4e-5 | 0.015 | near-critical 5.9–6.7e-5 (prior 0.193); TIR transmission 0 |
| ROUGH | K_ee / K_ie / K_ii / K_ei | 4.8e-4 / 6.4e-4 / 2.1e-3 / 1.5e-3 | 0.066–0.116 | lobe q50 error 0.19–0.42°; lobe q90 error 1.7–5.8° (targets 12–32°) |

- Passivity: max total 1.0000000.
- Training time: SMOOTH 38–41 s; ROUGH 759–810 s.
- Parameters: SMOOTH 9,858; ROUGH 10,508.

**Stage B** (bias_3.125 against B0). B4 = B0 to 0.0000 on every light, beam and TIR configuration (|flux| and L1 ≤ 1e-9).

| Arm | SLAB | PRISM | SPH | RSPH |
|---|---|---|---|---|
| B3, existing H2 moments, FIX–H3 | 0.17–0.36 | 0.40–1.00 | 0.81–1.15 | 0.71–0.95 |
| B3, beam / TIR configurations | 1.93–1.96 | 1.97–2.26 | 1.98–1.99 | 1.39–1.44 |
| B4d (fine moments), FIX–H3 | 0.07–0.18 | 0.18–0.70 | 0.60–0.87 | 0.48–0.67 |
| B2 (WL128 lattice), FIX–H3 | 0.05–0.12 | 0.13–0.52 | 0.43–0.57 | 0.30–0.39 |

BOUNCE / MIX configurations:
- B4 bias against B0 is ≤ 0.0121. The B4 room-cell state is the only difference, gated at 25 cm.
- B4m (gathered light projected onto moments) is 0.022–0.110.

Beam pair (same port cell, different position):
- separation is 1.0 / error 0 for B4 and B4m;
- B3 separates 0.18–0.35;
- B4d separates 0.56–0.70.

**Stage C** (bias_3.125; light configurations against B0, BOUNCE / MIX against B4 on the same state).

| Arm | SLAB | PRISM | SPH | RSPH |
|---|---|---|---|---|
| C2 (2 seeds), FIX–H3 | 3.4–7.1e-5 | 5.6e-5–1.6e-4 | 1.7–2.3e-5 | 0.024–0.028 |
| C2, beam / TIR | 1.0–1.4e-4 | 4.0e-5–3.1e-4 | 1.4–1.9e-4 | 0.028–0.029 |
| C2, BOUNCE / MIX | 1.3–2.9e-5 | 2.4–8.6e-5 | 1.1–1.5e-5 | 0.000–0.017 |
| C3 (WL128, better seed), FIX–H3 | 0.021–0.038 | 0.054–0.076 | 5.4e-4–9.4e-4 | 0.072–0.090 |
| C3, beam / TIR | 0.053–0.15 | 0.045–0.24 | 4.7e-4–1.1e-3 | 0.34–0.36 |
| C4 (prior), FIX–H3 | 9.5e-4–0.051 | 0.019–0.26 | 0.11–0.15 | 0.34–0.45 |
| C1 (scalar table) | 0.12–1.99 | 0.26–2.22 | 0.37–1.97 | 0.35–1.60 |

- Seed spread of C2 bias_3.125: 2e-5 / 8e-5 / 3e-6 / 0.0031 (SLAB / PRISM / SPH / RSPH).
- Interior families TRT / TRkT, C2 fam_bias3:
  - PRISM: ≤ 2.7e-4 (C3: 0.08–0.26);
  - RSPH: 0.089–0.099 (gate 0.15; C3: 0.20–0.33);
  - SLAB / SPH: ≤ 5.2e-4.
- PRISM total internal reflection (TIR) share and error:
  - FIX: TIR share 0.69, tir_rel ≤ 1.8e-5;
  - TIR_P: TIR share 1.0, tir_rel ≤ 1.5e-4.
- Beam-pair separation error: C2 1.0–2.0e-4 on smooth fixtures and 0.026 on RSPH; C3 0.0006–0.44.
- Per-order flux: every group passes against B4 within tol + 2·noise on every fixture and both seeds. This includes the
  PRISM H1 k = 3 group that failed in development.
- beyond_C4 applies where the interior share is ≥ 10 %: SLAB H1 and BOUNCE, all PRISM and RSPH configurations. It passed
  on all of them; SPH has none.
- Stage C wall time per configuration: 310–1,941 s, with four concurrent processes.

**Stage D** (ECRO + optical component against the Mitsuba reference Q; ROI pool-4 bias; WL128 Q / N reused).

| Fixture | ROI px | Native N | FIX: B0 = C2 | FIX + BOUNCE: B0 | FIX + BOUNCE: C2 | FIX + BOUNCE: C3 | R_C2 (min) |
|---|---|---|---|---|---|---|---|
| SLAB | 16,455 / 16,861 | 0.61–0.62 | 0.244–0.250 | 0.067–0.069 | 0.067–0.069 | 0.067–0.069 | 1.0000 |
| PRISM | 3,437 / 3,671 | 0.22–0.23 | 0.084–0.087 | 0.017–0.018 | 0.017–0.018 | 0.019–0.020 | 0.9989 |
| SPH | 3,637 / 3,826 | 0.84–0.85 | 0.278–0.287 | 0.056 | 0.056 | 0.056 | 0.9989 |
| RSPH | 3,413 / 3,596 | 0.84 | 0.270–0.278 | 0.054–0.057 | 0.052–0.055 | 0.071–0.074 | 1.0025 |

- Coverage of B0 over Q − N in the ROI is 0.59–0.65 for FIX alone and 0.89–0.93 with BOUNCE.
- C4 has a lower frame bias than B0 on some frames (SPH + BOUNCE 0.030 against 0.056) although its component error is
  larger. The frame comparison is not monotone in component accuracy, because of the unowned residual Q − N − B0.

**Stage E** (rigid edits, frozen weights; changed region relL1 for reused / stale).

| Edit | Cells (FIX / BOUNCE) | Signal | C2 reused, FIX | C2 stale, FIX | C2 reused, BOUNCE | B4 reused, BOUNCE |
|---|---|---|---|---|---|---|
| SLAB_moved (yaw 50°, translation) | 867 / 1,134 | 0.55 / 0.60 | 1.5e-5 | 0.545 | 0.045 | 0.045 |
| PRISM_moved | 281 / 1,346 | 1.05 / 0.95 | 2.1–2.4e-5 | 1.052 | 0.044 | 0.044 |
| SPH_moved | 61 / 1,551 | 2.57 / 1.77 | ≤ 1e-6 | 2.570 | 0.042 | 0.042 |
| RSPH_moved | 88 / 1,793 | 2.50 / 1.72 | 0.010–0.012 | 2.51 | 0.043–0.047 | 0.046 |

- Network parameter hashes are identical before and after for both seeds. The C3 and C1 historical objects are also
  identical before and after.
- The internal relation is the object-local convex domain, reused unchanged. Room-state update: 0.12–0.16 s.
- Moved-scene rendering:
  - ROI pool-4 bias for C2 + BOUNCE equals B0 (PRISM 0.017–0.019, SLAB 0.067–0.068, SPH 0.066–0.067,
    RSPH 0.062–0.064);
  - the stale FIX frame is 0.21 / 0.40–0.43 / 0.71–0.73 / 0.70–0.72 against 0.08 / 0.24 / 0.29–0.30 / 0.27–0.29 reused;
  - R_C2 is 0.9991–1.0008.

**Stage R** (uncontended micro-benchmarks; 0.56–1.04 M atoms per fixture).

| Quantity | Value |
|---|---|
| K_learn per interaction batch | 19.6–50.6 ms |
| K_phys | 0.63–3.60 ms |
| K_prior | 0.42–0.88 ms |
| C_int | 0.54–3.52 ms |
| Composition, 64 orders, no receivers: learned | 1.51–3.50 s |
| Composition, 64 orders, no receivers: physical | 0.19–0.52 s |
| Learned / physical composition time | 5.4–10.7× |
| Atom memory | 45–83 MB |
| Parameters: C2 vs C3 | 9,858 / 10,508 vs 573,528 / 592,008 |

### Scoped verdicts (frozen rules, `verdict130.py`)

| # | Item | Verdict |
|---|---|---|
| V1 | Optical-compatible functional source | SUPPORTED |
| V2 | Medium-aware transport state | SUPPORTED |
| V3 | Unified reflection / transmission response | SUPPORTED |
| V4 | Internal functional geometry coupling | SUPPORTED |
| V5 | Repeated physical composition | SUPPORTED |
| V6 | Repeated learned composition | SUPPORTED |
| V7 | Concentrated optical information | SUPPORTED |
| V8 | TIR / repeated internal reflection | SUPPORTED |
| V9 | Existing opaque H2 compatibility | SUPPORTED (scope: WL126D regression group) |
| V10 | Comparison with WL128 C3 | SUPPORTED |
| V11 | Actual optical rendering | SUPPORTED |
| V12 | Frozen-weight rigid-motion reuse | SUPPORTED |
| V13 | Intrinsic mechanism economics | CONDITIONALLY_SUPPORTED (parameters ≤ C3; learned composition time 5.4–10.7× physical > 2×) |
| — | **Central** (V1–V6, V8, V9, V11, V12 required) | **SUPPORTED** |

### Observation

- **What the learned response learns.** For the smooth material, C2 learns only the energy split τ_R / τ_T as a function
  of incidence and side. The reflected and refracted directions and the TIR condition come from the analytic kinematic
  prior (mirror / Snell), as declared before the freeze. For the rough material, C2 also learns the facet-slope lobe;
  directions follow from the sampled facet.
- **Where error remains.** RSPH is the only fixture where C2 deviates measurably from the physical contract:
  - bias 0.024–0.029;
  - TRT / TRkT 0.09–0.10 against a gate of 0.15.

  This follows the rough-lobe tail error (q90 1.7–5.8°).
- **The state, not the response, separates the comparison arms.** The existing H2 moment state (B3) and fine moments (B4d)
  lose the concentrated optical information: beam separation 0.18–0.70, bias up to 2.26. The atom state does not
  (separation 1.0).
- **Rendering.** Actual-rendering quality is set by the oracle B0. C2 reproduces B0's frame to ≤ 0.004 ROI bias, and the
  residual Q − N − B0 (coverage 0.59–0.65 without BOUNCE) is shared by every arm. The camera-visible appearance of the
  optical object itself lies outside the optical readout for every arm, as in WL128.
- **Cost.** Learned composition is 5.4–10.7× slower than physical composition at about 1 M atoms.

### Interpretation (bounded to what was measured)

Within four convex homogeneous fixtures and two materials, extending the H2–ECRO functional response and geometry coupling
with a medium-aware atom state at dielectric ports carries internal optical transport through repeated composition:
- up to 64 internal orders;
- prism TIR;
- room bounce into the dielectric.

A per-material interface network of about 10 k parameters reproduces the physical composition to ≤ 3e-4 (smooth) or
0.03 (rough). This is lower than WL128's object-level response (570–590 k parameters) on every fixture. The result
survives actual ECRO rendering and frozen-weight rigid motion.

The decisive ingredient, as measured, is the state representation: atoms at singular-response ports with analytic
kinematics. The learned part is the interface energy split and the rough lobe. This is not evidence that a learned
response can carry concentrated directions by itself, and not evidence about geometries outside the convex
object-local domain.

### Unresolved questions

- Non-convex, nested or multi-medium domains, and media without an analytic chord, were not tested.
- The learned response under textured or spatially varying interfaces was not tested.
- Smooth-interface learned directions were not tested: the smooth directions are analytic in this contract.
- Optical scenes use the scalar H2 cell state for the opaque room. The WL126D learned opaque sender was not composed with
  the dielectric state here (V9 covers the regression group only).
- The rough-lobe tail error on RSPH (q90 up to 5.8°) and its propagation to TRT / TRkT (0.09–0.10) are not attributed
  beyond the interface metrics.
- In rendering, the unowned residual Q − N − B0 is 7–41 % of the ROI optical difference, and the optical object's own
  camera appearance is not modelled by any arm.
- Learned composition cost (5.4–10.7× physical) was not optimised. Production-time objectives were not evaluated.
- The four-process rendering stall that led to Amendment 1 is not attributed. GPU scheduling between processes is
  inferred, not measured.
- BMW27 Glass remains downstream and not authorised.

### Architecture verdict

- Central verdict: **SUPPORTED** under protocol `mch130_v1` + Amendment 1, within the scope above. V13 is
  CONDITIONALLY_SUPPORTED on composition time.
- Owner-approved direction recorded with this batch (verbatim): "Extend the existing H2–ECRO functional response and
  geometry coupling to support internal optical transport. Do not select an independent object-level optical MLP as the
  primary development architecture."
- Nothing is adopted or merged. No successor is authorised.

### Reproducibility

- Code: `experiments/ecro_mch130/`.
  - Freeze: `a5b2e9dd`.
  - Amendment 1: `1431edb5`, `3abed71b`.
  - Imports `experiments/ecro_opt128/` unchanged.
- Protocol: `experiments/ecro_mch130/protocol/protocol130.json` (`mch130_v1`, sha256 `11b3260f…`).
- Raw results: `results/mch130/` (local, gitignored).
  - Stage JSON files, maps and checkpoints.
  - `chain.log` records both chains and the stop.
  - WL128 references were reused from `results/opt128/stageD/`.
- Commands:
  - `bash experiments/ecro_mch130/run130.sh` (A–C);
  - `bash experiments/ecro_mch130/run130_a1.sh` (D onward);
  - `python experiments/ecro_mch130/verdict130.py`;
  - `python experiments/ecro_mch130/package130.py`.
- Environment: Python 3.11.9, torch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1, RTX 5080. Module sha256 values are in
  `verdict130.json`.
