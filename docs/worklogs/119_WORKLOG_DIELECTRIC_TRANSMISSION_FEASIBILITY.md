# Worklog — Dielectric Transmission Compatibility and Feasibility Preflight (XDT) (2026-11-30)

> **Renumbered (owner decision, 2026-12-07).** This record was filed as the non-numbered `XDT_WORKLOG_DIELECTRIC_TRANSMISSION_FEASIBILITY.md`. Non-numbered records violate the numbering convention, so the owner had it numbered after its research lineage: **WL119**. On 2026-12-04 the owner made the follow-up D01 the suffix batch WL119A of this record and had XDT ≡ WL119 recorded as an alias only (lineage WL119 → WL119A → WL119B → WL120 on `ecro_dielectric`). The number follows that lineage, not the date; WL118 (2026-12-04) is later than this record. Only three things changed: the file name, the reviewer folder (`evaluation/XDT/` → `evaluation/119/`; files and hashes unchanged) and the path that points to that folder. The code package keeps its name `experiments/ecro_diel_xdt`, and the raw results stay in `results/ecro_diel_xdt`. In the code, the frozen protocol `xdt.json`, the reviewer `index.html` / `manifest.json` and the later dielectric records, "XDT" means WL119 and the old file paths mean the new ones. The text below is the original record; where it says "non-numbered" or "XDT", read WL119. Scope and verdicts are unchanged.

Non-numbered independent research batch (owner brief 2026-11-30). Branch `ecro_lr3_adapter`, no new branch or worktree. Executed on vislab70 RTX 3090 only (the 3080 Ti belongs to another session and was not touched).

**Closed by the owner after Stage B (2026-11-30).** Stage C (existing-operator factor fitting) and Stage D (learned smoke test) were **not run**, by owner instruction. No training, no fitting and no new estimator was implemented. The owner's reading of the result: the preflight has largely served its purpose, and the most important finding is that the current physical estimator omits the refracted light paths.

## 1. Scope, protocol and provenance

| Item | Value |
|---|---|
| Protocol | [`experiments/ecro_diel_xdt/protocol/xdt.json`](../../experiments/ecro_diel_xdt/protocol/xdt.json), committed `95574fe4` before any evidence |
| Code commits | `95574fe4` protocol + fixtures; `feccbdee` render passes ≤ 1,024 spp (memory; no scientific change); `cc3de1c6` Stage A/B tracer, tests and oracle; `298b0de2` per-depth loop evaluation (no scientific change; readout bit-equivalent, max diff 1e-10) |
| Renderer | Mitsuba 3.5.1 `cuda_ad_rgb`, Dr.Jit 0.4.6, native BSDFs; host venv `~/NeuralShaderDemo/external/8dna26/.venv` in a glibc container (`lab70/ctr_xdt.sh`) |
| Hardware | vislab70 RTX 3090 (GPU-ab3bc073…) |
| Raw results | `results/ecro_diel_xdt/{ref, A, B, stageA_metrics.json, stageB_metrics.json, stageB_tablenoise_posthoc.json}` (310 MB, gitignored; sha256 in the reviewer manifest) |
| Reviewer package | [`evaluation/119/`](../../evaluation/119/) (`index.html`, `manifest.json`, `figures_manifest.json`) |

**Fixtures** (`fixtures_xdt.py`). Every fixture is a 6 m × 6 m grey diffuse floor (albedo 0.5), lit by one spherical area emitter (r 0.10 m, radiance 60). There is also a point light of equal intensity, used only for the completeness check.

| Fixture | Content |
|---|---|
| A | Glass slab 0.6 × 0.6 × 0.05 m, 0.3 m in front of a diffuse checkerboard |
| B | Glass sphere r 0.25 m, centre 0.40 m above the floor; oblique camera |
| C | Same sphere; light straight above; camera on the focused caustic |

Each fixture has five variants:
- `diel`: smooth dielectric, int_ior 1.5 / ext_ior 1.0;
- `match`: index-matched control, ior 1.0;
- `opaque`: diffuse 0.5;
- `rough`: GGX α 0.1, a secondary control used only in the references;
- `moved`: `diel` shifted +0.15 m in x, the held-out rigid edit.

**Counting rules** used in the ownership audit:
- **R0:** every interaction is one event. This is how ECRO currently counts.
- **R1:** a run of consecutive delta interactions on the dielectric is one event, i.e. one entry-to-exit excursion is one optical-domain interaction. This follows the WL100 SSS precedent.

Under either rule, LOW = camera events 1–2 and HIGH = events ≥ 3.

**Path families.** Every contribution is attached to the vertex that precedes the light.
- **REACH:** that vertex is non-delta, so an NEE estimator can reach the light from it.
- **UNREACH (light-side-delta):** that vertex is the dielectric. This covers caustics, illumination transmitted through glass and the filling of glass shadows.

**Tolerances (frozen).**
- Reference ROI: half-to-half noise ≤ 1 %, and |path − ptracer| ≤ 3 % + 2σ.
- A representation is *adequate* for a ROI if its oracle readout block relative RMSE ≤ max(5 %, 2 × noise floor).
- The SSS 3 % gate is not used.

**Resources.**
- Stage A references: 75 renders, 8.2 GPU-min of render time.
- Decomposition and Stage B tables / readouts: under 2 GPU-min of actual kernel time after the `298b0de2` fix.
- Before that fix, wall time was dominated by about 30 min of single-threaded Dr.Jit compilation per variant: a 64-depth lazy mega-kernel compiled while the GPU sat idle.
- Total within the declared ≤ 6 GPU-h budget; outputs 310 MB, against the 5 GB budget.

## 2. Implementation facts (item 1: physical dielectric adapter, implemented and validated scope)

**Audit before evidence.**
- No ECRO tracer implements a refractive boundary: pt86, pt100, tracer112–116, pt102 and pt114a were checked.
- The only "medium" is the index-matched null-interface sphere of WL100.
- LR3 runs with its glass removed (TransGI conversion).
- Mitsuba's native dielectric support therefore does not establish ECRO compatibility.

**Implemented**, experiment-local only; nothing shared was modified:
1. **Physical references:** Mitsuba `path` (max depth 64, no roulette before depth 64) and `ptracer`, using native BSDFs.
2. **`tracer_xdt.py decompose`:** an unbiased camera path tracer equivalent to Mitsuba `path`.
   - It uses the same MIS, NEE only at non-delta vertices, and weight 1 for emitter hits after a delta vertex.
   - Every contribution is tagged by family (REACH / UNREACH) and by event index under R0 and R1. There are 13 buckets, including DIRECT_LIGHT: the emitter seen directly or only through delta vertices.
3. **`oracle_xdt.py`:** the physical HIGH oracle on the ECRO table interface (Stage B).
   - Address: B[patch, 4 rings uniform in cos θ × 16 azimuths on the patch-local front hemisphere], read at the R1 event-2 vertex as throughput × B[patch(x2), bin(x2 → x1)].
   - Patch layouts: coarse h = 0.25 m (≈ the WL86 / WL101 coarse density) and refined 0.0625 m (the WL113 / WL115 4 × 4 sub-cell density).
   - These are layouts on the XDT fixtures, not the WL101 code or tables.
4. **`tracer_xdt.py tests`:** analytic checks of Mitsuba's dielectric BSDF.

**Validation.**

| Check | Result |
|---|---|
| Snell direction | max error 1.6e-6 rad |
| R + T | 1 exactly |
| Fresnel pdf vs closed form | 1.0e-7 |
| TIR | correct above the critical angle 0.7297 rad |
| Transmitted radiance weight vs 1/η² | 3e-8 |
| ior 1 pass-through | direction 1.9e-7, weight exact |
| R0 vs R1 total (same paths, different counting) | ≤ 2.3e-9 relative |
| Decomposition total (256², 512 spp) vs reference (2 × 16,384 spp) | whole image +0.08 to +0.18 %; ROIs ≤ 0.2 % (floor / background), ≤ 1.7 % (glass object, at 512 spp) |

**Not implemented / not validated:**
- any change to ECRO tracers, shared modules or LR3;
- NEE or light tracing through dielectrics inside an ECRO-style estimator, i.e. no caustics integrator (forbidden by the brief);
- rough dielectric in the tracer or oracle (it appears in references only);
- a Stage B table for fixture A;
- source-linearity, zero-input and superposition tests of an operator, which belong to Stage C (NOT RUN).

## 3. Measurements

### 3.1 References (Stage A)

- Every (fixture, variant, ROI) qualifies.
  - Half-to-half ROI noise is ≤ 0.06 %.
  - `path` and `ptracer` agree on the receiver within 0.01–0.07 %, against a tolerance of 3 %.
  - The convergence ladder (256 / 1,024 / 4,096 spp vs the 32k mean) falls as 1/√spp.
- **The refractive caustic reference is valid** under the area light. In fixture C the caustic receiver mean agrees between `path` and `ptracer` within 0.07 %.
- **Controls on the receiver ROI**, relative to the index-matched control:

  | | A | B | C |
  |---|---|---|---|
  | opaque | −13.2 % | −19.3 % | −56.8 % |
  | glass | −0.4 % | +4.3 % | −6.3 % |

- **Displacement** (+0.15 m), mean |Δ| on the union of receiver ROIs: A 4.4 %, B 46 %, C 120 %.

### 3.2 Missing path family (item 2)

Shares are of the ROI radiance (RGB sum), from the tracer decomposition (area light). The point-light column is an independent check: `ptracer` (complete) minus `path` (NEE-reachable only).

| ROI | Light-side-delta share (area light) | Point-light check | Physical LOW (R1) | NEE-reachable HIGH (R1) |
|---|---|---|---|---|
| A receiver (floor behind / under the slab) | **17.1 %** | 17.3 % | 75.2 % | 7.7 % |
| A glass slab pixels (background seen through it) | **62.5 %** | — | 21.8 % | 15.7 % |
| A background not seen through glass | 1.3 % | 1.0 % | 94.6 % | 4.1 % |
| B receiver | **25.6 %** | 25.3 % | 73.8 % | 0.7 % |
| B glass pixels | 4.4 % (+10.8 % emitter seen through glass) | — | 84.6 % | 0.24 % |
| C receiver (caustic) | **55.2 %** | 55.0 % | 44.3 % | 0.5 % |
| C glass pixels | 4.6 % (+20.1 % emitter seen through glass) | — | 75.2 % | 0.12 % |

The missing family consists of light that reaches a diffuse surface only through the glass:
- the caustic;
- the refractive filling of the glass shadow;
- in A, all light on the checkerboard area behind the slab, because the light is in front of the slab.

An NEE-only estimator traces shadow rays that treat the dielectric as an occluder, so it produces none of it. The point light, a delta light where NEE is the only option, loses exactly the same share. The two estimators are independent, and they agree within 0.3 points.

The emitter seen through glass (DIRECT_LIGHT through delta vertices) is listed separately. It is emitter visibility, not GI, and ECRO's LOW, which has no emission at hit points, does not produce it either.

### 3.3 Ownership (item 5, part 1)

- **Under R0**, nearly all transport of glass-object pixels is HIGH: A 98 %, B 91 %, C 96 % (REACH + UNREACH HIGH).
  - The R0 event-2 vertex lies on the inside of the glass's exit surface.
  - In the ECRO address domain that is a back-face hit, where ECRO tracers end the path, and it has no front-hemisphere address.
  - R0 counting is therefore an **address-domain mismatch**.
- **Under R1**:
  - The glass-object pixels become 85 % (B) and 75 % (C) LOW.
  - Their event-2 vertex is the diffuse surface seen through the glass, which has a front-hemisphere address. HIGH is 0.12–0.24 %.
  - The receiver split is unchanged except for the event index of the missing family. It falls in LOW under R1 for B / C: 25.4 / 54.8 % of the receiver is LOW_UNREACH.
  - The R1 totals equal the R0 totals.
  - R1 is the counting under which ownership is consistent. Adopting it would be a change to the LOW/HIGH contract, so it is **not adopted** here.

### 3.4 HIGH representation (Stage B; item 3)

Readout of the NEE-reachable (REACH) HIGH table vs the true REACH HIGH, both from 2 × 512 spp camera walks.
- Error = 8 × 8-pixel block relative RMSE.
- Noise floor = readout-only (seed 3 vs 4).
- Tables: coarse 4,096 samples per (patch, bin) cell; refined 256.

| Case | Receiver ROI: reads the **glass-surface** table at x2 (bias / error / floor) | Glass-object ROI: reads the **floor** table seen through the glass (bias / error / floor) |
|---|---|---|
| B opaque sphere, coarse (control) | −10.1 % / 13.8 % / 0.8 % — inadequate | −2.4 % / 7.6 % / 2.6 % |
| B glass, coarse | −2.3 % / 9.7 % / 2.5 % — inadequate | +2.3 % / 27.3 % / 5.9 % |
| B glass, refined | −0.9 % / **4.5 %** / 2.5 % — **adequate** | −4.0 % / 43.3 % / 5.9 % |
| C glass, coarse | +4.2 % / 18.1 % / 2.4 % — inadequate | +6.7 % / 30.5 % / 6.5 % |
| C glass, refined | +0.2 % / **5.6 %** / 2.4 % — inadequate by 0.6 points | −8.7 % / 51.0 % / 6.5 % |
| C moved, stale table (coarse, built before the move) | +4.3 % / 19.4 % | **+20.7 %** / 58.9 % |
| C moved, rebuilt table (coarse) | +3.1 % / 18.4 % | **+1.5 %** / 27.6 % |

**Missing family in HIGH.** The light-side-delta HIGH is absent from the REACH table by construction. Its size relative to the REACH HIGH:
- receivers 0.24× (B) and 0.85× (C);
- glass pixels 17× (B) and 36× (C).

Even so, the whole REACH HIGH is only 0.5–0.7 % of the receiver radiance (3.9 % with the opaque sphere). The missing light-side-delta family is 25–55 % of the receiver radiance, about 35–100 times the entire NEE-reachable HIGH.

### 3.5 Post hoc: why the refined glass-object error grows (item 4)

This analysis is labelled post hoc. It uses only the stored tables, with no GPU and no new estimator: `analyzeB_tablenoise_xdt.py` writes `stageB_tablenoise_posthoc.json`.

1. **Address.** Under R1 a glass-object pixel's event-2 vertex is the *floor* seen through, or reflected by, the convex sphere. A ray that leaves a convex sphere cannot hit it again, and the miss fraction at x2 is 0. The glass-object ROI therefore reads the **Lambertian floor's** table, not a glass-surface table.
2. **Isotropy.** For a Lambertian floor the exact B[p, b] is the same in every bin. The stored floor tables near the sphere confirm it:
   - ring means / patch mean 0.987–1.016;
   - sector means 0.96–1.07.

   The 64 bins of one floor patch are therefore 64 independent estimates of one number. Their scatter is the per-cell Monte Carlo noise: relative standard deviation 0.15–0.16 coarse and 0.58–0.63 refined (heavy-tailed).
3. **Noise-only readout error.**
   - Method: deterministic pixel-centre rays (analytic sphere, transmitted branch) give the (patch, bin) each glass pixel reads. Each cell is replaced by its patch's isotropic mean, and the difference is aggregated like the Stage B metric.
   - The pixel-centre class map matches the rendered mask exactly.

   | | Table noise alone | Measured |
   |---|---|---|
   | B coarse | 19.3 % | 27.3 % |
   | B refined | 47.9 % | 43.3 % |
   | C coarse | 18.4 % | 30.5 % |
   | C refined | 46.3 % | 51.0 % |

   - Refined tables hold 16× fewer samples per cell (4× the noise), and the sphere maps each pixel deterministically onto one cell, so the noise is not averaged over directions.
   - A first version of this script also mapped receiver pixels; that mapping is wrong, because their x2 is a randomly sampled direction from the floor. It was removed before use.

**Correction of my interim chat report (2026-11-30):**
- I attributed the refined glass-surface error increase to "angular sharpness of glass exitant radiance that 64 bins cannot hold". That attribution is **withdrawn**.
- The ROI in question reads the floor table, where angular information cannot be the cause.
- Table Monte Carlo noise alone accounts for the size of the refined error. This is not a direct confirmation: no second table seed and no higher-sample table was run.
- At coarse resolution about 19–25 points remain beyond noise (in quadrature), consistent with spatial averaging over 25 cm cells. The opaque control's coarse inadequacy points the same way.

The **glass-surface** table is the one actually read by receiver pixels: refined B is adequate, C misses by 0.6 points. Whether that C miss is angular, spatial or table noise is unresolved, because the protocol noise floor contains readout noise only, not table noise.

## 4. Observations and interpretation

- **Dominant blocker: the physical estimator, not the HIGH representation.**
  - ECRO's NEE-only LOW and its NEE-only HIGH target construction cannot produce the light-side-delta family. That family is 17–55 % of stationary receiver radiance, and 62 % of the transmitted background behind the slab in fixture A.
  - This holds under either counting rule, and in LOW and HIGH alike. No HIGH representation can recover it, because it is absent from the targets.
  - This matches the WL93E finding for ideal-specular point-light NEE, now quantified for refraction.
- **Ownership is a separate, resolvable question.**
  - R0 counting puts glass-seen transport at addresses the ECRO interface cannot represent (back faces / glass interior).
  - Excursion counting (R1) gives a consistent split with front-hemisphere addresses and identical totals.
  - Neither fixes the estimator: under R1 the missing family simply moves into LOW.
- **Representation.**
  - Coarse is inadequate generically, as the opaque control shows.
  - A refined table represents the NEE-reachable HIGH near the glass, adequately in B and marginally in C.
  - On the glass object the refined readout is limited by table Monte Carlo noise at 256 samples per cell, not demonstrably by representation.
  - A moved dielectric invalidates the HIGH table: on the glass object the stale bias is +21 %, against +1.5 % when rebuilt. Rebuilding restores it, as the dynamic contract expects.
- **The existing ECRO operator's dielectric capacity is NOT RUN.** Stages C and D did not run, by owner instruction. Nothing here measures the learned operator, its source encoding or its capacity, and nothing here is a failure of the ECRO architecture.

## 5. Classification

| Item | Classification | Scope |
|---|---|---|
| Physical dielectric adapter (experiment-local) | **CONDITIONAL** | Native-BSDF references, the decomposition tracer and the table oracle are validated on the smooth dielectric in fixtures A–C (BSDF tests, totals vs references, R0 = R1 totals). An NEE-only ECRO-style estimator cannot produce the light-side-delta family, so a physical LOW / HIGH-target construction for dielectrics needs a different light-transport estimator. That was out of scope and not implemented. Rough dielectric was not tested in the tracer. |
| Boundary and event ownership | **CONDITIONAL** | R0 (current counting) gives an address-domain mismatch. R1 excursion counting is consistent: identical totals, front-hemisphere addresses. Adopting R1 would change the LOW/HIGH contract and is an owner decision. |
| Existing HIGH output representation | **CONDITIONAL** (NEE-reachable family) / **NOT SUPPORTED** (light-side-delta family, absent from the targets) | Coarse inadequate generically (opaque control). Refined adequate on the B receiver; C misses by 0.6 points; on glass pixels limited by table noise (post hoc). Source-linearity untested. |
| Source encoding | **NOT RUN** | Stage C, by owner instruction |
| Existing operator capacity | **NOT RUN** | Stage C, by owner instruction; not an architecture failure |
| Learned dielectric feasibility | **NOT RUN** | Stage D, by owner instruction |
| Dynamic dielectric transport reuse | **CONDITIONAL** (oracle level) | A stale coarse table is biased on the glass object (+21 %); a rebuilt table restores it (+1.5 %). Learned reuse not measured. |
| Refractive caustic reference validity | **SUPPORTED** | Area light, `path` vs `ptracer` within 0.07 % on the C caustic ROI; point-light completeness agrees with the decomposition within 0.3 points |

**Architecture verdict.** Transparent dielectric transport is **not** supported by a bounded extension of the current ECRO *material interface* alone. The established blocker is the physical estimator's light-side-delta path family, which carries 17–55 % of receiver radiance in these fixtures. The HIGH representation is not the blocker.

Whether ECRO's learned operator could represent dielectric transport once complete physical targets exist is **unmeasured**. This batch does not show an ECRO architecture failure.

## 6. Unresolved questions

- With complete physical targets (an estimator that reaches light-side-delta paths), would the HIGH table and the learned operator represent the caustic family?
- Is the C receiver's refined-table miss of 0.6 points angular, spatial or table noise? Table noise is outside the protocol noise floor.
- Direct confirmation of the table-noise attribution for glass pixels needs a second table seed or a higher-sample refined table. Not run.
- Rough dielectrics, the slab fixture in Stage B, and multiple-source linearity were not measured.

## 7. Notes on execution

- `stageA_dec.sh` re-attempted the six point-light `ptracer` renders; they segfaulted inside the container. The files from the earlier reference batch were used, and they are listed in `render_log.jsonl` with their seeds.
- The owner noticed the single-threaded CPU activity on vislab70: the lazy 64-depth mega-kernel compile. It was fixed by evaluating the loop state at every depth (`298b0de2`). The readouts are bit-equivalent.
- Interim chat claims corrected here: the "angular" attribution (§3.5), and "HIGH ≈ 2 % of receiver radiance" in an early figure draft (correct: 0.5–0.7 % glass, 3.9 % opaque).
