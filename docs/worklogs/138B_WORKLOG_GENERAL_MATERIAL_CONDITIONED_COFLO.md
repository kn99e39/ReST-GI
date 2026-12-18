# WL138B — Material-conditioned CoFLO and existing-scene requalification

## Starting point and execution graph

The owner selected direct development from the WL130B-era baseline and requested the original WL84, WL101 and WL138 area-light scenes and edits. The repository started at `f95389ae`. The fixed protocol and material acquisition first commit is `c15e352e`. WL138 stays frozen.

At the start of the batch the WL130 opaque wrapper accepted joint incident moments and returned an outgoing spatial-directional field. The existing coupling and projection delivered those values to a 21-probe terminal receiver. There was no subsequent outgoing field in that wrapper. The dielectric path did have repeated response and internal/external coupling of boundary atoms. WL130A combined the room term, emitter visibility, room optical readouts and camera-visible dielectric continuation. WL130B reused those mechanisms for matched path families on its dielectric fixtures. WL138 used the stock Mitsuba camera walker for the local coating fit and a separate point-source continuation for the panel and SSS. Its volume still sampled a physical random walk with fitted coefficients. These are different execution arrangements with different measured support.

## Shared material and transport contract

The candidate preserves the current position and direction carrier and extends the repeated response/coupling seam. `conditioned130.py` provides intrinsic surface actions. `transport138b.py` provides source input, visibility, repeated atom propagation and camera evaluation. The fixture adapter binds original scene assets and material descriptors only. It does not select a transport loop. Mitsuba supplies intersection, visibility and original emitter sampling. The original WL101 geometry adapter supplies its patch address and texture/material slot.

```text
material descriptors → learned intrinsic response coefficients
                                              ↓
camera-side incident atom → evaluate / sample Sθ → outgoing atom
                     ↑                           ↓
       next incident atom ← free-space intersection C(G)
                                                 ↓
                         emission and source connection → radiance AOVs
```

An atom carries a world-space position, unit direction and RGB radiance throughput for adjoint evaluation. Binding maps it to the material-local frame. A surface action evaluates radiance scattering times the projected cosine, integrates over outgoing solid angle, and returns this value divided by the sampled solid-angle density. The native geometric frame accounts for rotation. The unchanged WL101 patch and D01 UV lookups preserve the appearance assignment across rigid edits. The learned coefficients are intrinsic and immutable within a render. Geometry, visibility, incoming and outgoing samples rebuild each time. No world-space patch state or selective cache is reused.

The coating response predicts a full positive RGB slab/conductor transfer field from the 10 physical descriptors. Training solves a regularized generator in standardized descriptor space with linear and Gaussian radial features. A roughness-normalized reciprocal half-angle chart and the analytic outer reflection preserve the narrow peak without quantizing transport rays. The generator uses 40 distinct training descriptors and 11 held descriptors including all three scene materials. The three fixture fields are decoded from the shared predictor. The diffuse term learns the descriptor-to-RGB amplitude of the cosine basis. Glossy transport keeps the known GGX distribution and visible-normal sampling law; the learned joint masking table replaces the projected directional attenuation. The original refracted ER basis and its component selection remain a local surface action. Material coefficients, chart dimensions and sample budgets are in the frozen protocol.

The homogeneous-sphere response uses learned joint first-exit coefficients over boundary location and exterior direction. Local reference random walks generate training targets at several descriptor values; the runtime evaluates the learned descriptor interpolation and samples the resulting joint transfer directly. It never runs an interior collision walk. Known optical-path attenuation remains a separate ballistic atom. The fitted scattered exit kernel owns the entry-to-exit step; the world-space geometry owns continuation. Both have proper measures and one boundary event in WL101 accounting. Scope is a homogeneous index-matched sphere. The fixture-tested runtime does not support mixed finite light/medium MIS. The original WL130B dielectric execution stays separate and unchanged.

## Response evidence before rendering

The coated held directional L2 values for the three fixture materials were 0.402, 0.229 and 0.344 after split correction. The same angular chart and sample protocol with per-material oracle coefficients reduced those errors to 0.0044, 0.0279 and 0.0485. The comparison isolates the principal failure to descriptor-conditioned coefficient prediction on these cases. It does not justify increasing the transport state or substituting individually fitted controls. The independent extra held descriptors reached substantially larger errors. All cases advance to observation under the frozen protocol.

At the original SSS optical thickness 4.8, held joint-bin L2 was 0.0642 raw, 0.0492 corrected, with 0.0412 split noise. The other two held media had corrected errors 0.0553 and 0.0439. These checks measure the joint scattered kernel, with absolute channel-energy errors up to 0.026. Runtime sampling retains continuous directions within the bins. The medium test separately measures the ballistic atom and outgoing joint measure.

In the original dielectric test suite, T1 geometry/scene compatibility, T4 lens ports, T5 frozen checkpoints and T6 lens chain closure passed using the unchanged path. This is a scoped compatibility regression; it was not run as a learned branch of the new candidate.

## Primary rendered evidence

Revision `1e600981` freezes the common renderer before confirmatory rendering. Four-spp development probes exposed two Dr.Jit type/API issues; both were corrected before the freeze. Every R2 frame is 512 × 512 with two independent 256-spp realizations. R0 uses two new independent 256-spp physical halves in WL84 and WL101 and two 512-spp physical halves for the area-light cases. R1 reuses the existing fitted WL138 renders. For the area fixtures the archive contains independent 4096-spp physical presentation frames; WL138 supplied no learned R1 for these edits. No physical scene, material, edit or camera was changed.

| Original fixture | Full debiased RGB L2 | Material / receiver debiased L2 | Material / receiver energy ratio |
| --- | ---: | ---: | ---: |
| WL84 iid 1 / L2 | 26.83% | 91.13% | 1.65 |
| WL84 iid 0 / L2 | 13.10% | 30.65% | 1.26 |
| WL84 hard 1 / L1 | 20.63% | 37.69% | 0.64 |
| WL101 near 0 | Below split estimate | Below split estimate | 1.000 |
| WL101 near 1 | Below split estimate | 1.95% | 0.995 |
| WL101 SSS 0 | 3.05% | 30.09% | 1.291 |
| WL101 SSS 2 | 3.05% | 30.13% | 1.290 |
| Area baseline | 0.25% | Below split estimate | 1.001 |
| Area light moved | 0.18% | Below split estimate | 0.999 |
| Area sphere moved | 0.26% | Below split estimate | 1.001 |

WL84 fixed highlight energy ratios are 1.67, 1.28 and 0.63 respectively. The shared coefficient predictor changes the intensity and distribution of the highlights. The older material-specific R1 result is retained as the comparison. In Mirror Like, prominent checker structure is present but full-frame raw errors remain 105% and 99%, with sparse higher-order fireflies in independent streams. Panel E2 corrected error falls below the split estimate at both states. Near H correction is unresolved in state 0 and is 2.45% on the panel in state 1; this is not evidence of resolved pixel fidelity for the higher-order image. The SSS sphere shows a systematic positive light transfer in both states. The roughly 29% sphere energy excess is visible despite comparatively good full-frame agreement.

Area full-frame figures include direct emitter visibility, which accounts for 79.7–87.2% of total energy. The fixed floor-region raw residuals are 11.4%, 18.7% and 12.0%. The three signed split corrections there are nonpositive, with energy tightly matched. Repeated learned paths carry 8.7–10.9% of total frame energy. Both real area-light/opaque-sphere edits used the existing rectangle, material texture, power and pose changes recorded by the WL138 render driver.

Mixed path support is counted in camera-to-source order. The Mirror Like repeated learned path share is 61–63% of frame energy. Diffuse/glossy, glossy/diffuse and glossy/glossy paths all contribute visible energy. The SSS surface-to-medium-to-surface share is about 1.7%; multiple local/medium learned actions together contribute about 37% of the full image. The area renderer uses the same boundary propagation and differentiated source measure. These path shares establish executed transport support. They do not assign all path energy to the neural or fitted part of a response that also contains known analytic factors.

### Frozen-parameter edits

| Edit | Stale full L2 | Updated full L2 | Stale ROI L2 | Updated ROI L2 |
| --- | ---: | ---: | ---: | ---: |
| Mirror Like 0 → 1 | 1.168 | 0.992 | 0.874 | 0.777 |
| SSS 0 → 2 | 0.104 | 0.036 | 0.319 | 0.312 |
| Area light translated | 1.260 | 0.009 | 1.852 | 0.187 |
| Opaque sphere translated | 0.017 | 0.012 | 0.171 | 0.120 |

All table rows reuse identical fitted checkpoint hashes. Scene and material binding, inter-domain intersections, outgoing/incoming samples and camera accumulation are recomputed. ROI is the original stationary receiver or the fixed area floor crop. Raw Mirror Like figures are dominated by finite-sample noise; the table is descriptive. Area edits show a substantial improvement over stale in the floor crop. The sphere ROI still has the SSS model bias after updating the pose.

### Attribution, capacity diagnostics and resource scope

The post-primary paired ablations preserve the primary estimates. Removing the conditioned slab/conductor residual in WL84 iid 1/L2 removes 65.6% of object-region energy. Removing only the learned joint scattered exit kernel in WL101 SSS state 0 removes 93.6% of sphere-region energy, while the uncollided analytic branch stays present. The learned response materially drives both renders. This also confirms that image accuracy cannot be inferred from the amount of learned-path energy.

For SSS, a same-chart control at the exact original descriptor used 524,288 local paths per incidence, four times the primary local acquisition count. With the same renderer and fixed camera streams, the sphere-region L2 was 28.23% and energy ratio was 1.2605. This isolates the persistent error to the current boundary representation and source/readout chain after descriptor conditioning. It does not isolate which discretization or estimator term causes the residual, or establish a fundamental limitation of the WL130 atom representation. The control is not used in any R2 image or verdict claim.

The synthetic medium test reproduced a ballistic mass of 0.135335 and a learned scattered mass of 0.25 with measured combined mass 0.38558. Sampled exits are on the declared boundary to 3e-7, and a matched-seed rotation of the atom and local input frame reproduced the transformed result at tested precision. The stationary, untouched dielectric path passed all four focused checks. These diagnostics are numerical checks, with no global passivity or reciprocity guarantee.

The Windows environment is Python 3.11.9, Mitsuba 3.5.1, Dr.Jit 0.4.6, Torch 2.8.0+cu128, CUDA 12.8 and RTX 5080 driver 610.88. The learned checkpoint archives use 40.9 MB for coating, 0.10 MB for surfaces and 11.8 MB for the medium. Per-frame host accumulation is 60 MiB. An isolated 32-spp SSS resource run records 22.57 MiB live device allocations and a 445.6 MiB Dr.Jit reserved/peak arena in its allocator log. One-second device-wide samples over the latter scene runs and diagnostics reached 3283 MiB. The latter is a device snapshot including other allocations; it is not the renderer-only peak. Primary Torch allocation is zero because the renderer executes in Dr.Jit. Per-half CPU-wall times, bind time and edit-to-first-half time are in the case records.

## Architecture verdict and reproduction

| Capability | Verdict |
| --- | --- |
| Common material-processing architecture | SUPPORTED on the selected fixtures |
| Material conditioning | PARTIALLY_SUPPORTED |
| Held material descriptor generality | PARTIALLY_SUPPORTED |
| Coated material response at target fidelity | NOT_SUPPORTED |
| Diffuse and glossy response | SUPPORTED on the tested bases and fixtures |
| Mirror-like sharp interreflection | PARTIALLY_SUPPORTED |
| SSS transport | PARTIALLY_SUPPORTED |
| Heterogeneous material composition | SUPPORTED on exercised sequences |
| Repeated functional transport | SUPPORTED on exercised sequences |
| Scene-level learned rendering | PARTIALLY_SUPPORTED |
| Learned area-light transport | SUPPORTED for the original source and the two measured edits |
| Frozen-parameter dynamic reuse | PARTIALLY_SUPPORTED, full state rebuild |
| Existing dielectric compatibility | SUPPORTED on the focused original-path regression |

One execution path produced all selected images and actual repeated mixed-material transport. The held coating and SSS receiver results do not meet the evidence required to adopt that candidate as the common framework. Central architecture and roadmap documents stay in their current state.

From the repository root, invoke the existing `external/8dna26/.venv-cu128/Scripts/python.exe` with the following scripts. The commands write to `results/coflo138b/primary`, with launch logs in `results/coflo138b/inbox`.

- `experiments/ecro_material138b/train.py coat`, then `surface` and `medium`.
- `experiments/ecro_material138b/render.py coat`, then `tour` and `area`. The `--probe` option executes the preflight smoke scope.
- `experiments/ecro_material138b/checks.py capacity`, then `semantics`, `dielectric`, `ablation`, `medium-capacity` and `resources`. The latter reads the archived one-second GPU sampler CSV.
- `experiments/ecro_material138b/review.py` builds the HTML and figures. `--print` prints and checks the PDF.

The [protocol](../../evaluation/138B/protocol.json), [render and resource manifest](../../evaluation/138B/manifest.json), [HTML](../../evaluation/138B/index.html) and [PDF](../../evaluation/138B/index.pdf) record exact inputs, densities, sample budgets, checkpoints and primary evidence.

The supplementary [WL84 highlight measurements](../../evaluation/138B/highlights.json) use the original frozen highlight mask. The luminance-weighted centroid of R2 is displaced from R0 by 4.59, 0.56 and 0.19 pixels respectively at 512 × 512. These are descriptive measurements inside the mask. The full images and signed residual maps capture changes in the visible highlight profile beyond the centroid.
