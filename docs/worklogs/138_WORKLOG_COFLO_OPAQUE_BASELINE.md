# WL138 — Opaque capabilities of the existing CoFLO path (2026-12-18 KST)

## Owner direction and measured scope

The owner selected WL130B-era CoFLO and instructed us to start by using it directly, with all WL132/WL137 integration models excluded. This entry covers baseline execution under that instruction. The selected sources are identical to WL130B close-out `fbfe0e78` in the WL130B, WL130, WL130A, WL126D and D01 experiment paths. No new response model, checkpoint, training or optical-domain experiment was introduced. A separate evidence harness supplies opaque-room fixture inputs to the original physical walker and tagged MIS reference.

## What runs

- **Learned opaque response.** WL130 already exposes `opaque130.OpaqueK`. It runs the original frozen WL126D sender from joint patch-space and within-bin irradiance moments to directional outgoing radiance. Existing dense geometry-bank endpoints sample that outgoing field for one flight. The projected receiver field feeds a learned terminal readout of 21 values per receiver (seven actions × three channels). E2 input, outgoing, projected and terminal tensor shapes for one case are `[1,490,576,3]`, `[1,90,3136,3]`, `[1,16,28224,3]` and `[1,16,21]`. The terminal values do not provide a next outgoing functional radiance field.
- **Physical opaque scene path.** The existing `walk130a.render_n_split` estimates explicit BSDF transport through next-event light samples and BSDF-sampled flight. It returns first-event, second-event, higher-event and full room contributions. WL130B uses a physical Lambert room state for optical BOUNCE, and its learned C2 checkpoint belongs to the dielectric response. This scope leaves it unused.
- **Area emitter.** The existing scene renderer already samples the finite D01 sphere and rectangle emitters through a visible solid-angle sample and PDF at the receiver. The stock learned LIGHT inputs use point-light acquisition. Its source interface was not extended.

## Frozen learned results

Reran the original `FLOOR` regression on FF and SS for both Stage C1 seeds and applied the same original `OpaqueK` regression function to E2P FF for both seeds. The weight hashes match the stored provenance and remain unchanged. Outgoing coefficients, sampled hit radiance and terminal results at identical receiver input are bitwise equal to the unchanged replay. Full-chain numerical differences are within same-code sparse projection variability. The forward replay checks the existing behavior, while the following relative L1 values measure against independent physical targets.

| Existing learned path | Held case | Relative L1 for the two seeds |
| --- | --- | --- |
| FLOOR FF diffuse one flight | BEAMD held member, all actions | 0.269 / 0.266 |
| E2P FF glossy one flight | BEAM held member, directional action | 0.189 / 0.186 |
| E2P FF glossy one flight | BEAM held member, narrow action | 0.180 / 0.178 |
| E2P FF point-light driven one flight | LIGHT held, all actions | 0.107 / 0.113 |

The separate 1268101 E2P held point-light intensity edit scales RGB by (1,0.4,0.2) at fixed source position and geometry. Updated and stale relative L2 against the correspondingly scaled independent linear physical target are 0.096 and 1.453. Output and terminal scaling agree to (6.48	imes10^{-8}) and (2.05	imes10^{-7}) relative L2, respectively. Sender and receiver hashes remain fixed. This establishes fixed-geometry RGB intensity reuse for this held input. Light pose changes and rigid geometry edits were not exercised.

## Existing physical renderer

The [fixture protocol](../../experiments/ecro_use138/protocol.json) was committed at `5d78e5df`. Native 512 × 512, independent 16 spp halves with fixed 16-event depth. No dielectric is present. Fixtures use the original colored checker room and diffuse or standard conductor material inputs. All emitters are centered at the original lamp location and have equal RGB emitted power. Rectangle extent and orientation vary as fixture conditions. The comparison uses the same first-room support and excludes direct roomless camera-to-light visibility. Physical references come from the original independently seeded tagged MIS walker.

| Existing physical comparison | Original / MIS room energy | Debiased RGB L2 | Reference mean-noise estimate |
| --- | ---: | ---: | ---: |
| Point → diffuse | 1.000 | 0.000 | 0.130 |
| Sphere → diffuse | 1.000 | 0.000 | 0.132 |
| Smaller rectangle → diffuse | 1.000 | 0.000 | 0.059 |
| Larger rectangle → diffuse | 1.000 | 0.000 | 0.069 |
| Tilted larger rectangle → diffuse | 1.000 | 0.000 | 0.064 |
| Larger rectangle → GGX 0.24 | 1.000 | 0.005 | 0.096 |
| Larger rectangle → GGX 0.025, 128 spp/half | 0.999 | 0.009 | 0.145 |
| Larger rectangle → ideal mirror, 128 spp/half | 0.701 | 0.270 | 0.165 |

Zero corrected L2 denotes the truncation of a nonpositive debiased squared difference and does not establish exact image agreement. Native diffuse indirect energy is 29–49% of room energy depending on emitter. The larger rectangle moves the visible pattern relative to the point or sphere fixture and still drives indirect transport. GGX roughness reduces the checkerboard's reflected spatial contrast. The near-delta and ideal cases had high reference variance at the first budget, so the two [precision repeats](../../experiments/ecro_use138/precision_repeat.json) used 128 spp per half under `f16fb53b`.

The ideal mirror reproduces a reflected wall pattern but loses approximately 30% of room energy in this test. In `render_n_split`, the original NEE step excludes delta surfaces and hits on the emitter terminate without an emitter-radiance contribution. Tagged MIS includes emitter hits after a delta reflection. The direct reflected light is absent in the original room walk by construction. This is a physical estimator coverage issue rather than learned opaque capacity evidence. The guarded resolution, seeds and original metrics remain recorded for both sample budgets.

## Qualification frontier

| Capability | Existing result |
| --- | --- |
| Basic diffuse response | Learned execution and coupled action established on the original FLOOR cohort; separate full-room physical render. |
| Directional material response | Learned held glossy beam and point-light response on E2P; physical GGX roughness witness has wider material coverage. |
| Diffuse and glossy interreflection | One learned sender → geometry flight → terminal receiver on the two original cohorts. The room walker demonstrates physical interreflection independently. |
| Sharp interreflection and texture | Physical GGX and mirror structure visible; ideal reflected emission is incomplete in the native room estimator. A learned sharp textured scene or repeated learned reflection remains unqualified. |
| Area-light transport | Physical finite emitter integration has measured evidence on area, tilt and indirect light. Existing learned point-source transport was executed, and learned area-source transport remains unmeasured. |
| Frozen-weight reuse | Same-position light RGB intensity edit has measured learned evidence. Rigid geometry and moving-source learned edits remain unqualified. |

Representative physical native timing at 512² is about 0.14–0.15 s for warm 16-spp diffuse/rough halves and 1.06–1.13 s for 128-spp sharp/mirror halves on RTX 5080. Torch tracks 4.5 MiB during the room test and excludes Dr.Jit/OptiX allocations. The learned Torch peak is 2.52 GiB in the original FLOOR wrapper replay and 1.65 GiB for E2P. These timings cover distinct workloads and do not establish whole-scene learned performance.

## Reproduction and review

Run `python experiments/ecro_mch130/opaque130.py results/coflo138/primary/stock_floor.json`. For E2P call its `regression` with `group_name="E2P", arms=("FF",)`. Run `opaque_views.py` and again with `--precision-repeat`, then `stock_light_scale.py` in [the evidence harness](../../experiments/ecro_use138/). Sources and frozen checkpoints are read only. Raw data is under `results/coflo138/primary`. The [review HTML](../../evaluation/138/index.html) and [PDF](../../evaluation/138/index.pdf) show the physical views and separate learned measurements.

## Review image correction — directly visible emitters

WL130A's complete frame already added primary emitter radiance separately from its room walk. WL130B inherited the camera handling and excluded direct emitter visibility from its matched loss families. The first WL138 room-only montages omitted the camera-visible emitter term, making the finite lights look black. Both displayed rows now add the same saved tagged MIS primary-emitter layer. The quantitative comparisons still use the room-only estimand. This display composition does not add reflected emitter radiance to the native room term, so the measured ideal-mirror discrepancy remains visible. The saved native and reference transport arrays require no rerender.

## Continuation — original WL84 and WL101 scenes

The owner selected the original WL84 evaluation scenes and both the WL101 Mirror Like and SSS scenes. The continuation starts at `fef54134` with the same WL130B-era baseline (`fbfe0e78`). The [protocol](../../experiments/ecro_use138/fixtures_84_101.json) was frozen in `91919dee`. The selected WL101 edits are the first consecutive pair of each first timed tour, Mirror Like 0 → 1 and SSS 0 → 2. The original cameras, lights, materials, geometry and edits are used. Every frame is 512 × 512 with 512 spp, split across two independent 256-spp streams. No new scene or transport model was added.

WL84 uses the original three held cases at pose 0. The sphere and cube use the original `Lay81` material. The WL83 material descriptors were regenerated from the frozen material seed and original WL81 data. The resulting material-population metadata exactly matches the archived metadata. The physical comparison uses the existing CoFLO camera walker at three NEE vertices and the independent WL84 Mitsuba path estimator at maximum depth four. The point emitters have no directly visible emitting surface. The evidence harness broadcasts the single-packet camera origin across each ray batch.

Initial attempts aborted with Dr.Jit loop recording disabled by the D01 import. With both loop and virtual call recording disabled, a 32 × 32 smoke run passed but the 512 × 512 run did not finish its first reference image. An isolated full-grid diagnostic tested all four combinations. Loop and virtual-call recording together completed, the two mixed modes aborted, and the fully unrecorded mode timed out. The unrecorded primary attempt was terminated without scoring. Revision `4ce89b8e` restores both flags only within the WL84 evidence harness. The 512 × 512 four-spp smoke run passed both estimators, then the two frozen 256-spp streams per estimator ran with both flags recorded. The scene, seeds and scoring protocol were retained.

| WL84 original case | Object energy ratio | Highlight energy ratio | Object raw relative L2 / reference split noise | Object debiased relative L2 |
| --- | ---: | ---: | ---: | ---: |
| `test83_iid_1_L2` | 0.9984 | 0.9975 | 0.1236 / 0.0873 | 0.0127 |
| `test83_iid_0_L2` | 1.0008 | 0.9996 | 0.0649 / 0.0457 | 0.0072 |
| `test83_hard_1_L1` | 1.0002 | 0.9974 | 0.0515 / 0.0375 | 0.0098 |

Each object's integrated energy differs by less than 0.17% and the three highlight energy ratios differ by at most 0.27%. The raw pixel residual is 5.1–12.4% relative L2. The independent split cross-product estimates a 0.7–1.3% residual after subtracting the contribution of sampling variance. The visible highlight location and shape agree at the review scale. This comparison covers the original point-light estimates at the matched depth and the same stochastic coating model. No learned closure was involved.

WL101 uses `pt100.Ctx` in physical camera mode with six events and the original asset and light configuration. Mirror Like retains its GGX panel at α = 0.01. SSS retains the index-matched, homogeneous sphere and its original first-exit random walk. E1, E2 and H are contributions from the first, second and third through sixth scattering events. The control reuses the pre-edit *image* and compares it with the updated physical reference. The same-pixel receiver masks cover 101,983 panel pixels and 49,660 sphere pixels visible in both states.

| WL101 receiver and edit | E2 relative L2 change / split noise | H relative L2 change / split noise | H signed mean change |
| --- | ---: | ---: | ---: |
| Mirror Like panel, 0 → 1 | 0.698 / 0.019 | 0.602 / 0.512 | −1.28% |
| SSS sphere, 0 → 2 | 0.111 / 0.089 | 0.117 / 0.110 | +0.38% |

Relative changes use the edited reference norm in linear RGB. Mean changes use the edited mean. Split noise is the norm of the difference between the two independent edit estimates divided by two and normalized by the same reference norm. The panel's E2 signal substantially exceeds split disagreement. Its spatial E2 change is large even though integrated energy changes only −0.53%. The H difference image shows shifted checker edges in the panel reflection, alongside substantial pixel-level Monte Carlo variation. The SSS H difference is visible around the edited boxes and largely unresolved within the sphere mask. These results describe the two selected edits.

### Learned qualification on the selected fixtures

| Fixture | What ran | Current learned admission |
| --- | --- | --- |
| WL84 coated materials | CoFLO physical walker and original layered physical reference | The current OpaqueK checkpoints have no binding for the held coating descriptors, scene hit banks or receiver domains. |
| WL101 Mirror Like | Original material and rigid-edit physical reference with separated transport orders | The panel and checker floor use the original per-patch physical closure. The current learned chain has no binding for these receivers and no outgoing operator after the terminal readout. |
| WL101 SSS | Original volumetric physical reference before and after the rigid edit | The OpaqueK boundary has only the exterior reflection branch. It has no response for transmission through the index-matched volume. The existing dielectric response belongs to a different material contract. |

The original OpaqueK result establishes one learned sender → geometry flight → terminal response on its frozen diffuse and glossy cohorts. Its terminal 21 values do not form an outgoing field for another scatter. Repeated learned interreflection, sharp reflected textures, moving-source transport and frozen-weight rigid-geometry reuse remain unqualified. The selected scenes use existing point or spot sources. The earlier WL138 sphere and rectangle measurements provide the physical area-light evidence, while the current learned source path still has the original point-source acquisition. No historical learned checkpoint or integration model ran in this continuation.

### Reproduction and review

Run `python experiments/ecro_use138/existing_fixtures.py wl84` and the same command with `wl101` in the CUDA environment. The local runs used Windows build 26300, RTX 5080 driver 610.88, Python 3.11.9, Mitsuba 3.5.1, Dr.Jit 0.4.6, NumPy 1.26.4 and PyTorch 2.8.0+cu128. The frozen protocol records the split seeds, and `wl101.json` records the original configuration hash and both poses and light configurations. Raw arrays and launch logs are under `results/coflo138/wl84_wl101`.

At 512 × 512 and 256 spp per half, measured WL84 wall times were 13.3–31.7 s for the stock walker and 4.8–10.9 s for the historical physical reference. The harness batches and readback differ, so these timings document the render cost of the verification. The warm second WL101 half took 2.0–2.1 s for Mirror Like and 4.3–4.5 s for SSS across the two states. No scene-level learned timings were measured.

The [review HTML](../../evaluation/138/wl84_wl101/index.html), [PDF](../../evaluation/138/wl84_wl101/index.pdf) and [manifest](../../evaluation/138/wl84_wl101/manifest.json) preserve the physical comparisons and source hashes.
