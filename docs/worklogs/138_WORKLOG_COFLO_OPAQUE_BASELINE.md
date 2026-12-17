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
