# Worklog — WL137 CoFLO Framework Integration (2026-12-18 KST)

## Implementation approval and development

The owner selected WL130B as the current CoFLO development baseline and requested implementation first. The existing WL130B R0 and R4a frames and probes serve as frozen anchors. Their generation was not rerun. WL132 supplies compatible D01 loading, surface charts, relation endpoints and renderer plumbing. Prior candidate verdicts are preserved. The [design](../plans/WL137_COFLO_INTEGRATION.md) records the physical interfaces.

The scene engine emits finite O, OO, OOO, DO, ODO and DOO contributions, with named WL130A camera-side continuations. The opaque interface uses the WL125B joint 7×7×3×3 incident moments and the WL126D joint 3×3×7×7 outgoing hats across 64 native addresses. The same positive full-angular FF kernel is shared on congruent Lambert D01 patches; RGB albedo is applied once. The full interaction consumes area-light irradiance, actual opaque outgoing queries and exact optical exits. The kernel retains the original factor construction and applies it linearly to incident values. Geometry samples, optical continuations and learned response parameters have independent ownership.

The initial 50-step analytical smoke and 600-step shared opaque fit completed before Amendment 1 arrived. The latter trains on 72 analytic fields and 45 area-light, 46 opaque-flight and 32 optical-exit D01 fields, with independently sampled targets. The area-light target evaluates direct irradiance at the nine output knots. The other two target families use independent samples followed by positive moment reconstruction. Held analytical broad/sharp L2 is 0.197/0.114, and held D01 area-light, opaque-flight and optical-exit L2 against the respective target estimands is 0.207/0.281/0.275. These are development results for a single diffuse response family. Whole-phase training CUDA allocated/reserved peaks reached 2.66/2.86 GiB, including generation of training and validation inputs.

| D01 primary-camera contribution | Mixed sphere | Opaque room |
| --- | ---: | ---: |
| O | 0.084 | 0.084 |
| ODO | 0.120 | — |
| OOO | 0.102 | 0.101 |
| DO | 0.221 | — |
| DOO | 0.383 | — |

Values are normalized linear RGB L2 against the matched positive Lambert moment control at 64², 8 spp, 65,536 optical atoms and native relation κ = 8. The control shares the candidate's spatial resolution and diagnostics do not establish whole-frame physical accuracy. The mixed scene directly exercises learned outgoing → learned response and D → learned O → learned O. The actual error of DOO is higher than DO at this budget.

Frozen-weight recomputation for the sphere move and emitter RGB edit reduces isolated primary-room DO errors relative to stale transport (move 1.834 → 0.154; RGB 0.793 → 0.215). The comparison uses the edited camera geometry and fresh edited moment control in both arms. It establishes bounded full transport rebuilding with the same model SHA-256. Independent full-frame edited-path accuracy, selective recomputation and opaque rigid edits remain open. The room carrier has no movable opaque surface in these fixtures.

## Amendment 1 — after development, before the capacity run

The owner added pre-training functional-capacity and memory qualification. No further affected learned fit was started. The existing implementation and checkpoint remain available as the development arm. The [prospective capacity protocol](../../experiments/ecro_coflo137/amendment1.json) was committed with the integration code at `fd44fbaf`. The capacity executable was committed at `d65cf766` before its run. It uses the original FIX exits of the same smooth trained optical response, independent fit and two test streams at 2,097,152 atoms each, the 7.8125 mm bridge and the first camera-room vertex on the floor.

| Same-hit control | Floor ROI HDR L2 | Camera HDR L2 | Peak relative to bridge |
| --- | ---: | ---: | ---: |
| 7×7 input mass lumping + Lambert | 0.263 | — | 0.854 |
| 7×7 input Gram reconstruction + Lambert | 0.144 | — | 1.058 |
| 3×3 output signed oracle | 0.476 | 0.406 | 0.892 |
| 3×3 output positive oracle | 0.523 | 0.466 | 0.792 |
| 3×3 same-input positive Lambert control | 0.616 | — | 0.450 |
| Trained 3×3 response | 0.673 | 0.641 | 0.382 |
| 5×5 output signed oracle | 0.225 | 0.179 | 0.920 |
| 5×5 output positive oracle | 0.242 | 0.194 | 0.943 |

The independent mean-noise estimate is 0.021. The richer incident mode retains much more of the spatial footprint than the output oracle. In the matched Lambert estimand, the preserved incoming angular detail is not required for the immediate diffuse response. A controlled direction-sensitive probe distinguishes two equal-energy beams in original bin 40. Physical responses 0.886/0.106 become 0.543/0.183 through the current functional moment read; their coarse scalar states coincide. The joint representation retains useful direction information with a nonzero discretization residual. This synthetic action is not a scene-level glossy qualification.

The predeclared 5×5 refinement triggered. It is in the same tensor-hat class, with unchanged patches, angular basis and optical support. Positive 5×5 shape overlap is 0.862 against 0.697 for 3×3; centroid residual falls from 8.56 to 2.77 mm. Both fits still exceed the direct footprint capacity screen. Boundary and interior L2 are 0.218/0.250 for 5×5, against 0.593/0.497 at 3×3. The approximate outgoing target contains irreducible coarse spatial structure relative to the fine bridge. No new learned fit of either output capacity followed.

### Transfer beyond the first receiver

At identical endpoints in native and dense relation banks, 5×5 improves next-receiver irradiance relative to 3×3. The dense fine-field bank mean-noise estimate is 0.688, so those bank comparisons alone cannot qualify a physical transfer accuracy. The independent area-integral diagnostic was committed at `8880e8d9` before collection. It integrates the same piecewise-constant floor fields over the original room geometry with exact emitter and sphere occlusion, where the known convex empty space admits these segments. It samples 72 existing receiver patches, 16 stratified points per patch in each of two independent streams. Its fine-field mean-noise estimate is 0.0053. Next-receiver patch-mean irradiance L2 is **0.114** for 3×3 and **0.039** for 5×5. The learned floor-normal radiance used as an angle-constant proxy gives **0.114**. The actual trained directional transfer is tested separately by the D01 DOO result. These results qualify the measured additional free-space transfer under independent quadrature. They do not qualify the native relation or recover the lost direct spatial concentration.

### Memory and semantics

- On RTX 5080, mixed D01 evaluation peaks at 2.05 GiB allocated and 2.46 GiB reserved. Amendment 1 capture, output evaluation and dense bank diagnostics peak at 1.24 GiB allocated and 1.48 GiB reserved in their own process. Peak Windows working set for the capacity process is 3.77 GiB. Working set measures host residency and CUDA allocator figures measure device allocations.
- Logical persistent port size per 576-patch D01 state is 0.363 GiB for FP64 incident moments, 0.182 GiB for FP32 3×3 outgoing, and 0.505 GiB for FP32 5×5 outgoing. The original 3×3 scene streams path lifetimes and shares the angular response. Dense relation tensors occupy about 173 MiB per diagnostic bank.
- The 5×5 explicit tensor payload is 541,900,800 bytes. Its focused materialization and query peak is about 0.55 GiB allocated. Exact angular-constant evaluation and fully materialized evaluation agree to (9.8	imes10^{-17}) on that oracle. This result covers diagnostic sampling, not a learned 5×5 training peak. LR3 capacity and memory remain unmeasured.
- Selected angular evaluation and full evaluation, patch batching, and incident/geometry superposition agree within (1.81	imes10^{-7}) relative L2. The physical diffuse flux closure is (8.27	imes10^{-10}). The measured learned direct outgoing flux is 0.961–0.988 of the analytic diffuse energy across channels. These checks do not prove passivity for all learned inputs.

## Historical quality and disposition

Scored only the new integrated path at 1,048,576 atoms and 16 camera spp per independent half. Reused the original 256² archive, masks, physical reference, R4a, bootstrap and unchanged original tolerance on S128/S129 and L132/L155.

| Matched family | WL130B archived R4a ε ± SE | WL137 ε ± SE | WL137 energy ratio | Frozen estimator verdict |
| --- | ---: | ---: | ---: | --- |
| Sphere room-first BOUNCE | 0.000 ± 0.005 | 0.382 ± 0.016 | 0.744 | INADEQUATE |
| Lens FIX lens-first plus room-first | 0.000 ± 0.003 | 0.364 ± 0.002 | 0.639 | INADEQUATE |

The unchanged historical path remains the qualified fidelity witness. The integrated learned candidate does not preserve its quality on the matched families. Differences include learned opaque input and output contributions; the table is a matched end-to-end comparison, not an attribution to optical K. The isolated same-hit controls establish a substantial outgoing structural limitation separately. The primary and refinement had positive observable output in their repeated-transfer experiments. Finer positive output capacity improves the transfer diagnostic, while the direct footprint and historic integrated quality still fail.

| Qualification item | Disposition |
| --- | --- |
| WL130B level in the new candidate | **Not supported** on matched sphere/lens families |
| Opaque functional response | **Partially supported** for actual shared diffuse invocation and learning |
| Opaque–optical interoperability | **Partially supported** for executed path signatures, with unresolved fidelity |
| Repeated learned composition | **Partially supported** as a functional mechanism; full fidelity not supported |
| Material and scene scale | **Inconclusive** beyond the congruent, planar diffuse carrier |
| Frozen-weight reuse | **Partially supported** for rebuilt source and sphere-position edits |
| Memory | **Supported** on tested D01 workloads; refined learned training and LR3 are unmeasured |

The owner-selected CoFLO development direction remains in force. No production candidate is adopted. The explicit learned response runs on all represented finite paths; the physical controls remain diagnostics. This batch deferred affected further training under Amendment 1. Practical preservation of the direct footprint with existing chart capacity remains open. LR3 would require a qualified material response and feasible native coupling before a larger run. General mesh optics, full HIGH, and the execution optimization track remain outside the result.

## Reproduction

The [experiment sources](../../experiments/ecro_coflo137/) contain `run137.py train` and `run137.py scene SPH|NONE`, including `--moved` and `--rgb` for SPH. `capacity137.py`, `history137.py`, `flight137.py` and `check137.py` regenerate the diagnostics. `review137.py` and `print137.py` generate the [HTML](../../evaluation/137/index.html) and the [printed PDF](../../evaluation/137/index.pdf) from the same content. Raw files and the original fitted checkpoint are under `results/coflo137/primary`. The evaluation package contains the exact checkpoint hash, configurations, memory results and matched comparison records. The directional-moment metric key in the initial run was corrected from L1 to L2 to match the executed norm.

The WL137 forward response does not instantiate or evaluate `model86`. The original experimental scene and historical stack modules still import it transitively, so this prototype is not independently importable in an environment without those legacy Python modules. The [original brief](../plans/wl137/BRIEF.md) and [Amendment 1](../plans/wl137/AMENDMENT1.md) preserve the owner instructions.

Measured environment was Windows build 26300, RTX 5080, Python 3.11.9, PyTorch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1, Dr.Jit 0.4.6, NumPy 1.26.4 and SciPy 1.17.1.

## Reviewer package update — native 512 × 512 panels

At the owner's request, the opening mixed-room comparison was rerendered at 512 × 512 for every panel. Camera sampling remains 8 spp with 65,536 atoms per optical source. The render uses the same frozen checkpoint, path components, tone transform and scene settings. The original D01 quantitative files, capacity evidence and WL130B comparison retain their original sampling budgets. The [native-resolution montage](../../evaluation/137/composition.png) puts one rendered pixel into one PNG pixel within each panel.

Reproduce with `python experiments/ecro_coflo137/run137.py scene SPH --res 512 --spp 8 --artifact SPH_512`, then run the same review and print commands. The presentation-only render stores its raw arrays in `results/coflo137/primary/SPH_512.npz` and its provenance in [SPH_512.json](../../evaluation/137/SPH_512.json).
