# WL118K — MIS physical reference qualification and opaque BMW27 fidelity

2026-12-10 · `ecro_lr3_adapter` · RTX 3090 on LabServer69

## Frozen question

After reducing physical-reference uncertainty and removing dielectric geometry in a separate owner-provided scene, determine whether repeatable HIGH transport error persists with the existing native BMW27 oracle. The comparison uses the existing pre-dielectric ECRO representation and camera readout. WL118K does not train a generator or change the production estimator, table layout, partition rule, angular bins, Global Operator, or material rules. The sealed evaluation and historical WL118B–J records are preserved.

## A. Owner-operated experiment

Authenticated the original 142-shape BMW27 export, camera export, 20,911 native patches and 64 direction bins. The archived native oracle uses `slot = parent × 64 + bin`. Each of the four Balance MIS arrays has 512 proposals per slot, historically matched seeds 1668000000–1668000003 and identical accepted counts at every slot. Generation used WL118J's independent probe implementation, in launches of four proposals per slot. Per-slot totals are the accepted-count mean, with a zero value for an empty slot. Probe event 1 gathers the interaction but owns no emitter energy. Probe events 2–95 map to camera events 3–96.

The 640×360 owner images use cameras 00, 02 and 03. The two native MIS table halves share a 1,024-spp native camera prefix stream (seed 187200 + camera index). The old NEE physical reference is the mean of a saved manual half and a second 4,096-spp half (seed 118100000 + camera index). The first half and NEE oracle match the archived manual arrays exactly. That manual file does not separately authenticate its first-half seed. The owner-reported generation time of approximately 186 s per native table is historical. Source, tables and image arrays are pinned by hashes in [owner evidence](../../evaluation/118K/owner.json).

| Camera | NEE native rel L1 | MIS native rel L1 | NEE ref half disagreement | MIS table half disagreement | MIS signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 | .490 | .467 | .443 | .065 | −2.32% |
| 02 | 7.102 | .753 | .646 | .058 | −2.60% |
| 03 | .478 | .423 | .498 | .031 | −13.26% |

The retained owner metrics use RGB relative L1 in linear HDR, each against its recorded denominator. Camera 02's historical NEE native signed bias is +630.23%. These comparisons establish the run's observed removal of catastrophic overestimation. They do not qualify the old NEE reference or establish native representation fidelity.

## B. Camera estimator

At scatter event `k`, light sampling contributes `beta · f_cos · (Le / p_light) · p_light/(p_light + p_bsdf)`. When the BSDF continuation at that same vertex hits an emitter, the sampled BSDF throughput includes `f_cos/p_bsdf` and the hit uses the reciprocal weight `p_bsdf/(p_light + p_bsdf)`. Both scores use solid-angle PDFs for area lights. Visibility is enforced on the NEE shadow ray and the BSDF continuation's first hit. Delta emitter sampling uses unit weight. Both continuous strategies share the NEE-accessible outgoing hemisphere and existing valid-surface test.

A hit after event `k` belongs to event `k`. The additional intersection at depth 97 can credit event 96 and cannot scatter again. Direct camera emission E0 is exported separately. E1+E2 is LOW and 3–96 is HIGH. The historical walk can continue through a valid delta or null sample. Its direct emitter connection is outside the inherited NEE-accessible scatter domain and is excluded from both strategies. No roulette, radiance clipping or deletion of rare samples is used. This contract describes the native pre-dielectric integral. The original-scene estimator does not claim general dielectric or arbitrary volumetric rendering.

## C. Qualification checks

- Diffuse one-event illumination measured .21254770 ± .00012413 for Balance MIS, against .21235018 by independent solid-angle quadrature. The independent NEE and BSDF-only estimates were .21236566 ± .00003366 and .21259232 ± .00113462.
- The `alpha=.015` glossy fixture measured 2.08140668 ± .00125451 for Balance MIS, 2.10648737 ± .02878021 for NEE and 2.08451456 ± .00035090 for BSDF only. The predeclared five-standard-error pair tests passed. BSDF hits supply 88.51% of Balance MIS energy in this fixture.
- The directly visible emitter gives E0=3 per channel with zero E1. A black occluder leaves E1 exactly zero. Extending the cavity from two to three events adds positive HIGH without changing any E0–E2 value on paired lanes. NEE and BSDF contribution sums match event sums. The solid-angle PDF reconstruction uses 4,096 proposals, with maximum relative reciprocal/Jacobian differences 3.24e−7/5.73e−7.
- The new implementation in NEE-only mode agrees with the historical tracer on all camera/depth buckets. Maximum relative L1 across the three views is 8.28e−21. The production-style native lookup is separately compared against `frame9` on a paired prefix stream in each scene.

## D. Owner amendment and scene isolation

The owner directed reuse of `~/bmw27_scenes/scene_v2_original/` and `~/bmw27_scenes/scene_v2_noglass/`. Commit `6edb7683` adds a validation-only audit and uses those paths for the subsequent owner-scene runs. The pre-amendment scene audit and aborted opaque prebuild log are kept. No completed opaque table from the pre-amendment path enters the evidence. Original reference samples already drawn from the legacy original path remain eligible after verifying byte identity of XML, camera export and every referenced original mesh.

The audit compares ordered XML elements after excluding the eight manifest-listed shapes. Each retained mesh is byte-identical. The emitter and camera configuration are shared, with no added geometry or changed material. Two window meshes and two headlight covers use `thindielectric`. Two headlight interiors and two headlight lids use `roughdielectric`. The diffuse bulbs whose material name includes Glass are retained, as are the chrome reflectors and emitter. Shape, triangle and patch counts are 142→134, 682,552→668,904 and 20,911→19,882. The two scenes are distinct transport problems. The setup does not measure an isolated causal dielectric effect.

## E. Precision and decision rules

Four physical reference streams use a cumulative ladder of 128, 384 and 1,024 spp per stream, adding independent draws at each tier. The camera policy is common across scenes. The original table replicas are reused after authentication. The opaque table replicas are independently constructed from the owner's opaque asset. Each native table is crossed with each of four separate 128-spp readout walks. Camera sampling is shared across tables for the table comparison and independent of physical reference and probe samples. The two factors are also varied separately to estimate table and camera-readout uncertainty.

Compare linear HDR at 1×1, 4×4 and 16×16, summing spatial cells before measuring error at the coarser scales. Report relative RGB L1 and signed RGB energy bias, and estimate normalized L1 of the per-pixel/block standard-error maps. A region and scale qualify if every uncertainty component is ≤10% and reference half-stream energy difference is ≤8%. A repeatable residual additionally requires a positive cross-product of residuals from disjoint reference, table and readout halves, and relative L1 above twice the summed uncertainty. These are prospective operational criteria. They bound claim resolution rather than serving as a formal multiple-comparison significance test.

Cam02 retains the footprint of historical original parent 16682 and slot 1067650. The footprint is defined from camera geometry and a fixed prefix stream rather than an error heatmap. The same screen coordinates are retained in the opaque comparison, with no implied correspondence between the two scenes' patch indices. First-hit material masks are descriptive and do not change the primary precision rule.

Initial estimator/protocol `1d6bc23a`, evidence freeze `0eb4ac71`, locked table scheduling `d84f0337`, owner amendment `6edb7683`. The protocol records exact seed formulas and resource limits. No acceptance rule was changed after observing data.

## F. Original BMW27 measurement

At 1,024 spp per physical stream, the three original views reach the qualified residual rule at 4×4 and 16×16 and remain precision-unresolved per pixel. The largest per-pixel reference SE is 12.51% (Cam02). Relative L1 is 0.339 / 0.404 / 0.255 per pixel and 0.258 / 0.340 / 0.203 at 4×4 for Cameras 00 / 02 / 03. At 16×16 it is 0.206 / 0.303 / 0.189. The new reference lowers Cam02's signed bias for the MIS oracle to −5.21%; the archived NEE oracle compared with the new reference is still +610.16% and has RGB relative L1 6.687. The old aggregated NEE reference differs from the new reference by relative L1 0.520 and signed bias −2.75% on Cam02. These differences mix estimator and historical sampling effects.

Cam02's parent-16682 footprint covers 621 pixels. Its 16×16 relative L1 is .773, with 5.57% reference SE, 5.01% table SE and 11.07% readout SE. The footprint of slot 1067650 covers 183 pixels and has still higher readout SE (17.01% at 16×16). The archived colour band and wheel-rim errors are visible in the paired render, while formal attribution for the historic fender footprint remains unresolved. Owner asset validation identifies the event-2 object for this slot as `carShell__00__CarShellNew`.

The original-region audit `b22231d7` recomputes the primary metrics from all independent saved replicas, then adds exact shape-name masks. The broad original exploratory body selector omitted the `carShell` identifier. The new painted-shell mask is separate and does not replace a primary region, change a precision threshold or alter the original arrays. Original-camera readout relative L1 against the paired `frame9` check is at most 2.45e−8.

Using the same half-to-half spatial L1 definition as the archived owner metrics, the new original MIS reference gives .192 / .219 / .182 versus the old NEE .443 / .646 / .498. Each new half has 2,048 camera samples per pixel. The historical sample budgets are different and the first old half has incomplete seed provenance, so this is observed convergence evidence, not an equal-spp efficiency ratio. The largest new half energy imbalance is 0.0601%.

## G. Opaque BMW27 measurement

Each opaque native table uses 651,493,376 proposals (512 per native slot). Accepted counts span 624,528,479–624,548,471. Four independent tables have 728–742 empty slots each. The native lookup passes its paired implementation identity check. Four independent 1,024-spp MIS camera streams per view give full-frame half relative L1 .156 / .220 / .181. Camera 00 qualified at the pixel scale. Cameras 02 and 03 qualified at 4×4 and 16×16, with unresolved pixel-scale precision.

| Camera | Pixel HIGH rel L1 | 4×4 HIGH rel L1 | 16×16 HIGH rel L1 | Signed RGB bias | 16×16 ref / table / readout SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 | .383, qualified residual | .301 | .246 | −17.41% | 0.70% / 1.24% / 0.56% |
| 02 | .408, precision unresolved | .344 | .306 | −4.98% | 0.95% / 2.45% / 0.82% |
| 03 | .259, precision unresolved | .206 | .192 | −12.65% | 0.70% / 1.13% / 0.62% |

At 16×16 the independent residual RMS is .385 / .479 / .276. A supplemental diagnostic scales each native HIGH image to the physical total HIGH RGB energy. Its 16×16 relative L1 remains .226 / .309 / .189. This diagnostic uses no material compensation and does not enter the frozen decision. The residual contains spatial redistribution in addition to a net energy bias.

In Cam00 the actual error image shows blue underprediction on floor reflection streaks and mixed under- and overprediction at the bright headlight shapes. Its first-hit opaque reflector mask has a qualified 16×16 residual of .351, with −31.26% signed bias. Cam02 retains a coherent underprediction along the bright fender crease and alternating errors at wheel spokes. Its painted shell has .393 relative L1 with only −1.75% signed energy bias, while wheel rims have .215 relative L1 and −13.84% signed bias. Cam03's floor reflection and rear diffuser/exhaust masks have residuals .447 and .315. Only 4×4 and 16×16 are qualified for the full frame in Cam02 and Cam03. These shape-based masks are exploratory and classify first hits, without claiming that the first surface generates the entire HIGH path. The native back-clamp pixel group also retains a supported residual on each view, with no causal isolation of the clamp.

The inherited Cam02 fender footprint remains unresolved even in the opaque variant. At 16×16, its relative L1 is .873 and the three uncertainty terms are 5.43% reference, 3.67% table and 11.28% camera readout. The scene variant retains the original footprint as a screen region. It neither reuses the original table nor treats the two scenes' native patch numbers as interchangeable.

Opaque reference wall time by view was 152.4 / 156.4 / 156.3 s, and original reference time was 159.9 / 163.1 / 178.2 s. These sums cover reference rendering and checkpoint creation for the independent stages. Opaque native table construction took 194.8, 187.3, 184.2 and 184.2 s. Scheduling overlaps the early opaque table generation with original work on the same GPU, so the replica timings are not an isolated speed comparison. Peak sampled system-wide GPU memory was 5,848 MiB. The original and opaque run folders use about 866 MB and 979 MB respectively. Sequence-level timing, memory, storage and original-versus-opaque byte provenance are in [resource and provenance](../../evaluation/118K/resource_and_provenance.json).

## Interpretation and architecture verdict

The camera Balance MIS estimator qualifies for the inherited visible-continuous scatter integral. The existing native oracle and its native camera readout remain fidelity-limited on the three opaque views at the coarser qualified scales, with an additional qualified pixel-scale result on Cam00. Historical weak/highly variable reference sampling cannot account for these repeatable residuals on its own. The evaluation separates numerical readout implementation identity from systematic projection/readout behavior. It does not isolate spatial averaging, angular averaging, projection measure or inherited admissible-path support as individual causes. Dielectric fidelity, unsupported full-physics transport and learned-generator fidelity are outside this result. No experimental estimator or representation is adopted into the production path.

The [HTML review](../../evaluation/118K/index.html) and its [rendered PDF](../../evaluation/118K/index.pdf) contain actual scene frames, separately exposed HIGH components, signed error, uncertainty maps and local detail alongside the numerical results.

## Reproduction after the owner amendment

The owner-only qualification at `f1c28a91` reran successfully in a fresh scratch directory on LabServer69. It produced the scene validation, owner evidence and estimator checks without producing a new scene. The earlier derived attempt remains an archived setup artifact. Primary results were replayed from the independent banks in all six view/scene pairs, and the same-definition half-stream comparisons were reproduced by `4a2f0c68`. The server evidence chain finished at 03:57:25 KST, regional metric replay at 03:58:34 KST, and fresh owner-only qualification at 03:58:50 KST. Exact input and result hashes, artifact locations and commands are retained under [evaluation/118K](../../evaluation/118K/manifest.json).
