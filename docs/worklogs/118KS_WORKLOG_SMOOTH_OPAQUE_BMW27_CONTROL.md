# WL118K-S — Smooth opaque BMW27 control

2026-12-10 · `ecro_lr3_adapter` · LabServer69

## Frozen question

Under WL118K's qualified camera Balance MIS contract, measure whether changing the opaque BMW27 from faceted to smooth shading materially reduces the native HIGH residual. This is a suffix control of WL118K. The native geometry partition, table and readout use the pre-dielectric ECRO code. The primary comparison uses cameras 00, 02 and 03 at 640×360.

Frozen implementation and decision rule: [protocol](../../experiments/ecro_mis118ks/protocol.json), commit `2479479a`. The [WL118K baseline](118K_WORKLOG_MIS_PHYSICAL_REFERENCE_AND_OPAQUE_BMW27.md) remains the reference record.

## Scene provenance

The archived owner smooth asset at `~/rest_stab118c/bmw/scene_v2/scene_bmw118b_smooth.xml` is byte-for-byte what results from replacing `name="face_normals" value="true"` with `name="face_normals" value="false"` in the authenticated owner original. Its SHA-256 is `e2add024fa0eecc1e79a48bbdfed9fa279d96dc5ae6ba1a9a5a4417f01f58a0a`. The archived owner render `~/bmw_smooth_render_20261210_002009` has one saved reference and oracle mean per view and component. It serves as historical context. The optional original-with-glass comparison would require new qualified runs and was omitted.

The opaque control in `~/bmw27_scenes/scene_v2_noglass_smooth/scene_bmw27_noglass_smooth.xml` composes the same substitution with the existing eight-shape dielectric-removal rule. Both construction orders produce identical XML bytes. Flat opaque XML SHA-256 is `02ed7cfce75b6611b84d9ca7f3dfee712aacd0d2d194f38cda973e1fb52c1ccb`. Smooth opaque XML SHA-256 is `dc28384d33aaaf467cb130343f636a37a37457688a202f9bd866323ee237b994`. The shared camera export SHA-256 is `b9bb83343d2df203f3871943d333c0f8c901481587bb1236238490d1a9b40a5e`.

Every retained PLY file, triangle index, vertex position, material and emitter matches the flat control. Both scenes have 134 shapes, 668,904 triangles, 19,882 patches and 64 angular bins per patch. With face normals disabled, Mitsuba computes and interpolates vertex normals on the welded source mesh. The owner procedure averages across shared vertices, so it can affect hard creases and does not reproduce artist-marked sharp edges. The change produces measurable face-to-vertex normal deviation on 132 shapes. Area-weighted means are 2.14° on the painted shell, 7.95–8.20° on wheel rims, 27.81–27.97° on tyres, 3.81° on rear diffusers and 24.84° on exhausts. No measurable deviation was found on the single planar floor or emitter.

The supplementary scene audit `dea43264` checks the retained mesh files against the original WL118K ledger, compares all native geometry arrays, checks the original and smooth tracer sources for identical content, verifies the WL118J probe implementation hash, and exercises Balance MIS contribution accounting on each camera. Baseline raw banks are checked against their recorded hashes. The smooth exact readout is checked against the inherited `frame9` path. [Scene and changed shapes](../../evaluation/118KS/smooth_scene_validation.json) · [Native layout and estimator checks](../../evaluation/118KS/control_integrity.json)

## Evaluation contract

The inherited camera estimator owns LOW at events 1–2 and HIGH at 3–96. Four independent Balance MIS smooth tables use 512 proposals per slot each and divide by accepted-count means. Four 128-spp readout streams are crossed with all four tables. Camera references use four independent streams and the same cumulative 128 / 384 / 1,024 spp per stream, checked against the same reference precision gate. The uncertainty ledger separates physical reference, native table and native camera readout. The flat raw banks are reused from WL118K. No historical metrics or artifacts are rewritten.

The seed namespaces are 1973000000 + replica for tables, 1971000000 + 10000 × view + 100 × replica + tier for reference banks, and 1974000000 + 10000 × view + replica for readout streams. The first-hit mask seed is the same as in WL118K, 1966000100 + view. Its named first-hit masks and the fixed Cam02 fender screen footprints must match the flat masks exactly. The native back-clamp mask can change with shading and is retained as a descriptive per-scene measurement.

At 1×1, 4×4 and 16×16, WL118K's inherited rule qualifies the individual residual. A cross-scene change is supported only when both sides qualify, the absolute relative-L1 delta exceeds twice the sum of the six reference/table/readout uncertainty terms, and both independent halves agree with the direction of the aggregate delta. A material reduction is a supported reduction of at least 25% of the flat relative L1. Within the summed uncertainty the outcome is no resolvable change. Signed bias and energy-matched relative L1 are read separately. The degree of agreement does not establish statistical equivalence for smaller differences.

The qualitative report preserves the flat opaque WL118K tone scales for total, HIGH, signed and absolute error, and standard-error maps. Crops use that same report's screen bounds and display scaling. [Inherited exposures](../../evaluation/118K/visual_scales.json)

## Full-frame results

The chain completed on 2026-12-10 at 15:14:18 KST. All three smooth references reached 1,024 spp per stream. Each encoded table used 651,493,376 probes. The four smooth tables had 624,533,929–624,544,896 accepted probes and 729–746 empty slots. All quantitative masks matched the authenticated flat arrays, including both historical Cam02 masks. The per-scene back-clamp masks differed. All 22 native geometry arrays matched exactly. The maximum relative L1 for the camera contribution-accounting check was 9.76e−9 and the maximum error against the inherited `frame9` readout was 2.49e−8.

The six full-frame comparisons at 4×4 and 16×16 report supported residual in both scenes and no resolvable change. At the pixel scale Cam00 qualifies for comparison. Its smooth residual falls short of the individual support threshold and the paired L1 change remains within its uncertainty. Cam02 and Cam03 do not qualify for pixel-scale comparison.

Each row gives linear HIGH relative L1 and the normalized SE triplet (reference / table / readout, percent).

| Camera | Scale | Flat L1 | Smooth L1 | Δ L1 | Flat SE % | Smooth SE % |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Cam00 | 1×1 | .38322 | .36844 | −.01479 | 8.97 / 2.19 / 6.84 | 9.43 / 2.37 / 6.68 |
| Cam00 | 4×4 | .30137 | .29309 | −.00829 | 2.42 / 1.74 / 1.82 | 2.60 / 1.89 / 1.78 |
| Cam00 | 16×16 | .24558 | .24107 | −.00451 | .70 / 1.24 / .56 | .76 / 1.42 / .53 |
| Cam02 | 1×1 | .40827 | .42083 | +.01255 | 12.58 / 3.28 / 10.45 | 14.03 / 3.09 / 10.83 |
| Cam02 | 4×4 | .34362 | .34548 | +.00186 | 3.35 / 2.89 / 2.79 | 3.71 / 2.61 / 2.89 |
| Cam02 | 16×16 | .30636 | .30684 | +.00048 | .95 / 2.45 / .82 | 1.02 / 2.16 / .92 |
| Cam03 | 1×1 | .25929 | .25757 | −.00172 | 10.43 / 1.60 / 8.12 | 10.66 / 1.72 / 7.79 |
| Cam03 | 4×4 | .20596 | .20681 | +.00085 | 2.69 / 1.34 / 2.12 | 2.73 / 1.44 / 1.96 |
| Cam03 | 16×16 | .19222 | .19115 | −.00107 | .70 / 1.13 / .62 | .75 / 1.22 / .56 |

Full-frame signed bias moved from −17.41% to −16.97% on Cam00, −4.98% to −7.90% on Cam02 and −12.65% to −13.90% on Cam03. Cam02 and Cam03 support a shift toward stronger underprediction under the separate integrated-energy test at qualified scales. After matching total HIGH energy, the descriptive 16×16 L1 is .2262→.2222, .3093→.3159 and .1895→.1819 respectively. The shifts in signed energy leave a substantial spatial component on every view.

## Fixed regions and qualitative evidence

The entries below are 16×16 HIGH relative L1. A dash indicates no reported comparison for the region in that framing. The dagger marks a comparison limited by insufficient precision on at least one side.

| First-hit region | Cam00 flat → smooth | Cam02 flat → smooth | Cam03 flat → smooth |
| --- | ---: | ---: | ---: |
| Painted shell | .199 → .190 | .393 → .370 | .150 → .155 |
| Wheel rims | .167 → .178 | .215 → .242 | — |
| Tyres | .107 → .121 | .168 → .147 | .060 → .225† |
| Floor | .168 → .146 | .193 → .171 | .447 → .402 |
| Rear diffuser / exhaust | .207 → .110 | — | .315 → .300 |
| Historical fender footprint, parent 16682 | — | .873 → .805† | — |

No row in this table clears the frozen material-reduction rule. The smaller apparent shell and floor errors are within the paired uncertainty. Even the large relative decrease for Cam00's rear diffuser/exhaust falls within its summed uncertainty. The largest apparent reduction in a qualified pair is in the old Cam02 `body` mask, which contains 1,221 first-hit pixels from the eight shapes named `Cube__*`. There L1 is .376→.162. The reduction of .213 is short of the .249 support threshold, despite the two independent halves agreeing on direction. Its signed bias changes from +27.26% to +6.02%, a supported energy shift. The separate painted-shell mask covers 122,409 pixels in that view and its relative L1 change is .023.

The inherited Cam02 621-pixel fender footprint achieves 16×16 precision in the smooth scene. Readout SE falls from 11.28% flat to 9.64% smooth, so the flat side still leaves the paired comparison unqualified. The smooth residual itself is supported at .805. The narrower 183-pixel slot footprint remains precision-unresolved.

At the shared exposure, Cam02's physical paint highlight becomes smoother and the rim spokes change visibly. The native HIGH retains the thin blue underprediction on the fender edge and mixed-sign spoke residuals. In Cam00 the headlight errors and floor reflection pattern are visible in both scenes. Cam03 retains localized underprediction near the rear diffuser and exhaust, and the 16×16 floor residual remains .402 with smooth shading. The floor is planar and its own normals are unaffected. Its lighting can still vary through transport from other surfaces. [Matched HTML review](../../evaluation/118KS/index.html) · [Rendered PDF](../../evaluation/118KS/index.pdf)

## Interpretation and architecture verdict

Smooth shading changes the physical appearance and the energy bias of selected views and regions. The supported native HIGH residual largely persists at the qualified aggregate scales. The observed normal changes do not explain the main residual on the tested opaque BMW27 views. The test cannot allocate that residual among native spatial averaging, angular representation, projection or readout. The fixed fender and pixel-scale uncertainty also prevent finer causal attribution.

## Reproduction and cost

The frozen protocol and run code are at `2479479a`, with `dea43264` adding the native layout and input ledger checks. The camera references took 219.0 / 230.9 / 234.8 s for Cam00 / Cam02 / Cam03. Each table took 192.4–194.8 s. The raw smooth bank occupies 961 MB on LabServer69. The sampled peak of 18,525 MiB is system-wide during shared GPU use. Commands, environments, seeds and paths are in [resource and provenance](../../evaluation/118KS/resource_and_provenance.json). The full-precision values, side-specific residual flags and independent half deltas are in [paired comparison JSON](../../evaluation/118KS/flat_vs_smooth.json).
