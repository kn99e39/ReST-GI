# Worklog - WL123C ECRO Internal Factor Utilization

## 1 Question and scope

The 2026-12-09 owner brief assigns WL123C to the WL123 lineage. It tests two bounded uses of the frozen ECRO internals after
WL123B's negative same-state radiance interpolation. The owner approved the local RTX 5080. No new weights, rank, source
resolution, output resolution, learned residual or production code changes are in scope.

The starting dielectric HEAD was `164e9f18`. The main-branch inspection pointer was `ebe71411`. WL123B's frozen
A_STOP remains historical evidence. The current work is on the existing `d01` worktree.

## 2 Stage A implementation and semantic audit

- [ECRO v0](../../experiments/ecro86/model86.py) concatenates the physical bin-centre direction and a learned 13-component bin
  embedding with the patch token. The outgoing and incoming heads produce separate positive factors. The token contains
  geometry/material information and message passing over discrete flight relations. Training evaluates predicted final HIGH;
  it does not directly regress pointwise Bq or the receiver incident E1.
- [WL112](../../experiments/ecro_sss112/model112.py) uses the mean of the shared sub-patch head as the intermediate coarse
  factor. Its sub-patch parameters participate in intermediate transport through that mean. This is the exception to the claim
  that refined factors are used only at final readout. The exact-address sub-patch response to u still lacks separate labels.
- [WL113](../../experiments/ecro_sss113/model113.py), [WL115](../../experiments/ecro_sr115/model115.py) and the
  [Gen117 path used here](../../experiments/ecro_rt117/gen117.py) generate distinct coarse a, dense a_sub and active a_ch heads.
  Coarse a contracts with u for Bq and with y at the final coarse decoder. Dense and child factors contract with y in the
  released path. The WL115 OWN training losses supervise single-flight output and higher-order output against f2 and fhF for
  each supported decoder. In particular, the supervised single-flight child image is a_ch applied to c-transformed E1.
  There is no direct child supervision against a_ch applied to source activation u. The common latent dimension makes the
  proposed contraction well-defined and source-linear. Its first-event accuracy requires measurement.
- The relation builder computes actual world intersections and ray directions. Gen117 consumes hit IDs and direction bins.
  WL123C captures the local direction and exact CAR parent/child coordinates while constructing the same native rays.
  It reproduces the legacy hit/bin records before candidate evaluation and times the retained metadata path separately.
- WL115 CAR1/CAR2 are trained SSS-room checkpoints with dense and child heads (24,000 training steps each). WL86 8601/8602
  are trained coarse checkpoints on the sharp glossy fixture. The dielectric line contains oracle/EXC tables and fixed-geometry
  free-factor experiments. Those results do not establish compatible, qualified trained ECRO dielectric checkpoints.
  WL123C performs no new dielectric fit.

## 3 Frozen comparisons and preflight

H1 holds the patch token fixed, uses the actual world direction projected into the sender's existing local frame, and
interpolates only the learned bin embeddings before reevaluating the unchanged outgoing head. Azimuth wraps and the last
half-bin blends to its ring mean at the pole. The baseline is used behind the trained patch-centre hemisphere. Tests cover
the original bin centres, normalisation, seams, unit directions and source superposition. The matched linear factor and
radiance controls have the same interpolation weights and fixed u, so their outputs must agree.

H2 uses the existing dense/child heads with u at the original exact spatial address and retains the native CAR blend on active
children. Coarse sender, native refined final only, refined intermediate with coarse final, and refined intermediate with native
final are compared. H1 and H2 are independent. Both retain the original weighted geometry flight, c and global response.

The physical reference evaluates the one-event sender at the actual relation hit and uses the unchanged flight weights to
form a component-matched E1. WL115 uses the contact-valid renderer. The second-event ballistic term is outside this reference.
WL86 uses the renderer with the existing frozen local ER. The two FRESH WL115 fixtures N5 and N6 and the WL86 held-out E2_T1
stress fixture were fixed before primary evidence. The original 3% WL115 camera tests are used for camera interpretation.
No dielectric 0.05 criterion is transferred to these fixtures.

Development ran on F0/F1 and WL86 E1_T0. At F0, all 524,651 valid relation rays reproduced the native hit/bin addresses.
The learned-bin-centre and equivalent post-head controls reached relative L1 of 2.97e-8 and 4.25e-8. The renderer reproduced
the native final reduction to the numerical floor. After batching independent PCG sequences at the pinned SSS hits, F1
reference split disagreement fell to 0.123 in the measured E1 target at 256 paths per half. The direct per-ray split
disagreement was 0.286 and is reported separately. The E1 precision threshold is 0.20. Each tested gain must also be present
against both independent physical halves. N7 W0 exercised one original-scale two-seed camera readout, at 6.46–7.95 s per seed.

The [frozen protocol](../../experiments/ecro_if123c/protocol123c.json) records checkpoint hashes, seed sources, candidate
definitions, primary fixtures, evaluation rules and original archived image inputs. Primary results are stored in
`results/if123c/primary/` in worktree `d01`.

## 4 Stage B and C measurement

All six physics records passed the code contracts and target E1 reference precision gate. The two SSS physical reference
halves used 256 independent samples per sphere-hit query. The 1,185 N5 and 2,044 N6 near-floor sphere hits had E1 split relative
L1 of 0.107 and 0.041. The unpooled direct per-query disagreement was 0.253 and 0.099. The deterministic ER sharp panel
reference had 10,153 valid query hits and zero split disagreement. No physical probe reported a bad origin. The qualified
decision compares candidate errors against both reference halves using the fixed gain and shape rules.

Target relative L1 is shown as direct sender / E1 after gathering only the target sender contributions.

| Fixture and checkpoint | Coarse sender | Matched post-head/radiance | H1 pre-head | H2 refined sender |
|---|---:|---:|---:|---:|
| SSS N5 CAR1 | 1.1478 / 1.0402 | 1.1478 / 1.0402 | 1.1478 / 1.0402 | 1.6223 / 1.5148 |
| SSS N5 CAR2 | 1.1389 / 1.0314 | 1.1389 / 1.0314 | 1.1389 / 1.0314 | 1.6324 / 1.5249 |
| SSS N6 CAR1 | 0.8370 / 0.6796 | 0.8222 / 0.6718 | 0.8268 / 0.6772 | 0.8007 / 0.6025 |
| SSS N6 CAR2 | 0.8112 / 0.6326 | 0.7961 / 0.6257 | 0.7954 / 0.6272 | 0.8279 / 0.6775 |
| Glossy E2_T1 8601 | 1.2802 / 1.2364 | 1.2680 / 1.2310 | 1.2384 / 1.2007 | — |
| Glossy E2_T1 8602 | 1.2063 / 1.1595 | 1.1898 / 1.1471 | 1.1616 / 1.1191 | — |

**H1.** Post-head factor and radiance interpolation agree to the focused-test tolerance. Evaluating the unchanged nonlinear
head before radiance reconstruction produces a different field. Its whole-query relative L1 change from matched interpolation
is 0.0039–0.0069. On the glossy panel, the pre-head candidate modestly reduces direct and E1 errors, but the target direct gain
against the coarse sender is only 0.0418 and 0.0447 (about 3.3% and 3.7%). Angular unit-flux shape improves over coarse
(1.6212 to 1.5905 and 1.4498 to 1.4229), while the matched radiance interpolation has less shape error (1.5866 and 1.4059).
The strongest angular bin does not move for either seed. Target flux decreases from 48.4% to 44.9% and from 54.8% to 51.3%
of reference. The SSS target response is effectively unchanged on N5 and only weakly changed on N6. The H1 gate passes
0/4 SSS and 0/2 glossy cases.

**H2.** Replacing the intermediate sender changes the actual weighted flight. Across the SSS runs the resulting E1 differs
from the original by 9.1–12.4% relative L1. Whole-receiver E1 error improves in every case (coarse 0.132–0.145, refined
0.077–0.089). The near-floor target disagrees with this global average. N5 target error rises in both direct and gathered
measurements for both seeds. For N6 CAR1, target E1 improves by 0.0771 and angular shape improves while direct error reduces
by only 0.0363, below the required 5% of its coarse error. N6 CAR2 worsens by 0.0449 in E1. The H2 angular peak moves to
diagnostic bin 12 in both N6 cases, while the reference peak is bin 101, and its aggregate flux increases from 57.9–60.0% to
72.8–83.2% of reference. Thus the refined heads carry usable variations in the whole-scene E1 estimate, but their final-output
supervision does not give a consistent one-event sender on the near-contact target. The H2 gate passes 0/4.

The result separates direct accuracy from downstream compensation. In particular, whole-scene incident error and target
sender accuracy can move in opposite directions. Shape metrics use normalized weighted projections and do not introduce
new runtime state.

## 5 Camera diagnostics after the physical gate

Stage D practical admission did not open. The predeclared camera diagnostic still followed the independently substituted
sender through receiver c, the unchanged global term and the actual final readout. The N5/N6 diagnostics use the matched
archived 512 x 512, 4,096-spp WL115 reference passes and 24-event target. Candidate and reference LOW differ by at most
2.42e-8 relative L1. The native CAR HIGH replay agrees with the archived output within 2.62e-8 relative L1.

| Fixture | Native near HIGH / complete L1 | H1 near HIGH / complete L1 | H2 sender and refined final near HIGH / complete L1 | R1L windows native / H1 / H2 |
|---|---:|---:|---:|---:|
| N5 CAR1 | 0.0411 / 0.0339 | 0.0403 / 0.0333 | 0.0433 / 0.0358 | 183 / 178 / 294 |
| N5 CAR2 | 0.0416 / 0.0343 | 0.0402 / 0.0332 | 0.0469 / 0.0387 | 349 / 321 / 336 |
| N6 CAR1 | 0.0277 / 0.0235 | 0.0274 / 0.0232 | 0.0341 / 0.0289 | 10 / 6 / 3 |
| N6 CAR2 | 0.0269 / 0.0227 | 0.0265 / 0.0224 | 0.0319 / 0.0270 | 45 / 38 / 6 |

The original full WL115 3% gate fails for every native and substituted arm in these four views. H1 gives a small paired
near-region image improvement, at most 0.0014 HIGH L1. H2 with the native refined final decoder increases near HIGH L1 in all four
runs, even where R1L failing windows decrease. Against the coarse sender and coarse decoder, H2 intermediate-only near HIGH L1
changes from 0.3217/0.3447 to 0.3222/0.3483 on N5 and from 0.2696/0.2703 to 0.2280/0.2280 on N6. The native refined final decoder
already brings these four errors down to 0.0269–0.0416 using the coarse sender. Adding H2 to the refined final decoder erodes part of that benefit on all four views.

On glossy E2_T1, the reduced-budget paired ER image diagnostics yield native → H1 HIGH errors of 0.07280 → 0.07288 and
0.07235 → 0.07240 for 8601 and 8602. Complete-image errors stay about 0.0169 and 0.0168. The modest direct-panel improvement
does not carry through to better whole-image L1. The two 256-spp diagnostic streams do not adjudicate the historical WL86
high-spp sharp-region gate.

## 6 State, GPU cost and edit check

These are synchronized RTX 5080 wall-time medians for the current experiment-local implementation. Address capture includes
geometry traversal and collection. The synchronized head/response measurement includes its own stencil computation. The separate
stencil-only row is a diagnostic and should not be added to the same call.

| Component | Measured range |
|---|---:|
| Cold checkpoint loading | 53–60 ms |
| Warm native relation build | 8.35–8.54 ms |
| Relation capture with continuous coordinates | 14.10–17.58 ms |
| Patch tokens | 0.60–0.66 ms |
| Full frozen factor generation, CAR / WL86 | 16.12–18.35 / 1.55–1.61 ms |
| H1 stencil construction alone | 7.37–7.83 ms |
| H1 pre-head and sender response, including on-demand addressing | 13.50–14.63 ms |
| H2 sender table formation / gathering | 1.57–1.73 / 1.22–1.28 ms |
| Weighted E1 reduction | 0.05–0.14 ms |
| Receiver consumption and final tables, CAR / WL86 | 1.76–2.39 / 0.19–0.20 ms |

H1 retains 5.98–6.01 MiB of local directions for the captured valid rays plus 3.99–4.00 MiB for the compact-to-native index
as implemented. The audit also captures about 6 MiB of raw hit positions, which the pre-head evaluation itself does not read.
The existing tokens and radiance resolution are preserved. H2's parent/child addresses are about 1 MiB packed and about 8 MiB
in the two GPU int64 arrays used here. Its extra evaluated sender radiance table is 25.76–28.11 MiB. The 412–450 MiB of refined
factor arrays were already produced by the final-only generator in these fixtures. Retaining them across updates and fusing
the sender evaluation are separate resource decisions.

A 20 mm rigid lift of F0 changes 4,036 hit-ID slots. The moved context's hit IDs and direction bins agree with the native
builder. An independent rebuild of the moved context matches all inspected query arrays bit for bit, including exact
position, local direction, parent cell and child. This validates the rebuilt metadata path. It does not establish a selective
update or a learned dynamic GI timing. Final readout ran on the actual camera prefix for all arms. The SSS shared multi-arm
camera batches take about 6.39–8.11 s per 4,096-spp seed. They are offline evidence, with no per-frame deployment timing inferred.

## 7 Architecture verdict and reproducibility

- **H1 pre-head evaluation:** NOT_SUPPORTED on qualified SSS (0/4) and glossy (0/2) records. The existing nonlinear head genuinely
  changes the continuous response. On these cases it provides no material, consistent gain over coarse plus matched post-head
  controls.
- **H2 refined sender utilization:** NOT_SUPPORTED on the qualified SSS targets (0/4). Improved global E1 shows the refined outputs
  have information the coarse sender omits. Its use with u fails the preregistered direct target and downstream quality checks
  under this fixed construction.
- **Learned applicability:** actual CAR1/CAR2 and WL86 8601/8602 parameters, source encoding, receiving factors and camera ownership
  were preserved. The comparison closes these two mechanisms on the tested fixtures.
- **Dielectric applicability:** NOT_EVALUATED. No qualified trained dielectric asset was available, and no fitted control was run.
  The WL119B, WL120 and WL123-family dielectric oracle results retain their original interpretation.
- **Quality/cost feasibility:** neither independent mechanism was admitted to practical deployment validation. There was no
  combined arm or candidate adoption.

The freeze is `5c06f7c6` on `ecro_dielectric`. Local execution ran independently in `d01` from 22:20:41 to 22:23:08 KST.
Its six physics records, six paired camera records, shared physical reference files, retained tables, `summary.json`,
`rigid.json` and `chain.status` are under `results/if123c/primary/`. The supplementary source scaling and zero checks, run
after the frozen primary analysis, gave at most 4.87e-8 relative L1 for a 1.75x input and exact zero for zero input.
The [reviewer package](../../evaluation/123C/index.html)
includes renders, shared-scale residuals, directional profiles, the PDF and checksum manifest.
