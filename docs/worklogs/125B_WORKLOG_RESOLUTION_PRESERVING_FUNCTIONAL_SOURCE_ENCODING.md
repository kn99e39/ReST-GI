# WL125B — Resolution-preserving Functional Source Encoding

## Owner amendment and freeze · 2026-12-10 KST

The amended brief adds spatial and directional source information to the original bidirectional and FSR9 comparison. A–E remain independent comparison arms and F–H add the extended source and matched factorized comparison. The working branch is `ecro_lr3_adapter`. No original WL125B run or separate prior brief was found in the checkout or attachments. The amended brief restates A–E and defines their comparison here. Historical WL124, WL125 and WL125A serve as evidence and checkpoints.

```text
Native patch samples → visible atoms → scalar s[patch,64,RGB] → native Q/P → common global tail
                       └→ beta[patch,64,7×7×3×3,RGB] → positive weighted functional sender
                                                              ↓
                                      Bq[patch,64,RGB] → original C_G (8 rays) → E1[patch,64,RGB]
                                                              ↓
                                           scalar native-E1 restriction of learned functional receiver
                                                              ↓
                                   native CAR or 3×3 FSR9 shape → event 3 + common native global → HIGH
```

Each sample retains patch coordinates u,v, normalized within-bin cosine and azimuth t,p, visibility, and RGB irradiance including the exact native cosine and sample-count normalization. An analytic point-light emitter generates incident-direction atoms. The source encoder integrates each visible atom against the tensor product of four piecewise-linear hats. The node counts are 7,7,3,3 and their support is local. Each atom contributes to at most sixteen coefficients. Coefficients are nonnegative and additive. Their sum per original bin reproduces native irradiance. Shadow support is supplied by the original point-emitter visibility samples and may be disconnected or curved. Its discretization is finite, with no new geometry bins or rays. The primary sender consumes the coefficients directly. A density reconstructed from the same coefficients is an explicit diagnostic for boundary blur only.

Four positive geometry-conditioned response functions select weighted contractions of the source tests for the four original outgoing cosine rings. This factorization gives a learned subdomain response within each native incoming direction and emitted ring. Each weighted source is then applied through the existing WL125A B7 blocks. The matched rank16 variant uses the same source modulation and reference data. A single learned B7 receiver consumes the original scalar E1. Its response is learned against the physical pair projected into the original relation-bin closure and against event 3. The original CAR and FSR9 volume support and blend shapes come from source-independent unit-activation readouts. The normalized local event-3 multiplier applies before camera evaluation. Physical child-level event-3 supervision evaluates both frozen shapes.

The original receiver c and the frozen CAR global factors stay the basis of the global branch. Rendering separates event-3 decoding from the one common global-tail readout, including when FSR9 represents event 3. The WL86 E2 compare uses the original coarse decoder and its held camera masks. Both case families retain native physical LOW. There is no external Neural Full Recompute comparison.

Development qualification exercised 3×3×3×3 source tests, which underresolved strongly position-dependent probe actions. The 7×7×3×3 representation was chosen before primary acquisition and training to sample the physical variation across the original patches. This expands coefficient storage without imposing a compression goal. Commands, splits and acceptance rules are in the frozen protocol. Numerical qualification and rendering run on the local RTX 5080.

## Execution records

The parameterization, learning and physical criteria froze at `d7531aa7`. Camera implementation and the streamed positive source contraction froze at `dad43015`. The GPU rendering contraction commutes the tensor-product sums: evaluating the learned four-axis weights per atom and accumulating their weighted power gives the same result as materializing beta and applying the weights. The implementation streams patches in batches of 96 and does not allocate the logical beta for the full scene. The explicit beta path stays executable for numerical and timing controls. The spatial support and visibility of the per-emitter source samples are identified before either scalar or functional accumulation.

Supplemental diagnostics use the WL121 original 64-bin sphere/lens layout and the inherited LR3 room and coarse runtime where compatible. The dielectric experiment is a bounded Fresnel operator-capacity check rather than a learned material path. The full-room probe is descriptive no-refit transfer of the ER heads using the authenticated LR3 mesh. The amended brief supplies no validated camera-space pillar ROI. White-painted surfaces within 12 cm of the floor provide a separately identified contact proxy if the geometry checks pass. This proxy is not the owner-identified pillar-base artifact. The full room does not supply a matched native CAR/FSR9 checkpoint and support for this transfer. Its scope is coarse A/C/D/F and separate from the prespecified main camera gates.

The runtime uses three warmed synchronized trials per path, at 256² and 32 spp. Intensity-only updates start from measured cached light atoms with power rescaling. Light-position updates recompute physical visibility independently. Geometry edits use the registered WL115 sequence 0→2 and rebuild geometry-conditioned state with the same weights. Device and PyTorch peaks are recorded alongside identified logical persistent payload. Exact source visibility generation is fused with the native sampling call. Basis weighting and sender evaluation are timed separately. A 96-patch dense-beta timing control establishes the cost of materializing the coefficient array.

### Physical capacity and acquired information

The equal-source witness uses original bin 35. With equal unit irradiance in the two original incident directions, the scalar states are bit-identical and the functional states differ. Physical outgoing distributions differ by 24.05%, 68.48%, and 51.63% on ER materials 0, 1, and 2. The two independent reference streams disagree by 0.36%, 2.57%, and 1.14%, respectively. The local interpolated physical operator applied to functional coefficients has relative action error 0.69%, 9.43%, and 2.73%. The minimum shared-output scalar oracle gives 12.22%, 37.53%, and 26.80%. The predicted signed change projects positively on the physical change for all three materials. The three diffuse material controls return the same distribution for both inputs.

The fully joint representation improves all six controlled transfer probes with the same source samples. Relative L1 moves from 19.45% to 2.00% for smooth illumination, 49.08% to 4.51% for an edge, 13.30% to 2.92% for a disk shadow, 29.27% to 2.90% for two independent light contributions, 11.94% to 3.58% for narrow illumination, and 6.71% to 2.30% for spatial–angular correlation. The exact measured atoms give an independent separation between acquisition error and projected action error. The narrow case's native-atom error is about 1.77%, with 0.81% independent reference disagreement. Shadow validity is exact at the measured samples. Rebuilding a smooth density from the projected moments visibly leaks across the shadow boundary. The runtime uses direct weighted actions instead of this reconstructed density.

Scalar projection on integrated SSS geometry agrees with the historical estimator within 3.39e−8 relative. Fused and explicit beta contraction agree within 1.04e−7 relative. Integrated sender, coupling, functional receiver and global superposition agree within 6.13e−8, intensity homogeneity within 7.02e−8, and zero is exact. Native activation replay is exact under identical source values. Geometry and ray counts are fixed by the original address map.

### Learning, delivery and camera evidence

The 800-step final held B7 sender L1 for SSS is 9.24% and 9.12% with richer source versus 9.47% and 9.36% with the same frozen scalar sender. The receiver fitted against physical E1 and coarse and spatial event-3 targets improves held error from 6.54%/6.48% to 5.32%/5.27%. E2's planar held-source results are mixed across seeds. Scalar and functional cases share the initial sender weights, dataset and split. The positive source weighting heads are matched across the block and rank16 controls. The held targets do not prove per-query source recovery on the full scene.

N5_W0 pinned-ray errors for D→F are 10.27→10.10% and 10.23→10.14%. Original-layout receiver E1 moves from 5.49→5.36% and 5.49→5.48%. The required 10% paired reduction is unmet. The source-enriched rank16 control produces smaller sphere-origin errors (37.91% and 39.88%) than enriched B7 (43.09% and 44.51%). The original 64-address Bq projection cannot pass spatial or within-bin directional variation beyond its sampled scalar outgoing value. The common-support tests measure the residual remaining on those native pinned rays.

| SSS arm | Near HIGH L1 | Opaque HIGH L1 | Complete L1 | Historical all-gate pass |
|---|---:|---:|---:|---:|
| A | 2.395% | 1.552% | 0.453% | 0/20 |
| B | 2.424% | 1.546% | 0.452% | 0/20 |
| C | 2.555% | 1.917% | 0.540% | 0/20 |
| D | 2.969% | 1.895% | 0.550% | 0/20 |
| E | 2.993% | 1.887% | 0.548% | 0/20 |
| F | 2.937% | 1.889% | 0.544% | 0/20 |
| G | 2.964% | 1.881% | 0.543% | 0/20 |
| H | 2.882% | 1.807% | 0.522% | 0/20 |

The paired FSR9 swap adds no measured near-contact benefit to the enriched arm (F→G 2.937→2.964%). The learned receiver misses the quality of the native receiver on actual camera queries despite fitting the independently projected training targets. On N5_W0, event-3 error increases from 2.95–3.00% (A) to 4.88–4.96% (F) and 4.76–5.28% (G). The global-tail output is the same for every arm. The original LOW pairing and event-3 plus global closure pass the numerical criterion. The Worklog retains each unsuccessful intermediate arm.

On the E2 edit, the original scalar functional sender with native receiver (C) reproduces the WL125A benefit: reflection-region HIGH L1 is 10.49–10.82% against A's 12.43–13.15%. The bidirectional scalar arm D is 11.77–11.81%. Rich source F yields 12.08–12.65% and the rank16-enriched H yields 13.32–13.63%. The E2 reference splits remain roughly 13–15% at 256², so these paired camera trends are bounded to the measured setup. Adding joint source information to the learned receiver does not preserve the original isolated sender's HIGH gain.

### Binding and remaining limitations

The learned equal-bin witness reacts to the two different joint coefficients, but fails to recover the correct ER change. The B7 change cosine spans −0.069 to 0.034 across the measured materials and seeds. Under a unit single-bin source, this parameterization multiplies each fixed azimuth profile by one positive scalar per outgoing cosine ring and channel. That permits overall gain and energy changes while preserving each ring's azimuth pattern. Even a best rank-one ring fit to the physical responses has relative Frobenius floors of 15.84%, 32.63%, and 29.22% on ER materials 0, 1, and 2. This mechanism-level limit applies to this selected source-conditioned operator. It does not imply that a general native 64-output function lacks those distinct responses.

An independent projection control bins the pinned physical outgoing radiance on one reference half and replays that scalar mean at the original ray addresses against the other half. It incurs 9.12% pooled mismatch in N5 and 9.09% in E2 T1. The stress subsets have 28.17–28.19% on the sphere and 58.59% on the deterministic glossy panel. The underlying half disagreement is 8.25% on sphere stress rays and zero for the pinned ER panel. Mean projection includes within-patch spatial and within-bin angular variation. This witness does not apportion those two losses. It establishes a limitation of the inherited scalar outgoing and C_G interface alongside the learned sender's limitations.

The edge and curved-shadow threshold contour estimates have mean distance errors 0.0065 and 0.0182 in original normalized patch coordinates and pixel classification errors 0.67% and 3.00%. The narrow-input directional centroid is (0.60993, 0.32037) versus independent (0.61022, 0.31982). The supplemental contour estimator's first run omitted the native sample-count normalization on its all-visible denominator. The corrected diagnostic reports a missing contour as null if the threshold never crosses. The primary action encoder, model checkpoints, and camera comparisons are independent of this diagnostic.

On the qualified WL121 optical component, storing the exact sampled atoms yields 0.013–0.048% direct Fresnel footprint error from independent reference halves. The projected functional coefficient operator yields 93.77–111.32% L1 on the sphere and 116.85–158.49% on the lens, with integrated deposited energy preserved within 0.0021%. The sharp spatial footprint therefore exceeds the tested projected operator's capacity. The control is useful for locating the loss after collection, and supports no learned dielectric or full-scene optical claim.

### Full-room LR3 and execution

The native LR3 bridge preserved 8,051 parent patches, 64 bins and eight relation rays, using the existing WL114C VDEN checkpoint and the validated newer CUDA runtime. A total of 1,327,583 contributing original emitter samples were retained, with 1.86e−7 relative scalar projection disagreement. Four coarse arms A/C/D/F rendered the original room at 640×360 with two 128-spp paired depth-24 references. LOW is identical across the four arms. Full-frame HIGH L1 is 11.41%, 12.12%, 14.41%, and 14.47%, respectively. On the actual 4,079-pixel white-paint floor-contact proxy, errors are 13.12%, 13.85%, 14.93%, and 14.93%. These traces demonstrate real-scene execution and an unhelpful no-refit transfer on the available proxy. The owner-specific pillar ROI and full-room FSR9 comparison remain unverified.

| Arm | Intensity update (ms) | Light-position update (ms) | Geometry edit (s) | Enumerated resident MiB |
|---|---:|---:|---:|---:|
| A | 52.99 | 55.66 | 0.968 | 365.25 |
| D | 48.07 | 50.31 | 1.044 | 470.10 |
| E | 48.18 | 49.23 | 0.990 | 464.10 |
| F | 62.73 | 63.76 | 1.012 | 470.14 |
| G | 64.21 | 64.91 | 1.007 | 464.13 |
| H | 65.52 | 68.26 | 1.036 | 499.90 |

The intensity path reuses cached active source information and changes RGB power. F therefore costs about 15 ms more than D on the cached-intensity update and 13 ms more for the position update. The geometry totals are dominated by native rebuild and vary across arms at this sample size. The explicitly materialized 1,270-patch beta would use 430,133,760 bytes. Resident beta bytes are zero on the fused runtime, which keeps 751,840 bytes of original atomic light samples for this fixture. A timed 96-patch F control costs 0.360 ms to materialize beta, 0.618 ms to contract that beta, and 0.656 ms for the equivalent direct streamed contraction. The F and G PyTorch peaks across lifecycles are 2,740 and 2,762 MiB including camera intermediates.

### Close-out

| Question | Verdict for the measured workload |
|---|---|
| Original-resolution source state and linearity | Supported by identical scalar projection, all 64 addresses, strong zero/additive contracts, and actual fused consumption. |
| Physical source capacity | Supported for the controlled equal-bin and six smooth/shadow/atomic actions. Sharp dielectric footprint capacity is insufficient at the tested projection. |
| Learned source consumption | The operator consumes the extra coefficients. The 10% delivery criterion and a physically correct learned sharp direction witness are unmet. |
| Bidirectional functional transport | Held physical fitting improves. Native receiver composition remains stronger in the camera comparisons. |
| Interaction with FSR9 | A–H executed through actual SSS cameras. The enriched FSR9 arm provides no qualifying near-contact improvement. |
| Visual and complete system utility | The paired quality gates remain unmet, including the LR3 contact-proxy regression. F and G carry extra update cost. |
| Remaining limits | Source sampling, ring-shared learned modulation, and loss of per-query variation at the native Bq/E1 projection are separately measured. |

The artifacts are in `results/fs125b/primary`. On the local RTX 5080, reproduce all frozen stages using the CUDA 12.8 environment and the companion newer LR3 environment. The final package hashes its source checkpoints, target data, render streams and reviewer assets.

```powershell
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fs125b/run125b.py results/fs125b/primary
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fs125b/review125b.py results/fs125b/primary evaluation/125B
```

[Reviewer HTML](../../evaluation/125B/index.html) · [Reviewer PDF](../../evaluation/125B/index.pdf) · [Review manifest](../../evaluation/125B/manifest.json)

### Review verification and measured environment

The 16-page PDF was rendered from the HTML and inspected as page images. The paired residual plots show a stronger positive HIGH halo around the SSS sphere-to-floor contact in D, F and G than in native A. F and G give visually similar contact residuals at the same exposure. In the full-room LR3 review, the broad residual around the white-painted contact proxy persists across the scalar and rich functional receiver variants.

The main stages used Python 3.11, PyTorch 2.8.0+cu128, Mitsuba 3.5.1 and Dr.Jit 0.4.6. LR3 extraction and camera replay used Mitsuba 3.9.1 and Dr.Jit 1.5.0. The room XML normalized LF SHA-256 is `62583fb9faa68c87109ab4bcfbe84e67b2ed48cb9dc898c1cfadc1f4a4c0969d`, matching the authenticated WL114 source. The VDEN F_10202 checkpoint hash is `3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4`.

The runtime payload table enumerates the live transport arrays and geometry caches. The geometry-generation parameters beyond that table add 35,892 bytes each for the B7 sender and receiver, 831,748 bytes for the rank16 sender control, 177,632 bytes for FSR9, and 11,776 bytes for the shared packed selector bank, where used. The streamed source gain parameters are already included in the logical payload. Full allocator peaks already include these resident models. Adding the applicable generator weights and mask bank changes the enumerated sizes by at most about one MiB.

## Modular ablation addendum · 2026-12-10 KST

The owner added independent source, sender, receiver and spatial selection to WL125B. The original 48 streams, checkpoints, passed contracts and quality verdict remain historical. The addendum uses the existing `ecro_lr3_adapter` work branch and separate `results/fs125b/ablation` and `evaluation/125B/ablation` paths.

A four-bit run code orders source, sender, receiver and spatial mode. Zero selects scalar source, native sender, native receiver or CAR-16. One selects functional source, B7 sender, B7 receiver or FSR9. `F` prefixes frozen-weight substitution. `J` prefixes a matched bounded refit. SSS runs all 16 frozen combinations. E2 and the authenticated LR3 full room run eight coarse combinations, with spatial bit zero denoting the original coarse readout. Neither coarse scene has compatible historical CAR/FSR9 geometry support. The original historical renderer, source sample visibility, 64 native angular addresses, eight rays per bin, native C_G, physical LOW, and native Q/P remain the anchors.

The trained SSS contrast consists of J0000, J1111 and the four single removals J0111, J1011, J1101 and J1110. E2 uses J0000 and J1110 plus J0110, J1010 and J1100. This isolates the three available mechanisms during coarse comparison. The matched arms share Bq and event-3 supervision, twelve training and four held configurations, identical minibatches, two checkpoint seeds, and 240 steps per stage. Frozen operators and spatial geometry shapes remain the same. Each fitted sender and receiver gets the same geometry-only directional calibration. Only functionally enriched senders fit the positive source gains. Each receiver fits its own sender's delivered native E1. J1111 and J1110 also train against the respective FSR9/CAR spatial projection of the common held event-3 target. LR3 remains descriptive no-refit transfer.

The naturally overlapping sender pair is trained or applied once per scene/light. C_G delivery is reused across receiver and spatial modes. Each frozen receiver is evaluated once for each incoming state. CAR and FSR9 geometry shapes and the global-tail table are cached across arm comparisons. SSS and E2 share one camera trace and reference LOW across readouts per sample batch. LR3 replays one native coarse renderer with the same paired seeds per arm. It reuses the validated full/LOW reference and reconstructs the depth-3 physical reference only once per half. All outputs expose physical LOW, event 3, global tail, combined HIGH and complete images separately.

The registered masks and SSS gate remain the original primary targets. For component crops, the SSS pillar-base mask is the existing floor-standing Box B and the floor within 120 mm of its oriented footprint. The box mask includes its bottom 120 mm. This geometry rule was selected from the fixture and mask registry before reading the new image results. The LR3 painted floor-contact proxy is included separately without identifying it as the owner's intended pillar. The sharp crop uses the original E2 mirror-change mask, with a geometry-defined fixed view of its strongest connected support.

The prospectively selected matched ablation freezes at `1ecd9956`, and the common camera path at `5ffbc685`. A frozen native-sender substitution within the richer source condition applies the pre-existing rank16 source modulator to the original native factors. This runs with a compatible tensor interface, but the weights were trained with a refitted factorized sender. The matched stage calibrates that module pairing directly and is the appropriate viability comparison. Positive and negative contrasts are computed on paired reference errors. Interaction contrasts are difference-in-differences across the full frozen cube, including all held contexts.

### Modular results

Thirty paired camera streams were verified: 20 SSS, eight E2, and two LR3. The maximum relative physical LOW replay difference is 2.11e−8. The maximum discrepancy against overlapping original A–G/ER or LR3 combined HIGH is 3.01e−8. A named CLI run with functional source, native sender, functional receiver and FSR9 separately rendered only F1011. The two frozen LOW and Q/P paths are shared by the cube. In the signed image interactions their residuals are exactly zero. The original 125B review packet and historical render streams were left intact.

| Scene and fixed HIGH region | Frozen historical | Frozen full | Matched native | Matched full | Matched full minus functional receiver |
|---|---:|---:|---:|---:|---:|
| SSS sphere/contact | 2.318% | 2.914% | 2.269% | 2.831% | 2.311% |
| SSS Box B base | 1.878% | 2.656% | 1.845% | 2.534% | 2.041% |
| E2 reflective change | 12.282% | 12.500% | 13.626% | 11.858% | 11.846% |
| LR3 painted-contact proxy | 17.346% | 18.228% | — | — | — |

The frozen SSS receiver alone increases near HIGH error by 1.144 percentage points. Restoring it to the already enriched, matched sender and FSR9 arm increases near HIGH error by 0.520 points and Box B base error by 0.493 points. SSS source enrichment is small and context-dependent. Adding it last lowers the matched near HIGH error from 2.850% to 2.831%. The spatial effect changes sign by region. In the matched full architecture swapping CAR for FSR9 gives 2.801→2.831% near the sphere and 2.558→2.534% at the Box B base. No arm passes the complete historical SSS camera gate on the ten camera/checkpoint cases. The component maps show an event-3 halo near the sphere-to-floor contact and a stronger edge residual at the Box B base under the functional receiver. The matched native-receiver removal reduces both at common exposure.

The frozen B7 sender alone improves the E2 reflective-region HIGH error from 12.282% to 10.381%. Frozen receiver substitution alone worsens it to 14.837%. The matched full coarse model improves over the matched native control in the reflective region by 13.0% relative. It is essentially tied with its matched native-receiver removal and remains behind the frozen sender-only control on that region. The two reference halves disagree by 12.96–14.85% in the same region. These paired comparisons support a scoped B7-sender effect, with no extra reflection benefit demonstrated from the matched functional receiver. The LR3 no-refit cube remains exploratory. Its full arm increases the painted-contact-proxy HIGH error, and spatial swaps have no compatible support in that room.

The mean frozen sender×receiver interaction on paired HIGH error is −0.593 points on SSS sphere/contact, −0.813 on the E2 reflection mask, and +0.310 on the LR3 painted-contact proxy. For SSS this means the B7 sender partly offsets the receiver's penalty when combined. It does not cancel that penalty. On E2 it reduces the loss associated with the receiver swap, but the isolated B7 sender remains stronger. The complementary signed image contrast fixes rich source and the relevant spatial path. Its event-3 norm is 0.337% of physical event-3 luminance over the displayed SSS sphere mask, 0.386% at the Box B base, 1.346% at E2 T1 and 5.023% on the LR3 proxy. Differences in sign and scale are visible in the component residual maps. Level-of-error and signed image interactions are reported separately.

The full WL125B candidate remains below the combined delivery and camera-quality criteria. Individual frozen substitutions provide compatibility evidence. The matched endpoint and single removals give the bounded refit conclusion under the same training schedule. The model family and decoder support remained as specified in the addendum.

```powershell
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fs125b/run_ablation125b.py results/fs125b/ablation
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fs125b/camera_ablation125b.py results/fs125b/ablation sss --source functional --sender native --receiver functional --spatial fsr9
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fs125b/review_ablation125b.py results/fs125b/ablation evaluation/125B/ablation
```

The review package includes the full per-view component scores, paired single-removal and incremental contrasts, factorial context ranges, signed photometric interaction, and component crops and residuals. The 17-page PDF is rendered from the review HTML. The SSS Box B pillar base and LR3 painted-contact proxy are explicitly distinguished in the region maps.

[Modular reviewer HTML](../../evaluation/125B/ablation/index.html) · [Modular reviewer PDF](../../evaluation/125B/ablation/index.pdf) · [Contrast data](../../evaluation/125B/ablation/effects.json)
