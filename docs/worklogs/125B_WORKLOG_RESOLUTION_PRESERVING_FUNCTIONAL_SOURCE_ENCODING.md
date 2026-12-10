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
