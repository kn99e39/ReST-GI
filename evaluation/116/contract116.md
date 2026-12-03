# WL116 (Denoise_Reconstructor): transport-descriptor and TCK interface contract

This is the interface exercised by WL116. It describes an experimental candidate: it is not adopted, and nothing on Main uses it. The authoritative definition is `experiments/ecro_rep116/protocol/rep116.json` (`information_contract`, `mechanism`), frozen in `a6d8b441`.

## 1. Descriptors (per sub-sample of the guide pass's 4 × 4 lattice)

| name | meaning | source | owner / lifetime | arms |
|---|---|---|---|---|
| `edir` | BSDF-free direct irradiance at the primary hit, Σ_l V(x, l) I_l max(n·l, 0) / d² | renderer: shadow rays. SSS: the fixture's point lights with the contact-valid spawn. LR3: 4 fixed stratified emitter samples | camera × light × geometry; deterministic | G, T, D |
| `R1` | the frozen ECRO representation read at the primary vertex toward the camera: rep(patch(x), cell(x), bin(ω_cam)). This is the learned outgoing radiance of events ≥ 2, an expectation-level prediction of E2 + HIGH | SSS: ECRO-CAR 'pc' readout (4 × 4 cells, 16 × 16 at contacts) × 64 bins. LR3: VDEN F_10202 B[patch, bin] | camera × transport revision; read-only; invalid after a geometry or light edit until the table is regenerated | T |
| `R1D` | R1 read through a within-shape (SSS) or within-object (LR3) patch derangement, seed 116990001: the same values and support, with the wrong correspondence | as R1 | as R1 | D (control only) |

- **Never inputs:** storage addresses (patch, cell, bin) are diagnostics only. No object ids are used.
- **Never added:** no ECRO radiance is added to the output.

## 2. Field (per pixel, per descriptor X)

Over the pixel's valid sub-samples, with ε = 1e-3 × the frame's mean valid luminance:
- μ_X and σ_X of log(lum X + ε);
- valid_X: the pixel has at least one valid sample;
- feat_X: log1p of the RGB mean, plus σ_X (4 channels).

## 3. Relation and kernel modulation (`recon_r116`)

For a-trous pass p (dilation d ∈ {1, 2, 4}), component c ∈ {LOW, HIGH} and tap q:

```
logA_X(p, q) = max( -(μ_p - μ_q)² / (2 (0.05² + σ_p² + σ_q²)), -20 )     (0 if either pixel is invalid)
logits'      = logits + Σ_X β_X[pass, c] · logA_X
β_X          = softplus(head_b(f)) ≥ 0,  zero-weight head, bias -9
kernel       = softmax over the 25 taps   (unchanged: normalized, non-negative, constant-preserving)
```

- β = 0 reproduces U exactly (Stage D: relative difference 4.7e-6, head GEMM against the conv path).
- The feature path adds 4 channels per relation through a zero-initialized 3 × 3 convolution into the stem.
- Parameters: U 216,214; G 216,988; T and D 217,762.

## 4. Properties verified (Stage D, timing)

| property | SSS | LR3 |
|---|---|---|
| native frame unchanged by the descriptor pass | bitwise | bitwise |
| R1 / R1D equal a host recomputation at the captured addresses | bitwise | bitwise |
| identity relabeling changes T's output | no (bitwise) | no (bitwise) |
| fused operator vs reference | 6.9e-8 | 7.5e-8 |
| kernel normalization / constant field | ≤ 4.8e-7 / ≤ 3.6e-7 | ≤ 6e-7 |
| online fused guide pass = separate passes | guides and fields bitwise | bitwise at 3 resolutions |
| CUDA-graph reconstruction = eager | relative difference 0 | — |

## 5. What a consumer must provide

- A deterministic primary-hit pass on the reconstruction's sub-sample lattice.
- For `edir`: a direct-light shadow-ray routine.
- For `R1`: a read-only lookup of the transport representation at (patch, cell, direction toward the camera) for the current transport revision.
- The reconstruction network must be trained for the scene; WL115 showed that weights do not transfer across scenes.

## 6. Cost as measured (RTX 5080, unoptimised)

The camera-changing subsystem (guide pass + reconstruction) is 3.14 × U on SSS 512² and 3.08 × U on LR3 640 × 360, against a 1.15 × budget. The relation runs outside the fused a-trous kernel. The acquisition (shadow rays, table gather) alone takes the SSS subsystem to 1.63 × U.
