# WL125A — Resolution-preserving Functional Transport Compression

## Scope freeze · 2026-12-10 KST

WL125 reduced the angular state to sixteen domains. WL125A retains the original 64-bin state. The owner directed the experiment to run on the existing `ecro_lr3_adapter` checkout. New paths isolate all code, runs, and reviewer evidence. The local RTX 5080 executes all CUDA stages.

```text
Native s[64,RGB]  →  cᵀs → a(cᵀs) ──────────────────┐
             └─────────→ 16×16 stored functions → Bq[64,RGB]
                                                     ↓
Native s[64,RGB] → cᵀs → Q/area/P → y_global    C_G → E1[64,RGB]
                                                      ↓ cᵀ
                                      y_global + y_single → native CAR → HIGH
                                                     native physical LOW + HIGH
```

For each patch and RGB channel, positive coefficients describe a function evaluated at the original four outgoing and four incident addresses of a block. Order the original 4×16 cosine-ring and azimuth lattice into adjacent 2×2 groups. The fixed permutation maps each address exactly once. Each local address is assigned a distinct coordinate in (0, 1/4, 3/4, 1) using the cosine-ring-major order. B4 uses three quadratic Bernstein functions of the mean of the two coordinates and a localized term. B7 uses a quadratic outgoing × linear incident Bernstein basis and a localized term. The same selector is stored across RGB. Its bank contains three reflection caps, two coincidence caps, two local offset bands and each of the sixteen isolated entries. Curved caps are derived from the original representative unit directions. The smooth ablation replaces the bank term with a smooth bump of the same coefficient count. A block has a single positive localized contribution, which limits multiple discontinuities and simultaneous peaks.

Coefficients store FP32 values. B4 requires 12,544 bytes per patch and B7 21,760, including their 256 single-byte selectors; the packed bank is 11,776 shared bytes. The original isolated rank-16 payload is 24,576 bytes. With original receiver/global c retained, B4 requires 24,832 bytes and B7 34,048 before shared overhead. ER also retains a for the native final decoder. The CUDA kernel assigns one thread per patch, native outgoing address and channel, performs sixteen positive block-vector contractions and writes directly to the original output address. Every one of the 64 incident values is read independently. Work scales quadratically in direction count for fixed four-entry groups, whereas native application scales with direction count times rank.

The explicit entry lookup, synthetic checks, matched controls, sampling streams, and decision bounds are defined in the committed `protocol125a.json`. Source encoding, native geometry rays, coupling weights, (c^TE_1), global (u/Q/P), the CAR decoder, and physical LOW retain their original implementation contracts. The geometry generator reads frozen ECRO geometry/material tokens and block direction relationships. Coefficients use softplus, and each block uses an argmax selector with a straight-through softmax during training. Historical CAR and ER checkpoints are frozen. Matched rank16 is a geometry-conditioned adjustment of both positive sender factors, with the historical c still used by the receiver and global branch.

Initial synthetic engineering checks in `results/fc125a/dev` compared all 4096 entry addresses, independent one-hot actions, source sums and exact zero on CUDA. These are development checks before reading primary outcomes.
