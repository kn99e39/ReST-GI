# WL116A (Denoise_Reconstructor): TCK execution and acquisition contracts

This page states the contracts of the WL116A implementation generations. The TCK mechanism is defined in WL116's [contract116.md](../116/contract116.md) and is unchanged.

## 1. Generations

| generation | acquisition | reconstruction | code |
|---|---|---|---|
| historical (WL116) | `desc_r116.Ctx116X.guide_pass_x` (SSS) / `stageB_lr3_r116.guide_pass_x` (LR3), fields by `recon_r116.field` | `recon_r116.run_t` / `GraphT`: TNet → `modulate` (PyTorch) → `spatial_fused` | `experiments/ecro_rep116/` |
| exact execution | historical | `recon_r116a.run_x` / `GraphX`: TNet unchanged → `_cl2nchw` → `_atrous_tck` × 3 | `kern_r116a.py`, `recon_r116a.py` |
| exact acquisition | `acq_r116a.guide_pass_sss` / `guide_pass_lr3`, `impl="fused"` | exact execution | `acq_r116a.py` |
| approximation | not implemented (Stage D stopped at the gate) | — | `probeD_r116a.py` (development probe only) |

U (WL115 `run_u` / `GraphU`) is unchanged in every generation.

## 2. Reconstruction kernels (exact execution)

**Inputs, read in place:**
- logits: (1, 150, H, W) fp16 channels_last, from the unchanged cuDNN 1 × 1 head;
- β: (1, 6R, H, W) fp32 channels_last, `softplus(head_b)`;
- μ, σ, valid: (1, R, H, W) fp32;
- LOW, HIGH: (1, 3, H, W) fp32.

**Kernels per frame:**
1. `_cl2nchw`: one launch; a tiled copy of the logits to NCHW fp16. It is an exact element copy, checked bitwise in the synthetic suite.
2. `_atrous_tck`: three launches, one per pass with dilations 1 / 2 / 4, in order. Each program handles a block of 256 pixels and both components.
   - Per tap: reflect indexing as in `kern_r111._atrous`, and a gather of μ, σ, valid at q for each relation.
   - `logA = max(-(μp-μq)² / (2((σp²+S0²)+σq²)), -20)·(vp·vq)`, computed with libdevice `add_rn` / `mul_rn` / `div_rn` in the `recon_r116.relation` order. S0² is the fp32 value 0.0025.
   - `l_c = logit_c + β_{0,p,c}·logA_0 (+ β_{1,p,c}·logA_1)`.
   - The softmax and filtering statements are `_atrous`'s, unchanged: a max loop, then an exp-and-accumulate loop. The modulated logit is recomputed in the second loop and is deterministic.
3. The output buffer is the (2, 3, H, W) ping-pong pair of `spatial_fused`.

**Not materialized:**
- the 25-tap unfolds of μ / σ / valid;
- logA;
- the β·logA products;
- the fp32 modulated logits;
- the stacked (1, 150, H, W) tensor.

**Persistent state:**
- None beyond the CUDA-graph pool.
- Graph pool: T exec 416 MB vs historical 914 MB at 512², and 1,616 vs 3,226 MB at 1280 × 720 (final timing).
- The U pool deltas in the timing JSON are not interpretable: the measurement followed a cache release.

**Equivalence:**
- Bitwise against the historical operator on 96 synthetic stress cases: relation, modulated logits, every pass, LOW / HIGH / TOTAL.
- Bitwise on every WL116 decision item, 10,080 SSS and 6,912 LR3 reconstructions, all 18 TCK checkpoints.
- GraphX equals eager (78 checks).

## 3. Acquisition (exact)

**Unchanged:**
- The Dr.Jit statements of the single WL116 acquisition pass: 4 × 4 lattice, the R1 table gather at the primary vertex toward the camera, and edir with the fixed light contract.
- Sample positions, RNG (none), visibility, component ownership, table addresses.

**Descriptor statistics, per descriptor:**
1. `_fz` computes z = ((r0·l0 + r1·l1) + r2·l2) + 0 per sub-sample, directly from the lanes, and n = Σw.
2. PyTorch computes tot = (z·w).sum() and cnt = w.sum(); these are the WL116 kernels, so tot is identical.
3. eps is computed on the device in float64 and rounded to fp32. There is no host synchronization.
4. `_fstat` computes μ, σ and the mean RGB per pixel. It follows PyTorch 2.8's 16-term reduction order (four strided accumulators combined in order), with IEEE `div_rn` / `sqrt_rn` and libdevice `log` / `log1p`.

**Equivalence:**
- Bitwise for every guide and descriptor tensor on 34 SSS views (CAR1: dev, sealed116, edits and bases), 4 under CAR2, and 22 LR3 jobs (dev, final, three resolutions); arms G, T, D; both `impl="dev"` and `impl="fused"`.
- The native frame is bitwise unchanged by an acquisition pass with the same seed.

**Cost per descriptor (SSS 512², device):**

| implementation | ms |
|---|---|
| PyTorch | 0.77 |
| device eps | 0.72 |
| fused | 0.30 |

At 1280 × 720 the fused statistics take 1.12 ms against 3.66 ms. The first call in a process costs 1.16 s with an empty Triton cache and 14–22 ms after a cache hit; it is excluded from the steady state.

## 4. Cache and invalidation

The descriptors depend on the camera, the geometry, the lights and the transport revision (R1).

| frame type | what runs | measured cost |
|---|---|---|
| camera-changing | full guide pass with descriptors | the subsystem |
| static (camera and state fixed) | guides and descriptors stay cached; only the reconstruction runs | `recon_*` |
| geometry or light edit (SSS) | native transport regeneration, then guide pass, descriptors, native frame and reconstruction | `edits` in `timing__timing_sss.json` |

- Every call measured is a first use after invalidation.
- No cache is kept beyond one frame.
- Nothing is precomputed offline.

## 5. What remains, per workload (median wall, camera-changing; final timing)

| workload | U | T exact | added | of which: reconstruction | guide pass + descriptors |
|---|---|---|---|---|---|
| SSS 512² | 4.87 | 7.75 | 2.88 | 0.77 | 2.14 (Dr.Jit host tracing +1.15, device +0.30, fields 0.62) |
| LR3 640 × 360 | 4.63 | 8.65 | 4.02 | 0.68 | 3.26 (Dr.Jit device +1.74, host +1.26, fields 0.54) |
| LR3 1280 × 720 | 12.52 | 24.93 | 12.41 | 2.62 | 9.88 (Dr.Jit device +6.41, fields 2.25) |

The split of the guide-pass part comes from the Stage A / C attribution runs (instrumented phases, Dr.Jit kernel history, field timing). The parts overlap partly, so they do not sum exactly to the measured difference.
