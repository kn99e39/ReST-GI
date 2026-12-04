# Worklog — WL116A (Denoise_Reconstructor): TCK Execution and Information-Acquisition Optimization (2026-12-04)

Branch `Denoise_Reconstructor`. Numbering is branch-local; Main's (`ecro_lr3_adapter`) numbering is unrelated.

**Classification.** WL116A is a suffix batch of WL116 (owner brief, 2026-12-04). It keeps WL116's mechanism, checkpoints and information contract, and asks whether TCK's execution and acquisition costs can be reduced.

**Sources**
- **Protocol:** `experiments/ecro_rep116a/protocol/rep116a.json`.
  - Frozen in `f3241155`, before the Stage B / C evidence and the final timing.
  - Amendments D1 / D2 were appended before the Stage D data they govern.
- **Code:** `experiments/ecro_rep116a/`.
- **Reviewer package:** [evaluation/116A](../../evaluation/116A/README.md), with the implementation contracts in [execution_contract116A.md](../../evaluation/116A/execution_contract116A.md).
- **Host:** the Main workstation, RTX 5080 16 GB, as in WL114–WL116 (owner instruction "Main 써").

## Summary

**Question.** Can WL116's transport-aware kernel modulation (TCK) keep its quality gains while its execution and information-acquisition costs fall to a practical level? Which costs remain?

**Answer**

**Most of WL116's added cost was implementation overhead, and it is removed exactly.**
- The new execution is bitwise identical to WL116 on 96 synthetic stress cases and on 16,992 real reconstructions (all 18 TCK checkpoints, every decision item). WL116's quality results therefore hold unchanged.
- Reconstruction:

  | workload | historical | exact execution | U |
  |---|---|---|---|
  | SSS 512² | 8.24 ms | 2.17 ms | 1.40 ms |
  | LR3 640 × 360 | 6.85 ms | 1.89 ms | — |
  | LR3 1280 × 720 | 46.2 ms | 8.79 ms | — |

- With bitwise-equal descriptor statistics as well, the camera-changing subsystem / U becomes:

  | workload | historical | exact |
  |---|---|---|
  | SSS | 3.05 | 1.59 |
  | LR3 640 × 360 | 3.11 | 1.87 |
  | LR3 1280 × 720 | 5.33 | 1.99 |

- 59–77 % of WL116's TCK-added subsystem cost was avoidable.

**The 1.15 budget is not met (COST_BUDGET NOT_MET), and no frontier route holds.** The remaining added cost per scene:
- **SSS:** host-side tracing of the descriptor statements in the Python / Dr.Jit renderer (+1.15 ms), the descriptor device work (+0.30 ms), the descriptor statistics (0.62 ms), and the relation-aware filtering with its logit transpose (+0.77 ms).
- **LR3:** dominated by edir's emitter-sampled visibility queries on the device (+1.74 ms at 640 × 360, +6.41 ms at 1280 × 720).

**No cheaper information contract was found.**
- Two probed reductions lost the information behind the gain on development views with the existing checkpoints:
  - descriptors from 4 of 16 lattice points;
  - LR3 edir with one emitter sample per sub-sample.
- The losses are largest at material / texture / mixed-coverage boundaries (SSS) and on the whole image (LR3), up to 2× the exact MSE.
- Stage D therefore stopped at its gate (APPROXIMATE_ACQUISITION NOT_EVALUATED), and no retraining was done.

**Verdicts (frozen mapping)**

| verdict | value |
|---|---|
| EXACT_EXECUTION | QUALIFIED |
| EXACT_ACQUISITION | NO_MATERIAL_GAIN (31 % / 33 % on SSS / 1280 × 720, but 19.7 % < 20 % on LR3 640 × 360) |
| APPROXIMATE_ACQUISITION | NOT_EVALUATED |
| QUALITY_PRESERVATION | SUPPORTED |
| COST_BUDGET | NOT_MET |
| QUALITY_PERFORMANCE | QUALITY_GAIN_COST_UNQUALIFIED |
| MAIN_INTEGRATION_CANDIDACY | NOT_READY |

WL116's ECRO_INCREMENTAL_UTILITY stays INCONCLUSIVE; this batch does not re-decide it. Nothing is adopted or merged, and no successor is started.

## 1. Scope

**Frozen inputs (not changed):**
- WL116's TCK equations and invalid-hit rule;
- the U / G / T / D checkpoints (6 realizations × 2 scenes);
- SCF-9 and the material descriptor;
- the ECRO-CAR / VDEN transport, tables and sampling;
- the native renderer.

**Changed:** only the execution of the existing statements (Stages B–C), and one conditional approximation (Stage D, not reached).

**Generations, as implemented:**
- **historical (WL116):** WL116's code.
- **exec:** WL116 acquisition + the exact-execution reconstruction.
- **exact:** exact acquisition + exec.

D has T's cost: the same statements with another table. In the cost tables it is represented by T; its acquisition was timed separately and matches T within 1.5 %.

## 2. Stage A — baseline recovery and cost attribution

### 2.1 Authentication

- WL116's protocol sha256 matches the frozen hash.
- All 36 TCK checkpoints match the weight hashes in their WL116 training logs.
- **Replay** (`auth`): frames, guides, descriptors and all 24 reconstructions (U / G / T / D × 6) were recomputed for one sealed item per scene (SSS Y00, LR3 LG01, 4 spp, replicates 0–1) and compared with WL116's stored per-replicate metrics.
  - **LR3:** 48 / 48 bitwise.
  - **SSS:** 3 official runs.

    | run | metrics bitwise | max relative MSE difference | native frame self-repeat in one process |
    |---|---|---|---|
    | 1 | 24 / 48 | 5.5e-11 | not bitwise, 3.0e-8 |
    | 2 | 48 / 48 | 0 | bitwise |
    | 3 | 48 / 48 | — | not bitwise, 6.0e-8 |

  - The SSS native frame (frozen CAR renderer) does not repeat bitwise across or within processes. Stage B's replay quantifies this further (§3.2).
- **WL116's own timing script, rerun unchanged,** reproduces its table within 0–1.5 %:

  | workload | subsystem T today | WL116 |
  |---|---|---|
  | SSS | 15.47 ms | 15.46 ms |
  | LR3 640 × 360 | 14.38 ms | 14.59 ms |
  | LR3 1280 × 720 | 67.58 ms | 67.69 ms |

### 2.2 Measurement method

- **Wall-clock.** WL116's statements, uninstrumented: camera-changing (the camera alternates every call), 30 interleaved shuffled rounds after 5 warm-up rounds, synchronized boundaries, one exclusive process. To stay within the VRAM budget, two CUDA-graph groups were used ({U, T} and {U, G}).
- **Attribution.** Instrumented copies of the guide passes and of the eager reconstruction (identical statements with phase marks; outputs checked bitwise against the originals) record per phase:
  - host wall time;
  - CUDA-event span;
  - Dr.Jit kernel history, which gives the device time of every Dr.Jit / OptiX kernel.
- **Nsight Systems.** Every kernel and copy is attributed to its innermost NVTX phase range, with the device busy time as a per-instance median. GPU-metrics samples at 20 kHz add DRAM read / write and SM issue per phase.
- **Nsight Compute** could not launch a profiled process on this host (silent exit under ssh, fail-fast 0xC0000409 when detached). Hardware counters therefore come only from the nsys GPU-metrics sampling.

### 2.3 Where WL116's cost was (SSS 512², device unless marked)

**Reconstruction T: 7.88 ms busy, against U 1.30 ms.**
- The PyTorch `modulate` inside the CUDA graph accounts for 6.25 ms. It materializes:
  - 25-tap unfolds of μ / σ / valid per pass and relation, and the Gaussian overlap: 2.93 ms;
  - the β · logA products and sums: 1.77 ms;
  - the fp16 channels_last → fp32 NCHW conversion of the 150 logits: 1.17 ms;
  - the stack of the three passes: 0.38 ms.
- The relation, accumulation and stack phases run at 86–88 % of peak DRAM bandwidth (read + write), so they are bandwidth-bound. The conversion runs at 47 %.
- The a-trous filtering itself costs 0.25 ms.

**Guide pass T: 6.57 ms wall, against U 3.46 ms.**
- Host tracing of the Dr.Jit statements: 2.97 ms, against 1.82 ms for U. R1's sub-coordinate / lookup and edir's spawn / visibility statements add 1.15 ms.
- Dr.Jit / OptiX device time: 0.865 ms, against 0.565 ms for U. R1 adds 0.06 ms and edir 0.24 ms.
- PyTorch descriptor statistics: 0.69 + 0.73 ms. These are 15 small kernels with (m, 3, H, W) stack copies and two host synchronizations per descriptor.

**The native frame is host-bound.** Wall 24.6 / 27.2 / 30.2 ms at 1 / 4 / 8 spp, against 1.16 / 3.77 / 7.31 ms of device time.

### 2.4 The disproportionate cost at 1280 × 720 (LR3)

**Historical T reconstruction: 6.54 ms busy at 640 × 360 → 45.5 ms at 1280 × 720 (×6.96 for ×4 pixels).**

| phase | 640 × 360 | 1280 × 720 | factor | at 1280 × 720 |
|---|---|---|---|---|
| fp16 → fp32 NCHW conversion | 0.98 ms | 12.26 ms | ×12.5 | SM issue 4 %, DRAM read 41 % / write 10 %: neither compute- nor bandwidth-bound; a strided, untiled transpose that is latency-bound once its data leave L2 |
| relation | 2.31 ms | 17.33 ms | ×7.5 | — |
| accumulation | 1.51 ms | 7.52 ms | ×5.0 | bandwidth-bound |

- The relation's per-tap tensors are 23 MB at 640 × 360 and 92 MB at 1280 × 720, against a 64 MB L2.
- A PyTorch `.contiguous()` of the logits alone takes 0.47 → 9.98 ms, against 0.23 → 0.92 ms for a tiled copy (`devkern`).
- U also scales superlinearly (×5.3: trunk ×5.0, features ×8.1), because its trunk activations leave L2.
- **Classification:** the cause is implementation (materialized per-tap tensors and an untiled transpose) together with the memory hierarchy. It is not the mathematical workload, which is linear in pixels.

### 2.5 Classification of WL116's added cost (brief's four classes)

1. **Necessary for the mechanism:**
   - the relation per tap, pass and relation inside the filter;
   - the extra stem convolution and β head.
2. **Repeated unnecessarily:**
   - the relation evaluated, written, then read again per component;
   - two host synchronizations per descriptor field.
3. **Avoidable by fusion or layout:**
   - every materialized `modulate` tensor and the fp32 NCHW conversion;
   - the (m, 3, H, W) stacks and the small kernels of the field statistics.
4. **Required by the descriptor contract:**
   - the R1 table gather and the edir shadow / emitter queries for 16 sub-samples per pixel;
   - the statistics over those 16 samples;
   - in this Python research renderer, the host tracing of those statements.

## 3. Stage B — exact execution

### 3.1 Implementation and the one correction

**`kern_r116a._atrous_tck`** evaluates the relation inside the a-trous kernel:
- one program handles a block of pixels and both components, so logA is computed once per tap and shared by LOW and HIGH;
- each operation uses explicit round-to-nearest libdevice calls in `recon_r116.relation` / `modulate` order, so nothing is contracted where PyTorch rounds separately;
- the max and exp loops of `_atrous` are unchanged, and the modulated logit is recomputed in the second loop;
- nothing per-tap is stored.

**First realization.** It read the TNet head's channels_last fp16 logits in place (a stride of 150 elements between pixels) and was bitwise equal, but took 1.36 ms for the three passes on SSS. The same kernel on NCHW logits takes 0.42 ms (`devkern`, development inputs).

**Correction** (the permitted one): a tiled Triton copy of the logits to NCHW (`_cl2nchw`, exact), 0.26 ms.

| | historical modulate + filter | first realization | corrected (transpose + filter) |
|---|---|---|---|
| SSS 512² | 6.78 ms | 1.36 ms | 0.64 ms |
| LR3 1280 × 720 | 39.7 ms | 4.49 ms | 2.17 ms |

- Block sizes 128 / 512 were measured once and reported (0.40 / 0.66 ms against 0.42 ms at 256); the default 256 was kept, with no tuning.
- **Record correction.** The Stage B run's `devkern` labelled the corrected path as `x_cl`, because the default changed. The Stage C job reran `devkern` with the first realization under its own label (`stageB_dev__devkern_*.json`, logs `log_C_devkern_*`).

### 3.2 Equivalence (frozen criterion: bitwise; a derived tolerance only as a fallback)

- **Synthetic.** 96 / 96 stress cases bitwise.
  - Cases: R = 1, 2; four sizes including odd ones; HDR images with zeros; invalid blocks and pixels; an all-invalid frame; large σ; β of 0, initial, 5, 50 and 1000; seams of 0.5–30 log units; a constant field.
  - Checked: relation field, modulated logits (a debug kernel running the same jit statements), each pass, LOW / HIGH / TOTAL, NCHW vs channels_last input, the first realization, and the transpose.
  - Kernel normalization deviates by at most 4.2e-7 and a constant field by at most 7.7e-7; both come from `_atrous`'s approximate division, present in the historical operator too.
- **Real frames.** Every WL116 decision item (SSS sealed116 Y00–Y13 at 1 / 2 / 4 / 6 / 8 spp; LR3 final116 LG00–LG11 at 1 / 2 / 4 / 8 spp) × 8 replicates × 18 TCK checkpoints.
  - LOW' / HIGH' bitwise in 10,080 / 10,080 (SSS) and 6,912 / 6,912 (LR3) reconstructions; β bitwise; GraphX = eager 78 / 78.
- **Decision metrics against WL116's stored items.**
  - LR3: 6,912 / 6,912 bitwise.
  - SSS: 5,083 / 10,080 bitwise, max relative MSE difference 1.6e-5.
  - The exact-execution and historical outputs are bitwise equal on the same frame, so this residue is the native renderer's frame repeatability (§2.1), independent of the operator.
  - **Disclosure:** the frozen protocol expected this repeatability to be at most 1e-6 (from Stage A's two-replicate estimate); it is larger. The qualification criterion (bitwise operator equivalence) is unaffected.

### 3.3 Cost

| workload | T exec reconstruction | ratio to U | historical ratio |
|---|---|---|---|
| SSS | 2.17 ms | 1.55 | 5.89 |
| LR3 640 × 360 | 1.89 ms | 1.57 | 5.68 |
| LR3 512² | 2.17 ms | 1.54 | 6.26 |
| LR3 1280 × 720 | 8.79 ms | 1.42 | 7.48 |

**SSS device breakdown (nsys).** T exec 2.01 ms against U 1.30 ms:
- transpose + filter_tck 0.62 ms, against U's filter 0.13 ms; the relation's per-tap loads account for +0.26 ms over plain filtering on the same layout;
- cuDNN head with its NHWC output 0.32 ms, against U's GEMM head 0.25 ms;
- extra stem and features +0.10 ms; β +0.04 ms.

**Resolution scaling is near-linear.** 8.36 ms busy at 1280 × 720, ×4.8 from 640 × 360, against U's ×5.3.

**Graph pools:** 416 MB vs 914 MB (512²); 1.6 GB vs 3.2 GB (1280 × 720).

## 4. Stage C — exact acquisition

### 4.1 What can and cannot be reused exactly

**Already shared.** WL116 already acquires guides, R1 and edir in one primary-ray pass, and R1 reuses the material path's patch / bin addresses.

**Not exact (approximation, never used in this track):**
- the native frame's own primary hits: random sub-pixel positions, spp samples, sampled lights;
- its E1 radiance in place of BSDF-free edir;
- its event-2 HIGH readout in place of primary-vertex R1.

The Dr.Jit statements are therefore kept unchanged, and only the descriptor statistics are re-executed:
- `field_dev`: the same PyTorch statements with eps on the device;
- `field_fused`: two Triton kernels that reproduce PyTorch 2.8's 3- and 16-term reduction orders, IEEE division / sqrt and libdevice log / log1p. The tot / cnt full reductions still run in PyTorch, so eps is identical.

### 4.2 Equivalence

Bitwise for every guide and descriptor tensor:
- 34 SSS views under CAR1 (dev, sealed116, E_geo1–4, E_lgt1–3 and their bases);
- 4 views under CAR2;
- 22 LR3 jobs (dev, final at 640 × 360; LD00 / LD01 at 512² and 1280 × 720);
- arms G, T, D; both implementations.

The native frame rendered before and after an acquisition pass (same seed) is bitwise equal: the pass draws no random number.

### 4.3 Cost

**Statistics per descriptor:**

| implementation | SSS 512² | LR3 1280 × 720 |
|---|---|---|
| PyTorch | 0.77 ms | 3.66 ms |
| device eps | 0.72 ms | — |
| fused | 0.30 ms | 1.12 ms |

The host synchronizations were cheap, because the GPU was otherwise idle. First use in a process: 1.16 s with an empty Triton cache, 14–22 ms after a cache hit (excluded from the steady state).

**Guide pass T:**

| workload | historical | exact | U |
|---|---|---|---|
| SSS | 6.57 ms | 5.60 ms | 3.46 ms |
| LR3 640 × 360 | 7.51 ms | 6.71 ms | 3.45 ms |
| LR3 1280 × 720 | 21.11 ms | 16.27 ms | 6.39 ms |

**TCK-added acquisition cost, reduction (frozen threshold 20 % at every primary workload):**

| workload | reduction |
|---|---|
| SSS | 31.0 % |
| LR3 640 × 360 | 19.7 % |
| LR3 512² | 22.6 % |
| LR3 1280 × 720 | 32.8 % |

The threshold is missed on LR3 640 × 360, hence NO_MATERIAL_GAIN with that scope. The mapping is applied as frozen.

## 5. Stage D — conditional approximation (stopped at the gate)

**Entry assessment (amendment D1, appended before any Stage D data).** Conditions 1–3 hold:
1. exact execution is qualified;
2. exact acquisition is exhausted within the bounded scope (the remaining work is the Dr.Jit statements themselves);
3. acquisition is the largest remaining TCK-added cost.

Condition 4 needed evidence. A development probe (`probeD_r116a`; development views only; existing checkpoints; no retraining) evaluated two reductions separately:
- **sub4:** statistics from the centred 2 × 2 subset of the 4 × 4 lattice, for both descriptors;
- **klight1:** LR3 edir with one emitter sample per sub-sample.

**Pre-declared eligibility:** variant / exact MSE GM ≤ 1.02 on primary, ≤ 1.05 on transport_boundary and on its HIGH component, and ≤ 1.10 on every important ROI.

**Outcome (T, GM over 6 realizations).** No candidate was eligible.

| candidate | scene | primary | transport_boundary | other | T variant / U |
|---|---|---|---|---|---|
| sub4 | SSS | 1.269 [1.223, 1.317] | 1.092 | material 1.891, texture 1.534, mixed 1.440 | 0.933 (exact 0.735) |
| sub4 | LR3 | 1.733 [1.395, 2.152] | 1.477 | — | 1.516 (exact 0.875) |
| klight1 | LR3 | 2.025 [1.584, 2.588] | 1.721 | — | — |

**Diagnosis (amendment D2: features vs relation split).**
- **SSS sub4.** The loss enters through the relation: candidate relation with exact features gives material 1.80, texture 1.48, mixed 1.37, silhouette 1.14. With candidate features only, the boundaries stay at 1.00–1.06 but the whole image shifts (primary 1.16).
  - Mean descriptor changes are tiny (|Δμ| 0.001–0.007).
  - The relation built from 4 sub-samples misjudges mixed and boundary pixels: sub-pixel coverage information is lost and support is rejected wrongly.
- **LR3.** The loss enters mainly through the stem features (primary 1.67 sub4, 1.89 klight1, against 1.06 / 1.10 relation-only).
  - The edir field moves by 0.6–0.9 (sub4) and 2.4–3.8 (klight1) log units.
  - LR3's edir is an emitter-sampled estimator. Sub-samples whose samples are all occluded fall to log(ε), so its log statistics depend on the per-pixel sample budget: the cheaper descriptor is a different descriptor, a predictor-distribution shift.
  - The relation still adds boundary loss: mixed 1.43 / 1.19, silhouette 1.28 / 1.18, light boundary 1.15 / 1.35.

**Decision.** The development evidence does not show that the cheaper information stays useful: the relation-side loss sits exactly at the boundaries that carry TCK's gain, and in LR3 the descriptor itself changes. The adaptation precondition is not met, so no retraining was done. No fresh sealed workload was created, and APPROXIMATE_ACQUISITION is NOT_EVALUATED with this measured reason.

## 6. Final timing (frozen definitions; exclusive; median wall, bootstrap 95 % intervals)

### Camera-changing subsystem

| workload | U | T historical | T exec | T exact | T hist. / U | T exec / U | T exact / U | G exact / U |
|---|---|---|---|---|---|---|---|---|
| SSS 512² | 4.87 | 14.84 | 8.74 | 7.75 | 3.05 [3.04, 3.09] | 1.80 [1.79, 1.80] | 1.59 [1.59, 1.60] | 1.37 |
| LR3 640 × 360 | 4.63 | 14.42 | 9.35 | 8.65 | 3.11 [3.07, 3.14] | 2.02 [2.00, 2.05] | 1.87 [1.85, 1.88] | 1.75 |
| LR3 512² | 4.92 | 16.78 | 10.14 | 9.13 | 3.41 | 2.06 | 1.85 | 1.77 |
| LR3 1280 × 720 | 12.52 | 66.78 | 29.83 | 24.93 | 5.33 [5.31, 5.41] | 2.38 [2.34, 2.43] | 1.99 [1.94, 2.02] | 1.81 |

### E2E at 4 spp

| workload | static U | static T exec | static T hist. | camera-changing U | camera-changing T exact | camera-changing T hist. |
|---|---|---|---|---|---|---|
| SSS | 28.3 | 29.0 (1.03) | 35.1 (1.24) | 31.7 | 34.6 (1.09) | 41.7 (1.31) |
| LR3 640 × 360 | 10.8 | 11.5 (1.06) | 16.5 (1.52) | 14.2 | 18.3 (1.28) | 24.0 (1.69) |
| LR3 1280 × 720 | 18.7 | 21.3 (1.14) | 58.7 (3.14) | 25.0 | 37.5 (1.50) | 79.3 (3.17) |

### SSS edits (state alternates every call, so every call is a first use after invalidation)

| edit | U | T exact | ratio | T historical |
|---|---|---|---|---|
| geometry | 1045 ms | 1083 ms | 1.036 | 1092 ms |
| light | 1044 ms | 1073 ms | 1.028 | — |

The native transport regeneration alone takes 327–341 ms; the rest is native scene rebuild, frame, guides and reconstruction.

### Memory

- Peak VRAM ≤ 10.8 GB in every WL116A step.
- The one exception is WL116's unchanged timing script: 14.1 GB for one 30-s sample at 1280 × 720 (§10).
- New persistent state: none beyond the graph pools (§3.3).

## 7. Quality-performance frontier

Quality comes from WL116's eval items, which the exact generations replay bitwise. Cost is the measured camera-changing E2E. No route A or B holds on either scene.

| workload | T exact point | cost-nearest U point | primary RMSE ratio |
|---|---|---|---|
| SSS | T@4 (34.6 ms) | U@8 (35.1 ms) | 1.079 (hi95 1.114) |
| SSS | T@8 (38.0 ms) | U@8 (35.1 ms) | 0.851; 8 % dearer, outside the ±5 % match |
| LR3 640 × 360 | T@8 (19.2 ms) | U@8 (15.2 ms) | 0.944 |

On LR3 every T point costs more than every U point (T ≥ 18.1 ms against U ≤ 15.2 ms).

- The native renderers are host-bound, so extra spp are cheap in E2E terms (SSS +5.8 ms from 1 to 8 spp; LR3 +1.1 ms). U at higher spp therefore dominates T at lower spp.
- **Owner budgets 10 / 15 / 20 ms:**
  - SSS has no operating point, because the native CAR frame alone takes 24.4–30.2 ms (a renderer limitation).
  - LR3 640 × 360:
    - 10 ms: raw frames only;
    - 15 ms: U at 1–4 spp;
    - 20 ms: U, G exact and T exact at every spp, but no historical T point.
  - LR3 1280 × 720: no reconstructed point under 20 ms.

## 8. Verdicts (frozen mapping; scopes)

| verdict | value | scope |
|---|---|---|
| EXACT_EXECUTION | **QUALIFIED** | All workloads |
| EXACT_ACQUISITION | **NO_MATERIAL_GAIN** | Material on SSS (31 %), LR3 512² (23 %) and 1280 × 720 (33 %); 19.7 % on LR3 640 × 360 |
| APPROXIMATE_ACQUISITION | **NOT_EVALUATED** | Stage D gate (§5) |
| QUALITY_PRESERVATION | **SUPPORTED** | Exact generations are bitwise; no approximation used |
| COST_BUDGET | **NOT_MET** | 1.59 / 1.87 / 1.99 (SSS / LR3 640 × 360 / 1280 × 720); the subset clause is met nowhere |
| QUALITY_PERFORMANCE | **QUALITY_GAIN_COST_UNQUALIFIED** | No route on SSS or LR3 640 × 360; 1280 × 720 has no quality items (cost only) |
| MAIN_INTEGRATION_CANDIDACY | **NOT_READY** | Budget not met on SSS |

## 9. Interpretation (the brief's questions)

**1. How much of WL116's cost was avoidable implementation overhead?**
- Of the TCK-added camera-changing cost, 71 % on SSS (9.97 → 2.88 ms), 59 % on LR3 640 × 360 (9.79 → 4.02 ms) and 77 % at 1280 × 720 (54.3 → 12.4 ms).
- For the reconstruction alone: 89 % / 88 % / 93 %.
- The avoidable parts were:
  - `modulate`'s materialized per-tap tensors and its fp32 layout conversion;
  - the untiled conversions that break down at 1280 × 720;
  - the field statistics' small kernels, stacks and host synchronizations.

**2. What does the optimized exact TCK cost?**
- Reconstruction: 1.55 × U (SSS), 1.57 × (LR3 640 × 360), 1.42 × (1280 × 720).
- Camera-changing subsystem: 1.59 / 1.87 / 1.99 × U.
- Static E2E: 1.03 / 1.06 / 1.14.
- Outputs are bitwise identical to WL116.

**3. How much acquisition can be reused without changing semantics?**
- Nothing beyond what WL116 already shared (one primary-ray pass; R1 on the material path's addresses).
- Native frame samples and readouts differ in positions, sampling, events and stochasticity, so they cannot be reused exactly.
- What changed exactly is the execution of the descriptor statistics: 0.77 → 0.30 ms per descriptor, no host synchronization.

**4. What acquisition cost is necessary under the current contract?**
- The descriptor statements' device work:
  - +0.30 ms on SSS (one shadow ray and one table gather per sub-sample);
  - +1.74 / +6.41 ms on LR3 640 × 360 / 1280 × 720 (four emitter samples with visibility per sub-sample dominate).
- The 16-sample statistics: 0.62 / 0.54 / 2.25 ms.
- In this Python / Dr.Jit research renderer, the host tracing of those statements: +1.15 ms on SSS. This cost depends on the number of statements, not on pixels.

**5. Was approximation necessary, and what was lost?**
- It would have been needed to approach the budget, but none qualified.
- Descriptors from 4 of 16 sub-samples lose sub-pixel coverage, so the relation misjudges boundary and mixed pixels (SSS material 1.80× via the relation).
- On LR3 they change the sampled edir descriptor itself (shift of 0.6–3.8 log units).
- One emitter sample per sub-sample is worse (LR3 primary 2.03×).

**6. Were WL116's quality gains preserved?** Yes, exactly, for every exact generation. No approximation was adopted.

**7. Does optimized T add practical value over optimized G?**
- T exact costs +1.06 ms over G exact on SSS (7.75 vs 6.69), +0.58 ms on LR3 and +2.24 ms at 1280 × 720.
- On the measured SSS frontier, T and G lie close together: T@4 is 34.6 ms with RMSE 0.0130; G@4 is 33.6 ms with 0.0141 and G@6 35.8 ms with 0.0123.
- On LR3, T adds cost at equal quality (WL116 T / G ≈ 1.00).
- A practical increment of R1 over generic direct light at equal cost is not shown. WL116's INCONCLUSIVE stands.

**8. Does the mechanism meet the original budget?** No: 1.59 / 1.87 / 1.99 × U against 1.15.

**9. What prevents further improvement?**
- **On SSS** the remaining 2.88 ms is:
  - host tracing of the descriptor statements: 1.15 ms;
  - descriptor device work: 0.30 ms;
  - statistics: 0.62 ms;
  - reconstruction: 0.77 ms (transpose 0.26, relation loads +0.26 over plain filtering, cuDNN head +0.07, extra modules +0.14; device terms).
- Removing the reconstruction overhead entirely would leave 1.44 × U from acquisition. Removing the acquisition overhead entirely would leave 1.16 × U.
- **On LR3 640 × 360** the same two bounds are 1.70 × and 1.15 ×.
- Meeting the budget would therefore need both parts near zero, and the probed cheaper descriptors lost the information.
- **Not implemented, within the bounded scope:**
  - a GEMM head emitting NCHW logits, which removes the 0.26 ms transpose but is not bitwise: its fp16 logits round differently;
  - computing the statistics inside the Dr.Jit pass;
  - a compiled (non-Python) acquisition path.

**10. Does the evidence justify experimental Main integration?** No (NOT_READY): the budget is missed on every workload.
- Under the current information contract, the measured remaining cost is mostly acquisition.
- Part of it is specific to this Python / Dr.Jit harness (host tracing). How large the acquisition cost is in a compiled renderer was not measured.
- Whether a different acquisition contract could keep the information is also not measured: only two reductions were probed, with the existing checkpoints.
- The evidence shows that the current contract cannot meet 1.15 × in this harness. It does not decide whether a structural change of the mechanism is necessary.

## 10. Limitations and disclosures

- **SSS native frame repeatability.** The frame is not bitwise repeatable, so the replay matches WL116's stored metrics for 5,083 / 10,080 SSS records (max relative MSE difference 1.6e-5). The frozen expectation (≤ 1e-6) understated this. Operator equivalence is unaffected.
- **VRAM overrun.** WL116's unchanged timing script reached 14.1 GB in one 30-s sample at 1280 × 720 (three graph pools + Dr.Jit), above the ~12 GB batch budget.
  - There was no paging signature (226 W, 94 % utilization).
  - Its numbers equal the two-group measurement within 0.1 %.
  - All WL116A steps stayed ≤ 10.8 GB.
- **EXACT_ACQUISITION** misses its frozen 20 % threshold by 0.3 points on LR3 640 × 360. It is reported as NO_MATERIAL_GAIN; the threshold was not moved.
- **Tooling.**
  - Nsight Compute could not run. Memory-traffic evidence is nsys GPU-metrics sampling at 20 kHz: kernels shorter than 50 µs get few samples, so the per-phase percentages are averages over many calls.
  - The first nsys parse failed on a JSON type and was rerun parse-only.
  - The first per-call nsys numbers included warm-up instances of the first components measured (guides_U / R1 up to 2×). They were re-parsed with per-instance medians. In-process CUDA-event and Dr.Jit timings are the primary attribution.
  - An analysis read bug (a timing JSON key) was fixed with no criterion or mapping change.
- **Stage B record.** The Stage B run's `devkern` measured the corrected path under the first realization's label. The first realization was re-measured in the Stage C job (1.35 ms SSS, 4.49 ms at 1280 × 720).
- **D's cost** is represented by T's (same statements). Its acquisition was timed separately (within 1.5 %).
- **Not measured:** the graph-pool size of U (the measurement followed a cache release), dynamic LR3, C1 and temporal history.
- **Stage D** used development views only. No sealed or fresh evidence was used for it.

## 11. Reproducibility

**Commits** (pushed to `Denoise_Reconstructor`):

| commit | content |
|---|---|
| `6449e90d` | Stage A instrumentation |
| `dbb4b958` | nsys parse fix |
| `f3241155` | Stage B operator and the frozen protocol |
| `207693c1` | Stage C acquisition, final timing, analysis |
| `96f49389` | Amendment D1 + probe |
| `c2dc2155` | Amendment D2 + diagnosis |
| `26f75195` | Analysis / figures / images |
| `bdab8e00` | Analysis read fix |
| `cccaeeca` | Packager and figure layout |

**Protocol sha256:**

| version | sha256 |
|---|---|
| frozen | `ebce621a…ae16` |
| + D1 | `9bec7a07…74a0` |
| + D2 (final) | `cd4f5934…2535` |

**WL116 inputs:** protocol `52b9b727…eae3`; checkpoint hashes in `stageA__auth_*.json`.

**Jobs** (Main, `experiments/ecro_rep116a/main/`): `job_stageA.cmd`, `job_stageB.cmd`, `job_stageC.cmd`, `job_probeD.cmd`, `job_probeD2.cmd`, `job_final.cmd`, `job_final2.cmd`, `job_package.cmd`.
- Code is deployed by `deploy116a.sh` (git archive of HEAD).
- Wrappers: `py116a.cmd` (ECRO-CAR env), `pyl3_116a.cmd` (TransGI env).

**Seeds:** the WL116A families timing 1,171,000,000, prof 1,172,000,000 and devA 1,176,000,000. The WL116 eval seeds are used for replays.

**Evidence**
- `results/ecro_rep116a/`: 54 files hash-verified on the Mac, plus `main_logs/`.
- The nsys exports (~1.2 GB) stay on Main at `C:\Projects\rep116a\nsys`, hashed in `evidence_sha256.json`.
- Reviewer package: [evaluation/116A](../../evaluation/116A/README.md).
