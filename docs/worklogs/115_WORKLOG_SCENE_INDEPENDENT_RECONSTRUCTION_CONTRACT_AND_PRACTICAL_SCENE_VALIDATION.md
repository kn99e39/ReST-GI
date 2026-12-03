# Worklog — WL115 (Denoise_Reconstructor): Scene-independent Reconstruction Contract and Practical-scene Validation (2026-12-03)

Branch `Denoise_Reconstructor`. The numbering is branch-local: Main's (`ecro_lr3_adapter`) WL115 is unrelated. Regular numbered batch (owner brief, 2026-12-03): it tests a new architecture hypothesis, a scene-independent surface-information contract.
Protocol: `experiments/ecro_rep115/protocol/rep115.json`, frozen in `029e58aa` before final training and evidence. Code: `experiments/ecro_rep115/`. Reviewer package: [evaluation/115](../../evaluation/115/README.md).
Host: the Main workstation RTX 5080 (WL114's host; its data, references and models are reused inputs).

## Summary

**Question.** Can the material-aware CT-AK reconstructor run with one scene-independent architecture and surface-information contract, keep its quality and efficiency, and give useful practical-scene reconstruction without per-scene neural redesign?

**Answer.**
- **Architecture: yes.** One scene-independent contract (SCF-9) and one network (216,214 parameters) run unchanged on the SSS fixture and the 25-shape LR3 scene.
- **Weights: no.** A checkpoint does not carry over between scenes, so each scene needs its own reconstruction training.
- **Quality and cost on the fixture:** overall quality is better than before and cost is preserved. One region, texture boundaries, is not shown to be preserved, so the frozen preservation rule is not met.

**What WL115 did.**
- WL114 M's nine scene-indexed shape-coverage channels are replaced by **SCF-9**, a scene-independent surface correspondence field with nine channels.
  - SCF-9 holds same-surface probabilities: hit fraction, within-pixel mixedness, four direction-resolved neighbour affinities, and three ring affinities at the operator's tap radii.
  - It occupies the same nine stem slots. The network, its parameter count and the training contract are unchanged.
- Stage A: the frozen WL114 M depends on the arbitrary id assignment itself. A bijective relabeling of the same scene multiplies its debiased MSE by 2.0–2.9×.
- Stage C: SCF-9 is bitwise invariant to relabeling and to the number of scene surfaces.

**Verdicts** (frozen mapping in `protocol/rep115.json`, after the pre-declared precision escalation):

| question | disposition | deciding evidence |
|---|---|---|
| INPUT_CONTRACT | **QUALIFIED** | synthetic, SSS and LR3 invariance tests are bitwise (§4) |
| CONTROLLED_FIXTURE_PRESERVATION | **INCONCLUSIVE** | U / M-fixed primary RMSE 0.957 [0.921, 0.993] over 6 paired realizations (U better). Mixed coverage 0.951 [0.906, 0.999]. **Texture boundary 1.030 [0.956, 1.109]: upper bound above the 1.10 limit** |
| COST | **PRESERVED** | camera-changing subsystem U / M 0.944 [0.936, 0.949]; reconstruction 0.990 |
| ABSOLUTE_QUALITY | **QUALIFIED** (thin margin) | U meets contract C in 6 / 6 realizations. The largest material-boundary bias is 0.98 % against a 1 % limit. Before escalation the same realization failed at 1.16 % |
| PRACTICAL_SCENE_PORTABILITY | **QUALIFIED** | execution identity on LR3. LR3-trained U / R0 at 4 spp RMSE 0.077 [0.076, 0.078] |
| ZERO_SHOT_GENERALIZATION | **NOT_SUPPORTED** | SSS-trained U on LR3 / LR3-trained U: RMSE 1.99 [1.92, 2.07] |
| MAIN_INTEGRATION_READINESS | **INCONCLUSIVE** | follows from the preservation verdict. Readiness is not merge authorisation |

**Other findings.**
- **WL114's matched M controls.** The six historical M_k are contract-identical controls: same initial weights and first loss, re-verified bitwise.
- **LR3 R3 control.** An R3-equivalent control trained on LR3 (R3U) is 8 % better than LR3-trained U at equal spp. It costs 1.5–2.5× the end-to-end latency.
- **What remains open:** the texture-boundary interval, and the loss of absolute surface identity that is its plausible (unisolated) cause.
- No successor, adoption or merge is authorised.

## 1. The limitation

- WL114's reconstructors (A / M / R3C) consume nine per-shape coverage channels, indexed by the SSS fixture's Mitsuba shape ids: floor, five room surfaces, sphere, box A and box B.
- That blocked WL114's LR3 stage. The LR3 scene has 25 shapes, and a mapping would have been a new input contract.
- Stage A (below) shows the dependency is real. The frozen WL114 M relies on the arbitrary id assignment itself, not only on the information the ids carry.

## 2. Stage A — input-contract audit

### 2.1 Schema

The complete field table is in [evaluation/115/schema.md](../../evaluation/115/schema.md). Stem channels are:

| channels | content | identity dependence |
|---|---|---|
| 0–5 | log1p LOW / HIGH (native frame) | none |
| **6–14** | **coverage of shape ids 0..8 on the 4 × 4 sub-pixel lattice** (`rt_r114.guide_pass`) | **absolute** |
| 15–17 | mean camera-facing geometric normal | none |
| 18 | mean hit distance / 5 | none |
| 19 | log2 ESS / 11 | none |
| 20–23 | evaluated reflectance, mean (3) + sub-pixel luminance std (1) | none (values, not ids) |

The coverage slots:
- are a scene-indexed object vocabulary: slot c means shape c;
- drop every id ≥ 9;
- carry the valid fraction only implicitly, as their sum.

The coverage also drives the training data stream. WL111's mixed-age input synthesis protects pixels with max coverage < 1.

### 2.2 What the current predictor does with the slots (`audit_r115`; frozen WL114 M_r0..5; 11 development views, 4 spp)

Debiased MSE relative to the unmodified input. Values are the GM over six realizations with a t interval. The physical scene and the radiance are identical in every row.

| intervention | primary | silhouette | SSS interior | material boundary | texture boundary |
|---|---|---|---|---|---|
| bijective relabeling 1 | 1.99 [1.65, 2.39] | 2.80 | 1.54 | 1.47 | 2.45 |
| bijective relabeling 2 | 2.45 [1.95, 3.07] | 3.08 | 2.51 | 2.17 | 3.69 |
| bijective relabeling 3 | 2.92 [2.40, 3.55] | 3.82 | 1.79 | 1.82 | 3.04 |
| sphere ↔ floor ids only | 2.18 [1.86, 2.56] | 3.99 | 1.45 | 1.03 | 1.30 |
| all coverage in one slot (validity kept) | 1.71 [1.42, 2.06] | 2.97 | 1.49 | 1.43 | 2.43 |

- The existing predictor is **not invariant** to arbitrary id assignment. A relabeling of the same scene doubles to triples its error.
- A relabeling is worse than deleting all surface-correspondence information (collapse 1.71×).
- Swapping only the sphere's and the floor's ids costs 2.2× primary and 4× silhouette error. The network uses the sphere's slot as an object-class cue.
- So the slots carry correspondence information the network uses, and the network also binds it to absolute identities.

### 2.3 Discriminating synthetic cases (`synth_r115 --stage A`; [evaluation/115/stageA__synthetic_cases.json](../../evaluation/115/stageA__synthetic_cases.json))

| case | WL114 slots separate? | SCF-9 separates? |
|---|---|---|
| pure same vs pure different neighbouring surfaces | yes | yes (A_E 1 → 0) |
| mixed {a, b} next to {a, b} vs next to {c, d} (equal fractions) | yes | yes (A_E 0.5 → 0) |
| neighbour sharing one component ({a, b} \| {a, c}) vs none | yes | yes (A_E 0.25 → 0) |
| three or sixteen surfaces in one footprint | yes (only if all ids < 9) | yes (S = 0.336 / 0.0625) |
| miss / background | yes | yes (v, S) |
| texture boundary inside one shape | no | no (carried by the material descriptor) |
| a neighbourhood of {a, b} vs of {c, d} (absolute identity only) | yes | **no** (by construction) |
| arbitrary relabeling | input changes | identical |
| surface id ≥ 9 | dropped / needs a new channel | identical |
| same surface across an occluder of width 1 / 3 / 7 / 12 px | yes (anywhere in the receptive field) | at ring radii > width only (2, 4, 8 / 4, 8 / 8 / none) |
| one surface split into two meshes | two shapes | two surfaces (documented limitation) |

### 2.4 Correspondence granularity

- The surface key is the renderer's shape: one mesh with one material assignment.
- It is distinct from object identity. A sofa made of several meshes is several surfaces, and that boundary is kept.
- It is distinct from material identity. Material and texture changes inside a shape are carried by the reflectance descriptor.
- It is distinct from primitive identity. Triangles of one mesh are one surface.
- SSS keys are the fixture's shape indices. LR3 keys are Mitsuba registry ids, i.e. arbitrary implementation indices. Only their equality is used.

## 3. Stage B — the selected contract: SCF-9 (surface correspondence field)

One mechanism, frozen in the protocol before training. The full definition is in [schema.md](../../evaluation/115/schema.md) and `surf_r115.py`.

- **Semantics.** Each value is a probability over independent sub-sample draws, with the coverage fraction c_p(k) of surface k in pixel p on the existing 4 × 4 lattice and misses never matching:
  - A(p, q) = Σ_k c_p(k) c_q(k) is the probability that a random sub-sample of p and one of q hit the same surface.
  - v = Σ_k c_p(k) is the hit fraction.
  - S = A(p, p) is the within-pixel mixedness.
- **Channels (9).**
  - v and S;
  - four direction-resolved distance-1 affinities (E, S, SE, SW; the 3 × 3 stem sees the neighbours' values, so all eight neighbours are covered);
  - three rings: the mean of A over the eight dilated-3 × 3 positions at radius 2, 4, 8, which are the tap radii of the three CT-AK passes.
  - Neighbours are taken through the operator's reflect map.
- **Packing.**
  - The nine values occupy WL114's nine coverage slots. The network, operator, normalization, material descriptor and training contract are unchanged.
  - The stem shape is identical, so the parameter count is identical (216,214) and the initial weights for a seed are identical.
  - No input projection was needed.
- **Mixed coverage.** Exact fractions enter S and A. There is no truncation.
- **Information retained and discarded.** See schema.md. Absolute identity is discarded deliberately. Long-range correspondence is reduced to the operator's ring radii.
- **Cost.**
  - The fused Triton kernel is exact: bitwise equal to the torch reference.
  - A compact pass stores each pixel's two largest surfaces with counts. A pair costs four slot comparisons, falling back to the full 16 × 16 comparison where a footprint holds more than two surfaces.
  - Memory is the guide pass's own key buffer plus 6 + 9 planes, independent of the scene's object count.
- **Lifetime.**
  - Regenerated with every camera or geometry change, like WL114's guides.
  - Independent of light, radiance and seed.
  - Material changes affect only the reflectance descriptor.
- **Matched control.**
  - Fresh M-fixed training was not needed.
  - `train_r115 check` showed that WL115's code reproduces WL114 M_k's initial-weight hash and first-step loss **exactly** for all six realizations, and that U_k starts from the same weights and the same radiance batch.
  - The historical M_k are therefore contract-identical matched controls. Only the nine slots and GPU training noise differ.

## 4. Stage C — implementation and synthetic / renderer qualification

All of the following passed before final training.

| test | result |
|---|---|
| permutation invariance, 2 / 9 / 25 / 200 / 5,000 scene surfaces | reference and fused bitwise invariant; fused = reference; 9 channels |
| SSS adapter vs WL114 guide statements (4 views) | coverage, normal, depth, valid fraction, reflectance mean / std **bitwise equal** |
| SSS relabeling through the U reconstruction (3 bijections) | SCF-9 and U output **bitwise identical**; M's output changes (rel. L1 0.25–0.64 % per frame) |
| SSS camera cycling V0 → H1 → V0 | identical on revisit, different between cameras |
| SSS geometry SEQ_A 0 → 3 → 0 | identical on revisit; every SCF change within 9 px of a key change (20,629 key-changed px, 43,733 SCF-changed px) |
| U path properties | constant preserved (5e-7), HDR constant preserved, non-negative, history-free, CUDA graph = eager (0.0), Triton = reference operator (8e-8) |
| LR3 identity | the three VDEN F checkpoints and the imported LR3 sources equal the WL113 manifest; F_10202 table regenerated on the 5080 = WL114C's stored table (rel. L1 1.3e-7) |
| LR3 native equivalence | the adapter's frame (scene-file sensor, native seed rule) **bitwise equals** `pt114a.Ctx.render`; native repeat bitwise; zero table → HIGH = 0 with e1 / e2 unchanged |
| LR3 relabeling (3 bijections to arbitrary 31-bit labels) | SCF-9 and U output bitwise identical |
| LR3 object count (an invisible sphere added; 25 → 26 shapes) | keys, SCF-9 and material descriptor bitwise identical |
| LR3 dimensions | 25 shapes; 9 surface slots; 24-channel stem; 216,214 parameters (= SSS) |
| LR3 material evaluation | `eval_diffuse_reflectance` = π · BSDF.eval(wo = n) on 36,485 diffuse-only pixels (max rel. 6e-8); wood-floor texture varies (luminance std 0.107) |
| training contract (k = 0..5) | M-fixed init and first loss = WL114 M_k exactly; U_k init = M_k; same radiance batch |
| cost gate (exclusive GPU, before training) | camera-changing subsystem U / M **0.961**; static reconstruction U / M 1.015; moving E2E 0.994; limit 1.15 → not futile |
| SCF-9 cost vs local complexity (512², 4 × 4) | 0.14 ms (no footprint with > 2 surfaces), 0.68 ms (0.1 %), 2.9 ms (1 %), ≤ 3.5 ms (all). Measured real scenes: 0.001–0.002 % (SSS), 0.005–0.03 % (LR3). |

## 5. Execution record (disclosed)

None of the following changes evidence semantics. Evidence code on Main was hash-checked against the freeze `029e58aa`: analyze, eval (both), timing (both), refs, LR3 data, train and common are identical.

1. **VRAM oversubscription during training.**
   - The first sealed115 reference job ran next to the three training queues. That added up to ~15.1 GB on the 16 GB card, and WDDM paged instead of failing.
   - The reference job stalled on X01 for about 7 h, and the trainings ran 2–4× slower.
   - The reference job was stopped and rerun after training. It is resumable with deterministic seeds, and the X00 from the first run was kept.
   - Training wall times (1.7k–7.9k s per run) are therefore not cost evidence.
2. **Missing job files.** The post-evaluation chain called two job files that had not been uploaded. Timing started about 3 min late.
   - The first final pass also lacked `figs_r115.py` and `package_r115.py`, which were added after the freeze. They were redeployed at `329f8a5d`.
3. **Pre-declared escalation.** Run once and for precision only, it added blocks 32–63 with the same seed rule. Affected items were re-evaluated with unchanged sample seeds.
   - Covered views: SSS X01, X11, X12, X13 and LR3 LF03, LF04, LF06, LF07, LF10.
   - The `py115` / `pyl3` wrappers forward at most eight arguments after the script, so LF10 was dropped from the escalated reference call. It was escalated separately (`af5a135a`).
   - Kept for the record:
     - the unescalated LF10 re-evaluation: `eval/LR3_LF10_unescalated_reeval`;
     - the pre-escalation items: `eval/*_pre_escalation`;
     - the pre-escalation analysis: `analysis__*_pre_escalation.json`.
4. **LR3 1280 × 720 evaluation.** It ran under single-process VRAM pressure (15.9 GB, ~86 W), which only slowed it. It is descriptive.
5. **Timing conditions.** An NVML trace (`gpu_trace.csv`, every 10 s) shows the timing ran with no memory pressure: at most 6.6 GB (fixture) and 8.2 GB (LR3).

## 6. Stage D — controlled fixture (CAR1, sealed115)

### 6.1 Reference qualification

- **SSS.** 10 / 14 sealed115 views qualified before escalation and **13 / 14 after**. X11 still fails (reference SE 0.114 × the smallest RMSE). It is excluded and reported here.
- **LR3.** 7 / 12 final views qualified before escalation and **12 / 12 after**.

### 6.2 Matched preservation: U versus M-fixed (paired over 6 training realizations, 4 spp, 13 qualified views)

RMSE ratio = sqrt of the GM debiased-MSE ratio, with a t interval over realizations. Below 1 means U is better.

| ROI | U / M RMSE | 95 % | sd(log MSE) |
|---|---|---|---|
| **primary** | **0.957** | **[0.921, 0.993]** | 0.072 |
| sss_interior | 0.996 | [0.954, 1.040] | 0.083 |
| silhouette | 0.968 | [0.912, 1.026] | 0.112 |
| material_boundary | 0.947 | [0.887, 1.011] | 0.125 |
| **texture_boundary** | **1.030** | **[0.956, 1.109]** | 0.142 |
| mixed_coverage | 0.951 | [0.906, 0.999] | 0.093 |
| contact | 0.968 | [0.937, 1.000] | 0.062 |
| shadow | 0.996 | [0.972, 1.021] | 0.047 |
| LOW / HIGH | 0.943 / 0.998 | [0.902, 0.986] / [0.965, 1.032] | |

- Per-realization primary RMSE ratios: 0.974, 0.900, 0.934, 0.967, 0.974, 0.993. U is better in every realization.
- By spp, the gain grows from 0.977 [0.947, 1.009] at 1 spp to 0.940 [0.899, 0.983] at 12 spp.
- Variance: across views sd(log) is 0.21, and across sample replicates 0.023. Training realizations, not pixels, carry the uncertainty.
- **Frozen mapping.** Primary hi95 0.993 ≤ 1.05, and every important ROI except texture boundary has hi95 ≤ 1.10. Texture boundary has hi95 1.109 > 1.10 with lo95 0.956 < 1.10. That gives **INCONCLUSIVE**, neither SUPPORTED nor NOT_SUPPORTED.
- The 13-view set had 11 views with a texture-boundary ROI.

### 6.3 Other controlled-fixture sets (descriptive except where noted)

| set | U / M RMSE (4 spp, paired) | notes |
|---|---|---|
| WL114 sealed (14 views) | 0.975 [0.943, 1.009] | texture boundary **1.086 [1.017, 1.159]** (6 views); material boundary 0.913 [0.861, 0.967]; mixed coverage 0.920 [0.863, 0.982] |
| development (11 views) | 0.995 [0.957, 1.036] | |
| WL114-qualified edited states (3 geometry, 3 light) | 0.997 [0.916, 1.085] | per state 0.94–1.02; no state's interval excludes 1 |
| CAR2 transfer (seed-replicate representation, 7 views) | 0.968 [0.932, 1.005] | GM relative RMSE at 4 spp: R3C 0.0135, M 0.0148, U 0.0144 |

The texture-boundary deficit is consistent in direction. It is significant on WL114's sealed views, which are descriptive here.

### 6.4 Absolute quality (contract C, 4 spp, 13 views) and operating points

**Contract C (U).**
- Signed bias is within 1 % in **6 / 6** realizations:
  - silhouette −0.42 to −0.74 %;
  - material boundary −0.04 to +0.98 %;
  - SSS interior −0.19 to −0.28 %.
- The silhouette gradient ratio is 1.00–1.02.
- ROI RMSE against R3C@4: silhouette 0.926 [0.866, 0.990], material boundary 0.986 [0.948, 1.026]. Both are within 1.05.

**M on the same views.**
- M fails in 2 / 6 realizations: r1 material boundary +1.55 %, r5 silhouette −1.03 %.
- Its material-boundary ROI against R3C has hi95 1.099 > 1.05.
- Attribution of U against M: **no new failure; two M failures resolved; none pre-existing.**

**The margin is thin.**
- U r2's material-boundary bias was +1.16 % on the 10 pre-escalation views and is +0.98 % on 13. ABSOLUTE_QUALITY was therefore UNQUALIFIED before the escalation and QUALIFIED after it.
- The bias magnitudes are those of WL114 (1–2 %), now just below the contract limit.
- The key-only-boundary class (boundaries visible only through the surface key; 1 view) shows U +1.9 % against M +0.45 %. It is descriptive only.

**Operating points** (U against R3C@4 at 37.9 ms static end-to-end, 512²):

| U spp | quality RMSE ratio | static E2E ratio | ROI non-inferiority |
|---|---|---|---|
| 4 | 1.051 [1.029, 1.073] | 0.772 | yes |
| **6** | **0.923 [0.904, 0.943]** | **0.798** | yes, route A |
| 8 | 0.843 [0.824, 0.863] | 0.843 | yes, route A |
| 12 | 0.758 [0.739, 0.776] | 0.926 | yes, route B |

At equal spp, U and M cost the same: the static end-to-end ratio is 0.995 [0.979, 1.016] at 1 spp. U's quality advantage over M grows with spp (above).

### 6.5 Cost (exclusive RTX 5080, 512², CUDA graph, median of timed rounds)

| quantity | U | M | ratio |
|---|---|---|---|
| camera-changing subsystem (guide pass + reconstruction) | 5.22 ms | 5.53 ms | **0.944 [0.936, 0.949]** |
| guide pass 4 × 4 (keys + SCF-9 / coverage + normal, depth, reflectance) | 3.80 ms | 4.11 ms | 0.92 |
| SCF-9 kernel alone | 0.19 ms | — | |
| reconstruction | 1.41 ms | 1.43 ms | 0.990 |
| static E2E at 4 spp | 29.23 ms | 29.13 ms | 1.003 |
| moving E2E at 4 spp | 32.69 ms | 33.03 ms | 0.990 |
| geometry edit E2E at 4 spp (table regeneration dominates) | 1051.8 ms | 1055.0 ms | 0.997 |

- SCF-9 is cheaper than the coverage path it replaces: an exact compact kernel against nine per-shape reductions.
- Memory is the key buffer plus 15 planes, independent of the scene's object count.
- On SCF-9 cost against local surface complexity, see §4. Real scenes have 0.001–0.03 % of footprints with more than 2 surfaces.

### 6.6 Error structure (descriptive; realization 0, TOTAL squared error shares)

| class | R3C | M | U |
|---|---|---|---|
| smooth | 0.49 | 0.53 | 0.48 |
| CAR cell seams | 0.22 | 0.22 | 0.22 |
| texture boundary | 0.10 | 0.07 | 0.09 |
| geometric silhouette | 0.08 | 0.08 | 0.09 |
| SSS interior / rim / silhouette | 0.05 / 0.02 / 0.02 | 0.05 / 0.02 / 0.02 | 0.05 / 0.03 / 0.02 |
| shadow | 0.05 | 0.05 | 0.06 |

- U lowers the total but shifts a little of it toward texture boundaries and silhouettes.
- The representation's CAR cell seams remain about 22 % for every arm. They are a representation artifact, not a reconstruction one.

## 7. LR3 practical scene (VDEN F_10202, frozen transport, 640 × 360 primary)

### 7.1 Execution

- **Same network, unchanged.** The 24-channel stem and the 216,214 parameters are identical. The scene has 25 shapes and the stem still has 9 surface slots.
- **Adapter role.** The adapter supplies only native quantities:
  - registry-id keys;
  - geometric normal and depth;
  - `eval_diffuse_reflectance` with textures.
- **Native equivalence.** The native frame is bitwise equal to WL114C's `pt114a` render statements.
- **Identity invariance.** Relabeling and object-count invariance are bitwise (§4).
- **Training.** All 6 + 6 realizations completed; none failed:
  - U_LR3 (WL115 U contract on LR3 data, seeds 115900001–6);
  - R3U_LR3 (the WL105 R3 architecture and contract with SCF-9 at 8 × 8 in its nine coverage slots, seeds 115910001–6).

### 7.2 Quality (12 qualified final views, 4 spp unless noted; GM relative RMSE against T_ECRO)

| arm | 1 spp | 2 spp | 4 spp | 8 spp |
|---|---|---|---|---|
| R0 (raw native) | 0.996 | 0.704 | 0.497 | 0.352 |
| ZS (SSS-trained U, zero-shot) | 0.110 | 0.091 | 0.077 | 0.065 |
| **UL (LR3-trained U)** | **0.054** | **0.045** | **0.038** | **0.033** |
| R3U (LR3-trained R3 control) | 0.060 | 0.044 | 0.036 | 0.030 |

| comparison (4 spp) | primary RMSE ratio | ROIs |
|---|---|---|
| UL / R0 (paired) | **0.077 [0.076, 0.078]** | silhouette 0.174, fine geometry 0.249, texture boundary 0.181, shadow 0.171, mixed coverage 0.194 (all hi95 < 0.26) |
| ZS / UL (Welch) | **1.99 [1.92, 2.07]** | 1.72–2.70 in every ROI, worst in shadow |
| ZS / R0 | 0.154 [0.148, 0.160] | |
| UL / R3U (Welch) | 1.081 [1.068, 1.095] | 1.08–1.15. Texture boundary 0.989 [0.981, 0.997] (UL better) |

- **Usefulness.** UL at 4 spp matches raw native rendering at about 680 spp (extrapolated beyond the 128-spp grid).
- **Reproducibility.** LR3 realizations are tight: sd(log MSE) is 0.024 for UL / R0.
- **Signed bias, mean over realizations:**
  - UL: primary −0.18 %, silhouette +0.40 %, fine geometry +0.60 %, texture boundary −0.76 %, shadow +1.31 %, mixed coverage +1.71 %.
  - ZS: silhouette +5.2 %, fine geometry +7.1 %, light boundary +6.3 %, shadow +10.7 %, mixed coverage +6.8 %. ZS fails systematically, as a brightening at edges and in shadow, not only as residual noise.
- **Other view sets.** Development views: UL 0.036, R3U 0.034, ZS 0.086, R0 0.508. Historical V0: UL 0.041, R3U 0.038, ZS 0.088.
- **Secondary resolutions** (descriptive; final views, 16-block references):
  - 512²: UL 0.0429, R3U 0.0425, ZS 0.0767; ZS / UL 1.79.
  - 1280 × 720: UL 0.0306, R3U 0.0294, ZS 0.0606; ZS / UL 1.98.
- **Error structure (UL r0).**
  - Texture boundaries hold 30.6 % of the squared error on 20.4 % of the pixels; smooth regions hold 46 % and silhouettes 12 %.
  - ZS: shadow 14 %, silhouette 16 %, texture boundary 33 %, at 3.9× UL's total.
- **Visual** (`lr3_crops.png`, `maps_LR3_*`):
  - ZS leaves structured noise on saturated textures (the pink cushion) and smears the wood-floor grain.
  - UL and R3U both reconstruct the cushion. They keep most of the floor grain, softened.

### 7.3 LR3 cost (exclusive RTX 5080, ms)

| resolution | native frame 1 / 4 / 8 spp | guide 4 × 4 + SCF-9 (SCF alone) | U recon | R3U recon | static E2E 4 spp R0 / U / R3U | moving E2E 4 spp R0 / U / R3U |
|---|---|---|---|---|---|---|
| 640 × 360 | 9.49 / 9.78 / 10.64 | 3.53 (0.22) | 1.24 | 8.36 | 9.76 / 10.95 / 18.08 | 9.78 / 14.45 / 22.17 |
| 512 × 512 | 9.49 / 9.83 / 10.92 | 3.62 (0.27) | 1.43 | 9.68 | 9.89 / 11.27 / 19.54 | 9.91 / 14.90 / 23.93 |
| 1280 × 720 | 9.71 / 12.53 / 16.22 | 6.62 (0.55) | 6.21 | 34.79 | 12.54 / 18.68 / 47.30 | 12.61 / 25.30 / 57.89 |

- At these resolutions the native LR3 frame is dominated by fixed overhead: 1 → 8 spp costs +1.2 ms at 640 × 360.
- **Post hoc, descriptive.** UL at 8 spp (RMSE 0.033, about 11.9 ms static from the components) is better than R3U at 4 spp (0.036, 18.1 ms), so R3U's equal-spp advantage does not survive equal time. No frontier rule was frozen for LR3.

## 8. Interpretation (the brief's nine questions)

1. **Has the dependency on scene-specific global shape channels been removed?**
   - Yes. The architecture's surface input is nine fixed channels computed only from key equality.
   - The adapter holds no object vocabulary, channel mapping or scene-specific channel. A new scene needs a surface key per hit and an evaluated reflectance.
2. **Which surface information was preserved or lost?**
   - Preserved: hit fraction; within-pixel mixedness; exact same-surface relations to all eight distance-1 neighbours; same-surface fractions on the operator's tap rings; any number of surfaces.
   - Lost: absolute identity and class; mixture composition beyond S and A; correspondence direction beyond radius 1; correspondence beyond radius 8 or at non-ring offsets.
   - Measured consequence: mixed-coverage and material-boundary pixels improve. Texture boundaries are the one place not shown to be preserved (§6.2, §6.3).
   - Plausible (not isolated) explanation: M used absolute shape slots as a "this surface is textured" cue. SCF-9 removes that cue by design.
3. **Is the new contract invariant to arbitrary identity relabeling?** Yes, bitwise: synthetic up to 5,000 surfaces, three SSS bijections, three LR3 bijections to arbitrary 31-bit labels, and an added invisible object. M's output changes under relabeling.
4. **Was existing SSS reconstruction quality preserved?**
   - Primary quality is preserved and improved: 0.957 [0.921, 0.993], better in all six realizations.
   - Under the frozen rule, preservation is **INCONCLUSIVE**, because the texture-boundary upper bound is 1.109 against 1.10. That is a statistical non-resolution, not a demonstrated regression on the decision views. On WL114's sealed views the deficit is significant (1.086 [1.017, 1.159], descriptive).
5. **Was existing reconstruction efficiency preserved?** Yes. The camera-changing subsystem runs at 0.944× M and reconstruction at 0.990×. End-to-end is unchanged.
6. **Can the identical architecture operate on LR3?** Yes. It is the same network, input semantics and parameter count, with execution identity qualified. **Architecture portability: QUALIFIED.**
7. **Does the LR3-trained model provide useful reconstruction quality?**
   - Yes. RMSE at 4 spp is 0.077× raw, equivalent to about 680 raw spp, with every ROI far below raw.
   - It is not the best at equal spp: the R3-equivalent control is 8 % better. R3U is 1.5–2.5× slower end-to-end, and at equal time UL is ahead (descriptive).
8. **Did zero-shot weight generalization succeed?**
   - No. The SSS-trained weights are twice LR3-trained U's RMSE, with systematic edge and shadow brightening.
   - Scene-specific reconstruction training is needed. **Weight portability: NOT_SUPPORTED.**
9. **Is this ready for an experimental Main-integration review?**
   - **INCONCLUSIVE** by the frozen mapping. Input semantics are qualified, cost is preserved and LR3 usefulness is qualified. Quality preservation on the controlled fixture is not resolved at texture boundaries.
   - Nothing here is a negative verdict. Readiness would not be merge authorisation in any case.

## 9. Unresolved

- **Input information.** It is unresolved whether texture-boundary preservation needs a scene-independent texture or class cue: for example a reflectance-gradient or albedo-edge channel, or a learned per-surface descriptor computed from material evaluation rather than ids. This was not tested, because a second mechanism was out of scope.
- **Boundary bias.** Contract C passes with a 0.02-point margin on one realization. The pass depends on the qualified view set (10 → 13 views). WL114-era 1–2 % boundary biases have not disappeared.
- **Local surface complexity.** Footprints with more than 2 surfaces are rare in both scenes (≤ 0.03 %), so the exact fallback was barely exercised by real data. Scenes with dense small geometry are untested.
- **Mesh segmentation.** Correspondence is at the renderer's shape granularity. A surface split into meshes, or meshes merged into one shape, changes SCF-9. This was documented but not measured on a real asset.
- **Training variance.** The texture-boundary per-realization ratios range 0.91–1.11. Six realizations do not resolve a 3 % effect at that spread.
- **Cross-scene weights.** Zero-shot fails. Whether multi-scene training could produce portable weights is untested.
- **Dynamic scenes.** Edited fixture states are matched (0.997 [0.916, 1.085]). LR3 has no dynamic evaluation.
- **Main runtime compatibility.** LR3 runs through this branch's adapter on the TransGI Mitsuba 3.6.4 environment with the WL114C table statements. Main's current runtime, and its WL117 optimisations, were not exercised.
- **LR3 R3 control.** R3U is better at equal spp. Whether the CT-AK design is the right practical-scene backbone at equal time was not decided by a frozen rule.

## 10. Reproducibility and provenance

| item | identity |
|---|---|
| protocol | `experiments/ecro_rep115/protocol/rep115.json`, frozen at `029e58aa` |
| code | `029e58aa` (freeze, all evidence code), `1351f220` (job scripts, figures, package), `329f8a5d` (post-training chains), `040dae59` (escalation jobs), `af5a135a` (LF10 escalation fix) |
| SSS transport | CAR1 / CAR2 from `ecro_lr3_adapter` `57251d1a` (WL113 sync `b94c52d3`); WL114 data, references and M_k / R3C_k models reused read-only |
| LR3 transport | VDEN F_10202 checkpoint `3efd1573…`; table regenerated on the 5080 (rel. L1 1.3e-7 against WL114C's stored table); scene and sources match the WL113 manifest |
| views | `experiments/ecro_rep115/views/sss115.json`, `lr3_115.json` |
| seeds | 115xxxxxx families (`common_r115.seed`); training U 114900001+k (= WL114 M_k), U_LR3 115900001+k, R3U_LR3 115910001+k; splitmix64 launch rule |
| host | Main RTX 5080 16 GB, Windows 11, driver 610.88. SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.8.0+cu128 / triton-windows 3.4.0. LR3: TransGI venv (Mitsuba 3.6.4) |
| commands | `main/deploy115.sh`; `main/job_*.cmd` (queues, chains S / L / F, escalation); `figs_r115.py C:\Projects\rep115\figs115`; `package_r115.py` |
| evidence | `evidence_sha256.json` (894 files on Main, `C:\Projects\rep115\repo\results\ecro_rep115`). Reviewer package: [evaluation/115](../../evaluation/115/README.md) |

Historical WL111–WL114 verdicts are unchanged.
