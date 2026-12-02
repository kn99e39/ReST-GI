# Worklog — WL114 (Denoise_Reconstructor): Current ECRO Reconstruction Baseline and Bottleneck Attribution (2026-12-02)

Branch `Denoise_Reconstructor`. The numbering is branch-local: Main's (`ecro_lr3_adapter`) WL114 is unrelated. Regular numbered batch (owner brief, 2026-12-02).
Protocol: `experiments/ecro_rep114/protocol/rep114.json`, frozen in `4fd05e68` before final training and evidence. Code: `experiments/ecro_rep114/`. Reviewer package: [evaluation/114](../../evaluation/114/README.md).
Host: the Main workstation RTX 5080 (owner decision 2026-12-02).

## Summary

- **BASELINE: QUALIFIED.**
  - The strongest conventional reconstructor on the imported learned ECRO-CAR is **R3C**, the WL105 R3 architecture retrained on the current renderer: GM relative RMSE 0.0146 at 4 spp on 14 sealed views, against 0.213 for the raw frame.
  - All six training realizations of every arm completed, and every integrity, camera-identity and reference-precision rule holds.
- **MATERIAL_INFORMATION: SUPPORTED.**
  - Adding the evaluated surface reflectance to the S111A CT-AK reconstructor (M against the matched A) lowers primary debiased MSE at 4 spp to 0.884× [0.811, 0.964] over six paired training realizations.
  - Texture boundaries improve most (0.473× [0.43, 0.52]), and material boundaries improve as well (0.83×).
  - The SSS interior does not improve (0.98×), and neither do contact neighbourhoods (0.96×).
- **QUALITY_PERFORMANCE: FRONTIER_GAIN_BUT_QUALITY_UNQUALIFIED.**
  - M is cheaper than R3C: its reconstruction costs 1.7 ms against 10.5 ms, on a 25–34 ms native frame.
  - Route A passes: M at 6 spp has 0.944× R3C@4's RMSE at 0.81× its end-to-end latency.
  - Route B passes: M at 12 spp has 0.79× the RMSE at 0.94× the latency.
  - The absolute contract C fails: three of six M realizations exceed 1 % signed bias on silhouettes or material boundaries.
  - At equal spp R3C remains better: M is 1.07× R3C's RMSE at 4 spp.
- **REPRESENTATION_COUPLING_OPPORTUNITY: NO_ACTIONABLE_EVIDENCE.**
  - The remaining error of the best reconstructor is LOW-dominated: HIGH is 10 % of its component error.
  - The remaining error sits at smooth interiors (45 %), SSS interior (14 %), geometric silhouettes (11 %) and patch seams (12 %).
  - In pixels where only GI exists, the CAR1 primary-vertex GI readout is 4.5× *less* accurate than R3C's output.
  - The renderer's own representation error (T_ECRO against T_PHYSICAL) is about 10× smaller than the reconstruction error except near contact, where it reaches 30–60 % of it.

## 1. Current baseline admission (Stage A)

**Imported transport.** WL115 learned ECRO-CAR, imported by WL113 (Denoise_Reconstructor) from `ecro_lr3_adapter` `57251d1a` (sync `b94c52d3`).
- CAR1 (primary, sha256 `816f5c5d…`) and CAR2 (its training-seed replicate, `9f5d35da…`).
- Native frame:
  - physical camera events 1–2 give LOW = E1 + E2;
  - the CAR readout at the event-2 vertex gives HIGH = camera events 3..24;
  - C semantics, with complete regeneration per geometry / light state.
- Experimental on Main, not adopted.

**Host and environment.**
- The Main checkout and its venv (Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.8.0+cu128) are used read-only.
- The isolated triton-windows 3.4.0 from WL111's Main setup provides the fused kernels.
- This batch's code runs from `C:\Projects\rep114\repo` (git archive of this branch), with read-only copies of the inputs (`main/inputs114.cmd`).

**Admission tests** (`stageA_r114.py`; all eight pass on the frozen commit):

| test | result |
|---|---|
| ident | CAR1, CAR2, B1, B2 and the three VDEN F checkpoints equal the WL113 manifest's sha256; all 131 imported source files equal the manifest's git blobs; historical R3 `d51b6919…` |
| tables | the resident-model regeneration equals `core113.learned_tables` bitwise, and equals the stored WL115 Stage D tables **bitwise** at the five WL113 Stage B states (same machine as the originals) |
| streams | native-seed 4,096-spp readouts equal the stored WL115 streams within WL113 Amendment 1's frame rule (e1, e2, CAR1) |
| frames | the device-accumulated frame (timing path) equals the host path within the frame rule; camera cycling V0 → H1 → V0: guides bitwise, frames within the rule; a zero table gives HIGH = 0 with E1 / E2 unchanged |
| states | geometry SEQ_A 0 → 3 → 0 and light F0 → L1 → F0: tables bitwise on revisit and different in between; CAR support independent of the light |
| operator | CT-AK impulse support 29 × 29; constant fields preserved; weights non-negative and normalized; reflect boundary; fused (Triton) = reference |
| material | per-patch reflectance lookup exact; box A's checker (0.3 / 0.8) visible as within-shape texture edges; light- and seed-independent; camera- and geometry-dependent as expected |
| recon | history-free, HDR (no clipping), LOW / HIGH / TOTAL composition, CUDA graph = eager, R3 fused = reference |

Frames use WL113 Amendment 1's numerical-equivalence contract, because atomic accumulation is order-nondeterministic. The WL113 failed bitwise records stay as they are.

**Correction to WL113's description (append-only).**
- WL113 described its fixed operator's support as 17 × 17.
- Five-tap kernels at steps 1, 2 and 4 have radius 2 × (1 + 2 + 4) = 14, i.e. **29 × 29**, which is CT-AK's support.
- The operator WL113 ran is therefore the CT-AK-support operator; only the stated number was wrong. Its verdict is unaffected.

**Historical against current software.**
- The historical reconstructor implementations (`model105` R3; `recon_r111` / `recon_r111a` CT-AK / FullResNet) are torch + Triton and run unchanged on the current runtime.
- The historical renderer (rt101 on Dr.Jit 1.3.1, LabServer70) is not used.
- The S111A / WL112 checkpoints are on LabServer70, which the owner withdrew from this track. Only the historical R3 checkpoint is applied, as R3H: transfer, descriptive.

## 2. Reconstruction interface (experiment-local, read-only)

- `rt_r114.CarState`: the native regeneration with the model resident (no checkpoint I/O per edit), with per-phase timing.
- `rt_r114.Ctx114.frame9` / `frame9_dev`: the native frame, with host or device accumulation.
- `rt_r114.Ctx114.guide_pass`: the historical guide statements on a fixed sub-pixel lattice with fixed-order device reductions:
  - per-shape coverage (9), mean camera-facing geometric normal, mean depth, valid fraction;
  - plus the material descriptor and the evaluation ids.
- No ECRO computation was changed.

## 3. Material-information semantics

- **Scene.** Every material is Lambert.
  - The only within-surface texture is box A's checker: material states 6 / 7, albedo 0.3 / 0.8, one state per patch. Shape-id coverage cannot see it.
  - Other reflectance changes coincide with shape boundaries: floor 0.55, walls 0.7, box B 0.6, sphere medium albedo 0.92 / 0.80 / 0.65.
- **Descriptor.** The evaluated reflectance lam_0 of the actually hit patch's material state, gathered on the existing 4 × 4 guide rays:
  - mean over hit sub-pixels (3 channels);
  - sub-pixel standard deviation of its luminance (1 channel).
- **Mixed coverage.** A mixed pixel carries the linear footprint mixture of the visible reflectance plus a heterogeneity flag; misses do not count.
- **No identities.** No material id enters the network.
- **Cost.** One gather from an 8 × 3 table and four reductions; measured +1.6 ms on the 4 × 4 guide pass (3.4 → 5.0 ms).
- **SSS sphere.** The descriptor carries the medium's single-scattering albedo, a material parameter rather than its effective reflectance. This was declared before evidence.

## 4. Matched training and evaluation contracts

**Training data (common to every arm; `data_r114`; CAR1).**
- 40 training views:
  - the WL105 T00–T19 cameras on F0;
  - 2 cameras on each of 10 states of CAR's own training distribution (sss112 train split 0–9; never an evaluation state).
- 7 WL105 validation views, logged only.
- Inputs: ladder 2^l spp, l = 0..11, with 2 replicates; R3C frames at 4 / 16 / 32 spp × 4 replicates.
- Targets: 4,096-spp, from an independent seed family.

**Arms.**

| arm | definition | parameters |
|---|---|---|
| R0 | native frame | — |
| A | S111A FullResNet CT-AK, WL111 features + 4 neutralized slots | 216,214 |
| M | A with the 4 slots = material descriptor | 216,214 |
| R3C | WL105 R3 architecture and training contract, current renderer | 1,055,624 |
| R3H | historical R3 checkpoint, unchanged (descriptive transfer) | 1,055,624 |

- **A / M contract.** WL111A / WL112 statements:
  - mixed-age synthesis and LOW + HIGH + TOTAL relMSE;
  - Adam 2e-4 with cosine decay, 20,000 steps, batch 16 × 128², final weights.
- **Pairing.** A_k and M_k share seed 114900001 + k, which gives bitwise-identical initial weights (initial hashes equal in every pair) and an identical data stream.
- **R3C contract.** WL105 train105 statements; seeds 114910001 + k.
- **Determinism (disclosed).**
  - GPU training is not bitwise reproducible: the same command repeats the first loss exactly and then drifts, because cuDNN backward is nondeterministic, as in WL111 / WL112.
  - The realization unit includes this execution noise.

**Training-realization contract (frozen before training).**
- Six realizations per arm.
- Paired t intervals on log ratios for A / M; Welch intervals across architectures.
- No seed added or removed after evidence. All 18 final runs completed with finite loss.

**Evaluation.**
- **Views.**
  - 14 sealed views (S00–S13: 2 new cameras on each of F0, F4, N1, N3, N5, N6, N8; geometric acceptance; committed before training);
  - historical F0 V0 / H1–H5;
  - held fixture views F4 W0–W2 and N5–N8 W0 / W2, which have physical references;
  - the WL113 development views (reported only);
  - 7 edited states: 4 geometry, 3 light.
- **References (T_ECRO).** Blocks of 8,192 spp:
  - sealed and historical: 32 blocks;
  - others: 16 blocks;
  - CAR2 subset: 32 blocks (protocol text: 16; more precision, disclosed in §6).
- **Items.** 8 replicate cold frames per item, every arm reconstructing the identical frame. Spp 1, 2, 3, 4, 6, 8, 12 on sealed views; spp 1, 2, 4, 8 elsewhere.

## 5. Stage B: development diagnostics (descriptive; WL113's 11 development views)

- **Native error structure.**
  - The raw 4-spp frame's relative RMSE is 0.227, all variance.
  - E2 carries 54 % of the variance, HIGH 13 % and E1 7.5 %; the remainder is the E1–E2 covariance in LOW.
  - By region: smooth interiors 69 %, SSS interior 20 %, texture boundaries 0.08 %.
- **Fixed-operator material witness** (29 × 29 normalized à-trous on LOW, 8 frames at 4 spp). Adding a same-reflectance edge stop to WL113's geometry-only K_geo lowers LOW bias²:
  - by about 9 % on texture boundaries (rel. bias² 0.0053 → 0.0048);
  - by about 8 % image-wide (0.00075 → 0.00070).
  - The information was missing, but at the fixed-operator level its share of the error was small.
- **Texture-edge visibility.**
  - Only 4 of 11 development views see the checker.
  - On those edges the direct-light (E1) step is 0: the visible checker faces are not directly lit, so the edges live in E2 / HIGH.
  - Stage B therefore did not predict the size of the learned M / A effect.
- **Representation error.** T_ECRO against T_PHYSICAL on the development views:
  - 0.13 % primary relative RMSE;
  - contact class 1.7 % (signed +0.9 %).

## 6. Execution record (no evidence changed)

- **Execution fix 1** (`f2fecc74`, before any final model).
  - With three trainings beside the reference job and Stage A, GPU memory reached 15.2 / 16 GB and every job paged.
  - The second and third training processes could not pin 4.5 GB of host memory and stopped at data loading (CUDA OOM at `pin_memory`).
  - The ladder now lives in pageable host memory. Values and generator calls are unchanged.
  - Aborted attempts were restarted from scratch with the same seeds. Their logs are kept as `aborted_*` / `aborted2_*` on Main: A1, A2, M1, A4, M4, R3C1 in the first incident; R3C1, R3C2, R3C4 in a second memory-oversubscription incident when three R3C runs started together.
  - No completed run was discarded or replaced.
- **Reference scheduling.**
  - The owner asked (through another session) for a short GPU window for a Main WL114D diagnostic.
  - The reference job was paused at about 20:14 and resumed at about 20:17 (Main clock); completed views were skipped, so no reference was altered.
  - The timing *smoke* was stopped. It had already validated the timing code, including contamination detection, and is not evidence.
- **Precision escalation (pre-declared, executed once).**
  - S10 and S13 missed reference qualification (SE / min-RMSE 0.109 / 0.107 against 0.10).
  - They received blocks 32–63 (`escalate_r114.py`, `4c427cf7`) and were re-evaluated with unchanged sample seeds.
  - All 14 sealed views then qualify.
  - The pre-escalation analysis (12 / 14) is kept; its verdicts are identical.
- **CAR2 references.** CAR2 references were rendered with 32 blocks instead of the declared 16, because the block count follows the view class in code. This only increases precision. CAR2 is descriptive.
- **Physical references.** Camera identity was verified on 34 views (shape-id agreement ≥ 0.9995). Light-edited states have no physical reference.

## 7. Results

### 7.1 Conventional reconstruction quality (14 sealed views, GM relative RMSE over 6 realizations, T_ECRO)

| spp | R0 | R3C | A | M | R3H (historical checkpoint) |
|---|---|---|---|---|---|
| 1 | 0.427 | 0.0250 | 0.0253 | 0.0239 | 0.0260 |
| 2 | 0.302 | 0.0189 | 0.0204 | 0.0193 | 0.0199 |
| 4 | 0.213 | 0.0146 | 0.0166 | 0.0156 | 0.0156 |
| 8 | 0.151 | 0.0116 | 0.0136 | 0.0128 | 0.0124 |
| 12 | 0.123 | 0.0103 | 0.0123 | 0.0116 | 0.0112 |

**Equal-spp comparisons** (training-level Welch interval, RMSE ratio):
- A / R3C: 1.01 at 1 spp, 1.135 [1.10, 1.17] at 4 spp, 1.175 at 8 spp.
- M / R3C: 0.955 [0.93, 0.98] at 1 spp, 1.068 [1.03, 1.11] at 4 spp, 1.10 at 8 spp.
- **R3C is the strongest conventional reconstructor at 2 spp and above**: two independent half-capacity U-Nets with 15 × 15 kernels, about 5× the parameters.
- The historical R3 checkpoint, trained on the old renderer, transfers at the level of M without retraining.

**Other view sets at 4 spp** (realization 0):

| set | R0 | R3C | A | M |
|---|---|---|---|---|
| historical | 0.214 | 0.0144 | 0.0151 | 0.0149 |
| held fixtures | 0.210 | 0.0154 | 0.0163 | 0.0161 |
| development | 0.224 | 0.0166 | 0.0177 | 0.0175 |

**CAR2 transfer** (7 sealed views; reconstructors trained on CAR1 frames, no retraining).
- Quality equals the CAR1 quality on the same views: R3C 0.0141 against 0.0141; M 0.0150 against 0.0149.
- M / A is 0.917 [0.84, 1.00].
- This is checkpoint transfer within one fixture family, not cross-scene generalization.

### 7.2 Material information (M against A, six paired realizations)

| ROI (4 spp) | M / A debiased MSE | 95 % t interval | sd(log) across realizations |
|---|---|---|---|
| primary | **0.884** | [0.811, 0.964] | 0.082 |
| texture boundary | **0.473** | [0.432, 0.517] | 0.085 |
| material boundary | 0.833 | [0.749, 0.927] | 0.10 |
| primary-vertex cell seams (descriptive) | 0.840 | [0.759, 0.931] | 0.10 |
| shadow (direct ≤ 5 %) | 0.882 | [0.818, 0.951] | 0.07 |
| silhouette | 0.865 | [0.728, 1.027] | 0.16 |
| contact | 0.959 | [0.853, 1.078] | 0.11 |
| SSS interior | 0.980 | [0.924, 1.039] | 0.06 |

- **Per realization** (primary): 0.84, 0.86, 0.996, 0.92, 0.89, 0.75.
  - Every realization is below 1.0.
  - The spread (sd of log 0.08) is as large as half the effect, so six realizations were needed for the interval to exclude 1.0.
- **Across spp**: GM 0.89 at 1 spp, 0.88 at 4 spp, 0.88 at 12 spp.
- **Where the gain comes from.**
  - It is not only the checker. A's error at texture boundaries (9 % of its SSE) halves (M: 5 %).
  - The gain also appears at material / shape boundaries, at cell seams and in shadowed GI regions.
  - The reflectance carries edge and modulation information that the 9 shape-coverage channels lack.
- **Edited states** (6 qualifying; claims allowed under the ≥ 4 rule):
  - M / A is 0.928 [0.73, 1.18], so not resolved on edited states.
  - E_geo4 failed qualification: its stationary change is 1.2 %, below 10 × the noise.

### 7.3 Quality–performance (static regime, RTX 5080, median of 30 interleaved rounds, all blocks clean)

| spp | R0 | R3C | A | M |
|---|---|---|---|---|
| 1 | 25.0 | 36.7 | 26.8 | 26.8 |
| 4 | 27.4 | 37.5 | 28.8 | 28.8 |
| 6 | 28.9 | 38.6 | 30.4 | 30.3 |
| 12 | 33.8 | 43.6 | 35.1 | 35.1 |

All values are end-to-end latency in ms.

- **Static regime cost.**
  - The native frame dominates: 25–34 ms, mostly Dr.Jit tracing overhead of the imported frame program.
  - Reconstruction adds about 1.4 ms for A / M (the historical 2–3 ms target) and about 10 ms for R3C.
- **Moving regime** (guides acquired every frame), at 4 spp:
  - A 31.7 ms, M 33.0 ms, R3C 44.3 ms, R0 27.8 ms.
  - The changing-guide subsystem is +3.9 ms for A (about the 4 ms target), +5.2 ms for M and +16.5 ms for R3C (8 × 8 guides 10.1 ms).
- **Edit regime.**
  - About 1.03–1.08 s per frame.
  - This is dominated by the unoptimized native regeneration (tables 349 ms: state rays 88, descriptors / support 184, model 36, assembly 38) plus scene rebuild and first-frame compilation.
  - None of this is attributed to the reconstructor.
- **Route A.** M@6 against R3C@4: RMSE 0.944 [≤ 0.979]; time 0.809 [≤ 0.822]. Decision ROIs are non-inferior; material boundary is 1.031 with an upper bound of 1.087. **Pass.**
- **Route B.** M@12 against R3C@4 at 0.938 of the time: RMSE 0.792 [≤ 0.823]. **Pass.**
- **Contract C at M@6 fails.**
  - Material boundary signed bias is +1.14 % (r1) and +1.39 % (r5); silhouette is +1.06 % (r0).
  - The other three realizations pass. Silhouette gradient ratio is 0.96–1.01 and ROI RMSE against R3C@4 passes.
  - At 4 spp no arm satisfies the 1 % bias contract: R3C's silhouette bias is 1.0–2.2 % in 5 / 6 realizations.
  - The contract's "ROI RMSE against R3C@4" clause is degenerate for R3C itself.
  - So silhouette and boundary bias of about 1–2 % is a shared limit of all current conventional reconstructors, not an M-specific regression.

### 7.4 Error attribution (strongest arm R3C, 4 spp, sealed; realization means)

- **Component.** LOW carries 90 % of R3C's squared error, HIGH 10 %. E1 / E2 are not separated by the reconstructor, so they are not claimed separately.
- **Systematic against stochastic.** Bias² is 33 % of R3C's error (A 53 %, M 52 %). R0 is unbiased.
- **Disjoint regional shares** of R3C's error:

| class | share | bias part within class |
|---|---|---|
| smooth interior | 45 % | 0.24 |
| SSS interior | 14 % | 0.21 |
| patch seams (primary vertex) | 12 % | 0.43 |
| geometric silhouettes | 11 % | 0.54 |
| texture boundaries | 7 % | 0.57 |
| SSS rim / silhouette | 9 % | 0.4–0.7 |
| radiance edges (shadow boundaries) | 3 % | 0.65 |
| contact | 0.3 % | 0.24 |

- **Representation error.** Post hoc, descriptive (`repr_vs_recon.json`; 34 views with physical references).
  - T_ECRO against T_PHYSICAL: 0.06–0.3 % primary relative RMSE, against 0.8–2.6 % for R3C's reconstruction.
  - Silhouettes: 0.3–1.2 % against 4–28 %. Shadow: 0.5–1.2 % against 2–5 %.
  - Contact: 0.9–2.3 % against 2.3–6.5 %, i.e. 30–60 % of the reconstruction error.
  - Near contact the renderer's own error is a substantial part of the remaining error relative to physics.
  - The reconstructors target T_ECRO and cannot remove it.
- **Coupling witness** (frozen mapping).
  - s_shadow = 0.108 (share of R3C's error in GI-only pixels); s_H = 0.10.
  - ρ = 4.49: in those pixels the deterministic CAR1 GI readout P_gi is 4.5× less accurate than R3C's output against T_E2 + T_HIGH.
  - The per-realization values agree.
  - → NO_ACTIONABLE_EVIDENCE.

## 8. Interpretation (answers to the brief)

1. **Strongest qualified conventional baseline.** R3C: the R3 architecture retrained on the current renderer, 0.0146 at 4 spp. On cost-matched terms M (material-aware CT-AK) dominates it on the frontier: route A at 6 spp and route B at 12 spp. Both carry the same unresolved 1–2 % boundary signed bias.
2. **Did ordinary material information help reproducibly?** Yes. The gain is 12 % in primary MSE across six paired training realizations, 53 % at texture boundaries, and also at material boundaries and seams. It is not resolved on edited states, and it is borderline on CAR2 transfer (0.92 [0.84, 1.00]).
3. **Which errors dominate after it?**
   - Smooth-interior and SSS-interior residuals: low-frequency smoothing bias plus variance.
   - Geometric silhouettes and patch seams, which carry most of the bias.
   - The LOW component carries 90 %.
   - Silhouette / boundary signed bias of about 1–2 % is the limiting absolute-quality defect for every arm.
4. **Which errors belong to ECRO itself?** Image-wide the renderer's representation error is about 10× below the reconstruction error. Near contact it reaches 30–60 % of it, which is the known WL115 near-contact limitation. The native frame cost (25 ms of Python-traced frame program) and the edit regeneration (about 1 s) are renderer costs, not reconstruction costs.
5. **Credible unresolved bottleneck linked to ECRO-native information?** No.
   - The residual is LOW-dominated: the physical camera-event 1–2 samples that ECRO does not represent.
   - In the GI-only pixels where ECRO's table could inform the reconstructor, the table read at the primary vertex is several times less accurate than the conventional output.
   - This agrees with WL113's piecewise-structure finding.
6. **Does this justify another representation-aware reconstruction hypothesis?** Not from this evidence. The actionable gains here came from ordinary image-space information (reflectance), and from cost (the cheap CT-AK backbone at slightly higher spp). Any further ECRO-coupling hypothesis would need a different information channel than the primary-vertex table readout. Choosing it is an owner decision.

## 9. Unresolved

- **Training variability.** The sd of log ratios across realizations is 0.06–0.16 per ROI. Silhouette and contact effects are not resolved with six realizations.
- **Edited states and CAR2.** The material effect is not resolved there (interval spans 1). Light edits are qualified but there are only three.
- **Absolute quality.** No arm satisfies the 1 % signed-bias contract at silhouettes / material boundaries. This is separate from the Main Mandatory SSS Gate, which this batch cannot address.
- **Causal attribution inside LOW.** E1 against E2 is not separable from the reconstructor outputs; Stage B indicates that E2 carries most of the input variance.
- **LR3: not executed. Exact blocker.**
  - A / M / R3C consume 9 per-shape coverage channels whose identities are the SSS fixture's shape ids.
  - The LR3 scene (WL114C VDEN F, Mitsuba 3.6.4 TransGI stack) has a different, larger shape set. A mapping would be a new input-contract decision, not transfer.
  - The material descriptor would also need LR3's textured BSDF evaluation.
  - This was pre-declared in the protocol. The authenticated VDEN F checkpoints and the runtime are available; the interface is the blocker.
- **Timing.**
  - Main is a Windows WDDM desktop: exclusivity means no other python and ≤ 10 % idle utilization.
  - The imported frame program's tracing overhead dominates E2E. Main WL117's runtime optimization is independent and would change the frontier's absolute numbers.

## 10. Reproducibility

- **Commits:**
  - `4fd05e68` implementation, sealed views, frozen protocol;
  - `f2fecc74` execution fix 1;
  - `4c427cf7` escalation;
  - `0acdd95b` post hoc attribution;
  - `b0b9d63a` package.
- **Upstream:** `ecro_lr3_adapter` `57251d1a` via WL113 sync `b94c52d3`.
- **Environment:** Main RTX 5080; venv and triton as in §1.
- **Code and outputs:**
  - code `C:\Projects\rep114\repo` (deploy: `main/deploy114.sh`);
  - outputs `C:\Projects\rep114\repo\results\ecro_rep114`;
  - logs `C:\Projects\rep114\logs`.
- **Hashes:** `evaluation/114/evidence_sha256.json` (751 files) and `evaluation/114/manifest114.json`.
- **Seeds:** families in `common_r114.FAMILIES`; training 114900001–6 / 114910001–6; splitmix64 launch rule.
- **Commands:**
  - `data_r114.py`, `refs_r114.py --car CAR1|CAR2`, `stageA_r114.py`, `stageB_r114.py`;
  - `train_r114.py ARM k`, `eval_r114.py --shard i 3`, `escalate_r114.py S10 S13`;
  - `timing_r114.py`, `analyze_r114.py`, `repr_r114.py`, `figs_r114.py`, `package_r114.py`.
- **Job scripts:** `main/job_*`.

No adoption, merge or successor is authorised. The WL111–WL113 negative verdicts stand.
