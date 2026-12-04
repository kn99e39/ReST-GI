# Worklog — WL117 (Denoise_Reconstructor): Current Main Compatibility and Experimental Integration Qualification (2026-12-04)

Branch `Denoise_Reconstructor`. Numbering is branch-local; Main's (`ecro_lr3_adapter`) WL117 / WL118 are unrelated.

**Classification.** WL117 is a regular numbered batch (owner brief, 2026-12-04). It makes a new decision: whether the Denoising Track's reconstruction mechanisms can enter Main as optional experimental modules. It is intended as the last independent Denoising architecture-validation batch before experimental integration.

**Sources**
- **Protocol:** `experiments/ecro_rep117/protocol/rep117.json`, frozen in `9549cb36` (sha256 `fb51ab2d…`) before every final evidence run.
- **Code:** `experiments/ecro_rep117/`. The imported runtime is `experiments/ecro_rt117/`, unchanged.
- **Integration manifest:** `experiments/ecro_rep117/upstream/manifest117.json`.
- **Reviewer package:** [evaluation/117](../../evaluation/117/README.md):
  - [contracts117.md](../../evaluation/117/contracts117.md): information, cache and resource contracts;
  - [integration_plan117.md](../../evaluation/117/integration_plan117.md): the proposed Main change set.
- **Host:** the Main workstation (RTX 5080 16 GB), as in WL114–WL116A.

## Summary

**Question.** Can the Denoising Track's reconstructors (U, G, T; D as a control) run on the current Main ECRO runtime through one optional pipeline? Must they preserve native ECRO behavior, keep valid information contracts, and stay useful and reproducible?

**Answer: technically yes, on every functional, information and quality test. The frozen readiness verdict is still INCONCLUSIVE**, for two criterion-level reasons (below).

**Runtime and pipeline.**
- Main's shared runtime `ecro_rt117` (`d00221f2`; Mitsuba 3.9.1 / Dr.Jit 1.5.0) is imported unchanged.
- The optional pipeline runs RAW / U / G / T / D on it.
- **RAW** is bitwise the native frame, allocates nothing for reconstruction and leaves the native RNG untouched.
- **Camera** is now an explicit program input. This fixes Main's stale-camera hazard. On LR3 it is one persistent sensor, after the first adapter re-recorded the programs for every new camera (Amendment 1).
- **Guide / descriptor cache** is keyed by camera, geometry and transport revision. Every invalidation path was tested.

**Information and transfer.**
- Every input field keeps its meaning: R1 is still the primary-vertex lookup of the native table.
- SSS is numerically identical to the historical stack.
- LR3 shifts slightly (Mitsuba 3.9.1 texture evaluation, frames 3–5e-4).
- The existing checkpoints transfer, with a uniform +0.2 % LR3 boundary MSE. No retraining is needed.

**Quality** (fresh observations against regenerated current-runtime references; 14 / 14 SSS and 12 / 12 LR3 views qualified).
- **U, G and T are each useful on both scenes.**
- **T on SSS reproduces WL116 to the third decimal:** T / U primary RMSE 0.866 [0.841, 0.892], transport-boundary MSE 0.815 [0.791, 0.841]. Contract C passes 6 / 6.
- **T on LR3:** 0.916 / 0.908, all generic edir (T ≈ G).
- **U and G** keep their pre-existing absolute-quality limits.

**Cost** (complete integrated frames, exclusive GPU).

| scene | RAW | U | G | T (camera-changing, 4 spp) | T / U subsystem |
|---|---|---|---|---|---|
| SSS 512² | 3.4 ms | 6.2 ms | 7.2 ms | 7.7 ms | 1.55 |
| LR3 640 × 360 | 2.1 ms | 4.5 ms | 6.5 ms | 7.0 ms | 1.78 |

- The 1.15 budget is missed.
- On SSS, U, G and T at 1–2 spp beat RAW at 6–8 spp in less time.
- Acquisition (LR3 edir) remains the largest added cost.
- An SSS geometry edit's first frame costs about 1.2 s. This is native: Main's tracer bakes the sphere centre, so the frozen programs re-record.

**Why INCONCLUSIVE, and what the owner needs to decide.**
1. **Main's `test117_lr3`.**
   - My frozen upstream rule required T1–T8 to all pass. Main's own record shows this is impossible on one machine: T3 / T8 fail on this RTX 5080 (reference made on a 3090), and T2 fails on LabServer69.
   - Our values reproduce Main's recorded local values.
2. **One LR3 RAW-overhead point** (640 × 360, 1 spp).
   - Main's own frame has an A / A interval of 1.056 against the 1.05 noise rule, with a measured overhead of −0.001 ms.
   - The isolated diagnostic shows 0.65 vs 0.65 ms.

Under the labeled post hoc readings of both points, the frozen mapping would give **READY_FOR_REVIEW**. That is not adopted without the owner's decision. Production adoption is not decided.

**Main-side limits found (not repaired):**
- `gen117` fails after about 8 distinct geometry states per process (torch.compile recompile limit).
- The SSS geometry-edit re-recording.

Both matter for dynamic integrated sessions.

**Verdicts** (§11):

| verdict | value |
|---|---|
| UPSTREAM_SYNCHRONIZATION | INCONCLUSIVE |
| NATIVE_TRANSPORT_PRESERVATION | INCONCLUSIVE |
| INFORMATION_CONTRACT | QUALIFIED |
| INTEGRATED_EXECUTION | QUALIFIED |
| RECONSTRUCTION_UTILITY | U / G / T SUPPORTED |
| ABSOLUTE_QUALITY | U UNQUALIFIED, G UNQUALIFIED, T QUALIFIED |
| COST_BUDGET | NOT_MET |
| QUALITY_PERFORMANCE | PARTIAL_PRACTICAL_GAIN |
| EXPERIMENTAL_INTEGRATION_READINESS | INCONCLUSIVE |
| PRODUCTION_ADOPTION | NOT_DECIDED_IN_THIS_BATCH |

## 1. Scope

**Changed:**
- an upstream synchronization (path-level import of Main's shared runtime);
- read-only compatibility adapters;
- a common optional reconstruction pipeline;
- evaluation, timing and documentation.

**Not changed:**
- ECRO weights, tables, sampling, depth or generator;
- U / G / T / D checkpoints, the TCK equations, SCF-9, losses and criteria.

No training bridge was run (its condition, §6, did not arise). No new acquisition approximation, C1 or temporal reconstruction was implemented. No branch, merge or push to Main was made. Historical WL111–WL116A verdicts are unchanged.

## 2. Stage A — Main audit and snapshot selection

**Observed heads:**
- `ecro_lr3_adapter` at batch start: `d00221f2` (WL118 Stage A in progress);
- during WL117 on origin: `afbf9448`;
- in the Main host working tree: `be08e0bd` (WL118 close-out).

`experiments/ecro_rt117` has the same git tree (`66ed57ef`) in all three. It is also identical to Main WL117's closure `0712686d`.

**What Main has, by status:**

| class | Main item | role in WL117 |
|---|---|---|
| adopted architecture | none (no ECRO representation is adopted on Main) | — |
| preferred development runtime | Main WL117 shared runtime `ecro_rt117`. Frozen Dr.Jit programs with explicit inputs; `gen117` exact generator (compiled heads, CUDA graphs); GPU `pc` table assembly; Mitsuba 3.9.1 / Dr.Jit 1.5.0 through the rt101 shims. Main records numerical preservation as SUPPORTED on the same machine | **selected** runtime |
| experimental learned candidates | SSS: ECRO-CAR CAR1 (CAR2 = seed replicate; Main source `57251d1a`, HIGH = camera events 3–24). LR3: WL114C VDEN F_10202 (static only, glass removed, "NOT ELIGIBLE" recipe on Main) | the two scene representations, kept distinct (no combined architecture) |
| physical oracles | Main WL116 / 116A / 116B angular joint tables and the CARM ladder | excluded: not deployable learned state |
| diagnostics / in progress | WL114D (LR3 sofa-crease attribution); WL118 (generator dependency and incremental transport: "no reuse mechanism with a measured end-to-end advantage") | excluded; recorded |

**Changes since the WL113 synchronization** (`57251d1a`) that matter to reconstruction:
- **Execution changed:**
  - frozen programs and explicit inputs;
  - exact generator re-organization;
  - GPU table assembly (`table_b3`);
  - Mitsuba 3.5.1 → 3.9.1 through `pcg_046`, which emulates the Dr.Jit 0.4.6 PCG seeding, so SSS sample streams are unchanged.
- **Unchanged:**
  - HIGH semantics (events 3–24);
  - readout coordinates (patch / bin / CAR sub-cell);
  - primary-vertex response availability;
  - the native frame statements and the relation / generator semantics.
- **New hazard: stale camera.** `rt117_rep.Rep.frame_b3` bakes the camera as a closure constant. `rt117_lr3.LR3.frame` uses the scene's own sensor. A frozen frame called with a second camera would silently render the first one.

## 3. Stage B — synchronization and native replay

**Method.** `git checkout d00221f2 -- experiments/ecro_rt117`: 24 files, unchanged, in commit `6bcf45b9`. Every module it imports already had an identical git tree on both branches (10 trees, listed in the manifest).

**Excluded:** Main WL116 / 116B oracle code, WL118, WL114D, Main docs and Main `evaluation/117`. Conflicts: none (the path did not exist on this branch). Rollback: revert `6bcf45b9`.

**Authentication** (`auth_r117`, Main host):
- **Transport checkpoints** (full sha256; the deployed copies and Main's working-tree files agree):
  - CAR1 `816f5c5d…`;
  - CAR2 `9f5d35da…`;
  - VDEN F_10202 `3efd1573…`.
- **Reconstruction checkpoints:** 30 per scene, all authenticated. They are U × 6, G / T / D × 6 and R3C / R3U × 6. 24 per scene match WL116A's Stage A records.
- **Imported runtime files:** all 24 equal Main's working tree after line-ending normalization. The Main host checks out with `core.autocrlf=true`, so 8 differ only in bytes.

**Main's own native tests on the imported copy (this host):**
- **`bench117_rep.py --arms CAR1`**: B1 original code vs B3 exact runtime, same stack.
  - Table rel L1 8.6e-8.
  - Outputs B / B_sub / B_child rel L1 7–10e-8.
  - Frozen frame vs direct call: max abs 0.
- **`test117_lr3.py`**:
  - T1 (geometry), T2 (relation), T4 (tables / factors), T5 (graphs), T6 (linearity / zero / non-negativity) and T7 (frames) pass.
  - T3 (source vs the WL114C stored source) fails: rel L1 1.68e-4.
  - T8 (512-spp readout vs WL114C) fails: e1 1.38e-3, e2 1.08e-4, hl 1.11e-4.
  - These reproduce Main WL117's own record for this machine (T3 1.7e-4; T8 1.4e-3 / 1.1e-4 / 1.1e-4). Main attributes them to stored references generated on an RTX 3090. Both tests pass on LabServer69, where T2 fails instead.
  - The WL114C stored inputs were copied from LabServer69 with sha256 verified at source and copy.

**Native replay against the historical runtimes** (`hist_r117` → `test_r117`):
- Same checkpoint, state, camera and launch seed.
- Historical SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6. Historical LR3: Mitsuba 3.6.4.

| quantity | SSS (4 cases: F0 / V0, F0 / H1, E_geo1, E_lgt1) | LR3 (640 × 360 LD00, LG01; 1280 × 720 LD00) |
|---|---|---|
| table | rel 0.8–5.5e-7, `Kp` / `off` equal | rel 3.9e-6 vs the WL115 table |
| native frame, same seed | mean rel 2.3–5.7e-7 | mean rel 3.2–5.0e-4. The RNG probe is identical, so the difference is Mitsuba 3.9.1 texture evaluation (albedo 1.4–1.7e-4) |
| repeat, same runtime | bitwise (both runtimes) | bitwise (both runtimes) |
| frozen vs eager frame | bitwise | bitwise |
| U_r0 / T_r0 on each runtime's own inputs | mean rel 3–6e-6 | mean rel 1.4–1.9e-4 |

## 4. Stage C — representation and information contract

Field definitions, ownership, layout, acquisition point, dependencies and invalidation are in [contracts117.md](../../evaluation/117/contracts117.md).

**Semantic audit (code, both scenes).**
- **R1** is still the primary-vertex lookup of the native table:
  - SSS: patch / bin / CAR sub-cell `pc` addressing of the events 3–24 response;
  - LR3: patch / direction-bin rows of the VDEN coarse table at depth 'MI' kmax 2.
  - It is read in the outgoing direction −d.
  - Transport depth, spatial and angular support, direction convention and ownership are all unchanged.
  - After a geometry, light or transport update, the cache forces re-acquisition from the updated table (tested, §5).
- **edir** is BSDF-free direct irradiance (not E1).
- **SCF-9** is built from key equality only.
- **Material** is the evaluated diffuse reflectance.
- **No statement reads a reference.**

**Measured agreement, current vs historical runtime** (worst case over the replay cases). Classes follow the frozen tolerances: Main's frame mean rel 1e-4 / table rel L1 1e-4, and ≤ 1e-2 for "distribution shifted".

| field | SSS | LR3 |
|---|---|---|
| transport table | 5.5e-7 → EXACTLY_COMPATIBLE | 3.9e-6 → EXACTLY_COMPATIBLE |
| native LOW / HIGH / TOTAL | 5.7e-7 → WITH_ADAPTER | 5.0e-4 → DISTRIBUTION_SHIFTED (texture evaluation) |
| SCF-9 | bitwise → WITH_ADAPTER | bitwise under relabeled ids → WITH_ADAPTER |
| material (alb, alb_std) | bitwise → WITH_ADAPTER | alb 1.7e-4, alb_std 3.3e-3 → DISTRIBUTION_SHIFTED |
| geometry guides | ≤ 3.9e-7 → WITH_ADAPTER | ≤ 4.6e-8 → WITH_ADAPTER |
| edir field | ≤ 2.8e-6 → WITH_ADAPTER | ≤ 7.3e-5 → WITH_ADAPTER |
| R1 field | feat / mu ≤ 1e-6; sig 1.3e-4 on F0 / H1 → DISTRIBUTION_SHIFTED by the rule | ≤ 7.5e-6 → WITH_ADAPTER |
| R1D field | as R1 (same statements on the deranged current table) | as R1 |

- No field is SEMANTICALLY_INCOMPATIBLE or UNAVAILABLE.
- The SSS R1 "shift" is a float-level effect: `sig` is the log-luminance standard deviation over 16 sub-samples, so near-constant pixels amplify relative differences. Its mean and features agree to 1e-6.

## 5. Stage D — common execution pipeline

**Structure** (`pipe_r117.Pipeline` over `rtsss_r117.Runtime` / `rtlr3_r117.Runtime`; flow diagram [information_flow.png](../../evaluation/117/information_flow.png)).
- **Renderer side.** The renderer owns the transport state and its revision, (geometry_rev, transport_rev). It also owns the native frozen frame, with the camera as an input, and the frozen guide programs.
- **Pipeline side.** The pipeline owns the lazily loaded checkpoints, the CUDA-graph reconstructors per (arm, realization, resolution), and the dependency-keyed guide cache.
- **Modes:**
  - RAW: native only;
  - U: WL115 CT-AK;
  - G / T / D: the WL116 TCK networks with the WL116A fused operator.
- **Camera as an input.**
  - SSS passes the camera basis as Dr.Jit scalars.
  - LR3 passes a Mitsuba sensor, through one persistent sensor updated per camera (Amendment 1, §5.3).
  - Both are bitwise equal to the eager statements.

### 5.1 Integration tests (final, committed code; `tests/test_<scene>.json`)

| test | SSS | LR3 |
|---|---|---|
| RAW bypass = native frame | bitwise | bitwise |
| RAW creates no reconstruction resource | yes (torch allocation delta 0 MB) | yes |
| RNG: frame before / after a guide acquisition | bitwise | bitwise |
| camera cycling A → B → A | frames and guides bitwise (frozen = eager at B; A ≠ B) | same |
| mode switching U → T → G → D → RAW → T (→ U) | graph = eager direct, bitwise; non-negative; finite | same |
| cache: same camera / camera change / cached camera-B guides vs eager | hit / miss / bitwise | hit / miss / bitwise |
| light (SSS) or transport (LR3) update: U hit, T miss | yes (light update vs full regeneration: table rel 5.3e-8) | source update: table bitwise; cached T guides after update = eager |
| geometry edit (SSS) | table changes; cache miss; revisit table 5.2e-8, frame 7.4e-9 | — (static scene) |
| LR3 full recompute (relation rays) | — | table vs the stored-relation table 9.1e-8; D guides on the rebuilt deranged table = eager |
| resolution change through one pipeline | — | 1280 × 720 graph built, bitwise vs eager; return to 640 × 360 without a new graph, bitwise |
| release | empties checkpoints, graphs, cache | same |

### 5.2 Information reuse audit

| class | item | status |
|---|---|---|
| already shared | scene, BVH, lights, camera record and the native table, read-only and never copied | in place |
| exact reuse, implemented | guides of an unchanged camera and revision (static frames: every guide is a cache hit); geometry guides across light / transport updates (U slot) | measured: static vs camera-changing frames |
| exact reuse needing changed scheduling | overlap of the guide program (Dr.Jit) with the native frame or with the previous frame's reconstruction on separate streams; one combined guide program for G / T / D instead of one per descriptor set | not implemented (inventory, §10) |
| reuse changing the information contract | native random camera samples for the lattice sub-pixels; E1 for edir; event-2 HIGH for R1 | forbidden; not done |
| reuse needing joint architecture work | primary-vertex table readout and descriptor statistics produced inside the native frame program (the frame already intersects the primary vertex, at random positions) | inventory only |

### 5.3 Amendment 1 (execution; before any LR3 fresh or timing evidence)

**Finding.** The final LR3 replay and reference logs showed Dr.Jit re-recording the frozen frame and guide programs for every new camera ("recorded 12 times"). The cause: the adapter passed a new `lr3_r115.sensor` object per camera.
- The values were correct.
- Under camera motion, however, every frame would pay a recording.
- The frozen alternating-camera workload cannot show this, because both of its cameras are recorded once.
- SSS does not re-record, because its camera basis is passed as Dr.Jit scalars.

**Fix.** The adapter keeps one persistent sensor per runtime and sets `to_world` / `x_fov` through `mi.traverse`.

**Development check** (`devcam_r117`, 10 cameras, isolated copy):
- Frozen frames and guides are bitwise equal to the eager statements with a fresh sensor, for every camera. The pre-amendment LR3 replay and references therefore remain valid.
- Recordings fall from 10 to 2.

**Added measurement.** A timing `motion` workload (a new camera every frame) is reported next to the frozen workloads. The pre-amendment camera input is sized as `motion_fresh_sensor`. Criteria are unchanged.

**Amendment 2.** That sizing variant runs in its own process. Interleaved, it slowed every LR3 frame of the timing process (§13).

## 6. Stage E — checkpoint transfer (paired replay)

**Setup.**
- WL116's evaluation seeds at 4 spp, on every sealed116 / final116 view.
- WL116's references are used, so per-replicate metrics are directly comparable with WL116's stored items.
- All arms run on the current runtime: U × 6, G / T / D × 6, R3C / R3U × 6 and R0.

**Statistic.** The current / historical replicate-mean MSE, as a GM over views per realization, with a t interval over the six realizations.

| family | SSS primary | SSS transport_boundary | LR3 primary | LR3 transport_boundary |
|---|---|---|---|---|
| R0 (native) | 1.00000 | 1.00000 | 1.00004 | 0.99963 |
| U | 1.00000 | 1.00000 | 1.00013 [1.00007, 1.00020] | 1.00209 [1.00195, 1.00224] |
| G | 0.99999 | 1.00000 | 1.00003 | 1.00228 |
| T | 0.99999 | 1.00000 | 1.00019 [1.00009, 1.00028] | 1.00223 [1.00210, 1.00235] |
| D | 0.99999 | 1.00001 | 1.00005 | 1.00215 |
| R3C / R3U | 1.00000 | 1.00000 | 1.00014 | 1.00214 |

**Class: TRANSFER_PRESERVED.**
- Every 95 % interval lies within [0.95, 1.05].
- It is not TRANSFER_EXACT: on LR3 the transport-boundary MSE of every reconstruction family is +0.2 %. That exceeds the 1e-3 exactness bound.

**Interpretation.**
- **SSS:** software, information and weights all transfer exactly, to 1e-5.
- **LR3:** a small, uniform distribution shift.
  - It comes from Mitsuba 3.9.1's texture evaluation: albedo 1.4–1.7e-4, frames 3–5e-4.
  - It costs every learned reconstructor about the same 0.2 % at boundaries, R3U included.
  - It is not specific to any mechanism, and it does not reach the native image (R0 −0.04 %).
- No training bridge is indicated (protocol `training_bridge`).

## 7. Reconstruction utility and quality on the current runtime

### 7.1 References

**SSS: the frozen reuse rule failed, so its fallback was applied.**
- The identity check compared 8 new blocks against the WL116 references. It failed its per-pixel rule (z² 2.0–2.3, |z| > 3 in 4–5 %), while the global difference was 0.3–0.8 SE.
- All 21 SSS views (sealed116 + edited) were therefore regenerated on the current runtime: 32 blocks × 8,192 spp.
- Post hoc check, regenerated vs WL116 / WL114 references with the RGB covariance bounded by full correlation: z² 1.00–1.13, |z| > 3 in 0.3–0.6 %. The references agree within noise, and the frozen check's failure came from its own variance formula (§13).

**LR3:** new T_ECRO_current, 64 blocks × 4,096 spp. Against WL116's references the global difference is −1.5e-4 to +7e-5 relative, which is the stack shift.

**Precision.**
- Frozen escalation was applied once to the views first below the rule: SSS Y02 / Y07 / Y10 / Y11 (+32 blocks) and LR3 LG00 / LG03 (+64 blocks).
- After escalation all 14 / 14 sealed116 and 12 / 12 final116 views qualify. The largest reference SE / smallest decision RMSE is 0.094 (SSS) and 0.096 (LR3).
- The pre-escalation items are kept.

### 7.2 Utility at 4 spp (fresh WL117 seeds; six realizations; GM of debiased MSE ratios with t intervals; RMSE ratio = √)

| comparison | SSS sealed116 (14 views) | LR3 final116 (12 views) | WL116 (historical runtime) |
|---|---|---|---|
| U / R0 primary RMSE | 0.070 [hi 0.071] | 0.076 [hi 0.077] | — |
| G / U primary RMSE | 0.937 [hi 0.968] | 0.924 [hi 0.945] | — |
| G / U transport_boundary MSE | 0.861 [0.803, 0.922] | 0.912 [0.890, 0.934] | — |
| **T / U primary RMSE** | **0.866** [0.841, 0.892] | **0.916** [0.881, 0.951] | SSS 0.865 [0.840, 0.890] |
| **T / U transport_boundary MSE** | **0.815** [0.791, 0.841] | **0.908** [0.875, 0.942] | SSS 0.817 [0.789, 0.847] |
| T / G primary MSE | 0.854 [0.821, 0.889] | 0.981 [0.915, 1.051] | SSS 0.856 [0.822, 0.890] |
| T / D primary MSE | 0.902 [0.881, 0.924] | 0.947 [0.874, 1.026] | SSS 0.903 [0.882, 0.924] |
| T / G transport_boundary HIGH MSE | 0.936 [0.904, 0.969] | 0.986 [0.949, 1.024] | — |
| T / D transport_boundary HIGH MSE | 0.964 [0.919, 1.012] | 0.964 [0.937, 0.993] | — |

- **SSS:** the current-runtime results reproduce WL116 to the third decimal.
- **SSS important ROIs, T / U RMSE upper 95 % bound:**

  | silhouette | material boundary | texture boundary | SSS interior | mixed coverage |
  |---|---|---|---|---|
  | 1.017 | 0.787 | 0.720 | 1.030 | 0.895 |

  All are ≤ 1.10. The SSS interior sits at 1.014 (hi 1.030), as in WL116.
- **LR3 important ROIs, T / U RMSE:**

  | silhouette | fine geometry | light boundary | mixed coverage | texture boundary |
  |---|---|---|---|---|
  | 0.860 | 0.757 | 0.840 | 0.865 | 1.002 (hi 1.026) |

- **Where T's gain comes from on LR3.** It is the generic edir: T / G is ≈ 1 everywhere. R1 adds no measurable increment on LR3's coarse table, as WL116 found.
- **ECRO increment on SSS** (WL116 mapping, descriptive): INCONCLUSIVE, as in WL116. T / G HIGH hi95 0.984 < 1, but T / D HIGH hi95 1.006 ≥ 1.
- **Edited SSS views** (7 views, descriptive): T / U primary RMSE 0.806 (hi 0.839), transport_boundary 0.895 (hi 0.926).

### 7.3 Absolute quality and safety (contract C at 4 spp, per realization)

| candidate | SSS | LR3 |
|---|---|---|
| U | fails in 2 / 6 realizations: silhouette bias (r1), material-boundary bias (r2); both pre-existing (the same failures on the historical runtime), none new | silhouette RMSE vs R3U 1.111 (hi 1.128) > 1.05; pre-existing (historical runtime 1.112) |
| G | passes 6 / 6 | silhouette vs R3U 1.077 (hi 1.106) > 1.05; pre-existing (historical runtime 1.076) |
| T | **passes 6 / 6** (silhouette vs R3C 0.932, material boundary 0.697) | **passes** (silhouette vs R3U 0.955) |

- No reconstruction is negative or non-finite (all items, all arms).
- No candidate has a new contract failure in ≥ 3 realizations, so none is blocked.
- The reused-reference SSS items (only Y00 / Y01, finished before the chain was stopped) are not comparable and not interpreted.



## 8. Integrated online cost

**Method.**
- Main RTX 5080, one exclusive process per scene. The exclusivity gate passed before and after, both scenes on attempt 0.
- Median wall clock of the complete integrated frame (`Pipeline.render`), 40 interleaved shuffled rounds after 5 warm-up rounds. p99 is reported.
- SSS record: the first final run. LR3 record: the Amendment 2 re-run.
- Clocks, temperatures and power are in the timing JSON.

### 8.1 Complete integrated frame, 4 spp (ms)

| workload | RAW | U | G | T |
|---|---|---|---|---|
| SSS 512²: camera-changing | 3.43 | 6.15 | 7.15 | 7.71 |
| SSS 512²: static (cached guides) | 3.39 | 4.78 | 5.38 | 5.56 |
| SSS 512²: camera-changing p99 | 4.02 | 6.80 | 7.85 | 8.35 |
| LR3 640 × 360: camera-changing | 2.10 | 4.51 | 6.51 | 7.02 |
| LR3 640 × 360: static | 1.65 | 2.49 | 3.77 | 3.19 |
| LR3 640 × 360: motion (new camera every frame) | 2.14 | 4.53 | 6.62 | 7.05 |
| LR3 512² (cost-only): camera-changing | 2.16 | 4.91 | 7.22 | 7.85 |
| LR3 1280 × 720 (cost-only): camera-changing | 4.28 | 14.19 | 22.17 | 24.14 |
| LR3 1280 × 720 (cost-only): static | 4.17 | 9.60 | 11.55 | 12.19 |

The spp grids (1–8) are in [tables.md](../../evaluation/117/tables.md) and [timing_frames.png](../../evaluation/117/timing_frames.png).

### 8.2 Camera-changing reconstruction subsystem (guides incl. descriptors + reconstruction)

| | U | G | T | T / U [95 %] | G / U |
|---|---|---|---|---|---|
| SSS 512² | 2.78 | 3.79 | 4.32 | **1.55** [1.53, 1.56] | 1.36 |
| LR3 640 × 360 | 3.23 | 5.39 | 5.76 | **1.78** [1.60, 1.84] | 1.67 |
| LR3 512² | 3.59 | 5.95 | 6.47 | 1.80 | 1.66 |
| LR3 1280 × 720 | 10.89 | 18.73 | 20.75 | 1.91 | 1.72 |

- On SSS, T / U 1.55 is within noise of WL116A's 1.59, which was measured on the historical runtime.
- On LR3 640 × 360, T / U is 1.78, against WL116A's 1.87.
- The 1.15 criterion is missed on both scenes.

### 8.3 Frame breakdown

Components are measured separately and shown next to, never instead of, the end-to-end frame ([frame_breakdown.png](../../evaluation/117/frame_breakdown.png)). Values in ms, median.

| | native frame (4 spp) | guides U (Dr.Jit / post) | guides G | guides T | reconstruction U / G / T (device = wall) |
|---|---|---|---|---|---|
| SSS 512² | 3.91 | 1.40 (0.61 / 0.76) | 1.81 (0.75 / 1.04) | 2.17 (0.82 / 1.34) | 1.39 / 1.98 / 2.17 |
| LR3 640 × 360 | 2.10 | 2.07 (0.60 / 0.62) | 3.72 (1.90 / 0.88) | 4.13 (1.97 / 1.13) | 1.21 / 1.74 / 1.89 |
| LR3 1280 × 720 | 4.32 | 4.74 (1.32 / 2.55) | 10.94 (6.15 / 3.66) | 12.05 (6.32 / 4.79) | 6.17 / 8.15 / 8.80 |

- Torch post sub-steps: SCF-9 0.19 ms; descriptor fields 0.32 (G) / 0.55 (T) at 640 × 360.
- On LR3, edir's four emitter samples per sub-pixel (Dr.Jit G − U: 1.3 ms at 640 × 360, 4.8 ms at 1280 × 720) are the largest added acquisition cost. R1 adds only 0.07–0.17 ms on top of edir.

### 8.4 First frame after invalidation, cold start, memory

**First frame after a native update** (every call alternates the state):

| update | update only | RAW | U | G | T |
|---|---|---|---|---|---|
| SSS geometry edit (state rebuild 301 ms, of which relation rays 57, CAR descriptors 156, generator 62) | 310 ms | 1,214 ms | 1,264 ms | 1,269 ms | 1,292 ms |
| SSS light edit (source 3.6 ms + table 2.4 ms) | 3.6 ms | 7.2 ms | 8.6 ms | 11.1 ms | 11.5 ms |
| LR3 source update | 5.7 ms | 7.0 ms | 8.2 ms | 11.5 ms | 11.9 ms |
| LR3 full recompute (relation, source, generator + table) | 16.7 ms | 18.0 ms | 19.2 ms | 22.5 ms | 22.9 ms |

- An SSS geometry edit costs about 0.9 s beyond the state rebuild.
  - The Main tracer bakes the sphere centre, so every new state re-records the frozen frame and guide programs. This is a native cost; reconstruction adds 4–6 %.
- After a light or transport update, U keeps its guides (cache hit), while G and T re-acquire.

**Cold start:**
- SSS: runtime construction 1.39 s, first state 1.41 s; module start to first state 8.4 s.
- LR3 640 × 360: runtime and first state 6.3 s; module start 11.9 s.
- First frame (program recording and kernel compilation): 0.89 s (SSS), 0.34 s (LR3).
- First guide program: 60–147 ms.
- Graph capture: 47–210 ms.
- First integrated frame per mode after warm-up: within 1.5× steady state.

**VRAM, one mode per process** (`vram_r117`, process footprint above baseline):

| | RAW | U | G | T |
|---|---|---|---|---|
| SSS 512² | 3.5 GB | 2.9 GB | 3.0 GB | 3.1 GB |
| LR3 640 × 360 | 3.1 GB | 3.7 GB | 3.9 GB | 4.0 GB |
| LR3 1280 × 720 | 3.1 GB | 5.5 GB | 6.3 GB | 6.7 GB |

- SSS RAW includes Dr.Jit caches that differ between processes.
- The timing harness, which holds every mode at once, reached 14.8 GB at 1280 × 720. Power stayed at 300 W, so it did not page, but it exceeded the 12 GB operating budget (§13).

**Camera motion** (Amendment 1).
- LR3: motion frames equal camera-changing frames (T 7.05 vs 7.02 ms). Frame recordings stay at 2–5 per program over 1,035 new cameras.
- The pre-amendment camera input costs 6.38 ms (RAW) and 14.66 ms (T) per frame at 640 × 360, against 2.10 / 7.02 ms, and it re-records on every call.
- SSS motion frames are not comparable in absolute terms: the 0.25°-per-frame orbit reached 259° and left the fixture's front. Only their subsystem (2.77 vs 2.78 ms U) and recording counts (≤ 6) are interpreted.

## 9. Quality–performance frontier

[quality_performance.png](../../evaluation/117/quality_performance.png); measured camera-changing integrated frames against the current-runtime primary relative RMSE.

- **SSS 512².**
  - Routes A / B hold for U, G and T against RAW. Examples:
    - U@1 (4.01 ms) vs RAW@8 (7.34 ms): RMSE ratio 0.17;
    - T@1 (5.52 ms) vs RAW@8: 0.15;
    - G@4 vs RAW@8 at equal cost: 0.105.
  - No route holds for G or T against U. Example: T@4 (7.71 ms) vs U@6 (7.60 ms) is not 10 % better.
- **LR3 640 × 360.** No route holds.
  - RAW is cheap: 2.1 ms at 4 spp, but its RMSE is 0.52.
  - U@1 (3.96 ms) costs more than RAW@8 (2.79 ms). Every reconstruction is about 10× better in RMSE, but at unequal cost.
  - G and T cost 1.5–2.5 ms more than U per frame for 7–8 % lower RMSE at equal spp. That is not enough for route B against U at matched cost.
- **Owner budgets** (camera-changing; static frames are cheaper):

  | budget | SSS 512² | LR3 640 × 360 | LR3 1280 × 720 |
  |---|---|---|---|
  | 10 ms | RAW, U to 8 spp; G, T to 6 spp | every mode, 1–8 spp | RAW only |
  | 15 ms | all to 8 spp | all | U to 4 spp |
  | 20 ms | all | all | U to 8 spp; G / T only static |

## 10. Post-integration opportunity inventory

| item | class | evidence |
|---|---|---|
| edir's emitter sampling dominates LR3 acquisition (1.3 / 4.8 ms at 640 × 360 / 1280 × 720) | measured cost | §8.3 |
| the guide program re-traces the primary hit that the native frame also traces (at random positions) | observed fact; sharing changes the lattice sample contract (forbidden as a substitution) | §5.2 |
| one guide program per descriptor set (U, G, T separately). A combined program for a session that switches modes would share the trace | reasoned hypothesis; scheduling only | §5.2 |
| torch post (SCF-9, statistics) is 0.6–4.8 ms; a fused SCF + statistics kernel inside the guide program could remove a hand-off | unverified design possibility | §8.3 |
| the SSS geometry edit's first frame (~0.9 s of re-recording) comes from a baked sphere centre; making geometry a program input would remove it | observed Main limitation; native work | §8.4 |
| `gen117` compile fails after ~8 geometry states per process | observed Main limitation | §13 |
| R1 on LR3's coarse table adds no measurable increment over generic light (T ≈ G on LR3) | measured; representation limitation | §7 |
| C1 / reconstruction interaction, temporal reuse of guides across static frames (already exact: static frames hit the cache) | not evaluated | — |

## 11. Verdicts (frozen mapping, protocol `rep117.json`)

| verdict | value | basis |
|---|---|---|
| UPSTREAM_SYNCHRONIZATION | **INCONCLUSIVE** | Tree identity, checkpoint authentication, the manifest and the native runtime all hold, and Main's bench117_rep CAR1 equivalence passes. Main's `test117_lr3` fails T3 / T8 on this machine, so the frozen "T1–T8 all_pass" is not met. Main records the same failures (cross-GPU stored references), and no single machine can pass all eight (§13). Post hoc same-machine rule: QUALIFIED (not adopted) |
| NATIVE_TRANSPORT_PRESERVATION | **INCONCLUSIVE** | RAW bypass, RNG, camera cycling and state transitions all pass bitwise / within tolerance on both scenes. RAW overhead passes at 11 of 12 points. The exception is LR3 640 × 360 at 1 spp: Main's own frame has an A / A upper bound of 1.056 > 1.05. The measured ratio there is 0.999 [0.97, 1.03], a difference of −0.001 ms |
| INFORMATION_CONTRACT | **QUALIFIED** | Every field of U, G, T and D is exact / with adapter / distribution-shifted, with no incompatible or unavailable field (§4) |
| INTEGRATED_EXECUTION | **QUALIFIED** | Every integration test passes on both scenes. Timing cache misses equal the expected count, with 0 hits on camera-changing calls (§5.1) |
| RECONSTRUCTION_UTILITY | **U SUPPORTED, G SUPPORTED, T SUPPORTED** | Each candidate's frozen criterion holds on SSS and on LR3 (§7.2) |
| ABSOLUTE_QUALITY | **U UNQUALIFIED, G UNQUALIFIED, T QUALIFIED** | Every failure is pre-existing, reproduced from the historical runtime (§7.3) |
| COST_BUDGET | **NOT_MET** | T / U subsystem 1.55 (SSS) and 1.78 (LR3 640 × 360) against 1.15 |
| QUALITY_PERFORMANCE | **PARTIAL_PRACTICAL_GAIN** | The budget is missed; routes hold for U, G and T against RAW on SSS only (§9) |
| EXPERIMENTAL_INTEGRATION_READINESS | **INCONCLUSIVE** | READY / PARTIAL need UPSTREAM and NATIVE QUALIFIED. Both are INCONCLUSIVE, for the two criterion-level reasons above. U, G and T are each eligible (information, execution, utility, safety and VRAM; peak 5.5 / 6.3 / 6.7 GB) |
| PRODUCTION_ADOPTION | NOT_DECIDED_IN_THIS_BATCH | — |

**Descriptive (not verdicts).**
- Checkpoint transfer: TRANSFER_PRESERVED.
- ECRO increment on SSS (WL116 mapping): INCONCLUSIVE.

**Post hoc reading, labeled and not adopted.** Two changes would make the infrastructure verdicts QUALIFIED:
1. the same-machine upstream rule (Main WL117's own reading);
2. for the single LR3 1-spp point, the isolated diagnostic: 0.65 vs 0.65 ms, unimodal.

With all three candidates eligible and every test passed, the frozen mapping would then give **READY_FOR_REVIEW**. Applying either change is an owner decision.

## 12. Interpretation (the brief's questions)

1. **Is the selected snapshot faithful to current Main development?** Yes, for the runtime.
   - `ecro_rt117` is Main's preferred shared runtime and is imported byte-identically.
   - Its tree is unchanged through Main's later WL118 commits (`afbf9448`, `be08e0bd`).
   - Main has no adopted ECRO architecture. CAR1 (SSS) and VDEN F_10202 (LR3) are the executable learned representations, both experimental. The physical-oracle tables were excluded.
2. **Does the pipeline preserve native ECRO behavior when reconstruction is off?** Yes, by every functional test: RAW is bitwise the native frame, allocates nothing for reconstruction, and the guide pass does not perturb the RNG.
   - Overhead: none measurable on LR3. On SSS: +0.08 ms at 1 spp, −0.06 / −0.24 ms at 4 / 8 spp. One LR3 point is formally INCONCLUSIVE by timing noise.
3. **Which information contracts remain valid?**
   - All of them: native LOW / HIGH, SCF-9, material, geometry, edir, R1, R1D.
   - SSS is numerically identical to the historical stack.
   - LR3 shifts slightly (Mitsuba 3.9.1 texture evaluation: albedo 1.4–1.7e-4, frames 3–5e-4). R1 semantics did not change.
4. **Which of U, G, T operate usefully?** All three, on both scenes, with the existing checkpoints.
   - T reproduces WL116's quality on SSS to the third decimal.
   - On LR3, T's gain over U is generic edir (T ≈ G).
5. **Which checkpoint failures come from software, semantics or distribution shift?** None failed.
   - The only effect is a uniform +0.2 % LR3 boundary MSE in every learned reconstructor: a small distribution shift from the renderer's texture evaluation.
   - No training bridge was needed.
6. **Has the frontier changed relative to WL116A?**
   - The subsystem ratio is about the same: SSS 1.55 vs 1.59; LR3 640 × 360 1.78 vs 1.87.
   - Measured whole frames are now available. On SSS, reconstruction at 1–2 spp beats RAW at 6–8 spp in less time. On LR3, RAW is so cheap (2.1 ms at 4 spp) that no route holds, even though every reconstructor is about 10× better in RMSE.
   - G and T still do not pay for themselves against U at matched cost.
7. **Is acquisition still the dominant added cost?**
   - On LR3 G / T, yes. edir's emitter sampling alone is 1.3 ms at 640 × 360 and 4.8 ms at 1280 × 720 in Dr.Jit, plus 0.9–4.8 ms of torch post. R1 costs ≤ 0.17 ms.
   - On SSS, acquisition (1.4–2.2 ms) and reconstruction (1.4–2.2 ms) are comparable.
8. **What would benefit from joint ECRO / reconstructor development?**
   - The geometry-edit first frame: about 0.9 s of program recording, because the sphere centre is baked.
   - `gen117`'s recompile limit.
   - edir acquisition shared with the renderer's emitter sampling, via scheduling, not substitution.
   - A combined guide program.
   - R1 on coarse tables (no increment on LR3).
   - The inventory is in §10.
9. **Can optional experimental integration proceed without claiming production adoption?**
   - Technically yes. The RAW default is untouched, the modes are opt-in and resources release.
   - Formally, the frozen readiness verdict is INCONCLUSIVE until the owner rules on the two criterion-level issues.
10. **Which components are eligible, and which remain blocked?**
    - **Eligible:** the common pipeline (RAW / U / G / T; D as a research control), the camera-input adapters and the WL116A fused operator.
    - **Absolute quality:** U and G keep pre-existing limits — U's SSS silhouette / material bias in 2 / 6 realizations, and U / G LR3 silhouette vs R3U. T qualifies.
    - **Cost:** T and G are cost-unqualified (1.15 missed). U has no cost criterion of its own.
    - **Blocked:** nothing by a candidate-specific failure. Integration is gated by the owner decision above and by the Main-side limits of §13 for dynamic use.

## 13. Limitations and disclosures

1. **Protocol defect: the upstream criterion cannot hold on one machine.**
   - The frozen UPSTREAM_SYNCHRONIZATION rule requires Main's `test117_lr3` T1–T8 to all pass.
   - Main WL117's own record shows that this cannot happen on any single machine. T3 / T8 fail on this RTX 5080, because the stored WL114C references were made on an RTX 3090. T2 fails on LabServer69.
   - The frozen mapping is applied unchanged.
   - The same-machine alternative is computed but labeled post hoc. It is not used without an owner-approved amendment.
2. **SSS reference reuse.**
   - The frozen reuse rule failed at its per-pixel identity statistic, while the global difference was 0.3–0.8 SE.
   - The statistic sums per-channel variances into a luminance variance and ignores the RGB covariance, an under-estimate of up to 1.78× for fully correlated channels. It is a defect of the check.
   - The frozen fallback was applied regardless: every SSS decision uses references regenerated on the current runtime (32 blocks × 8,192 spp). The reused-reference items are descriptive only.
3. **Amendment 1** (§5.3): the LR3 camera-input execution fix and the motion timing workload. Both were made before any LR3 fresh or timing evidence.
4. **Execution incidents (no evidence affected).**
   - The first final chain was stopped by the operator at its descriptive SSS step.
   - One deploy aborted after emptying the remote code folder, which was in use as a running job's directory. The same committed archive (`9549cb36`) was restored before that job's next step; that step's modules were already imported.
   - The part-2 chain was relaunched from a separate tree (`repo2`, HEAD `033236c3`).
   - `deploy117.sh` now aborts explicitly in this case.
5. **Main runtime limit found: `gen117` stops after ~8 geometry states per process.**
   - What happened: the SSS reference regeneration visited 13 distinct geometry states in one process. It stopped at the 8th distinct state (N1) with `torch._dynamo` `FailOnRecompileLimitHit`. `gen117`'s compiled heads use `torch.compile(fullgraph=True)`, and each new child-cell count is a new shape.
   - Main's own workloads visit at most two states per process, so this is a native Main limitation, not an integration defect. It is not repaired here (no Main code was changed).
   - The regeneration was restarted in a new process for the remaining five states. Finished files are skipped, and item writes are atomic.
   - Every evidence process stays within the limit: SSS evaluation visits 7 states, edited views 6, timing 3.
   - A long-running integrated session with more than ~8 distinct geometry edits would fail. Dynamic shapes or a recompile policy are needed before dynamic integration (integration plan §6).
6. **VRAM budget breach (execution).**
   - Running the LR3 fresh evaluation beside the SSS regeneration reached 15.9 GB at 114 W, a WDDM paging stall of about 15 min.
   - The LR3 evaluation was stopped, with 21 / 48 items valid, and resumed after the SSS job. From then on, evidence jobs ran one at a time.
   - No value is affected: the items are deterministic per seed and written atomically.
7. **Amendment 2: the first LR3 timing record is contaminated.**
   - The first final LR3 timing (exclusive, clean) interleaved Amendment 1's sizing variant with the frozen workloads. That variant gives the pre-amendment camera input, a new sensor object per call that re-records on every call.
   - Post hoc diagnostics (`rawdiag_r117`):
     - in isolation, LR3 frames are 0.65 / 1.2 ms (1 / 4 spp), unimodal, for Main's program and the integrated RAW frame alike;
     - interleaved with the reconstruction pipeline, still 0.68 / 1.24 ms;
     - with the fresh-sensor variant added, every LR3 frame of the process turns bimodal: median ~6 ms, p10 ~1 ms.
   - The variant therefore now runs in its own process (`--fresh-only`), and the LR3 timing was re-run.
   - The contaminated record is kept (`timing__timing_lr3_contaminated_by_fresh_variant.json`). SSS had no such variant, and its record is the first run.
8. **Per-candidate VRAM (post hoc measurement).**
   - The eligibility rule ("fits the VRAM budget at every measured resolution") was first evaluated on the timing harness total, which holds every mode at once: 14.8 GB at LR3 1280 × 720. Power stayed at 300 W, so there was no paging, but this harness exceeded the 12 GB operating budget.
   - Each candidate's own single-mode session was then measured (`vram_r117`, one process each), peaking at 5.5 / 6.3 / 6.7 GB (U / G / T, 1280 × 720). The eligibility term uses these, and both are reported.
9. **Precision escalation ordering.**
   - The frozen once-per-view escalation was executed after the first analysis showed 10 / 14 and 10 / 12 qualified views. Those counts already met the minimum.
   - It brought all views to qualified. The verdicts are the same before and after.
10. **Analysis read fixes after evidence** (no criterion change): the transfer class over primary and transport_boundary, as written; cache-miss accounting of Amendment 1's motion calls; the SSS fallback routing.
11. **Motion workload geometry.** The SSS motion orbit reached 259°, so its absolute frame times are not representative views (§8.4).
12. **Pre-freeze smoke timing** ran while another session's 8DNA job used the GPU at 100 %. It is contaminated and is not evidence. Final timing used an exclusivity gate.
13. **Not executed:**
   - T_PHYSICAL is not regenerated. SSS's native expectation is unchanged, so WL114's relation is cited. LR3 has no qualified physical reference.
   - CAR2 was not evaluated.
   - LR3 512 × 512 and 1280 × 720 are cost-only.
   - Dynamic LR3, glass, C1 and temporal reconstruction are out of scope.

## 14. Reproducibility

**Commits (`Denoise_Reconstructor`):**

| commit | content |
|---|---|
| `6bcf45b9` | upstream sync |
| `2632b136` | adapters and contracts |
| `76af7c68` | pipeline and tests |
| `5d7f898b` | pre-freeze execution fixes |
| `9549cb36` | **protocol frozen** (sha256 `fb51ab2d…`; with the append-only Amendments 1–2: `3c795238…`) |
| `033236c3` | Amendment 1 |
| `663e191e` | Amendment 2 |

The analysis read fixes, the post hoc diagnostics, the per-candidate VRAM run, the precision-escalation job and the close-out follow (git log).

**Host:**
- Main RTX 5080, driver 610.88, Windows 11.
- `rest_rt117_venv`: Python 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.
- Mitsuba 3.9.1 / Dr.Jit 1.5.0 (`external/mi39_dyn101`).
- Historical stacks: the ECRO cu128 venv (SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6) and the TransGI venv (LR3: Mitsuba 3.6.4).

**Jobs** (`experiments/ecro_rep117/main/`):

| job | content |
|---|---|
| `job_final.cmd` | native, tests, references, replay |
| `job_regen.cmd` | SSS fallback |
| `job_final2.cmd` | LR3 fresh evaluation and gated timing |
| `job_final4.cmd` | LR3 timing re-run |
| `job_escal.cmd` | precision escalation |
| `job_vram.cmd` | per-candidate VRAM |
| `job_post.cmd` | post hoc diagnostics |

**Seeds:** WL117 families (`common_r117`); the replay uses WL116's eval seeds.

**Evidence:** `C:/Projects/rep117/repo/results/ecro_rep117` on the Main host. `evidence_sha256.json` lists 149 evidence files and the labeled pre-freeze development files.

**Reviewer package:** [evaluation/117](../../evaluation/117/README.md), with provenance and hashes in `manifest117E.json`.

---

## Amendment — Targeted Qualification Closure (2026-12-04)

Append-only; everything above is unchanged and its verdicts remain the original WL117 record.

**Owner decisions** (brief "WL117 Amendment: Targeted Qualification Closure", 2026-12-04):
1. Replace the integration-specific requirement that every historical upstream test pass with a same-environment native-versus-imported regression qualification. The original outcomes are preserved, and a failed native reference test is never read as a correctness success.
2. Run one prospectively specified, isolated timing campaign for the single unresolved RAW-overhead point, under the unchanged 1.05 limits, with no repetition.
3. Main integration remains a separate owner decision. No merge.

**Frozen before any evidence.**
- Protocol `protocol/rep117_amendment_qc.json` (commit `32ce7c78`, sha256 `34a74a59…`; the base protocol `rep117.json` is unchanged).
- Scripts in `amend_qc/` (`18d94c94`; the tested deployment).
- A development smoke ran 2 + 6 'dev' blocks and one dump per scene. It checked mechanics only and is not evidence (`amendQC__dev__rawqc_lr3_dev.json`).
- After the evidence, only the figure and package helpers were added (`c60a66bc`).

### A. Same-environment upstream qualification

**Trees.**
- **A (native):** a pristine read-only git archive of `d00221f2` at `C:/Projects/rep117a/up`. After the runs, all 2,015 files of `experiments/` still match the commit's git blobs. `results/` and `external/` are read-only junctions to Main's own working-tree artifacts.
- **B (imported):** the Denoise_Reconstructor deployment at `18d94c94`. `experiments/ecro_rt117` (24 files) matches tree `66ed57ef`.
- **Main now:** HEAD `be08e0bd` (origin and the Main host). `ecro_rt117` and the ten dependency trees are unchanged since `d00221f2`.

**Environment identity, A = B:**

| item | value |
|---|---|
| loaded modules | 7 (LR3) and 22 (SSS), LF-normalized bytes identical; none loaded from outside each root |
| Mitsuba / Dr.Jit build files | identical |
| versions | Mitsuba 3.9.1, Dr.Jit 1.5.0, torch 2.8.0+cu128, Python 3.11.9 |
| hardware | RTX 5080, driver 610.88 |

**Inputs, A = B (sha256):**

| input | sha256 |
|---|---|
| VDEN F_10202 | `3efd1573…` |
| LR3 geometry | `03090930…` |
| scene XML | `bd062579…` |
| WL114C stored table | `e7db8e56…` |
| WL114C readout h0 / h1 | `8167019d…` / `7c8c36ac…` |
| CAR1 | `816f5c5d…` |

**Main's own tests, run from each tree:**

| test | A (native) | B (imported) | value (A / B) |
|---|---|---|---|
| T1 geometry, T2 relation, T4 tables / factors, T5 graphs, T6 linearity, T7 frames | PASS | PASS | — |
| T3 source vs WL114C stored (3090) | **FAIL** | **FAIL** | rel L1 1.6842e-4 / 1.6842e-4 (identical) |
| T8 512-spp readout vs WL114C | **FAIL** | **FAIL** | e1 1.3782e-3 / 1.3782e-3, e2 1.0779e-4 / 1.0779e-4, hl 1.1064e-4 / 1.1063e-4 |
| bench117_rep CAR1 (B1 vs B3 equivalence) | PASS | PASS | its frozen frame A = B bitwise |

The hl value differs only because the HIGH readout is nondeterministic in native repeats too.

**Direct native-vs-imported comparison** (frozen rule: bitwise where the native repeat is bitwise, else Main's frozen tolerance of the quantity class).
- **LR3 (49 quantities).**
  - 31 are bitwise across native repeats and A vs B: geometry; relation; both T3 sources (GPU and eager numpy); B2 factors and table; B2 frozen and eager frames; T8 E1 / E2; the PCG32 probe.
  - 18 are nondeterministic in native repeats themselves: the gen117-compiled B3 factors and tables, graph tables, linearity tables, B3 frames, T8 HIGH and graph-runtime frames.
  - For those 18, A vs B differs by the same amount as A vs A. For example, the B3 table rel L1 is 9.29e-8 vs 9.36e-8, frames 3.5e-8 vs 3.5e-8, factors ≤ 5.5e-7. That is 2–4 orders of magnitude inside Main's tolerances.
- **SSS (16 quantities).**
  - 8 are bitwise: relation, source, B1 outputs and table, `pcg_046` probe.
  - 8 are nondeterministic (B3 outputs, table, frames) at 4–6e-8 in both A / A and A / B.
- **Integrated execution (C), same process.**
  - LR3: the integrated frame program fed the scene's sensor object equals Main's native frame bitwise (1 / 4 spp, two seeds).
  - SSS: the integrated frame equals `frame_b3` bitwise.
  - The complete pipeline RAW path is bitwise on SSS and ≤ 3.5e-5 component mean rel on LR3. There the scene camera record's `look_at` rebuilds the XML matrix only to float rounding.

**Dispositions.**
- **ORIGINAL_UPSTREAM_REFERENCE_TESTS = FAIL.**
  - T3 and T8 fail identically in the pristine native runtime: a cross-GPU reference limitation of Main, not a correctness success.
- **UPSTREAM_SYNCHRONIZATION_AMENDED = QUALIFIED.**
  - Identities are authenticated, native output is preserved, there is no new failure, and no discrepancy lies outside the contract.

### B. RAW-overhead campaign (LR3 640 × 360, 1 spp)

**Workload.** It keeps the original WL117 definition: both paths render the scene's own camera, because Main's native LR3 frame program has no camera input.
- **A0 / A1:** Main's native `LR3.frame` (identical work).
- **B:** the complete integrated RAW path, `Pipeline.render` with the persistent sensor at the scene camera record and the same PCG launch state.

**Design.** One exclusive process; no reconstruction resources. 10 warm-up and 120 measured blocks; each of the 6 orders appears exactly 20 times, shuffled.

**Untimed checks** before warm-up and after the measured blocks:
- program vs native: bitwise;
- pipeline vs native: ≤ 2.6e-5 component mean rel;
- camera identity: LD00 ≠ LD01, the LD00 repeat bitwise, the return to the scene camera bitwise;
- RAW resources empty.

**Integrity.**
- Exclusive before and after.
- No frozen-program recording during the measured blocks: the native program recorded once more during warm-up, and the integrated program held 2 recordings throughout.
- Torch allocation unchanged at 750 MB.
- GPU at 39 °C, no throttle reasons.

| label | median | p10 | p90 | p99 | max |
|---|---|---|---|---|---|
| A0 native | 0.6636 ms | 0.640 | 0.696 | 0.820 | 0.919 |
| A1 native | 0.6701 ms | 0.644 | 0.708 | 0.806 | 0.848 |
| B integrated RAW | 0.6878 ms | 0.662 | 0.719 | 0.767 | 0.777 |

| statistic | value | 95 % (block bootstrap, decision) | 95 % (original unit resampling) |
|---|---|---|---|
| A / A | 1.0099 | [0.996, 1.022] | [0.994, 1.023] |
| B / A0 | **1.0365** | **[1.024, 1.045]** | [1.023, 1.045] |
| difference | +0.0242 ms (+3.7 %) | — | — |

- No bimodality: no sample above 1.5× its median ([figure](../../evaluation/117/amendQC_raw_overhead_lr3_640x360_1spp.png)).
- **RAW_OVERHEAD_POINT = QUALIFIED:** A / A upper 1.022 ≤ 1.05, and overhead upper 1.045 ≤ 1.05.
- The overhead is resolved but small (lower bound 1.024 > 1): about 24 µs of pipeline dispatch and camera-record lookup in the complete RAW path. WL117's original point measured the frame program alone (0.999).
- **NATIVE_TRANSPORT_PRESERVATION_AMENDED = QUALIFIED.** The other 11 points and every functional native test keep their WL117 PASS.

### C. Readiness (WL117 mapping, only the two authorised dispositions substituted)

| verdict | original WL117 | amended |
|---|---|---|
| UPSTREAM_SYNCHRONIZATION | INCONCLUSIVE | **QUALIFIED** (ORIGINAL_UPSTREAM_REFERENCE_TESTS: FAIL, inherited) |
| NATIVE_TRANSPORT_PRESERVATION | INCONCLUSIVE | **QUALIFIED** (RAW_OVERHEAD_POINT: QUALIFIED) |
| EXPERIMENTAL_INTEGRATION_READINESS | INCONCLUSIVE | **READY_FOR_REVIEW** |
| PRODUCTION_ADOPTION | NOT_DECIDED_IN_THIS_BATCH | NOT_DECIDED_IN_THIS_BATCH |

Unchanged:
- INFORMATION_CONTRACT and INTEGRATED_EXECUTION: QUALIFIED.
- RECONSTRUCTION_UTILITY: U, G and T SUPPORTED.
- ABSOLUTE_QUALITY: U and G UNQUALIFIED (pre-existing), T QUALIFIED.
- COST_BUDGET: NOT_MET.
- QUALITY_PERFORMANCE: PARTIAL_PRACTICAL_GAIN.
- U, G and T remain eligible.

READY_FOR_REVIEW is experimental-integration readiness only. It is not production adoption and not dynamic-renderer qualification.

**Limitations that stay documented:**
- Main's T3 / T8 reference limitation (stored references from another GPU).
- The `gen117` recompile limit after ~8 geometry states per process.
- The SSS geometry-edit re-recording (~1.2 s first frame).
- LR3 is static only.
- G and T are cost-unqualified (1.15 missed).
- The integrated RAW path costs +3.7 % at sub-millisecond LR3 frames.

The concrete change-set proposal is in [integration_plan117.md](../../evaluation/117/integration_plan117.md) §9.

**Reproducibility.**
- Protocol `32ce7c78` (sha256 `34a74a59…`); scripts and tested deployment `18d94c94`; job `amend_qc/job_qc.cmd`.
- Seeds: timing blocks `seed('timing', 8, 0, b)`, permutation `('timing', 8, 1, 0)`, bootstrap `('timing', 8, 2, 0)`.
- Evidence: `C:/Projects/rep117/repo/results/ecro_rep117/amend_qc`, hashes in `amendQC__evidence_sha256_qc.json`. The dump arrays stay on the Main host.
- Reviewer copies: `evaluation/117/amendQC_*`.
