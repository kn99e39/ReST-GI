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

<!-- SUMMARY -->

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

<!-- STAGE D onwards -->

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

<!-- STAGE E onwards -->

<!-- RESULTS -->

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
7. **Pre-freeze smoke timing** ran while another session's 8DNA job used the GPU at 100 %. It is contaminated and is not evidence. Final timing used an exclusivity gate.
8. **Not executed:**
   - T_PHYSICAL is not regenerated. SSS's native expectation is unchanged, so WL114's relation is cited. LR3 has no qualified physical reference.
   - CAR2 was not evaluated.
   - LR3 512 × 512 and 1280 × 720 are cost-only.
   - Dynamic LR3, glass, C1 and temporal reconstruction are out of scope.

<!-- REPRO -->
