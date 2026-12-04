# WL117 (Denoise_Reconstructor) — proposed Main integration change set

**Status: proposal for owner review only.** No merge, cherry-pick or push to `ecro_lr3_adapter` has been made. Production adoption is not decided in WL117. The candidate eligibility below follows the frozen WL117 mapping ([protocol/rep117.json](../../experiments/ecro_rep117/protocol/rep117.json)). The measured evidence is in the [WL117 worklog](../../docs/worklogs/117_WORKLOG_CURRENT_MAIN_COMPATIBILITY_AND_EXPERIMENTAL_INTEGRATION.md) and [tables.md](tables.md).

## 1. Source and target

| | commit | note |
|---|---|---|
| source | `Denoise_Reconstructor` at the WL117 close-out commit (listed in the worklog) | contains the imported runtime `experiments/ecro_rt117` (tree `66ed57ef`), the adapters and the pipeline |
| target | `ecro_lr3_adapter` HEAD at merge time | observed: `d00221f2` at batch start, `afbf9448` on origin during WL117, `be08e0bd` in the Main host working tree. `experiments/ecro_rt117` was unchanged across all three |
| runtime snapshot | `d00221f2:experiments/ecro_rt117` | the imported runtime is byte-identical (git tree hash), so the change set does not touch it |

## 2. What to bring to Main (runtime code only)

A minimal, self-contained reconstruction package. It is a copy of exactly these functions, without the research path chains (`common_r11x` modules add `sys.path` entries and constants). It is bitwise-tested against the originals before use.

| role | source files (Denoise_Reconstructor) | used by |
|---|---|---|
| CT-AK backbone, fused spatial kernel | `ecro_recon111/recon_r111.py`, `kern_r111.py`; `ecro_recon111a/recon_r111a.py`; `ecro_rep114/recon_r114.py` (AMNet, material descriptors only) | U, G, T, D |
| U input contract and graph | `ecro_rep115/recon_r115.py` (features_u, GraphU, run_u), `ecro_rep115/surf_r115.py` (SCF-9) | U |
| TCK network and fused operator | `ecro_rep116/recon_r116.py` (TNet, features_t, GraphT base), `ecro_rep116a/recon_r116a.py` (tck_fused, GraphX), `kern_r116a.py` | G, T, D |
| descriptor fields | `ecro_rep116a/acq_r116a.py` (`_fields`, `field_fused` only) | G, T, D |
| current-runtime acquisition | `ecro_rep117/rtsss_r117.py` and `rtlr3_r117.py` (guide programs: guide_lanes, guide_post; camera-input frame) | all modes |
| pipeline | `ecro_rep117/pipe_r117.py` | all modes |
| checkpoints | `results/ecro_rep115/models/U*_r<k>.pt`, `results/ecro_rep116/models/{G,T,D}*_r<k>.pt` (sha256 in `auth.json`) | eligible candidates only |

**Not brought.** Training, data, evaluation, timing and analysis scripts; WL114–WL117 protocols; generated evidence; R3C / R3U anchors (engineering controls); historical-runtime adapters (`rt_r115`, `lr3_r115`, `desc_r116`, `stageB_lr3_r116`). These stay on `Denoise_Reconstructor` as research history.

## 3. Shared interface changes the integration needs on Main

1. **Camera as an explicit frozen-program input.**
   - `rt117_rep.Rep.frame_b3` bakes the camera as a closure constant. A frame with another camera then silently renders the old one (stale-camera hazard).
   - `rt117_lr3.LR3.frame` renders the scene's own sensor.
   - WL117 passes the camera basis (SSS) or a Mitsuba sensor object (LR3) as a frozen input. Values are bitwise equal to the eager statements.
   - Proposal: add this as an optional argument. The existing calls stay unchanged.
2. **Transport revision.**
   - The runtime exposes `(geometry_rev, transport_rev)`. These are incremented on a state rebuild, a light/source update and a full recompute.
   - Every guide and descriptor cache keys on them, never on buffer addresses.
3. **Read-only table access.**
   - R1 reads the native table through the current state's `pc` rep (SSS) or `Bd` (LR3).
   - The D control needs a derangement of the current table, rebuilt after every update.
   - No write path exists.

## 4. Activation policy and default behavior

- **Default is RAW.** RAW creates no checkpoint, graph, guide or descriptor, and returns the native frame unchanged. Its output is bitwise equal to the native frame (WL117 tests).
- **Reconstruction is opt-in.** A per-session setting selects the mode (`U` / `G` / `T` / `D`) and a realization. It is labeled experimental.
- `D` is a research control. It is not a user-facing mode.
- Resources are released explicitly when reconstruction is switched off (`Pipeline.release`).

## 5. Tests to add on Main (focused regression)

- From `ecro_rep117/test_r117.py`:
  - RAW bypass (bitwise, no resources);
  - RNG independence;
  - camera cycling (no stale camera);
  - cache contract: camera / light / transport / geometry, with cached guides equal to eager guides;
  - mode switching (graph = eager, bitwise);
  - resolution change and return;
  - release.
- The existing Main tests (`test117_lr3.py`, `bench117_rep.py`) stay the native regression.
  - Their cross-GPU reference comparisons (T2 on LabServer69; T3 / T8 on the RTX 5080) need same-machine references to be pass/fail gates.

## 6. Conflict risks

- **Folder and worklog numbering collide.**
  - Both branches have `evaluation/114`, `115`, `116`, `116A` and `117` with different contents, plus differently named worklogs with the same numbers.
  - Never merge `docs/`, `evaluation/` or `results/` from `Denoise_Reconstructor` wholesale.
  - Bring code only. Any wish to preserve Denoising evidence on Main needs a separately approved, namespaced location.
- **Living documents.** `docs/Architecture.md`, `RESEARCH_ROADMAP.md` and `BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md` differ between the branches. Edit them by hand, never by merge.
- **Main keeps evolving** (WL118 and later). Re-verify the runtime tree hash, and re-run the focused regression, at merge time.
- **Stacks.**
  - The integrated path runs on Mitsuba 3.9.1 / Dr.Jit 1.5.0 (Main host).
  - On LR3, the current stack differs from the historical 3.6.4 stack by 3–5e-4 relative in frames (texture evaluation). Checkpoint transfer was measured under exactly this difference.
- **Triton on Windows** (`triton-windows`) is required for the fused kernels.
- **Main runtime limit under geometry edits.**
  - `gen117` (`compile=True`, `torch.compile(fullgraph=True)`) raises `FailOnRecompileLimitHit` at about the 8th distinct geometry state in one process (WL117 SSS reference regeneration).
  - This does not involve the reconstruction modules, but an integrated dynamic session would hit it.
  - Main must resolve it (dynamic shapes or a recompile policy) before dynamic workloads run through the integrated pipeline.

## 7. Rollback

- Set reconstruction off (RAW): the native path is unchanged.
- To remove the code, revert the single integration commit: the change set is additive, and the runtime is untouched.

## 8. Candidate eligibility (frozen rule; `analysis__analysis.json` → `candidate_eligibility`)

*Readiness statement below is the original WL117 result; after the owner-approved amendment the readiness is READY_FOR_REVIEW (§9).*

| component | information | execution | utility (SSS / LR3) | safety | VRAM peak (single mode) | eligible | recorded limitations (not blockers) |
|---|---|---|---|---|---|---|---|
| pipeline + RAW default | qualified | all tests pass | — | — | native 3.1–3.5 GB | yes | — |
| U | qualified | pass | SUPPORTED | no new failure | 5.5 GB (1280 × 720) | **yes** | pre-existing absolute-quality limits: SSS silhouette / material bias in 2 / 6 realizations; LR3 silhouette vs R3U 1.11 |
| G | qualified | pass | SUPPORTED | no new failure | 6.3 GB | **yes** | LR3 silhouette vs R3U 1.08 (pre-existing); G / U subsystem 1.36 / 1.67; not an increment over T |
| T | qualified | pass | SUPPORTED | no new failure; contract C 6 / 6 | 6.7 GB | **yes** | T / U subsystem 1.55 / 1.78 (1.15 missed); on LR3 the gain is generic edir (T ≈ G) |
| D | qualified (as R1) | pass | control only | — | as T | research control, not a user mode | — |

**Readiness.**
- The frozen readiness verdict is **INCONCLUSIVE**. UPSTREAM_SYNCHRONIZATION and NATIVE_TRANSPORT_PRESERVATION are INCONCLUSIVE for criterion-level reasons (worklog §11, §13).
- Under the labeled post hoc readings it would be READY_FOR_REVIEW. The owner decides whether either reading is accepted.
- No merge is proposed before that decision.

**Proposed order if the owner proceeds:**
1. Main-side interface: the camera input and the transport revision.
2. The reconstruction package with U.
3. G / T behind an experimental flag.

Each step is followed by the focused regression of §5.

## 9. Amendment (Targeted Qualification Closure): concrete proposal for review

**Status.** After the owner-approved amendment, the readiness verdict is READY_FOR_REVIEW (worklog §Amendment). Production adoption is not decided. No merge has been made. Main integration is a separate owner decision.

| item | proposal |
|---|---|
| source | `Denoise_Reconstructor` at `18d94c94`. This is the tested implementation; the runtime / reconstruction code is unchanged since, and later commits are evidence and documentation only |
| target | `ecro_lr3_adapter` HEAD `be08e0bd`, as observed on 2026-12-04 (origin and the Main host). `experiments/ecro_rt117` (`66ed57ef`) and the ten dependency trees are unchanged since `d00221f2`; re-check at merge time |

**Already shared** (identical trees on both branches; nothing to bring):
- `ecro_rt117`, `ecro86`, `ecro_dyn101`, `ecro_fd114`, `ecro_lr3_102`, `ecro_lr3_114a`, `ecro_material100`, `ecro_sr115`, `ecro_sss112`, `ecro_sss113`, `fnto_compiled81`, `fnto_compiled83`.

**To bring:** the Denoising modules the pipeline actually loads (runtime import closure on the Main host, plus the lazily imported Triton kernels).

| directory | files |
|---|---|
| `ecro_rep117` | `pipe_r117.py`, `rtsss_r117.py`, `rtlr3_r117.py`, `common_r117.py` (path constants only; to become package configuration) |
| `ecro_rep116a` | `recon_r116a.py`, `kern_r116a.py`, `acq_r116a.py`, `common_r116a.py` |
| `ecro_rep116` | `recon_r116.py`, `desc_r116.py`, `stageB_lr3_r116.py`, `stageB_r116.py`, `views_r116.py` (camera records only), `common_r116.py` |
| `ecro_rep115` | `recon_r115.py`, `surf_r115.py`, `rt_r115.py`, `lr3_r115.py`, `common_r115.py` |
| `ecro_rep114` | `recon_r114.py`, `rt_r114.py`, `common_r114.py` |
| `ecro_rep113` | `core113.py` |
| `ecro_recon111` | `recon_r111.py`, `kern_r111.py`, `common_r111.py` |
| `ecro_recon111a` | `recon_r111a.py`, `common_r111a.py` |
| `ecro_denoise105` | `cameras105.py` |

- Recommended consolidation: one experimental package with these functions and no `common_r11x` path chains, bitwise-tested against the originals.
- **Checkpoints** (sha256 in `auth__auth.json`):
  - `U_r<k>` / `U_LR3_r<k>` (WL115);
  - `{G,T}_r<k>` / `{G,T}_LR3_r<k>` (WL116);
  - D only as a research control.

**Dependencies:**
- `rest_rt117_venv`: torch 2.8.0+cu128, triton-windows 3.4.0.
- Mitsuba 3.9.1 / Dr.Jit 1.5.0 (`external/mi39_dyn101`).
- The LR3 scene data. Fused kernels need Triton.

**Interface changes on Main** (§3):
- the camera as an optional frozen-program input. Existing calls are unchanged, and the native frame stays bitwise (amendment C);
- the `(geometry_rev, transport_rev)` revision;
- read-only table access.

**Activation:**
- RAW is the default. Bitwise native; +3.7 % at LR3 640 × 360 / 1 spp through the pipeline object, 0.999 for the frame program alone.
- U / G / T are opt-in experimental modes, with G / T labeled cost-unqualified.
- D is not user-facing.
- `release()` frees everything.

**Collision risks:**
- Branch-local numbering: `evaluation/114`–`117` and the same-numbered worklogs exist on both branches with different content.
- Living documents differ between the branches.
- Bring code and checkpoints only, never `docs/`, `evaluation/` or `results/`.
- Denoising evidence stays on `Denoise_Reconstructor`, or moves to a namespaced location only by a separate decision.

**Known runtime limitations, to keep documented:**
- `gen117`'s recompile limit (~8 geometry states per process).
- The SSS geometry-edit re-recording (~1.2 s first frame).
- LR3 is static only.
- Main's T3 / T8 cross-GPU reference failures (inherited).
- G / T cost (1.55 / 1.78 × U subsystem).

**Post-merge checks:**
- Re-run, on the merged tree on the Main host, `test117_lr3` (T1–T8, expecting the inherited T3 / T8 FAIL with unchanged values) and `bench117_rep`.
- Re-run `test_r117` (RAW bypass, RNG, camera cycling, cache contract, mode switching, resolution change, release).
- Re-run `amend_qc/upint_qc.py` (integrated = native bitwise).
- Run one RAW-overhead spot check with `amend_qc/rawqc_qc.py`.

**Rollback:** RAW mode is the native path. The change set is additive, so reverting the integration commit removes it, and the runtime is untouched.
