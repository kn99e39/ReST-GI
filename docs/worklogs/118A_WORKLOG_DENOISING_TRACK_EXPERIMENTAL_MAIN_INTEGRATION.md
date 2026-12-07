# Worklog — Denoising Track Experimental Main Integration (XRI) (2026-12-05)

> **Renumbered (owner decision, 2026-12-07).** This record was filed as the non-numbered `XRI_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md`. Non-numbered records violate the numbering convention, so the owner assigned it the suffix number **WL118A**. Only three things changed: the file name, the reviewer folder (`evaluation/XRI/` → `evaluation/118A/`; evidence files and hashes unchanged) and the paths that point to that folder. The code package keeps its name `experiments/ecro_recon_xri` (owner decision). In the code, its manifests and the frozen protocol, "XRI" means WL118A. The text below is the original record; where it says "non-numbered" or "XRI", read WL118A. Scope and verdicts are unchanged.

This is a **non-numbered integration record** (owner brief of 2026-12-04, "Denoise_Reconstructor — Experimental Main Integration"). It is not a mechanism-research worklog.
- **Scope.** The independent Denoising Track's qualified reconstruction components enter `ecro_lr3_adapter` as optional experimental modes. Experimental integration is authorized; production adoption is not.
- **Citation of Denoising worklogs.** Their numbers are branch-local and are cited as `WL<N> (Denoise_Reconstructor)`. Main's own WL105–WL118 are different documents.
- **Branch.** Work was done on `ecro_lr3_adapter` from a separate clone at a detached `origin/ecro_lr3_adapter`. The local `Denoise_Reconstructor` checkout was not touched, and no merge was made.

| Item | Value |
|---|---|
| Source | `Denoise_Reconstructor`. Tested deployment `18d94c94` (WL117 Amendment (Denoise_Reconstructor)); head `ececcadd` (adds only two reviewer helpers). The branch is kept |
| Target before integration | `ecro_lr3_adapter` `be08e0bd`, re-authenticated with `git ls-remote` before deployment and before the push. The Main host checkout was at the same commit |
| Merge base | `c0daf390` (WL101G); 178 commits on Main and 177 on the source since |
| Integration commits | `39e71ef9` (54 files imported byte-identical); `aa26f5c6` = **V**, the validated code commit (glue, manifests, frozen protocol, checks); docs and evidence commit P (this record) |
| Protocol | [`experiments/ecro_recon_xri/protocol/xri_validation.json`](../../experiments/ecro_recon_xri/protocol/xri_validation.json), committed in V before any evidence run |
| Change-set manifest | [`experiments/ecro_recon_xri/integration/manifest_xri.json`](../../experiments/ecro_recon_xri/integration/manifest_xri.json) |
| Checkpoint manifest | [`experiments/ecro_recon_xri/checkpoints/recon_checkpoints_xri.json`](../../experiments/ecro_recon_xri/checkpoints/recon_checkpoints_xri.json). Binaries are outside git |
| Hardware / stack | Main host RTX 5080 (driver 610.88). `rest_rt117_venv`: Python 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21. Mitsuba 3.9.1 / Dr.Jit 1.5.0 from `C:\Projects\ReST-GI\external\mi39_dyn101` |
| Raw results | Main host `C:\Projects\recon_xri\out\<run>` (one folder per run; sha256 in the reviewer manifest) |
| Reviewer package | [`evaluation/118A/`](../../evaluation/118A/) |

## 1. Owner decisions in this task

- **Git method (owner, 2026-12-04, in chat).** A separate clone with non-merge commits on top of `origin/ecro_lr3_adapter`, then a fast-forward push.
  - If the remote moves, only the unpushed integration commits are rebased, and the relevant checks are repeated.
  - Never forced. Rollback is by `git revert`.
- **RAW-session residuals (owner, 2026-12-05, in chat).** The qualified adapter files are kept byte-identical. Their three small RAW-session residuals are documented, not edited away:
  - the reconstruction modules and Triton imported by the adapters;
  - LR3 `Runtime.perm`, created in `__init__`;
  - the SSS context table `ALBF`, which Main's frame program also receives as a frozen input.
- **Owner request (2026-12-04).** The pre-integration audit was run as a parallel review workflow (§2).
- **Push under a labelled correction (owner, 2026-12-05, in chat).** The frozen analysis closed the push gate through an N2 analysis-implementation defect (§7). The owner accepted the labelled post hoc correction and authorised the push, with both readings recorded side by side.

## 2. Stage A — pre-integration audit

Six independent read-only reviewers each covered one dimension: file closure, Main state, documentation, activation contract, checkpoints and validation design. A completeness critic then cross-checked them (2026-12-04 / 05). The integrator re-verified the decisive facts.

| Question | Finding |
|---|---|
| Main changes since the amendment | None; remote and host still at `be08e0bd`. WL118 (`d00221f2..be08e0bd`) adds evaluation code only. `experiments/ecro_rt117` (tree `66ed57ef`) and every directory its import / data closure reaches are tree-identical on target and source. That is 16 directories, 5 more than the WL117 plan listed: `fnto_compiled82`, `fnto_compiled80c`, `ecro_nearmirror93e` (read at import by native SSS) and `ecro_lr3_114c` (results path only) |
| Shared files | The source changed 155 files outside its own directories, `docs/` and `evaluation/` since the merge base. All are byte-identical to Main: they are earlier imports from Main |
| Name collisions | No Denoising-only experiment directory exists on Main. No module-name shadowing among the 24 directories on `sys.path`. No Main ignore rule matches a brought path |
| Worklog / evaluation numbers | 105, 110, 112–117 and 116A exist on both branches with different content. A plain merge would have mixed `evaluation/114–117` silently and conflicted in the roadmap. Hence no Denoising docs or evaluation folders were copied, and this record uses the code XRI |
| Import closure | The WL117 plan's §9 list is **not importable**. `ecro_recon111/protocol/recon111.json` is read unconditionally at import, and 8 lazily imported modules plus the test and replay entry files were missing. Its §2 exclusion of the historical adapters contradicts the tested code |
| Activation contract of the tested `Pipeline` | Committing it unchanged as Main's ordinary API would have tripped the §6 stop condition "cache / resource-lifetime correctness fails". Reasons: mode switches never evict; D is an ordinary mode; the paired `reconstruct()` shares the class; `release()` is partial. Fixed by glue (§4) without touching qualified files |
| Checkpoints | 60 / 60 reconstruction and 3 / 3 transport checkpoints are authenticated: Main-host `certutil` equals four independent records. R3C existed in one physical copy only |
| Peer activity | Another Claude Code session is active on the Main host. It holds an unpushed local branch `ecro_dielectric` that edits `docs/Architecture.md` §9 lines 118–121. The XRI document edits avoid §8 / §9 and the roadmap's per-batch paragraphs |

No brief §6 stop condition was triggered.

## 3. Stage B — selective integration (change set)

- **Imported code (`39e71ef9`).** 54 files copied with `git checkout 18d94c94 -- <paths>`; every blob is equal to its source blob, and none of the paths existed on Main.
  - Rule: the static import closure of the pipeline (`ecro_rep117` `pipe_r117` / `rtsss_r117` / `rtlr3_r117`), the focused tests (`test_r117`, `amend_qc/upint_qc`, `amend_qc/rawqc_qc`) and the replay harness (`eval_r117`, `refs_r117`).
  - Also brought: the data files those paths read (`recon111.json`, `views/sss116.json`, `views/lr3_116.json`, the amendment protocol) and three validation entry points (`equiv_r116a`, `devcam_r117`, `vis_r117`).
  - Directories: `ecro_rep117`, `ecro_rep116a`, `ecro_rep116`, `ecro_rep115`, `ecro_rep114`, `ecro_rep113`, `ecro_recon111`, `ecro_recon111a`, `ecro_denoise105`.
  - Per-file roles and import chains are in the change-set manifest.
- **Glue and records (`aa26f5c6`, V).** `experiments/ecro_recon_xri` holds the interface, the manifests, the protocol, the validation scripts and the Main-host wrappers. No qualified file, weight, operator, descriptor, generator, sampling or threshold changed. Main's runtime is untouched.
- **Not brought.** Reasons are listed per file in the manifest:
  - the 9 Denoising-only directories outside the closure (WL105–WL112 research);
  - 245 files inside the brought directories: training, data, evaluation, analysis, figures, packaging, wrappers and batch protocols;
  - the Denoising `docs/` and `evaluation/` trees (number collisions);
  - checkpoint binaries;
  - copies of Main's own runtime.
- **Checkpoint store.** 48 U / G / T / D and 12 R3C / R3U anchor checkpoints were **copied** (not moved) to `C:\Projects\restgi_artifacts\ecro_recon_xri\store`, outside every checkout.
  - 12 focused-test and replay inputs were copied alongside: 7 `hist_*.npz`, 2 WL117 `vis_*.npz` and 3 WL114C references.
  - Every copy was re-hashed against an independent record: the reviewed four-way checkpoint hashes, `evaluation/117/evidence_sha256.json` (Denoise_Reconstructor) and Main's `evaluation/114C/manifest.json`.
  - A second R3C copy was made on the Mac.
  - The originals in `C:\Projects\rep11x` are untouched historical evidence.
  - Training provenance (logs, protocols, evidence manifests) was re-verified by git for all 60 entries.
- **Corrections to the WL117 (Denoise_Reconstructor) integration plan.** They are recorded in the change-set manifest:
  - the §9 file list is incomplete, and its dependency list has 15 directories, not 10 / 11;
  - "`release()` frees everything" was inaccurate for the qualified `Pipeline`;
  - "D is not user-facing" was not enforced;
  - "RAW is bitwise native" holds for the frame program and for SSS. The LR3 public path at a camera record is within the frame rule, as the amendment measured;
  - the plan's proposed `ecro_rt117` interface edits were not made, because the adapters already provide them.

## 4. Stage C — experimental activation contract

The contract is in [`Architecture.md`](../Architecture.md) §10; the implementation is [`recon_xri.py`](../../experiments/ecro_recon_xri/recon_xri.py).

- **`ReconPipeline`, the ordinary single-mode path.**
  - RAW is the default and is the qualified `pipe_r117.Pipeline.render`, inherited unchanged.
  - U / G / T are explicit opt-in modes. At most one (mode, realization) is resident, and switching evicts the other checkpoints, graphs and guide slots.
  - `set_mode` validates on the CPU only: the manifest role, the stored file's sha256 / size and the renderer's transport binding. Nothing is read for RAW.
  - Checkpoints and graphs load lazily on the first frame of a mode; the parameter count is checked after loading.
  - A scene guard refuses another scene's renderer. A renderer replaced without `set_renderer` drops the guide cache.
  - `release()` frees the pipeline, the adapter guide programs and D tables, the Dr.Jit allocator cache and the per-stream cuBLAS workspaces, and returns to RAW.
- **`ResearchPipeline`, research tooling only.** It adds the D control, paired `reconstruct()` and multi-residency.
- **Defect found and corrected (development smoke, before V).** Each graph capture in the qualified `GraphU` / `GraphT` runs its warm-up on a new CUDA stream. Torch caches one cuBLAS workspace per (handle, stream): 8,519,680 B, the default `:4096:2:16:8`.
  - The allocation after `release()` therefore grew by exactly that amount per U → G → T cycle.
  - It is bounded by torch's stream pool, but `release()` did not free it.
  - `ReconPipeline.release()` now clears the workspaces (`torch._C._cuda_clearCublasWorkspaces`) and collects cycles. Nothing else changed.
- **Documented residuals (owner-accepted).** Measured in the RAW-only run (§6).

## 5. Stage D — validation design

The run list, order, comparison rules, verdict mapping, push gate and re-validation triggers are fixed in the protocol (V).

- **Isolation.**
  - Trees: new `C:\Projects\recon_xri\{A, C, D}` = `git archive` of `be08e0bd`, V and `18d94c94`.
  - Results junctions point to the WL117 deployment's targets and are used read-only. `experiments\` is marked read-only; no junction lies below it.
  - Every run writes only to `C:\Projects\recon_xri\out\<run>`. The WL117 evidence manifests are hashed before and after.
  - Strictly one GPU process at a time. The chain waits while any other python process runs. Timing runs last, behind its own exclusivity gate.
- **Arms (brief §4).**
  - A = Main before integration; B = C in RAW mode; C = integrated Main; D′ = the qualified WL117 source pipeline.
  - A vs B / C establishes native preservation; C vs D′ establishes reconstruction preservation.
  - Neither is an architecture-superiority comparison.

## 6. Stage D — results

The evidence chain ran once: 2026-12-05, 02:26–02:36, on the Main host, from trees A `be08e0bd`, C `aa26f5c6` and D′ `18d94c94`. Every planned run completed. A development smoke on a separate `dev` tree preceded V and is not evidence.

### 6.1 Identity
- **Deployed trees.** A (2,028 files), C (2,102) and D′ (2,170) equal their git blob lists before and after all runs: 0 mismatches, 0 missing, 0 extra.
- **Store.** 72 / 72 files equal the manifest, before and after.
- **WL117 evidence.** The Main-host evidence manifests are unchanged by the validation: `327c946b…`, and amendment `88e24370…`.
- **Native runtime in C vs A.** All 16 runtime directories are blob-equal. No Main-owned file under `experiments/` changed; 74 files were added (54 imported and 20 in the package).

### 6.2 Native preservation (A vs B / C)
- **N1 native arrays (frozen amendment rule).** Each pair below reads "quantities in total, of which bitwise A = C":
  - LR3: 49 quantities, 31 bitwise. These are exactly the 31 that the native repeat A1 vs A2 reproduces bitwise: geometry, relation, source T3, B1 / B2 tables and frames, T8 E1 / E2 and the PCG probe.
  - The other 18 are non-deterministic across processes in the native repeat itself (gen117 B3 tables and everything derived from them). They are within Main's class tolerances, for example: B3 table rel L1 9.3e-8; T8 HIGH component mean rel 1.5e-8 (native repeat 7.3e-9); graph-runtime frames 2.6e-9.
  - SSS: 16 quantities, 8 bitwise, again exactly the native-repeat bitwise set. The rest are within tolerance (table rel L1 5.4e-8, frames 9.6e-9).
  - Identities: loaded-module provenance is identical (7 LR3 and 22 SSS modules, path and LF sha256). Mitsuba / Dr.Jit build hashes, input hashes and versions are equal. No `ecro` module loads from outside the tree.
- **N2 Main's own tests.**
  - `test117_lr3`: per-test PASS / FAIL is identical in A and C. T1, T2 and T4–T7 PASS; T3 and T8 FAIL in both, inherited.
  - T3 source values are identical (rel L1 vs WL114C 1.6842e-4), and T8 E1 / E2 errors are identical (1.3782e-3 / 1.0779e-4).
  - The T8 HIGH error differs by 2.1e-5 relative, cross-process (§7).
  - `bench117_rep` CAR1: the checks are within Main's table tolerances in both trees, and the frozen frame `rep_frame_new_CAR1.npz` is bitwise A = C.
- **N3 RAW equivalence through the public interface.**
  - SSS: the integrated frame program, the public `ReconPipeline` RAW path and TOTAL × spp are all bitwise equal to Main's statements, at spp 1 / 4 × 2 seeds.
  - SSS against a state built by **Main's own** `rt117_rep.Rep` + gen117 + `table_b3`, which closes the critic's gap: table rel L1 5.3e-8 and frames 7–10e-9 rel L1, both within the table / frame rules. They are not bitwise because table generation is non-deterministic.
  - LR3: the program fed Main's scene sensor is bitwise equal to `rt117_lr3.LR3.frame`. Program TOTAL × spp is bitwise equal to the native image.
  - LR3 public RAW at the scene camera record: per-component mean rel ≤ 3.5e-5, from the persistent sensor's `look_at` rounding as the amendment measured; within the frozen frame rule.
- **N4 RNG and state.** The RAW frame at a fixed launch state is bitwise identical before and after all reconstruction activity of the focused run: activations, switches, evictions, releases, D, checkpoint sweeps, descriptor and TCK checks. Native table bytes and revisions are unchanged.
- **N6 RAW-only fresh process (both scenes).**
  - Default mode is RAW. There are 0 checkpoint loads and 0 guide acquisitions; both were armed to raise. The manifest and the store were never read, and the pipeline holds nothing.
  - Allocated memory after frame 50 equals that after frame 1, and RAW repeats bitwise.
  - Documented residuals:
    - Triton and 8 reconstruction modules are imported;
    - LR3 `perm`: int32 × 8,051 = 32,204 B on the GPU;
    - SSS `ALBF`: Dr.Jit Float × 24 (plus a host `ALB` array).

### 6.3 RAW-overhead sanity check (T1, T2; one exclusive run each, valid)

Labels:
- A0 / A1 are Main's own native frame;
- Q is the qualified `pipe_r117.Pipeline` RAW;
- B is the public `ReconPipeline` RAW.

Each run has 12 warm-up and 120 measured blocks covering the 24 label orders. The table shows the ratio of medians with its 95 % block-bootstrap interval.

| point | median A0 / A1 / Q / B (ms) | A1 / A0 | B / A0 | Q / A0 | B / Q (integration) | decision |
|---|---|---|---|---|---|---|
| T1 LR3 640 × 360, 1 spp | 0.641 / 0.638 / 0.657 / 0.652 | 0.995 [0.990, 1.003] | **1.018 [1.009, 1.032]** (+0.012 ms) | 1.025 [1.014, 1.034] | 0.993 [0.984, 1.010] | 1.05 contract **QUALIFIED**; integration overhead **NOT_MATERIAL** |
| T2 SSS 512², 1 spp (descriptive) | 1.096 / 1.098 / 1.204 / 1.201 | 1.002 [0.987, 1.013] | 1.096 [1.085, 1.109] (+0.105 ms) | 1.099 [1.086, 1.112] | 0.998 [0.989, 1.010] | base rule: FAIL (descriptive, no SSS contract exists); integration overhead **NOT_MATERIAL** |

- **Timing boundaries.**
  - WL117's original points timed the frame program alone; its LR3 point was 0.999.
  - The amendment timed `Pipeline.render` in RAW: 1.0365 [1.024, 1.045], an earlier session.
  - Here B is the same callable reached through the public class, and Q is the amendment's callable. Every ratio is relative to the native frame in its own process.
- **SSS.** Main's native SSS frame returns raw Dr.Jit buffers. The public path also converts and stacks them into torch and splits them into LOW / HIGH, which adds about 0.1 ms at 512².
  - It is inherited from the qualified path (Q / A0 = B / A0), not introduced by the integration (B / Q = 0.998).
  - WL117's SSS 1 spp point (1.066, +0.077 ms) used the adapter-built state as A, where this run uses a state built by Main's own code.
  - This is a retained limitation, not a qualified contract.
- **Gate.** The exclusivity gate waited 67 s for an idle GPU before T1. The owner's desktop session held about 17 % utilisation earlier.

![RAW timing distributions](../../evaluation/118A/xri_raw_timing.png)

### 6.4 Reconstruction preservation (C vs D′)
- **R1, identical inputs.** C's replicate-0 native components and the guides each mode used were fed through D′'s qualified `pipe_r117` graphs. The output is **bitwise equal** for every (view, mode): SSS Y00, E_geo1 × U / G / T / D; LR3 LG01 × U / G / T / D.
- **R2, end-to-end replay against the stored WL117 arrays.** WL117 `vis_r117` inputs: views, 8 fresh-seed replicates, 4 spp, realization 0.
  - RAW: per-component mean rel ≤ 8e-9.
  - Reconstructions: rel L1 ≤ 2.5e-6 (SSS) and ≤ 1.1e-5 (LR3), for replicate 0 and the 8-replicate mean.
  - All are within the frozen rules (1e-4). They differ from bitwise only through the cross-process B3-table non-determinism.
  - D′ against the stored arrays and C against D′ end-to-end are within the same rules.
- **R4.** The qualified harness `test_r117`, run unchanged in C and in D′, gives identical WL117 execution flags, all true, on both scenes. The within-process native repeats are bitwise.
- **R5 and R6.**
  - WL116A synthetic TCK equivalence: 96 / 96 cases bitwise in C.
  - WL116 `run_t` vs WL116A `run_x` on real frames (G, T × r0, r1, both scenes): bitwise.
  - Fused vs WL116 torch descriptor statistics: bitwise.

### 6.5 Activation, cache and resource contract
- **R9 activation, switching, eviction and release** (both scenes, sequence RAW → U → G → T → RAW → T → U).
  - `set_mode` loads nothing. The first frame of a mode loads exactly one checkpoint and builds one graph.
  - Exactly one net, one graph and one guide slot are resident; RAW holds nothing. Outputs equal the eager statements bitwise, and revisits equal their first outputs bitwise.
  - A realization switch evicts.
  - Whole-GPU memory after each activation: SSS 4.4–5.1 GB, LR3 640 × 360 5.1–5.9 GB.
  - The ordinary pipeline refuses D and paired `reconstruct()`. The research D graph and its cached guides equal the eager statements.
  - `release()` empties the pipeline and the adapter guide programs and D tables, and returns RAW. Allocated memory after release is identical over 3 cycles and equal to the RAW baseline.
  - Contract: non-RAW outputs alias the graph's static buffers until the next frame, as documented.
- **R10 loading.** All 24 checkpoints per scene load exactly their manifest store path: U / G / T r0–r5 through the ordinary pipeline, D r0–r5 through the research pipeline. The following are refused:
  - a corrupted file;
  - a missing store;
  - an unknown realization;
  - a scene mismatch, at construction and at `set_renderer`;
  - a non-adapter renderer;
  - on SSS, the unqualified CAR2 binding.
- **R11 scene independence.**
  - SCF-9 is bitwise invariant under a seeded bijective relabelling of the surface ids, for both the fused and the reference implementation, and fused equals reference.
  - Routing is per scene (`U_r0` / `U_LR3_r0`).
- **R7 invalidation.** Hit / miss counts are exact for:
  - camera changes;
  - SSS light and geometry changes and the revisit;
  - LR3 source / full update, resolution change and replacing the renderer without `set_renderer`.

  After each change the cached guides equal the eager guides of the current state, bitwise; so does research D after a change.
- **R8 camera cycling.** A → B → A is bitwise in RAW / U / G / T, with B equal to the eager statements. `devcam`: 10 cameras bitwise against fresh-sensor eager, with ≤ 2 recordings per program.

## 7. Verdicts (brief §9)

**Frozen analysis output** (`analysis__verdict_xri.json`, unchanged):
- NATIVE_TRANSPORT_PRESERVATION **NOT_SUPPORTED**;
- RECONSTRUCTION_PRESERVATION QUALIFIED;
- ACTIVATION_CACHE_RESOURCE_CONTRACT QUALIFIED;
- RAW_OVERHEAD (LR3 1.05 contract) QUALIFIED;
- integration overhead NOT_MATERIAL (both scenes);
- push gate **false**.

The only failing component is N2's sub-check "T3 / T8 values equal in A and C".

**Defect (analysis implementation, found after the run).** `analyze_xri.n2()` compared the whole `T8_readout_vs_wl114c` dict for exact equality. That dict contains:
- `readout_s`, a wall-clock time that differs in every run;
- the HIGH-readout error, which the native runtime itself does not repeat bitwise across processes.

The check could not pass by construction. The protocol's own N1 rule classes these readouts as "frames / readouts", with the class tolerance, because the native repeat is not bitwise.

**Labelled post hoc correction** (`experiments/ecro_recon_xri/evidence/posthoc_n2_xri.py` → `posthoc_n2_xri.json`). No evidence was re-run and no limit changed.
- Identical PASS / FAIL: holds.
- T3 values exactly equal: holds.
- T8 E1 / E2 exactly equal: holds.
- T8 HIGH and GI-pixel errors within the frozen frame tolerance: 2.0–2.1e-5 relative ≤ 1e-4.
- The wall-clock field is excluded.
- The same T8 arrays already pass N1.
- With N2 corrected, the frozen verdict mapping gives the corrected column below.

| Verdict | Frozen | Post hoc corrected |
|---|---|---|
| NATIVE_TRANSPORT_PRESERVATION | NOT_SUPPORTED (analysis defect, N2) | **QUALIFIED** |
| RECONSTRUCTION_PRESERVATION | **QUALIFIED** | QUALIFIED |
| ACTIVATION_CACHE_RESOURCE_CONTRACT | **QUALIFIED** | QUALIFIED |
| RAW_OVERHEAD (LR3 640 × 360, 1 spp; 1.05 contract) | **QUALIFIED** (1.018 [1.009, 1.032]) | QUALIFIED |
| Integration-introduced RAW overhead | **NOT_MATERIAL** (LR3 0.993, SSS 0.998) | NOT_MATERIAL |
| EXPERIMENTAL_MAIN_INTEGRATION | see §10 | see §10 |
| PRODUCTION_ADOPTION | NOT_DECIDED | NOT_DECIDED |

Historical verdicts are not upgraded by the integration:
- original upstream T3 / T8 reference tests FAIL;
- U / G absolute quality UNQUALIFIED, T QUALIFIED;
- TCK subsystem budget NOT_MET;
- quality-performance PARTIAL_PRACTICAL_GAIN;
- ECRO incremental utility INCONCLUSIVE.

## 8. Retained limitations (not removed by integration)

1. **SSS geometry-edit first frame.** About 1.2 s: the frozen programs re-record because Main's tracer bakes the sphere centre. This is native work (WL117 (Denoise_Reconstructor)).
2. **`gen117` recompile limit.** It raises `FailOnRecompileLimitHit` at about the 8th distinct geometry state in one process. An integrated dynamic session would hit it.
3. **Descriptor-acquisition cost.**
   - LR3 edir: 1.3 ms at 640 × 360 and 4.8 ms at 1280 × 720 in Dr.Jit, plus 0.9–4.8 ms of torch post-processing; R1 adds ≤ 0.17 ms.
   - T / U subsystem cost is 1.55 (SSS) and 1.78 (LR3) against the 1.15 engineering criterion.
4. **ECRO-native R1 on the coarse LR3 table.** It adds nothing over generic light in HIGH (WL116 (Denoise_Reconstructor)); the ECRO-specific incremental utility is INCONCLUSIVE.
5. **TCK quality-performance budget.** COST_BUDGET NOT_MET; QUALITY_PERFORMANCE PARTIAL_PRACTICAL_GAIN.
6. **U / G absolute quality.** UNQUALIFIED: silhouette and material-boundary limits, pre-existing.

Also retained:
- Main's `test117_lr3` T3 / T8 reference failures (inherited);
- LR3 is static only;
- the SSS public RAW path costs about 0.1 ms above Main's raw-buffer frame at 512², 1 spp (§6.3);
- the owner-accepted adapter residuals (§6.2 N6);
- the qualified scope is the Main-host stack only. LabServer69 (torch 2.3.1 / Mitsuba 3.8.0) is not qualified and would likely not import the Triton kernels;
- the adapters duplicate Main's frame statements, so a change to `ecro_rt117` frame or state code must re-run the integrated RAW-equivalence regression.

## 9. Reproducibility

- **Commits.**
  - Source: `Denoise_Reconstructor` `18d94c94` (tested) / `ececcadd` (head, preserved).
  - Target before integration: `be08e0bd`.
  - Integration: `39e71ef9` (import), `aa26f5c6` (V), then this documentation / evidence commit.
- **Commands (Mac → Main host).**
  - Deploy: `experiments/ecro_recon_xri/main/deploy_xri.sh be08e0bd aa26f5c6 18d94c94`.
  - Run: `powershell -File C:\Projects\recon_xri\launch.ps1 -Cmd C:\Projects\recon_xri\job_xri.cmd`. The chain writes `C:\Projects\recon_xri\xri.status`, one log per run, outputs under `C:\Projects\recon_xri\out\<run>`, and `out\analysis\{analysis,verdict}_xri.json`.
  - Figure: `experiments/ecro_recon_xri/evidence/figs_xri.py`.
  - Post hoc N2: `posthoc_n2_xri.py --eval evaluation/118A`.
- **Environment.**
  - `C:\Users\dna10\rest_rt117_venv`: Python 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21, numpy 1.26.4. Its site-packages also hold Mitsuba 3.5.1 / Dr.Jit 0.4.6, which are never selected.
  - Mitsuba 3.9.1 / Dr.Jit 1.5.0 via `RT117_MI_DIR` / `DYN101_MI_DIR`, guarded by `rt101.py`.
  - RTX 5080, driver 610.88.
- **Artifacts.**
  - Checkpoint store: `C:\Projects\restgi_artifacts\ecro_recon_xri\store`, 60 entries. A second R3C copy is on the Mac.
  - Focused-test inputs: `…\ecro_recon_xri\inputs`, 12 files.
  - Raw evidence: `C:\Projects\recon_xri\out`, 71 files, sha256 in the reviewer package.
- **Historical reproduction** of the Denoising Track (WL105–WL117 (Denoise_Reconstructor)) needs:
  - that branch at pinned commits;
  - its environments: the 8dna26 venv in `C:\Projects\ReST-GI\external`, `C:\Projects\recon111\pylib` and the TransGI venv;
  - its result folders `C:\Projects\rep11x`.

  All were present on 2026-12-05.
- **Rollback.** `git revert` the XRI commits. The change set is additive, and Main's runtime is untouched. Alternatively keep RAW, the default: nothing reconstruction-related runs or loads.

## 10. Interpretation and closure

- **Is the integrated Main a valid baseline for joint ECRO / reconstruction development?** Within the qualified scope, yes:
  - the native transport path is untouched and reproduces Main's own results;
  - the integrated reconstruction reproduces the qualified WL117 pipeline bitwise on identical inputs;
  - the activation, cache and resource contracts hold through the public interface.

  The integrated RAW path adds no material overhead to what was qualified. The scope is the Main-host stack, the SSS CAR1 and static LR3 VDEN F_10202 snapshots, and RAW / U / G / T.
- **Does any independent Denoising Track work remain technically necessary?** No, not for the integrated components. Historical reproduction stays on `Denoise_Reconstructor`.
- **Not decided here:**
  - production adoption;
  - the final reconstruction architecture;
  - the final spp;
  - the ECRO-specific contribution;
  - dynamic-scene performance;
  - frame-budget qualification;
  - external-baseline superiority.
- **EXPERIMENTAL_MAIN_INTEGRATION: COMPLETED.**
  - The frozen push gate was false only through the N2 analysis defect (§7). The owner accepted the labelled correction (§1), under which every push-gate check holds.
  - The integration was pushed to `ecro_lr3_adapter` as a fast-forward of `be08e0bd`.
  - Push gate: V `aa26f5c6` is the validated code commit. The documentation and evidence commit changes only `docs/`, `evaluation/118A/` and `experiments/ecro_recon_xri/evidence/` (protocol `validated_vs_pushed` rule).
- **Owner decisions left open (not prioritised):**
  - whether to import the Denoising-only governance documents (Contribution Approval Gate, SSS-gate text), which this record cites by branch only;
  - which branch future reconstruction work uses;
  - the six limitations of §8.

