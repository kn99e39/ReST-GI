# ecro_recon_xri: experimental frame reconstruction on Main (record WL118A)

**Status.** Optional experimental infrastructure. It came from the Denoising Track (branch `Denoise_Reconstructor`) under the owner's "Experimental Main Integration" brief of 2026-12-04.
- It is **not adopted**.
- RAW, the native frame, is the default.
- U, G and T are opt-in experimental modes. None of them is the final ReST-GI reconstructor.
- Production adoption is not decided.

The integration record is [docs/worklogs/118A_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md](../../docs/worklogs/118A_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md). The design contract is in [docs/Architecture.md](../../docs/Architecture.md) §10.
The record was filed as XRI and renumbered WL118A (owner decision, 2026-12-07). The package keeps its code name; "XRI" in its files means WL118A.

## What is here

- **Qualified code.** It was copied byte-identical (git blob equal) from `Denoise_Reconstructor` @ `18d94c94`, the WL117 Amendment tested deployment, to the same paths. Each file's blob, role and import chain is in [integration/manifest_xri.json](integration/manifest_xri.json). Directories:
  - `ecro_rep117`: pipeline and current-runtime adapters;
  - `ecro_rep116a`, `ecro_rep116`: TCK, WL116A fused operator, descriptor statements;
  - `ecro_rep115`, `ecro_rep114`, `ecro_recon111`, `ecro_recon111a`: SCF-9, CT-AK, kernels;
  - `ecro_rep113`, `ecro_denoise105`: shared helpers.

  Rule: the static import closure of the pipeline, its focused tests and the replay harness, plus the data files they read. Do not edit these files in place; a change re-opens their qualification.
- **This package.**
  - `recon_xri.py`: the public interface and the activation policy (glue only).
  - `checkpoints/recon_checkpoints_xri.json`: the checkpoint manifest.
  - `integration/`: the change-set manifest.
  - `protocol/xri_validation.json`: the frozen validation protocol.
  - `validation/`: focused checks.
  - `main/`: Main-host wrappers.
  - `tools/`: helper scripts.
- **Main's native runtime.** `experiments/ecro_rt117` and its dependency trees are unchanged. The adapters wrap Main's own objects; they never modify them.

## Using it

```python
import sys; sys.path.insert(0, "experiments/ecro_recon_xri")
import recon_xri as XR                                  # imports no Mitsuba; the adapter import selects Main's Mitsuba 3.9.1 build

rt = XR.open_renderer("lr3", res=(640, 360))            # or: rt = XR.open_renderer("sss"); rt.set_state(geometry, light)
pl = XR.ReconPipeline(rt)                               # mode RAW: the native frame, nothing else is created or read
low, high = pl.render(cam, 1, XR.main_launch_state(seed))
total = low + high                                      # TOTAL is composed by the caller

pl.set_mode("T", k=0)                                   # opt-in; CPU-only validation (manifest role, sha256, transport binding)
low, high = pl.render(cam, 4, XR.main_launch_state(seed))   # first call: lazy checkpoint load + CUDA-graph capture
pl.set_mode("RAW"); pl.release()                        # switch off and free every reconstruction resource
```

- `cam` is a camera record: `origin`, `target`, `up`, `fov_deg`.
- `render(cam, spp, sd)` takes the PCG launch state `sd`. Main's native API uses `seed * 1000003`; `main_launch_state(seed)` applies the same rule.
- **Ordinary pipeline (`ReconPipeline`).**
  - Modes: RAW, U, G, T.
  - At most one (mode, realization) is resident. Switching evicts every other checkpoint, graph and guide slot.
  - Non-RAW outputs are the CUDA graph's static buffers. They stay valid until the next `render()` in that mode; clone them to keep them.
- **Research tooling only (`ResearchPipeline`).** Adds:
  - D, the deranged-R1 semantic control;
  - paired `reconstruct()`;
  - multi-residency.
- **Supported state changes while a pipeline is attached:**
  - SSS: `set_state` and `set_light`;
  - LR3: `update("source" | "full")`;
  - `set_renderer` (scene-checked).

  These bump the revisions that key the guide and descriptor cache.
- **Unsupported (they bypass the revisions):**
  - Main's own lifecycle ops (`rt117_lr3` `op_*`, direct `apply_graph`);
  - SSS `State.set_light`;
  - LR3 scene-emitter edits.

## Checkpoints

The binaries stay outside git.

- **Manifest.** `checkpoints/recon_checkpoints_xri.json` lists 60 entries. Each has sha256, size, parameter count, role, transport binding, training provenance (`Denoise_Reconstructor@<commit>:<path>`) and known copies.
  - Roles: `experimental_mode` (U, G, T), `research_control_only` (D) and `research_replay_anchor` (R3C, R3U).
- **Store.** Set `RESTGI_RECON_STORE`; the default is `<repo>/results/ecro_recon_xri/store`. On the Main host the store is `C:\Projects\restgi_artifacts\ecro_recon_xri\store`, copied and verified 2026-12-05.
  - Its layout mirrors the Denoising output folders, so research tools also resolve through `REP115_OUT` / `REP116_OUT` / `REP114_OUT = <store>\ecro_rep11x`.
- **Bindings.** The checkpoints are per scene and bound to their native snapshot: SSS CAR1, LR3 VDEN F_10202.
  - CAR2 is refused; it was a WL115 transfer control only.
  - Any change to the native checkpoints, table layout, estimator or guide semantics needs re-qualification.

## Environment (qualified scope)

- **Host.** The Main host RTX 5080, driver 610.88.
- **Python environment.** `C:\Users\dna10\rest_rt117_venv`: Python 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21, numpy 1.26.4.
- **Mitsuba build.** Mitsuba 3.9.1 / Dr.Jit 1.5.0 from `RT117_MI_DIR` = `DYN101_MI_DIR` = `C:\Projects\ReST-GI\external\mi39_dyn101`, guarded by `rt101.py`. The venv's own site-packages hold an older Mitsuba 3.5.1, which must not be selected.
- **Not qualified elsewhere.** The integrated pipeline is not qualified on other hosts or stacks, for example LabServer69 with torch 2.3.1 / Mitsuba 3.8.0. Main's native `ecro_rt117` RAW does not depend on this package.

## Known residuals and limitations (not removed by integration)

**Residuals of the qualified adapters.** The owner accepted these (2026-12-05) on condition that they are documented, not edited away:
- A pipeline RAW session imports the reconstruction modules and Triton.
- LR3 `Runtime.__init__` allocates the D permutation `perm`: int32 × 8,051 patches, about 32 KB.
- The SSS state context carries `ALBF` (24 floats), which Main's frame program also receives as a frozen input.
- `release()` does not free these.

**Inherited limitations.** Measured values are in the record:
- SSS geometry-edit first-frame re-recording.
- `gen117`'s recompile limit after about 8 distinct geometry states per process.
- Descriptor-acquisition cost, especially LR3 edir.
- The limited incremental utility of ECRO-native R1 on the coarse LR3 table.
- The TCK quality-performance budget failure.
- Pre-existing U/G absolute-quality limits.
- LR3 is static only.
- Main's own `test117_lr3` T3 / T8 reference failures.

## Validation

[protocol/xri_validation.json](protocol/xri_validation.json) was frozen with the code commit, before any evidence run.

To run it:
1. From this checkout on the Mac, run `main/deploy_xri.sh <pre-integration> <integration> 18d94c94`.
2. On the Main host, run `C:\Projects\recon_xri\job_xri.cmd` (detached through `launch.ps1`).
3. `validation/analyze_xri.py` writes `analysis_xri.json` and `verdict_xri.json`.

Reviewer-facing results are in `evaluation/118A/`.
