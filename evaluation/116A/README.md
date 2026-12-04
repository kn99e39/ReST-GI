# WL116A (Denoise_Reconstructor): TCK execution and information-acquisition optimization — reviewer artifacts

- **Worklog:** [docs/worklogs/116A_WORKLOG_TCK_EXECUTION_AND_ACQUISITION_OPTIMIZATION.md](../../docs/worklogs/116A_WORKLOG_TCK_EXECUTION_AND_ACQUISITION_OPTIMIZATION.md)
- **Parent:** WL116 (Denoise_Reconstructor), [evaluation/116](../116/README.md). Its protocol (`a6d8b441`, sha256 `52b9b727…eae3`), checkpoints and verdicts are frozen inputs.
- **Protocol:** `experiments/ecro_rep116a/protocol/rep116a.json`.
  - Frozen in `f3241155` before Stage B / C evidence and final timing: sha256 `ebce621a…ae16`.
  - Amendment D1, appended in `96f49389`: `9bec7a07…74a0`.
  - Amendment D2, appended in `c2dc2155`: final file `cd4f5934…2535`.
- **Cite as** "WL116A (Denoise_Reconstructor)". Main's (`ecro_lr3_adapter`) numbering is unrelated.
- **Host:** Main workstation, RTX 5080 16 GB (Windows 11), driver 610.88.
  - SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6.
  - LR3: Mitsuba 3.6.4 / Dr.Jit 1.0.5.
  - torch 2.8.0+cu128, triton-windows 3.4.0.
  - Profiling: Nsight Systems 2026.1.3 with GPU-metrics sampling at 20 kHz. Nsight Compute 2026.2 could not launch a profiled process on this host.
- **Implementation contracts:** [execution_contract116A.md](execution_contract116A.md).

## Verdicts (frozen mapping)

| question | disposition | scope |
|---|---|---|
| EXACT_EXECUTION | **QUALIFIED** | Bitwise identical to WL116 on 96 synthetic cases and 16,992 real reconstructions (18 checkpoints). Reconstruction 8.24 → 2.17 ms (SSS), 6.85 → 1.89 ms (LR3 640 × 360), 46.2 → 8.79 ms (1280 × 720) |
| EXACT_ACQUISITION | **NO_MATERIAL_GAIN** | Fields bitwise identical. The TCK-added acquisition cost falls by 31 % (SSS) and 33 % (1280 × 720), but by 19.7 % on LR3 640 × 360, below the frozen 20 % |
| APPROXIMATE_ACQUISITION | **NOT_EVALUATED** | Stage D stopped at its gate: no probed cheaper contract kept the information on development views (amendments D1 / D2) |
| QUALITY_PRESERVATION | **SUPPORTED** | Exact generations reproduce WL116's outputs bitwise, so WL116's quality results stand unchanged |
| COST_BUDGET | **NOT_MET** | Subsystem / U: SSS 1.59, LR3 640 × 360 1.87, 1280 × 720 1.99. Budget 1.15 |
| QUALITY_PERFORMANCE | **QUALITY_GAIN_COST_UNQUALIFIED** | Neither frontier route holds on SSS or LR3 |
| MAIN_INTEGRATION_CANDIDACY | **NOT_READY** | The budget is not met on SSS. WL116's ECRO_INCREMENTAL_UTILITY stays INCONCLUSIVE |

## Contents

**Analysis**
- `analysis__analysis.json`: every input of the mapping (Stage A–D summaries, cost blocks with bootstrap intervals, frontier points and routes, budget).
- `analysis__verdict.json`: the verdicts above.
- `tables.md`: cost tables and frontier rows.

**Stage A: baseline recovery and attribution**
- `stageA__auth_*.json`: protocol and checkpoint sha256, and replay of sealed decision items against WL116's stored metrics. SSS was run three times for cross-process repeatability.
- `wl116_replay__timing__*.json`: WL116's own timing script, unchanged, rerun today.
- `stageA__stages_{sss,lr3}.json`: WL116 statements timed uninstrumented, plus per-phase attribution. The attribution has host wall, CUDA-event spans and Dr.Jit kernel history; the instrumented statements are checked bitwise against the originals.
- `stageA__nsys_*.json`: Nsight Systems attribution: device busy time per phase (per-instance medians), kernels, and DRAM read / write, SM issue and warps in flight from the GPU-metrics samples.
- `stageA__stages_*_stageB.json`: the same workload with the exact-execution operator added.

**Stage B: exact execution**
- `stageB__equiv_synthetic.json`: 96 stress cases.
- `stageB__replay_{sss,lr3}.json`: every WL116 decision item.
- `stageB_dev__devkern_*.json`:
  - the first realization (strided channels_last reads) against the corrected one (tiled transpose);
  - the PyTorch layout conversion;
  - block sizes 128 / 512, reported, not tuned.
- `stageB__nsys_B_recwork_*.json`: device phases of U, T historical and T exact execution at four resolutions.

**Stage C: exact acquisition**
- `stageC__acq_equiv_*.json`: bitwise guide / descriptor equivalence, native-frame independence, field timing, first call.

**Final timing**
- `timing__timing_{sss,lr3}.json`, for every generation:
  - camera-changing subsystem, static parts and native frames at 1 / 2 / 4 / 6 / 8 spp;
  - SSS geometry and light edits;
  - graph device time, Dr.Jit device time, graph pools, VRAM, raw rounds.

**Stage D (development only)**
- `stageD__probe_{sss,lr3}.json`: sub4 and klight1 with the existing checkpoints.
- `stageD__probe_*_diag.json`: the feature / relation split.

**Figures**
- `cost_breakdown.png`: the subsystem per generation.
- `recon_phases_device.png`: reconstruction device phases.
- `resolution_scaling.png`: device ms per megapixel.
- `dram_utilization.png`: historical T by phase at 640 × 360 vs 1280 × 720.
- `execution_diagram.png`: the historical vs optimized kernel sequence.
- `frontier.png`: camera-changing E2E latency vs primary RMSE.
- `images_{sss,lr3}.png`: historical vs exact outputs (difference maps are exactly zero), and the Stage D development error maps.

**Provenance**
- `gpu_watch_*.txt`: 30-s samples of GPU memory, utilization, power and clocks for every chain.
- `evidence_sha256.json`: sha256 of the 54 evidence files under `results/ecro_rep116a` (re-verified after the copy to the Mac), and of the 20 nsys exports kept on Main at `C:\Projects\rep116a\nsys` (~1.2 GB).
- `manifest116A.json`: every file here with its sha256 and source path.

## Reading notes

- **Equivalence is bitwise.** Every exact-generation output equals the historical output computed in the same process on the same frame.
- **The WL116 stored metrics differ in places.** The SSS native frame itself does not repeat bitwise across processes: in Stage A, 2 of 3 runs had last-bit frame differences ≤ 6e-8. The replay therefore matches WL116's stored per-replicate metrics bitwise for 5,083 of 10,080 SSS records (max relative MSE difference 1.6e-5) and for all 6,912 LR3 records. This is native repeatability; it does not depend on the operator. The frozen protocol expected at most 1e-6 and understated it.
- **VRAM.** The unchanged WL116 timing script reached 14.1 GB for one 30-s sample at 1280 × 720, above the batch's ~12 GB budget. Its numbers match the two-group measurement, which stayed ≤ 9.4 GB. Every other step stayed ≤ 10.8 GB.
