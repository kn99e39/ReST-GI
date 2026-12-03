# WL115 (Denoise_Reconstructor): scene-independent reconstruction contract and practical-scene validation — reviewer artifacts

- **Worklog:** [docs/worklogs/115_WORKLOG_SCENE_INDEPENDENT_RECONSTRUCTION_CONTRACT_AND_PRACTICAL_SCENE_VALIDATION.md](../../docs/worklogs/115_WORKLOG_SCENE_INDEPENDENT_RECONSTRUCTION_CONTRACT_AND_PRACTICAL_SCENE_VALIDATION.md)
- **Protocol:** `experiments/ecro_rep115/protocol/rep115.json`, frozen at `029e58aa` before final training and evidence.
- **Cite as** "WL115 (Denoise_Reconstructor)". Main's (`ecro_lr3_adapter`) WL115 is unrelated.
- **Host:** Main workstation RTX 5080 16 GB (Windows 11, driver 610.88).
  - SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.8.0+cu128 / triton-windows 3.4.0.
  - LR3: the TransGI venv (Mitsuba 3.6.4).
- **Input schema and SCF-9 definition:** [schema.md](schema.md).

## Verdicts (frozen mapping, after the pre-declared precision escalation)

| question | disposition |
|---|---|
| INPUT_CONTRACT | **QUALIFIED**. SCF-9 is bitwise invariant to relabeling and to the number of scene surfaces (synthetic, SSS, LR3). |
| CONTROLLED_FIXTURE_PRESERVATION | **INCONCLUSIVE**. U / M-fixed primary RMSE is 0.957 [0.921, 0.993] (6 paired realizations, 13 / 14 views), so U is better. Texture boundary is 1.030 [0.956, 1.109], with its upper bound above the 1.10 limit. |
| COST | **PRESERVED**. Camera-changing subsystem U / M is 0.944 [0.936, 0.949]. |
| ABSOLUTE_QUALITY | **QUALIFIED**, with a thin margin. Contract C holds in 6 / 6 U realizations; the largest material-boundary bias is 0.98 %. Before escalation (10 views) it was UNQUALIFIED at 1.16 %. |
| PRACTICAL_SCENE_PORTABILITY | **QUALIFIED**. LR3 execution identity holds. LR3-trained U / raw at 4 spp gives RMSE 0.077 [0.076, 0.078]. |
| ZERO_SHOT_GENERALIZATION | **NOT_SUPPORTED**. SSS-trained U on LR3 against LR3-trained U gives RMSE 1.99 [1.92, 2.07]. |
| MAIN_INTEGRATION_READINESS | **INCONCLUSIVE**. It follows from the preservation verdict. It is not merge authorisation. |

`analysis__*_pre_escalation.json` keeps the first analysis (SSS 10 / 14 and LR3 7 / 12 qualified views).

## Contents

**Stage A and Stage C**
- `stageA__audit_usage.json`: what the frozen WL114 M does with its shape slots (relabeling, swap, collapse) on 11 development views.
- `stageA__synthetic_cases.json`: discriminating synthetic cases, WL114 slots against SCF-9.
- `stageC__synthetic_contract.json`: permutation invariance up to 5,000 surfaces, fused kernel = reference.
- `stageC__contract_sss.json`: adapter equivalence, U-path properties, relabeling, camera and geometry cycling.
- `stageC__contract_lr3.json`: LR3 identity, native equivalence, relabeling, object count, material evaluation.
- `stageC__train_contract_check.json`: U_k and M_k have the same initial weights and first loss as WL114 M_k.
- `stageC__cost_gate.json`: pre-training cost futility gate.

**Data and training**
- `data__data115_manifest.json` and `lr3__data_manifest.json`: SCF-9 guide data and LR3 training data hashes.
- `lr3__table_manifest.json`: the F_10202 table regenerated against WL114C's stored table.
- `training__*_log.json`: every final run (U, U_LR3, R3U_LR3; 6 each). Each log has the seed, initial / final weight hash, loss curve and logged-only validation. Wall times are affected by the disclosed VRAM oversubscription, so they are not cost evidence.

**Analysis and timing**
- `analysis__analysis.json`: every input of the frozen mapping:
  - qualification;
  - paired U / M per ROI and spp;
  - other fixture sets;
  - contract C and routes;
  - accounting;
  - LR3 (zero-shot, LR3-trained, R3U, secondary resolutions, bias, accounting, usefulness).
- `analysis__verdict.json`: the verdicts above.
- `timing__timing.json`: fixture static / moving / edit blocks and the component breakdown.
- `timing__timing_lr3.json`: LR3 components at 640 × 360, 512² and 1280 × 720. All blocks are clean exclusive blocks.
- `gpu_trace.csv` and `gpu_trace_summary.json`: NVML trace taken every 10 s. During timing, memory stayed at most 6.6 GB (fixture) and 8.2 GB (LR3).
- `tables.md`: verdicts, GM relative RMSE tables, U / M per ROI, LR3 tables and comparisons.

**Figures**
- `wl114_identity_dependence.png`: Stage A, WL114 M's error under relabeling, swap and collapse.
- `guides_scf9.png`: the computed SCF-9 channels, next to WL114's shape coverage.
- `preservation_per_realization.png`: U / M per training realization (primary and important ROIs) with the t interval.
- `frontier.png`: quality against spp and against static latency (fixture), and the LR3 spp curves.
- `runtime_breakdown.png`: guide pass, SCF-9, reconstruction and native frame, for the fixture and LR3.
- `scf_cost_vs_complexity.png`: SCF-9 kernel time against the fraction of footprints with more than 2 surfaces.
- `regional_accounting.png`: disjoint-class shares of the squared error.
- `maps_CAR1_<view>_spp<k>.png` and `maps_LR3_<view>_spp4.png`: reference, input, reconstructed frame and bias / std maps, identically exposed.
  - Fixture arms: R0 / R3C / M / U. LR3 arms: R0 / ZS / UL / R3U.
- `lr3_crops.png`: LR3 texture / boundary crops (reference, R0, ZS, UL, R3U). Each crop is chosen from the guide's albedo-gradient energy.

**Provenance**
- `evidence_sha256.json`: sha256 of every evidence file on Main (`C:\Projects\rep115\repo\results\ecro_rep115`, 894 files).
- `manifest115.json`: hashes of this folder.

## Provenance

| item | identity |
|---|---|
| transport | SSS: CAR1 / CAR2 (`ecro_lr3_adapter` `57251d1a`, sync `b94c52d3`). LR3: VDEN F_10202 `3efd1573…` (frozen) |
| code | `029e58aa` (freeze), `1351f220` (jobs, figures, package), `329f8a5d` (chains), `040dae59` (escalation), `af5a135a` (LF10 escalation fix) |
| views | `experiments/ecro_rep115/views/sss115.json`, `lr3_115.json` |
| seeds | 115xxxxxx families; training U 114900001+k (= WL114 M_k), U_LR3 115900001+k, R3U_LR3 115910001+k; splitmix64 launch rule |
| commands | `main/deploy115.sh`, `main/job_*.cmd`, `figs_r115.py C:\Projects\rep115\figs115`, `package_r115.py` |
