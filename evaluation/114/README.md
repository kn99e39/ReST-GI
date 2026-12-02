# WL114 (Denoise_Reconstructor): current ECRO reconstruction baseline — reviewer artifacts

- **Worklog:** [docs/worklogs/114_WORKLOG_CURRENT_ECRO_RECONSTRUCTION_BASELINE_AND_BOTTLENECK_ATTRIBUTION.md](../../docs/worklogs/114_WORKLOG_CURRENT_ECRO_RECONSTRUCTION_BASELINE_AND_BOTTLENECK_ATTRIBUTION.md)
- **Protocol:** `experiments/ecro_rep114/protocol/rep114.json`, frozen in `4fd05e68` before final training and evidence.
- **Cite as** "WL114 (Denoise_Reconstructor)". Main's (`ecro_lr3_adapter`) WL114 is unrelated.
- **Host:** Main workstation RTX 5080 (Windows 11, driver 610.88); Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.8.0+cu128 / triton-windows 3.4.0.

## Verdicts (frozen mapping, after the pre-declared precision escalation)

| question | disposition |
|---|---|
| BASELINE | **QUALIFIED**. The strongest conventional reconstructor on the current ECRO-CAR is **R3C** (R3 architecture retrained on the current renderer). 14 / 14 sealed views qualify. |
| MATERIAL_INFORMATION | **SUPPORTED**. M / A primary debiased MSE at 4 spp is 0.884 [0.811, 0.964] over 6 paired training realizations. Texture boundaries: 0.473 [0.432, 0.517]. |
| QUALITY_PERFORMANCE | **FRONTIER_GAIN_BUT_QUALITY_UNQUALIFIED**. M passes route A (6 spp: RMSE 0.944× R3C@4, E2E 0.81×) and route B (12 spp at 0.94× cost: RMSE 0.79×). Absolute contract C fails: signed bias above 1 % in 3 of 6 M realizations (silhouette / material boundary). |
| REPRESENTATION_COUPLING_OPPORTUNITY | **NO_ACTIONABLE_EVIDENCE**. In GI-only (shadow) pixels the CAR1 primary-vertex GI readout is 4.5× less accurate than R3C's output. Shadow pixels carry 11 % of R3C's error and HIGH 10 %. |

`analysis__verdict_pre_escalation.json` keeps the first analysis (12 / 14 sealed qualified). The verdicts are identical.

## Contents

**Admission and diagnostics**
- `stageA__*.json`: Stage A admission (8 / 8 pass). Notable results:
  - tables are bitwise equal to the stored WL115 tables;
  - the CT-AK and WL113 operator support is 29 × 29 (WL113's stated 17 × 17 is corrected).
- `stageB__digest.json`: Stage B development diagnostics. These are descriptive only:
  - native variance structure;
  - fixed-operator material witness;
  - texture-edge visibility;
  - T_ECRO vs T_PHYSICAL.
- `inputs_phys__phys_manifest.json`: physical-reference sources and camera identity (shape-id agreement ≥ 0.9995 on 34 views).

**Training**
- `data__data_manifest.json`: training data hashes.
- `training__*_log.json`: every final training run, with:
  - seed and initial-weight hash (A_k and M_k are identical);
  - weight hash and loss curve;
  - logged-only validation.

**Analysis**
- `analysis__analysis.json`: all frozen-mapping inputs, covering:
  - qualification;
  - training-level M / A per ROI and spp;
  - cross-architecture Welch comparisons;
  - routes and contract C;
  - disjoint accounting;
  - coupling witness;
  - edited states, CAR2 transfer, physical attribution.
- `analysis__repr_vs_recon.json`: post hoc, descriptive. Representation error (T_ECRO vs T_PHYSICAL) against R3C's 4-spp reconstruction error, per ROI and view.
- `timing__timing.json`: RTX 5080 timing. Static / moving / edit blocks are all clean exclusive blocks. Includes the component breakdown and memory.
- `tables.md`: GM relative RMSE tables per set and arm; material table; latency tables; Stage B digest.

**Figures**
- `frontier.png`: quality against spp and against static E2E latency.
- `material_per_realization.png`: M / A per training realization (primary, texture boundary) with the t interval.
- `regional_accounting.png`: disjoint-class shares of the debiased squared error (TOTAL / LOW / HIGH; R0, R3C, A, M; realization 0).
- `maps_CAR1_<view>_spp<k>.png`: T_ECRO, input, one reconstructed frame, expectation-bias map and std map for R0 / R3C_r0 / A_r0 / M_r0, all identically exposed. Views:
  - sealed S00 / S04 / S08 / S12;
  - historical F0 V0;
  - geometry edit E_geo1 and light edit E_lgt1;
  - S00 at 1 spp.
- `material_guides.png`: the material descriptor actually computed (reflectance, sub-pixel std), the existing shape-id guide and the disjoint classes.

**Provenance**
- `evidence_sha256.json`: sha256 of every evidence file on Main (`C:\Projects\rep114\repo\results\ecro_rep114`, 751 files).
- `manifest114.json`: hashes of this folder.

## Provenance

| item | identity |
|---|---|
| transport | CAR1 `816f5c5d…`, CAR2 `9f5d35da…` (ecro_lr3_adapter `57251d1a`, sync `b94c52d3`) |
| code | `4fd05e68` (freeze), `f2fecc74` (execution fix 1), `4c427cf7` (escalation), `0acdd95b` (post hoc attribution), `b0b9d63a` (package) |
| views | `experiments/ecro_rep114/views/views114.json` |
| seeds | families 1141xxxxx–1148xxxxx; training 114900001–6 (A / M), 114910001–6 (R3C); splitmix64 launch rule |
| commands | `main/deploy114.sh`, `main/job_*.cmd` / `.ps1`, `figs_r114.py C:\Projects\rep114\figs114` |
