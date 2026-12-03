# WL116 (Denoise_Reconstructor): ECRO-aware transport correspondence and boundary reconstruction — reviewer artifacts

- **Worklog:** [docs/worklogs/116_WORKLOG_ECRO_TRANSPORT_CORRESPONDENCE_AND_BOUNDARY_RECONSTRUCTION.md](../../docs/worklogs/116_WORKLOG_ECRO_TRANSPORT_CORRESPONDENCE_AND_BOUNDARY_RECONSTRUCTION.md)
- **Protocol:** `experiments/ecro_rep116/protocol/rep116.json`, frozen in `a6d8b441` before final training and evidence. sha256 `52b9b727…eae3`.
- **Cite as** "WL116 (Denoise_Reconstructor)". Main's (`ecro_lr3_adapter`) WL116 is unrelated.
- **Host:** Main workstation RTX 5080 16 GB (Windows 11).
  - SSS: Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.8.0+cu128.
  - LR3: the TransGI venv (Mitsuba 3.6.4).
- **Interface contract** (descriptors, field, relation, verified properties, cost): [contract116.md](contract116.md).

## Arms

All arms are WL115's U (SCF-9 + material CT-AK) with the transport-compatibility kernel modulation (TCK); only the relations differ:
- **G** = U + generic direct irradiance (edir);
- **T** = G + ECRO readout R1;
- **D** = G + R1 with deranged correspondence.

There are 6 paired training realizations per arm, with U_k's seed and initial weights. SSS (CAR1) and LR3 are trained separately.

## Verdicts (frozen mapping, after the pre-declared reference escalation)

| question | disposition |
|---|---|
| INFORMATION_UTILITY | **INCONCLUSIVE**. T / D transport_boundary HIGH MSE: SSS 0.969 [0.924, 1.017], LR3 0.992 [0.966, 1.019] |
| TRANSPORT_CORRESPONDENCE_MECHANISM | **SUPPORTED**. T / U transport_boundary MSE 0.817 [0.789, 0.847] |
| ECRO_INCREMENTAL_UTILITY | **INCONCLUSIVE**. T / G TB HIGH 0.941 [0.913, 0.970] and TOTAL 0.957 [0.913, 1.003] pass, but T / D HIGH does not |
| QUALITY_PRESERVATION | **SUPPORTED**. T / U primary RMSE 0.865 [0.840, 0.890]; contract C 6 / 6 for T |
| PRACTICAL_SCENE_UTILITY | **SUPPORTED**. LR3 T / U primary RMSE 0.929 [0.896, 0.962], TB MSE 0.922 [0.877, 0.969] |
| QUALITY_PERFORMANCE | **QUALITY_GAIN_COST_UNQUALIFIED**. Subsystem T / U 3.14 (SSS), 3.08 (LR3) against a 1.15 limit |
| MAIN_INTEGRATION_CANDIDACY | **INCONCLUSIVE** (by the mapping). This is not merge authorisation |

- Values are paired GMs over 6 realizations with 95 % t intervals, at 4 spp.
- Decision views: SSS sealed116 Y00–Y13 (14 / 14 qualified); LR3 final116 (10 / 12; LG00 and LG03 excluded).
- `analysis__*_pre_escalation.json` keep the first analysis (SSS 10 / 14, LR3 5 / 12 qualified). Its verdicts are identical except PRACTICAL_SCENE_UTILITY, which was INCONCLUSIVE.

## Contents

**Analysis and verdicts**
- `analysis__analysis.json`: every input of the frozen mapping:
  - reference qualification;
  - paired U / G / T / D comparisons per ROI, component and spp;
  - equal-spp tables;
  - texture vs U and M-fixed;
  - contract C and attribution;
  - signed bias;
  - continuity sets, edits, CAR2, LR3;
  - cost.
- `analysis__verdict.json`: the verdicts above.
- `analysis__decomp.json`: the descriptive post-analysis, not part of the mapping. Bias² / variance ratios per region and the learned β per relation, pass and component.
- `tables.md`: all paired tables with per-realization values.

**Stage B–E**
- `stageB__stageB_{sss,lr3}_summary.json`: boundary discrimination on development views (AUC, incremental logistic, kernel leakage, seam classes).
- `stageD__contract_{sss,lr3}.json` and `stageD__train_contract_check.json`: extraction and correctness tests, plus the initial-weight / first-loss identity with WL115 U_k.
- `stageE__devan_sss_eval_dev_c1.json` (first candidate T1 / G1 / D1) and `stageE__devan_sss_eval_dev2.json` (refined arms): development-view results, realization 0.

**Data, training and timing**
- `data__x_manifest_{sss,lr3}.json`: descriptor-field data hashes.
- `views__*.json`: decision and continuity view definitions.
- `training__models__*_log.json`: the 36 final runs. Each log has the seed, descriptors, parameter count, losses, β, weights sha256 and protocol sha256.
- `training__models_dev__*_log.json`: the Stage E development runs.
- `timing__timing_{sss,lr3}.json`: component medians, ratios, equality checks and exclusivity records.
- `gpu_watch_final_chain.txt` and `gpu_watch_escalation.txt`: 5-min and 2-min samples of GPU memory and power. They document the disclosed VRAM overrun (14.7–15.4 GB) while the two evaluations ran in parallel.
- `evidence_sha256.json`: sha256 of all 578 evidence files on Main. All were re-verified after the copy to the Mac.

**Figures** (descriptive; realization 0 unless the file says otherwise)
- `per_realization_{sss,lr3}.png`: paired ratios per realization with the GM and t interval.
- `maps_{sss,lr3}_<view>.png`: reference, 4-spp input, each arm's 8-frame mean, bias and std. The transport_boundary mask, μ of log R1, and the relation maps at the d = 2 tap. LG00 and LG03 are excluded decision views, shown descriptively.
- `kernels_*.png`: the composed LOW / HIGH kernels of U and T at four transport-boundary pixels (exact Jacobian).
- `beta_*.png`: T's learned β maps.
- `seams_vs_transport.png`: CAR cell seams against true E2 + HIGH changes and against R1 steps.
- `stageB_auc_{sss,lr3}.png`, `stageE_development.png`, `runtime_breakdown.png`.

`manifest116.json` lists every file here with its sha256 and its source path.
