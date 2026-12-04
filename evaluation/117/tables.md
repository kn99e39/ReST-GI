# WL117 tables

protocol sha256 3c7952385b8e39b62b90e327b0d16db0f45c32b844df200590a757e4147f8f8f

## Verdicts

- UPSTREAM_SYNCHRONIZATION: INCONCLUSIVE
- INFORMATION_CONTRACT: QUALIFIED
- INTEGRATED_EXECUTION: QUALIFIED
- NATIVE_TRANSPORT_PRESERVATION: INCONCLUSIVE
- TRANSFER (stage E, reported): TRANSFER_PRESERVED
- RECONSTRUCTION_UTILITY: {'U': 'SUPPORTED', 'G': 'SUPPORTED', 'T': 'SUPPORTED'}
- ABSOLUTE_QUALITY: {'U': 'UNQUALIFIED', 'G': 'UNQUALIFIED', 'T': 'QUALIFIED'}
- COST_BUDGET: NOT_MET
- QUALITY_PERFORMANCE: PARTIAL_PRACTICAL_GAIN
- EXPERIMENTAL_INTEGRATION_READINESS: INCONCLUSIVE
- PRODUCTION_ADOPTION: NOT_DECIDED_IN_THIS_BATCH

## Information-contract matrix (current vs historical runtime, worst case over replay cases)

| scene | field | class | worst mean rel | bitwise |
|---|---|---|---|---|
| sss | transport_table | EXACTLY_COMPATIBLE | 5.49e-07 | False |
| sss | native_LOW_HIGH_TOTAL | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 5.66e-07 | False |
| sss | SCF-9 | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 0.00e+00 | True |
| sss | material_guides | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 0.00e+00 | True |
| sss | geometry_guides | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 3.92e-07 | False |
| sss | edir_field | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 2.81e-06 | False |
| sss | R1_field | COMPATIBLE_BUT_DISTRIBUTION_SHIFTED | 1.27e-04 | False |
| sss | reconstruction_on_own_inputs_T | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 5.21e-06 | False |
| sss | reconstruction_on_own_inputs_U | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 5.72e-06 | False |
| sss | R1D_field | COMPATIBLE_BUT_DISTRIBUTION_SHIFTED | - | - |
| lr3 | transport_table | EXACTLY_COMPATIBLE | 3.93e-06 | False |
| lr3 | native_LOW_HIGH_TOTAL | COMPATIBLE_BUT_DISTRIBUTION_SHIFTED | 4.96e-04 | False |
| lr3 | SCF-9 | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 0.00e+00 | True |
| lr3 | material_guides | COMPATIBLE_BUT_DISTRIBUTION_SHIFTED | 3.34e-03 | False |
| lr3 | geometry_guides | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 4.58e-08 | False |
| lr3 | edir_field | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 7.29e-05 | False |
| lr3 | R1_field | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | 7.47e-06 | False |
| lr3 | reconstruction_on_own_inputs_T | COMPATIBLE_BUT_DISTRIBUTION_SHIFTED | 1.86e-04 | False |
| lr3 | reconstruction_on_own_inputs_U | COMPATIBLE_BUT_DISTRIBUTION_SHIFTED | 1.77e-04 | False |
| lr3 | R1D_field | SEMANTICALLY_COMPATIBLE_WITH_ADAPTER | - | - |

## Integration tests

- sss: camera_cycle_frame_A_vs_A2=PASS, camera_cycle_frame_B_vs_eagerB=PASS, camera_cycle_frame_A_differs_B=PASS, camera_cycle_guides_A_vs_A2_bitwise=PASS, camera_cycle_guides_B_vs_eagerB_bitwise=PASS, rng_frame_before_after_acquisition=PASS, E_lgt1_geometry_equals_F0=PASS, light_update_vs_full_regeneration_table=PASS, geometry_edit_table_changes=PASS, revisit_table=PASS, revisit_frame=PASS, raw_bypass_bitwise_vs_native_frame=PASS, raw_no_reconstruction_resources=PASS, mode_switch_sequence=PASS, cache_same_camera_same_revision_hit=PASS, cache_camera_change_miss=PASS, cache_cameraB_equals_eager=PASS, cache_light_change_U_hit_T_miss=PASS, cache_geometry_change_miss=PASS, release_empties=PASS
- lr3: camera_cycle_frame_A_vs_A2=PASS, camera_cycle_frame_B_vs_eagerB=PASS, camera_cycle_frame_A_differs_B=PASS, camera_cycle_guides_A_vs_A2_bitwise=PASS, camera_cycle_guides_B_vs_eagerB_bitwise=PASS, rng_frame_before_after_acquisition=PASS, raw_bypass_bitwise_vs_native_frame=PASS, raw_no_reconstruction_resources=PASS, mode_switch_sequence=PASS, cache_same_camera_hit=PASS, cache_camera_change_miss=PASS, cache_cameraB_equals_eager=PASS, source_update_table_vs_before=PASS, cache_transport_update_U_hit_T_miss=PASS, after_source_update_T_guides_equal_eager=PASS, after_full_recompute_D_guides_equal_eager=PASS, resolution_change_1280x720_graph_built=PASS, resolution_change_1280x720_graph_vs_eager_bitwise=PASS, resolution_return_640x360_no_new_graph=PASS, resolution_return_640x360_graph_vs_eager_bitwise=PASS, release_empties=PASS
- timing cache misses: {'sss_512x512': {'expected': 1620, 'observed': 1620, 'hits': 0, 'expected_alternating': 810, 'expected_motion': 810}, 'lr3_640x360': {'expected': 1620, 'observed': 1620, 'hits': 0, 'expected_alternating': 810, 'expected_motion': 810}, 'lr3_512x512': {'expected': 1620, 'observed': 1620, 'hits': 0, 'expected_alternating': 810, 'expected_motion': 810}, 'lr3_1280x720': {'expected': 1620, 'observed': 1620, 'hits': 0, 'expected_alternating': 810, 'expected_motion': 810}}

## RAW-mode overhead (integrated RAW vs Main's native frame program, same camera)

| point | native ms | integrated ms | ratio [95 %] | A/A ratio hi95 | status |
|---|---|---|---|---|---|
| sss_512x512_spp1 | 1.17 | 1.25 | 1.066 [1.053, 1.079] | 1.015 | PASS |
| sss_512x512_spp4 | 3.45 | 3.39 | 0.984 [0.975, 0.990] | 1.005 | PASS |
| sss_512x512_spp8 | 6.47 | 6.23 | 0.963 [0.960, 0.966] | 1.001 | PASS |
| lr3_640x360_spp1 | 0.73 | 0.73 | 0.999 [0.970, 1.029] | 1.056 | INCONCLUSIVE |
| lr3_640x360_spp4 | 1.30 | 1.29 | 0.996 [0.986, 1.006] | 1.008 | PASS |
| lr3_640x360_spp8 | 2.03 | 2.01 | 0.989 [0.984, 0.997] | 1.005 | PASS |
| lr3_512x512_spp1 | 0.77 | 0.76 | 0.977 [0.960, 1.010] | 1.014 | PASS |
| lr3_512x512_spp4 | 1.41 | 1.39 | 0.983 [0.973, 0.998] | 1.000 | PASS |
| lr3_512x512_spp8 | 2.23 | 2.21 | 0.994 [0.987, 0.998] | 1.001 | PASS |
| lr3_1280x720_spp1 | 1.30 | 1.33 | 1.024 [1.014, 1.035] | 1.010 | PASS |
| lr3_1280x720_spp4 | 3.50 | 3.50 | 0.999 [0.995, 1.004] | 0.999 | PASS |
| lr3_1280x720_spp8 | 6.38 | 6.41 | 1.004 [1.002, 1.006] | 1.003 | PASS |

## Checkpoint transfer (paired replay, WL116 seeds / references): TRANSFER_PRESERVED

- sss D|primary: 1.000 [1.000, 1.000]
- sss D|transport_boundary: 1.000 [1.000, 1.000]
- sss G|primary: 1.000 [1.000, 1.000]
- sss G|transport_boundary: 1.000 [1.000, 1.000]
- sss R0|primary: 1.000 [1.000, 1.000]
- sss R0|transport_boundary: 1.000 [1.000, 1.000]
- sss R3C|primary: 1.000 [1.000, 1.000]
- sss R3C|transport_boundary: 1.000 [1.000, 1.000]
- sss T|primary: 1.000 [1.000, 1.000]
- sss T|transport_boundary: 1.000 [1.000, 1.000]
- sss U|primary: 1.000 [1.000, 1.000]
- sss U|transport_boundary: 1.000 [1.000, 1.000]
- lr3 D_LR3|primary: 1.000 [1.000, 1.000]
- lr3 D_LR3|transport_boundary: 1.002 [1.002, 1.002]
- lr3 G_LR3|primary: 1.000 [1.000, 1.000]
- lr3 G_LR3|transport_boundary: 1.002 [1.002, 1.003]
- lr3 R0|primary: 1.000 [1.000, 1.000]
- lr3 R0|transport_boundary: 1.000 [1.000, 1.000]
- lr3 R3U|primary: 1.000 [1.000, 1.000]
- lr3 R3U|transport_boundary: 1.002 [1.002, 1.002]
- lr3 T_LR3|primary: 1.000 [1.000, 1.000]
- lr3 T_LR3|transport_boundary: 1.002 [1.002, 1.002]
- lr3 U|primary: 1.000 [1.000, 1.000]
- lr3 U|transport_boundary: 1.002 [1.002, 1.002]

## SSS utility (fresh, 4 spp, qualified views 14)

- U/R0|primary: 0.005 [0.005, 0.005] (RMSE 0.070, hi 0.071)
- G/U|primary: 0.878 [0.823, 0.936] (RMSE 0.937, hi 0.968)
- G/U|transport_boundary: 0.861 [0.803, 0.922] (RMSE 0.928, hi 0.960)
- T/U|primary: 0.750 [0.707, 0.795] (RMSE 0.866, hi 0.892)
- T/U|transport_boundary: 0.815 [0.791, 0.841] (RMSE 0.903, hi 0.917)
- T/G|transport_boundary: 0.947 [0.903, 0.993] (RMSE 0.973, hi 0.997)
- T/D|transport_boundary: 0.949 [0.919, 0.980] (RMSE 0.974, hi 0.990)
- T/G|transport_boundary|high: 0.936 [0.904, 0.969] (RMSE 0.967, hi 0.984)
- T/D|transport_boundary|high: 0.964 [0.919, 1.012] (RMSE 0.982, hi 1.006)
- D/U|transport_boundary: 0.859 [0.823, 0.898] (RMSE 0.927, hi 0.948)

primary relative RMSE (GM) by spp: {"R0": {"1": 0.4305, "2": 0.3047, "4": 0.2152, "6": 0.1756, "8": 0.1521}, "R3C": {"1": 0.026, "2": 0.0193, "4": 0.0148, "6": 0.0128, "8": 0.0116}, "U": {"1": 0.024, "2": 0.019, "4": 0.015, "6": 0.0132, "8": 0.012}, "G": {"1": 0.0228, "2": 0.0179, "4": 0.0141, "6": 0.0123, "8": 0.0112}, "T": {"1": 0.0215, "2": 0.0167, "4": 0.013, "6": 0.0113, "8": 0.0103}, "D": {"1": 0.0226, "2": 0.0175, "4": 0.0137, "6": 0.0119, "8": 0.0108}}
- contract C U: pass=False; failures per realization {"0": [], "1": ["silhouette"], "2": ["material_boundary"], "3": [], "4": [], "5": []}; attribution {"0": {"new": [], "pre_existing": [], "resolved": []}, "1": {"new": [], "pre_existing": ["silhouette"], "resolved": []}, "2": {"new": [], "pre_existing": ["material_boundary"], "resolved": []}, "3": {"new": [], "pre_existing": [], "resolved": []}, "4": {"new": [], "pre_existing": [], "resolved": []}, "5": {"new": [], "pre_existing": [], "resolved": []}}
- contract C G: pass=True; failures per realization {"0": [], "1": [], "2": [], "3": [], "4": [], "5": []}; attribution {"0": {"new": [], "pre_existing": [], "resolved": []}, "1": {"new": [], "pre_existing": [], "resolved": []}, "2": {"new": [], "pre_existing": [], "resolved": []}, "3": {"new": [], "pre_existing": [], "resolved": []}, "4": {"new": [], "pre_existing": [], "resolved": []}, "5": {"new": [], "pre_existing": [], "resolved": []}}
- contract C T: pass=True; failures per realization {"0": [], "1": [], "2": [], "3": [], "4": [], "5": []}; attribution {"0": {"new": [], "pre_existing": [], "resolved": []}, "1": {"new": [], "pre_existing": [], "resolved": []}, "2": {"new": [], "pre_existing": [], "resolved": []}, "3": {"new": [], "pre_existing": [], "resolved": []}, "4": {"new": [], "pre_existing": [], "resolved": []}, "5": {"new": [], "pre_existing": [], "resolved": []}}
- safety: {"U": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}, "G": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}, "T": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}, "D": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}}

## LR3 utility (fresh, 4 spp, qualified views 12)

- U/R0|primary: 0.006 [0.006, 0.006] (RMSE 0.076, hi 0.077)
- G/U|primary: 0.854 [0.818, 0.893] (RMSE 0.924, hi 0.945)
- G/U|transport_boundary: 0.912 [0.890, 0.934] (RMSE 0.955, hi 0.966)
- T/U|primary: 0.838 [0.776, 0.905] (RMSE 0.916, hi 0.951)
- T/U|transport_boundary: 0.908 [0.875, 0.942] (RMSE 0.953, hi 0.971)
- T/G|transport_boundary: 0.996 [0.958, 1.035] (RMSE 0.998, hi 1.018)
- T/D|transport_boundary: 0.969 [0.937, 1.004] (RMSE 0.985, hi 1.002)
- T/G|transport_boundary|high: 0.986 [0.949, 1.024] (RMSE 0.993, hi 1.012)
- T/D|transport_boundary|high: 0.964 [0.937, 0.993] (RMSE 0.982, hi 0.997)
- D/U|transport_boundary: 0.937 [0.899, 0.976] (RMSE 0.968, hi 0.988)

primary relative RMSE (GM) by spp: {"R0": {"1": 1.014, "2": 0.7183, "4": 0.508, "8": 0.3583}, "R3U": {"1": 0.0611, "2": 0.0448, "4": 0.0363, "8": 0.0304}, "U": {"1": 0.0537, "2": 0.0454, "4": 0.0384, "8": 0.0327}, "G_LR3": {"1": 0.0474, "2": 0.041, "4": 0.0355, "8": 0.0306}, "T_LR3": {"1": 0.047, "2": 0.0406, "4": 0.0351, "8": 0.0304}, "D_LR3": {"1": 0.0484, "2": 0.0418, "4": 0.0361, "8": 0.0311}}
- contract C U: pass=False; failures per realization {"0": [], "1": [], "2": [], "3": [], "4": [], "5": []}; attribution {"0": {"new": [], "pre_existing": [], "resolved": []}, "1": {"new": [], "pre_existing": [], "resolved": []}, "2": {"new": [], "pre_existing": [], "resolved": []}, "3": {"new": [], "pre_existing": [], "resolved": []}, "4": {"new": [], "pre_existing": [], "resolved": []}, "5": {"new": [], "pre_existing": [], "resolved": []}}
- contract C G: pass=False; failures per realization {"0": [], "1": [], "2": [], "3": [], "4": [], "5": []}; attribution {"0": {"new": [], "pre_existing": [], "resolved": []}, "1": {"new": [], "pre_existing": [], "resolved": []}, "2": {"new": [], "pre_existing": [], "resolved": []}, "3": {"new": [], "pre_existing": [], "resolved": []}, "4": {"new": [], "pre_existing": [], "resolved": []}, "5": {"new": [], "pre_existing": [], "resolved": []}}
- contract C T: pass=True; failures per realization {"0": [], "1": [], "2": [], "3": [], "4": [], "5": []}; attribution {"0": {"new": [], "pre_existing": [], "resolved": []}, "1": {"new": [], "pre_existing": [], "resolved": []}, "2": {"new": [], "pre_existing": [], "resolved": []}, "3": {"new": [], "pre_existing": [], "resolved": []}, "4": {"new": [], "pre_existing": [], "resolved": []}, "5": {"new": [], "pre_existing": [], "resolved": []}}
- safety: {"U": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}, "G": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}, "T": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}, "D": {"invalid_reconstructions": 0, "new_contract_failure_realizations": 0, "blocked": false}}

## Cost rows

- sss_512x512: sub T/U 1.550 [1.530, 1.561], G/U 1.359; sub ms {"U": 2.78, "G": 3.79, "T": 4.32}; camera 4 spp {"RAW": 3.43, "U": 6.15, "G": 7.15, "T": 7.71}; static 4 spp {"RAW": 3.39, "U": 4.78, "G": 5.38, "T": 5.56}; p99 {"RAW": 4.02, "U": 6.8, "G": 7.85, "T": 8.35}; smi 4768 MiB; graph pools {"U": -800.0, "G": 372.0, "T": 378.0}
- lr3_640x360: sub T/U 1.784 [1.598, 1.838], G/U 1.669; sub ms {"U": 3.23, "G": 5.39, "T": 5.76}; camera 4 spp {"RAW": 2.1, "U": 4.51, "G": 6.51, "T": 7.02}; static 4 spp {"RAW": 1.65, "U": 2.49, "G": 3.77, "T": 3.19}; p99 {"RAW": 2.37, "U": 4.71, "G": 7.0, "T": 7.4}; smi 5966 MiB; graph pools {"U": 208.0, "G": 368.0, "T": 392.0}
- lr3_512x512: sub T/U 1.802 [1.592, 1.826], G/U 1.657; sub ms {"U": 3.59, "G": 5.95, "T": 6.47}; camera 4 spp {"RAW": 2.16, "U": 4.91, "G": 7.22, "T": 7.85}; static 4 spp {"RAW": 1.39, "U": 3.54, "G": 3.77, "T": 4.33}; p99 {"RAW": 2.36, "U": 5.05, "G": 7.51, "T": 8.04}; smi 6342 MiB; graph pools {"U": 206.0, "G": 412.0, "T": 416.0}
- lr3_1280x720: sub T/U 1.905 [1.890, 1.967], G/U 1.719; sub ms {"U": 10.89, "G": 18.73, "T": 20.75}; camera 4 spp {"RAW": 4.28, "U": 14.19, "G": 22.17, "T": 24.14}; static 4 spp {"RAW": 4.17, "U": 9.6, "G": 11.55, "T": 12.19}; p99 {"RAW": 4.58, "U": 14.67, "G": 23.2, "T": 25.01}; smi 14804 MiB; graph pools {"U": 778.0, "G": 1518.0, "T": 1626.0}

## Camera motion (Amendment 1, descriptive): a new camera every frame

- sss_512x512: motion 4 spp {"RAW": 0.8, "U": 3.4, "G": 4.29, "T": 4.82}; p99 {"RAW": 3.27, "U": 5.95, "G": 6.92, "T": 7.5}; motion sub T/U 1.5119958131560018; pre-amendment LR3 sensor input null; frozen recordings {"frame(512, 1)": 3, "frame(512, 2)": 5, "frame(512, 4)": 5, "frame(512, 6)": 5, "frame(512, 8)": 5, "guides((), True)": 6, "guides(('edir',), True)": 6, "guides(('edir', 'R1'), True)": 6} over 1035 motion frames
- lr3_640x360: motion 4 spp {"RAW": 2.14, "U": 4.53, "G": 6.62, "T": 7.05}; p99 {"RAW": 2.35, "U": 4.71, "G": 6.97, "T": 7.33}; motion sub T/U 1.7588070149508948; pre-amendment LR3 sensor input {"RAW": 6.384850006725173, "T": 14.656450002803467}; frozen recordings {"frame(1, True)": 5, "frame(2, True)": 2, "frame(4, True)": 5, "frame(6, True)": 2, "frame(8, True)": 4, "guides((), True)": 3, "guides(('edir',), True)": 3, "guides(('edir', 'R1'), True)": 3} over 1035 motion frames
- lr3_512x512: motion 4 spp {"RAW": 2.26, "U": 4.97, "G": 7.38, "T": 7.92}; p99 {"RAW": 2.49, "U": 5.28, "G": 7.57, "T": 8.27}; motion sub T/U 1.8137867581860465; pre-amendment LR3 sensor input null; frozen recordings {"frame(1, True)": 5, "frame(2, True)": 2, "frame(4, True)": 5, "frame(6, True)": 2, "frame(8, True)": 4, "guides((), True)": 3, "guides(('edir',), True)": 3, "guides(('edir', 'R1'), True)": 3} over 1035 motion frames
- lr3_1280x720: motion 4 spp {"RAW": 4.29, "U": 14.26, "G": 22.12, "T": 24.16}; p99 {"RAW": 4.6, "U": 14.41, "G": 22.82, "T": 24.51}; motion sub T/U 1.9076257496819642; pre-amendment LR3 sensor input null; frozen recordings {"frame(1, True)": 5, "frame(2, True)": 2, "frame(4, True)": 5, "frame(6, True)": 2, "frame(8, True)": 4, "guides((), True)": 3, "guides(('edir',), True)": 3, "guides(('edir', 'R1'), True)": 3} over 1035 motion frames

## Frontier routes

- sss: route A True, route B True; holding: ['G@1 vs R0@6 (B)', 'G@1 vs R0@8 (A)', 'G@2 vs R0@8 (A)', 'G@4 vs R0@8 (B)', 'T@1 vs R0@8 (A)', 'U@1 vs R0@6 (A)', 'U@1 vs R0@8 (A)', 'U@2 vs R0@6 (B)', 'U@2 vs R0@8 (A)', 'U@4 vs R0@8 (A)', 'U@6 vs R0@8 (B)']
- lr3: route A False, route B False; holding: []

## Owner budgets (operating points within the budget; camera-changing / static)

- sss_512x512_10ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6] static [1, 2, 4, 6, 8]
- sss_512x512_15ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- sss_512x512_20ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_640x360_10ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_640x360_15ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_640x360_20ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_512x512_10ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_512x512_15ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_512x512_20ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; T cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]
- lr3_1280x720_10ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [] static [1, 2, 4]; G cam [] static []; T cam [] static []
- lr3_1280x720_15ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4] static [1, 2, 4, 6, 8]; G cam [] static [1, 2, 4, 6]; T cam [] static [1, 2, 4, 6]
- lr3_1280x720_20ms: RAW cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; U cam [1, 2, 4, 6, 8] static [1, 2, 4, 6, 8]; G cam [] static [1, 2, 4, 6, 8]; T cam [] static [1, 2, 4, 6, 8]

## Cold start and first frames

- sss 512x512: {"first_frame_spp1_ms": 887.0, "first_frame_spp2_ms": 5.9, "first_frame_spp4_ms": 6.8, "first_frame_spp6_ms": 8.0, "first_frame_spp8_ms": 9.4, "first_guides_U_ms": 72.5, "first_guides_G_ms": 59.8, "first_guides_T_ms": 70.8, "graph_build_U_ms": 210.3, "graph_build_G_ms": 116.0, "graph_build_T_ms": 94.7, "first_integrated_RAW_spp4_ms": 4.1, "first_integrated_U_spp4_ms": 6.8, "first_integrated_G_spp4_ms": 7.5, "first_integrated_T_spp4_ms": 8.1} | {"runtime_construction_ms": 1388.1, "first_state_ms": 1409.7, "first_state_components_ms": "...", "module_start_to_first_state_s": 8.4}
- lr3 640x360: {"first_frame_spp1_ms": 342.5, "first_frame_spp2_ms": 5.5, "first_frame_spp4_ms": 5.4, "first_frame_spp6_ms": 5.7, "first_frame_spp8_ms": 6.1, "first_guides_U_ms": 109.6, "first_guides_G_ms": 143.4, "first_guides_T_ms": 139.4, "graph_build_U_ms": 147.6, "graph_build_G_ms": 58.9, "graph_build_T_ms": 48.6, "first_integrated_RAW_spp4_ms": 3.6, "first_integrated_U_spp4_ms": 5.4, "first_integrated_G_spp4_ms": 6.4, "first_integrated_T_spp4_ms": 7.5} | {"runtime_construction_and_first_state_ms": 6283.1, "first_state_components_ms": "...", "module_start_to_first_state_s": 11.9}
- lr3 512x512: {"first_frame_spp1_ms": 346.9, "first_frame_spp2_ms": 5.4, "first_frame_spp4_ms": 5.5, "first_frame_spp6_ms": 5.9, "first_frame_spp8_ms": 6.3, "first_guides_U_ms": 12.3, "first_guides_G_ms": 132.2, "first_guides_T_ms": 140.6, "graph_build_U_ms": 54.2, "graph_build_G_ms": 46.3, "graph_build_T_ms": 55.3, "first_integrated_RAW_spp4_ms": 4.1, "first_integrated_U_spp4_ms": 5.9, "first_integrated_G_spp4_ms": 7.2, "first_integrated_T_spp4_ms": 8.0} | {"runtime_construction_and_first_state_ms": 5829.1, "first_state_components_ms": "..."}
- lr3 1280x720: {"first_frame_spp1_ms": 339.3, "first_frame_spp2_ms": 6.3, "first_frame_spp4_ms": 7.4, "first_frame_spp6_ms": 8.8, "first_frame_spp8_ms": 10.1, "first_guides_U_ms": 16.3, "first_guides_G_ms": 138.2, "first_guides_T_ms": 146.9, "graph_build_U_ms": 64.4, "graph_build_G_ms": 75.6, "graph_build_T_ms": 77.6, "first_integrated_RAW_spp4_ms": 11.7, "first_integrated_U_spp4_ms": 17.0, "first_integrated_G_spp4_ms": 21.8, "first_integrated_T_spp4_ms": 27.0} | {"runtime_construction_and_first_state_ms": 5853.3, "first_state_components_ms": "..."}
