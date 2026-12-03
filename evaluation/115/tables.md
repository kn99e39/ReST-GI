# WL115 tables

## Verdicts

| question | disposition |
|---|---|
| INPUT_CONTRACT | QUALIFIED |
| CONTROLLED_FIXTURE_PRESERVATION | INCONCLUSIVE |
| ABSOLUTE_QUALITY | QUALIFIED |
| COST | PRESERVED |
| PRACTICAL_SCENE_PORTABILITY | QUALIFIED |
| ZERO_SHOT_GENERALIZATION | NOT_SUPPORTED |
| MAIN_INTEGRATION_READINESS | INCONCLUSIVE |

## Controlled fixture: GM relative RMSE (sealed115, qualified views, realization mean)

| arm | 1 spp | 2 spp | 3 spp | 4 spp | 6 spp | 8 spp | 12 spp |
|---|---|---|---|---|---|---|---|
| R0 | 0.3895 | 0.2755 | 0.2250 | 0.1947 | 0.1589 | 0.1376 | 0.1124 |
| R3C | 0.0256 | 0.0195 | 0.0167 | 0.0151 | 0.0131 | 0.0118 | 0.0105 |
| M | 0.0250 | 0.0204 | 0.0181 | 0.0165 | 0.0146 | 0.0134 | 0.0121 |
| U | 0.0244 | 0.0197 | 0.0174 | 0.0158 | 0.0139 | 0.0127 | 0.0114 |

## U / M-fixed (paired training-level, 4 spp, sealed115)

| ROI | RMSE ratio | 95 % | sd(log MSE) | per realization |
|---|---|---|---|---|
| primary | 0.957 | [0.921, 0.993] | 0.072 | 0.974, 0.900, 0.934, 0.967, 0.974, 0.993 |
| sss_interior | 0.996 | [0.954, 1.040] | 0.083 | 0.979, 1.039, 0.939, 0.968, 1.021, 1.036 |
| silhouette | 0.968 | [0.912, 1.026] | 0.112 | 1.014, 0.997, 0.910, 0.932, 0.922, 1.039 |
| material_boundary | 0.947 | [0.887, 1.011] | 0.125 | 0.934, 0.866, 0.911, 1.021, 0.947, 1.010 |
| control | 0.946 | [0.889, 1.007] | 0.118 | 1.027, 0.870, 0.927, 0.912, 0.971, 0.981 |
| contact | 0.968 | [0.937, 1.000] | 0.062 | 0.992, 0.951, 0.965, 0.994, 0.988, 0.919 |
| texture_boundary | 1.030 | [0.956, 1.109] | 0.142 | 1.066, 1.006, 0.914, 1.094, 1.005, 1.105 |
| cell_seam | 0.967 | [0.923, 1.013] | 0.089 | 0.980, 0.902, 0.936, 0.990, 0.976, 1.022 |
| bin_seam | 0.981 | [0.946, 1.017] | 0.069 | 1.010, 0.952, 0.951, 0.989, 0.956, 1.031 |
| shadow | 0.996 | [0.972, 1.021] | 0.047 | 0.983, 0.972, 0.984, 0.998, 1.003, 1.039 |
| mixed_coverage | 0.951 | [0.906, 0.999] | 0.093 | 0.982, 0.903, 0.920, 0.984, 0.916, 1.008 |
| key_only_boundary | 1.067 | [0.834, 1.366] | 0.470 | 0.854, 1.114, 0.996, 0.896, 1.056, 1.649 |
| LOW | 0.943 | [0.902, 0.986] | 0.085 | 0.964, 0.874, 0.925, 0.951, 0.967, 0.983 |
| HIGH | 0.998 | [0.965, 1.032] | 0.064 | 1.014, 0.976, 0.952, 1.015, 0.993, 1.041 |

## LR3 (640 x 360, qualified final views): GM relative RMSE, realization mean

| arm | 1 spp | 2 spp | 4 spp | 8 spp | 16 spp | 32 spp | 64 spp | 128 spp |
|---|---|---|---|---|---|---|---|---|
| R0 | 0.9956 | 0.7044 | 0.4972 | 0.3516 | 0.2491 | 0.1763 | 0.1252 | 0.0885 |
| ZS | 0.1103 | 0.0911 | 0.0765 | 0.0654 | - | - | - | - |
| UL | 0.0539 | 0.0453 | 0.0384 | 0.0326 | - | - | - | - |
| R3U | 0.0603 | 0.0438 | 0.0355 | 0.0296 | - | - | - | - |

| comparison (4 spp) | ROI | RMSE ratio | 95 % |
|---|---|---|---|
| UL_over_R0 | primary | 0.077 | [0.076, 0.078] |
| UL_over_R0 | silhouette | 0.174 | [0.173, 0.176] |
| UL_over_R0 | fine_geometry | 0.249 | [0.244, 0.253] |
| UL_over_R0 | texture_boundary | 0.181 | [0.179, 0.182] |
| UL_over_R0 | light_boundary | 0.174 | [0.172, 0.176] |
| UL_over_R0 | shadow | 0.171 | [0.169, 0.173] |
| UL_over_R0 | mixed_coverage | 0.194 | [0.192, 0.195] |
| UL_over_R0 | key_only_boundary | 0.159 | [0.158, 0.161] |
| ZS_over_R0 | primary | 0.154 | [0.148, 0.160] |
| ZS_over_R0 | silhouette | 0.394 | [0.381, 0.407] |
| ZS_over_R0 | fine_geometry | 0.556 | [0.531, 0.582] |
| ZS_over_R0 | texture_boundary | 0.428 | [0.394, 0.466] |
| ZS_over_R0 | light_boundary | 0.391 | [0.373, 0.411] |
| ZS_over_R0 | shadow | 0.463 | [0.425, 0.503] |
| ZS_over_R0 | mixed_coverage | 0.438 | [0.422, 0.453] |
| ZS_over_R0 | key_only_boundary | 0.274 | [0.261, 0.288] |
| ZS_vs_UL (Welch) | primary | 1.993 | [1.917, 2.073] |
| ZS_vs_UL (Welch) | silhouette | 2.256 | [2.183, 2.332] |
| ZS_vs_UL (Welch) | fine_geometry | 2.239 | [2.138, 2.344] |
| ZS_vs_UL (Welch) | texture_boundary | 2.369 | [2.179, 2.576] |
| ZS_vs_UL (Welch) | light_boundary | 2.246 | [2.140, 2.357] |
| ZS_vs_UL (Welch) | shadow | 2.702 | [2.484, 2.939] |
| ZS_vs_UL (Welch) | mixed_coverage | 2.260 | [2.182, 2.341] |
| ZS_vs_UL (Welch) | key_only_boundary | 1.721 | [1.638, 1.807] |
| UL_vs_R3U (Welch) | primary | 1.081 | [1.068, 1.095] |
| UL_vs_R3U (Welch) | silhouette | 1.101 | [1.088, 1.114] |
| UL_vs_R3U (Welch) | fine_geometry | 1.083 | [1.064, 1.102] |
| UL_vs_R3U (Welch) | texture_boundary | 0.989 | [0.981, 0.997] |
| UL_vs_R3U (Welch) | light_boundary | 1.112 | [1.092, 1.132] |
| UL_vs_R3U (Welch) | shadow | 1.148 | [1.132, 1.164] |
| UL_vs_R3U (Welch) | mixed_coverage | 1.113 | [1.099, 1.127] |
| UL_vs_R3U (Welch) | key_only_boundary | 1.029 | [1.016, 1.042] |
