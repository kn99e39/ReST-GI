# WL113 (Denoise_Reconstructor) tables

## Stage B (LabServer69 RTX 3090, Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.3.1)

| check | result |
|---|---|
| ident | pass = True |
| smoke | pass = True |
| prefix | pass = False |
| prefix_r2 | pass = False |
| prefix_r3 | pass = True |
| tables | pass = True |
| streams | pass = True |
| cycle | pass = False |
| cycle_a1 | pass = True |
| edit | pass = True |

## Stage C witness (development views, medians over 11 views)

| operator | spp | ECRO/DIRECT | bias^2 ratio | GENERIC/DIRECT | PERFECT(diag)/DIRECT | CORRUPT/ECRO | H_ECRO/H_DIRECT | DIRECT rel. MSE | RAW rel. MSE |
|---|---|---|---|---|---|---|---|---|---|
| K_geo | 1 | 1.042 | 1.169 | 1.035 | 1.008 | 2.238 | 1.100 | 0.002 | 0.211 |
| K_geo | 2 | 1.078 | 1.164 | 1.020 | 1.011 | 2.832 | 1.150 | 0.001 | 0.105 |
| K_geo | 4 | 1.107 | 1.164 | 1.002 | 1.011 | 3.630 | 1.202 | 0.001 | 0.053 |
| K_geo | 8 | 1.131 | 1.167 | 0.985 | 1.013 | 4.353 | 1.247 | 0.001 | 0.026 |
| K_iso | 1 | 0.758 | 0.696 | 0.855 | 0.809 | 2.868 | 0.807 | 0.005 | 0.211 |
| K_iso | 2 | 0.730 | 0.696 | 0.756 | 0.789 | 3.364 | 0.787 | 0.005 | 0.105 |
| K_iso | 4 | 0.714 | 0.696 | 0.695 | 0.776 | 3.603 | 0.774 | 0.005 | 0.053 |
| K_iso | 8 | 0.705 | 0.695 | 0.659 | 0.769 | 3.670 | 0.768 | 0.005 | 0.026 |

## Stage C witness per view (4 spp, ECRO / DIRECT rel. MSE)

| view | K_geo | K_iso | bias^2 ratio (K_geo) | contact px | SSS-interior ratio (K_geo) |
|---|---|---|---|---|---|
| F1_W0 | 1.114 | 0.714 | 1.176 | 106 | 3.140 |
| F1_W1 | 0.925 | 0.520 | 0.895 | 8 | 2.976 |
| F1_W2 | 1.256 | 0.737 | 1.520 | 0 | 2.341 |
| F2_W0 | 1.033 | 0.923 | 1.040 | 0 | 3.079 |
| F2_W1 | 1.025 | 0.923 | 1.032 | 0 | 1.864 |
| F2_W2 | 1.314 | 1.286 | 1.734 | 0 | 2.474 |
| F3_W0 | 1.042 | 0.513 | 1.106 | 106 | 3.224 |
| F3_W1 | 1.127 | 0.472 | 1.503 | 8 | 3.352 |
| F3_W2 | 0.587 | 0.351 | 0.393 | 0 | 2.067 |
| SEQ_C_independent_1_W0 | 1.107 | 0.711 | 1.164 | 0 | 3.062 |
| SEQ_C_independent_3_W2 | 1.252 | 0.806 | 1.477 | 0 | 2.340 |

## Regions (4 spp, median ECRO / DIRECT rel. MSE)

| region | K_geo | K_iso | views scored |
|---|---|---|---|
| all | 1.107 | 0.714 | 11 |
| silhouette | 0.970 | 0.570 | 11 |
| material_boundary | 0.026 | 0.097 | 4 |
| sss_interior | 2.976 | 1.452 | 11 |
| contact | 0.425 | 0.057 | 4 |
| patch_seam | 1.103 | 0.609 | 11 |
| interior_nonseam | 1.144 | 0.788 | 11 |

## Residual structure (references; medians; energies relative to mean |L_gi|^2)

| prior | residual energy | nd all | nd seam | nd inner | prior nd seam | target nd seam | HF fraction | fixed-K bias^2 K_geo | K_iso |
|---|---|---|---|---|---|---|---|---|---|
| zero | 3.000 | 0.003 | 0.062 | 0.001 | 0.000 | 0.062 | 0.001 | 0.002 | 0.011 |
| ECRO | 0.018 | 0.002 | 0.019 | 0.002 | 0.059 | 0.062 | 0.048 | 0.003 | 0.004 |
| CORRUPT | 1.162 | 0.019 | 0.558 | 0.006 | 0.536 | 0.062 | 0.006 | 0.036 | 0.058 |
| HIST | 0.046 | 0.003 | 0.067 | 0.001 | 0.113 | 0.060 | 0.019 | 0.005 | 0.007 |

## Verdict

```
{
 "C1_headroom": {
  "median": 1.1067968011040172,
  "n": 11,
  "n_below_1": 2,
  "pass": false
 },
 "C2_bias": {
  "median_bias2_ratio": 1.1640944230730035,
  "pass": false,
  "var_ratio_range": [
   1.0,
   1.000000077893856
  ]
 },
 "C3_correspondence": {
  "median_ECRO_over_CORRUPT": 0.27544846310888144,
  "pass": true
 },
 "C4_seams": {
  "median_seam_ratio": 1.1029291680269413,
  "pass": false
 },
 "direct_prior_Bq": {
  "median_ECRO_Q_over_ECRO": 2.774395488212716,
  "use_in_stage_D": false
 },
 "generic_descriptive": {
  "median_GENERIC_over_DIRECT": 1.0018286875976554
 },
 "historical_bridge_descriptive": {
  "median_H_ECRO_over_H_DIRECT": 1.2019914031214396
 },
 "operator": "K_geo",
 "spp": 4,
 "verdict": "STOP_NO_ACTIONABLE_HEADROOM"
}
```

