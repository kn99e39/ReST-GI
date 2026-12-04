# WL116A tables

## Verdicts

- EXACT_EXECUTION: QUALIFIED
- EXACT_ACQUISITION: NO_MATERIAL_GAIN
- APPROXIMATE_ACQUISITION: NOT_EVALUATED
- QUALITY_PRESERVATION: SUPPORTED
- COST_BUDGET: NOT_MET
- QUALITY_PERFORMANCE: QUALITY_GAIN_COST_UNQUALIFIED
- MAIN_INTEGRATION_CANDIDACY: NOT_READY
- note: readiness is never merge or adoption authorisation; WL116 ECRO_INCREMENTAL_UTILITY stays INCONCLUSIVE (not re-decided)

## Camera-changing subsystem (median wall ms; ratio to matched U with bootstrap 95 % interval)

| workload | U | T hist. | T exec | T exact | T hist./U | T exec/U | T exact/U | G exact/U | added acquisition exact / hist. |
|---|---|---|---|---|---|---|---|---|---|
| SSS 512x512 | 4.87 | 14.84 | 8.74 | 7.75 | 3.05 [3.04, 3.09] | 1.80 [1.79, 1.80] | 1.59 [1.59, 1.60] | 1.37 [1.37, 1.38] | 0.69 |
| LR3 640x360 | 4.63 | 14.42 | 9.35 | 8.65 | 3.11 [3.07, 3.14] | 2.02 [2.00, 2.05] | 1.87 [1.85, 1.88] | 1.75 [1.73, 1.77] | 0.80 |
| LR3 512x512 | 4.92 | 16.78 | 10.14 | 9.13 | 3.41 [3.39, 3.43] | 2.06 [2.05, 2.07] | 1.85 [1.84, 1.86] | 1.77 [1.76, 1.78] | 0.77 |
| LR3 1280x720 | 12.52 | 66.78 | 29.83 | 24.93 | 5.33 [5.31, 5.41] | 2.38 [2.34, 2.43] | 1.99 [1.94, 2.02] | 1.81 [1.76, 1.83] | 0.67 |

## Components (median wall ms)

| workload | guides U | guides T hist. | guides T exact | recon U | recon T hist. | recon T exec | frame 1 / 4 / 8 spp |
|---|---|---|---|---|---|---|---|
| SSS 512x512 | 3.46 | 6.57 | 5.60 | 1.40 | 8.24 | 2.17 | 24.4 / 26.9 / 30.2 |
| LR3 640x360 | 3.45 | 7.51 | 6.71 | 1.21 | 6.85 | 1.89 | 9.4 / 9.6 / 10.6 |
| LR3 512x512 | 3.52 | 8.03 | 7.01 | 1.41 | 8.80 | 2.17 | 9.4 / 9.7 / 10.8 |
| LR3 1280x720 | 6.39 | 21.11 | 16.27 | 6.17 | 46.21 | 8.79 | 9.8 / 12.5 / 16.3 |

## Frontier routes (frozen A / B)

- sss_512x512: route A holds = False, route B holds = False; candidate rows A 0, B 0
  - T exact @1 spp (32.1 ms) vs cost-nearest U @4 (31.7 ms): primary RMSE ratio 1.414 (hi95 1.463)
  - T exact @2 spp (33.0 ms) vs cost-nearest U @6 (34.0 ms): primary RMSE ratio 1.265 (hi95 1.309)
  - T exact @4 spp (34.6 ms) vs cost-nearest U @8 (35.1 ms): primary RMSE ratio 1.079 (hi95 1.114)
  - T exact @6 spp (36.8 ms) vs cost-nearest U @8 (35.1 ms): primary RMSE ratio 0.932 (hi95 0.960)
  - T exact @8 spp (38.0 ms) vs cost-nearest U @8 (35.1 ms): primary RMSE ratio 0.851 (hi95 0.876)
- lr3_640x360: route A holds = False, route B holds = False; candidate rows A 0, B 0
  - T exact @1 spp (18.1 ms) vs cost-nearest U @8 (15.2 ms): primary RMSE ratio 1.435 (hi95 1.513)
  - T exact @2 spp (18.1 ms) vs cost-nearest U @8 (15.2 ms): primary RMSE ratio 1.247 (hi95 1.303)
  - T exact @4 spp (18.3 ms) vs cost-nearest U @8 (15.2 ms): primary RMSE ratio 1.087 (hi95 1.127)
  - T exact @8 spp (19.2 ms) vs cost-nearest U @8 (15.2 ms): primary RMSE ratio 0.944 (hi95 0.974)
