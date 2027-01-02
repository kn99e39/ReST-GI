
### Selective update of the learned Global factors: E against all four factors made anew (same geometry, same source state)

#### Living Room 3 (7,152 patches)

| tolerance | made again, % of the patches: median (least to most) | .. of what moves, % | .. of what stands, % | rule: E off all anew, L2 % | rule: L2 of the field (per area), % | oracle of the field at the same number: L2 of the field, % | flux % | per patch: median / ninth decile, % | oracle at the same number, L2 % | oracle that knows no light (by the change of the patch's operator a P, absolute), L2 % | .. by its relative change, L2 % | random at the same number, L2 % | rule with Q and P kept too (all four), L2 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.025 | 2.5 (1.5 to 20.3) | 100 | 1.3 | 0.104 | 0.107 | 0.058 | 0.032 | 0.026 / 0.16 | 0.044 | 0.045 | 0.099 | 0.794 | 0.183 |
| 0.05 | 1.9 (1.0 to 16.6) | 96 | 0.7 | 0.172 | 0.186 | 0.068 | 0.039 | 0.026 / 0.22 | 0.052 | 0.053 | 0.159 | 0.809 | 0.276 |
| 0.1 | 1.4 (0.2 to 9.3) | 30 | 0.3 | 0.325 | 0.406 | 0.202 | 0.046 | 0.034 / 0.26 | 0.163 | 0.165 | 0.423 | 0.850 | 0.463 |
| 0.2 | 0.4 (0.0 to 3.7) | 5 | 0.2 | 0.574 | 0.775 | 0.486 | 0.064 | 0.036 / 0.33 | 0.388 | 0.399 | 0.823 | 0.857 | 0.843 |
| 0.4 | 0.1 (0.0 to 1.6) | 0 | 0.0 | 0.726 | 0.894 | 0.751 | 0.073 | 0.036 / 0.36 | 0.621 | 0.622 | 0.859 | 0.859 | 1.391 |

| edit (making at rest) | change: median of all / of what moves | made again at 0.1, % (patches, by KeptFactors itself) | rule 0.1, L2 % | oracle, L2 % | gap 1 - oracle / rule, % | L2 of the field: rule / its oracle (gap), % | oracle that knows no light (absolute change of a P), L2 % | .. relative change, L2 % | random, L2 % | patches the oracle needs for the rule's L2 | all four kept, L2 % | nothing made again (c, a of the rest pose), L2 % | no update at all, L2 % | rank agreement of the change with the true error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sofa -40 cm | 0.0045 / 0.102 | 9.3 (667) | 0.755 | 0.376 | 50 | 0.965 / 0.423 (56) | 0.378 | 1.190 | 3.222 | 238 of 667 | 1.421 | 3.295 | 9.695 | 0.74 |
| table +30 deg | 0.0008 / 0.518 | 1.4 (102) | 0.342 | 0.053 | 84 | 0.358 / 0.066 (82) | 0.054 | 0.141 | 0.536 | 9 of 102 | 0.402 | 0.539 | 0.833 | 0.22 |
| sofa -2 cm | 0.0005 / 0.070 | 2.7 (196) | 0.646 | 0.203 | 69 | 0.751 / 0.288 (62) | 0.209 | 0.703 | 0.720 | 3 of 196 | 0.888 | 0.726 | 0.980 | 0.61 |
| sofa -5 cm | 0.0004 / 0.057 | 1.7 (119) | 0.529 | 0.291 | 45 | 0.671 / 0.394 (41) | 0.294 | 0.698 | 0.702 | 16 of 119 | 0.832 | 0.707 | 1.430 | 0.82 |
| sofa +5 cm | 0.0006 / 0.060 | 2.5 (182) | 0.611 | 0.252 | 59 | 0.740 / 0.376 (49) | 0.257 | 0.825 | 0.850 | 21 of 182 | 0.966 | 0.859 | 1.969 | 0.64 |
| sofa -10 cm | 0.0013 / 0.073 | 4.1 (296) | 0.710 | 0.245 | 66 | 0.931 / 0.392 (58) | 0.248 | 0.912 | 1.243 | 63 of 296 | 1.089 | 1.262 | 3.086 | 0.47 |
| sofa +10 cm | 0.0010 / 0.077 | 4.4 (318) | 0.720 | 0.227 | 69 | 0.837 / 0.355 (58) | 0.229 | 0.884 | 1.301 | 54 of 318 | 1.154 | 1.327 | 3.371 | 0.77 |
| sofa -20 cm | 0.0021 / 0.091 | 7.1 (508) | 0.733 | 0.238 | 68 | 0.873 / 0.322 (63) | 0.242 | 1.107 | 2.061 | 130 of 508 | 1.174 | 2.100 | 5.769 | 0.70 |
| table -5 cm | 0.0002 / 0.056 | 0.3 (18) | 0.310 | 0.163 | 48 | 0.406 / 0.202 (50) | 0.165 | 0.423 | 0.534 | 5 of 18 | 0.396 | 0.534 | 0.861 | 0.76 |
| table +5 cm | 0.0002 / 0.066 | 0.2 (13) | 0.325 | 0.215 | 34 | 0.444 / 0.292 (34) | 0.219 | 0.446 | 0.468 | 5 of 13 | 0.456 | 0.468 | 0.663 | 0.38 |
| table -20 cm | 0.0002 / 0.082 | 0.6 (46) | 0.284 | 0.129 | 55 | 0.372 / 0.174 (53) | 0.131 | 0.392 | 0.923 | 20 of 46 | 0.430 | 0.924 | 2.553 | 0.83 |
| table +20 cm | 0.0002 / 0.079 | 0.6 (45) | 0.244 | 0.137 | 44 | 0.332 / 0.165 (50) | 0.141 | 0.328 | 1.203 | 24 of 45 | 0.365 | 1.203 | 2.420 | 0.81 |
| table -50 cm | 0.0004 / 0.114 | 1.3 (92) | 0.291 | 0.118 | 60 | 0.355 / 0.151 (57) | 0.119 | 0.294 | 1.700 | 37 of 92 | 0.466 | 1.700 | 4.838 | 0.79 |
| table +50 cm | 0.0003 / 0.108 | 1.2 (87) | 0.314 | 0.120 | 62 | 0.334 / 0.161 (52) | 0.121 | 0.321 | 1.931 | 35 of 87 | 0.463 | 1.933 | 4.826 | 0.84 |
| table -15 deg | 0.0002 / 0.261 | 1.4 (97) | 0.163 | 0.038 | 77 | 0.170 / 0.051 (70) | 0.038 | 0.110 | 0.410 | 18 of 97 | 0.244 | 0.411 | 0.614 | 0.75 |
| table +15 deg | 0.0005 / 0.261 | 1.4 (97) | 0.157 | 0.031 | 80 | 0.164 / 0.041 (75) | 0.032 | 0.111 | 0.350 | 20 of 97 | 0.264 | 0.351 | 0.608 | 0.16 |
| table -30 deg | 0.0004 / 0.518 | 1.4 (99) | 0.185 | 0.049 | 74 | 0.192 / 0.063 (67) | 0.049 | 0.168 | 0.466 | 24 of 99 | 0.271 | 0.467 | 0.874 | 0.53 |

| mirrored pair | rule 0.1, L2 % (the two) | apart, % of their mean |
| --- | --- | --- |
| sofa -5 cm / sofa +5 cm | 0.529 / 0.611 | 14 |
| sofa -10 cm / sofa +10 cm | 0.710 / 0.720 | 1 |
| table -5 cm / table +5 cm | 0.310 / 0.325 | 5 |
| table -20 cm / table +20 cm | 0.284 / 0.244 | 15 |
| table -50 cm / table +50 cm | 0.291 / 0.314 | 8 |
| table -15 deg / table +15 deg | 0.163 / 0.157 | 3 |
| table -30 deg / table +30 deg | 0.185 / 0.342 | 60 |

| one kind of factor of the rest pose kept on ALL patches, the others new: E off all anew, L2 %, median over the edits (largest) | c | Q | P | a | c and a | Q and P | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 0.011 (0.17) | 0.012 (0.23) | 1.559 (7.97) | 0.859 (3.29) | 0.859 (3.30) | 1.560 (7.95) | 1.969 (9.70) |

#### Spaceship among pillars (8,228 patches)

| tolerance | made again, % of the patches: median (least to most) | .. of what moves, % | .. of what stands, % | rule: E off all anew, L2 % | rule: L2 of the field (per area), % | oracle of the field at the same number: L2 of the field, % | flux % | per patch: median / ninth decile, % | oracle at the same number, L2 % | oracle that knows no light (by the change of the patch's operator a P, absolute), L2 % | .. by its relative change, L2 % | random at the same number, L2 % | rule with Q and P kept too (all four), L2 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.025 | 44.7 (39.5 to 49.7) | 100 | 1.1 | 0.919 | 0.561 | 0.055 | 0.234 | 0.072 / 0.39 | 0.004 | 0.004 | 0.359 | 1.150 | 2.705 |
| 0.05 | 39.1 (14.7 to 44.4) | 88 | 0.0 | 1.735 | 1.233 | 0.095 | 0.404 | 0.099 / 0.87 | 0.006 | 0.007 | 0.900 | 1.246 | 4.618 |
| 0.1 | 5.8 (0.3 to 44.3) | 13 | 0.0 | 2.165 | 2.154 | 0.533 | 0.563 | 0.232 / 3.78 | 0.024 | 0.025 | 1.260 | 1.357 | 5.402 |
| 0.2 | 0.0 (0.0 to 44.3) | 0 | 0.0 | 2.166 | 2.331 | 2.192 | 0.627 | 0.262 / 3.89 | 0.978 | 0.978 | 1.269 | 1.359 | 5.402 |
| 0.4 | 0.0 (0.0 to 44.3) | 0 | 0.0 | 2.177 | 2.734 | 2.734 | 0.644 | 0.381 / 5.51 | 1.705 | 1.705 | 1.705 | 2.081 | 5.419 |

| edit (making at rest) | change: median of all / of what moves | made again at 0.1, % (patches, by KeptFactors itself) | rule 0.1, L2 % | oracle, L2 % | gap 1 - oracle / rule, % | L2 of the field: rule / its oracle (gap), % | oracle that knows no light (absolute change of a P), L2 % | .. relative change, L2 % | random, L2 % | patches the oracle needs for the rule's L2 | all four kept, L2 % | nothing made again (c, a of the rest pose), L2 % | no update at all, L2 % | rank agreement of the change with the true error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frame 16 | 0.0247 / 0.389 | 44.3 (3646) | 2.297 | 0.009 | 100 | 1.173 / 0.110 (91) | 0.010 | 0.716 | 0.672 | 1 of 3646 | 5.184 | 2.349 | 5.208 | 0.11 |
| frame 32 | 0.0244 / 0.389 | 44.3 (3646) | 2.911 | 0.008 | 100 | 1.523 / 0.106 (93) | 0.009 | 1.352 | 1.754 | 1 of 3646 | 7.352 | 2.967 | 7.373 | 0.13 |
| ship -5 cm | 0.0056 / 0.042 | 0.3 (25) | 1.032 | 0.064 | 94 | 2.075 / 1.139 (45) | 0.066 | 1.032 | 1.032 | 1 of 25 | 2.982 | 1.032 | 2.982 | 0.54 |
| ship +5 cm | 0.0050 / 0.042 | 0.3 (22) | 0.924 | 0.067 | 93 | 1.779 / 1.143 (36) | 0.069 | 0.924 | 0.924 | 1 of 22 | 2.107 | 0.924 | 2.108 | 0.57 |
| ship -20 cm | 0.0097 / 0.065 | 5.8 (479) | 2.107 | 0.023 | 99 | 2.707 / 0.534 (80) | 0.024 | 2.107 | 1.829 | 1 of 480 | 4.055 | 2.109 | 4.057 | 0.52 |
| ship +20 cm | 0.0097 / 0.065 | 5.8 (474) | 1.232 | 0.024 | 98 | 2.215 / 0.532 (76) | 0.025 | 1.231 | 1.106 | 1 of 476 | 3.973 | 1.235 | 3.974 | 0.52 |
| ship -50 cm | 0.0179 / 0.080 | 13.5 (1115) | 2.045 | 0.024 | 99 | 2.688 / 0.383 (86) | 0.025 | 2.049 | 1.707 | 1 of 1114 | 7.723 | 2.053 | 7.726 | 0.41 |
| ship +50 cm | 0.0163 / 0.079 | 12.8 (1052) | 3.827 | 0.023 | 99 | 2.554 / 0.379 (85) | 0.024 | 3.829 | 3.199 | 1 of 1050 | 12.141 | 3.830 | 12.141 | 0.43 |
| ship z -20 cm | 0.0131 / 0.062 | 4.6 (377) | 2.848 | 0.036 | 99 | 2.551 / 0.606 (76) | 0.037 | 2.848 | 2.603 | 1 of 376 | 8.943 | 2.849 | 8.943 | 0.37 |
| ship z +20 cm | 0.0108 / 0.062 | 4.9 (402) | 2.645 | 0.032 | 99 | 2.509 / 0.591 (76) | 0.034 | 2.644 | 2.558 | 1 of 402 | 8.208 | 2.646 | 8.208 | 0.40 |
| ship up 10 cm | 0.0188 / 0.061 | 3.2 (260) | 1.141 | 0.052 | 95 | 2.549 / 0.796 (69) | 0.054 | 1.142 | 1.126 | 1 of 261 | 2.816 | 1.142 | 2.817 | 0.13 |
| ship down 10 cm | 0.0174 / 0.062 | 3.3 (268) | 1.300 | 0.050 | 96 | 4.910 / 0.777 (84) | 0.052 | 1.289 | 1.296 | 1 of 268 | 3.283 | 1.302 | 3.285 | 0.19 |
| ship -5 deg | 0.0072 / 0.087 | 1.3 (110) | 1.356 | 0.045 | 97 | 2.094 / 0.871 (58) | 0.047 | 1.356 | 1.353 | 1 of 110 | 3.136 | 1.356 | 3.136 | 0.45 |
| ship +5 deg | 0.0070 / 0.087 | 1.5 (120) | 2.458 | 0.043 | 98 | 2.539 / 0.848 (67) | 0.044 | 2.458 | 2.416 | 1 of 120 | 8.293 | 2.458 | 8.293 | 0.46 |
| ship -15 deg | 0.0102 / 0.260 | 44.3 (3646) | 2.224 | 0.002 | 100 | 1.143 / 0.036 (97) | 0.003 | 0.025 | 1.361 | 1 of 3646 | 5.620 | 2.245 | 5.630 | 0.45 |
| ship +15 deg | 0.0104 / 0.260 | 44.3 (3646) | 1.033 | 0.002 | 100 | 0.533 / 0.032 (94) | 0.003 | 0.581 | 0.792 | 1 of 3646 | 3.344 | 1.080 | 3.363 | 0.47 |
| ship -45 deg | 0.0179 / 0.763 | 44.3 (3646) | 3.965 | 0.005 | 100 | 1.976 / 0.071 (96) | 0.006 | 0.625 | 1.352 | 1 of 3646 | 9.180 | 4.053 | 9.224 | 0.41 |
| ship +45 deg | 0.0182 / 0.763 | 44.3 (3646) | 3.091 | 0.005 | 100 | 1.588 / 0.065 (96) | 0.006 | 0.722 | 2.325 | 1 of 3646 | 6.439 | 3.185 | 6.492 | 0.46 |

| mirrored pair | rule 0.1, L2 % (the two) | apart, % of their mean |
| --- | --- | --- |
| ship -5 cm / ship +5 cm | 1.032 / 0.924 | 11 |
| ship -20 cm / ship +20 cm | 2.107 / 1.232 | 52 |
| ship -50 cm / ship +50 cm | 2.045 / 3.827 | 61 |
| ship z -20 cm / ship z +20 cm | 2.848 / 2.645 | 7 |
| ship -5 deg / ship +5 deg | 1.356 / 2.458 | 58 |
| ship -15 deg / ship +15 deg | 2.224 / 1.033 | 73 |
| ship -45 deg / ship +45 deg | 3.965 / 3.091 | 25 |

| one kind of factor of the rest pose kept on ALL patches, the others new: E off all anew, L2 %, median over the edits (largest) | c | Q | P | a | c and a | Q and P | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 0.004 (0.02) | 0.058 (0.16) | 3.486 (8.48) | 2.177 (4.05) | 2.177 (4.05) | 3.490 (8.55) | 5.419 (12.14) |

#### Spaceship among pillars, floor of 0.5 (8,228 patches)

| tolerance | made again, % of the patches: median (least to most) | .. of what moves, % | .. of what stands, % | rule: E off all anew, L2 % | rule: L2 of the field (per area), % | oracle of the field at the same number: L2 of the field, % | flux % | per patch: median / ninth decile, % | oracle at the same number, L2 % | oracle that knows no light (by the change of the patch's operator a P, absolute), L2 % | .. by its relative change, L2 % | random at the same number, L2 % | rule with Q and P kept too (all four), L2 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.025 | 41.9 (15.1 to 44.5) | 94 | 0.0 | 0.411 | 0.614 | 0.078 | 0.103 | 0.051 / 0.74 | 0.010 | 0.011 | 0.364 | 0.285 | 1.281 |
| 0.05 | 18.7 (0.7 to 44.3) | 42 | 0.0 | 0.456 | 1.133 | 0.346 | 0.134 | 0.159 / 3.94 | 0.022 | 0.023 | 0.368 | 0.326 | 1.284 |
| 0.1 | 1.7 (0.0 to 44.3) | 4 | 0.0 | 0.463 | 1.565 | 1.143 | 0.154 | 0.210 / 4.73 | 0.054 | 0.056 | 0.416 | 0.343 | 1.286 |
| 0.2 | 0.1 (0.0 to 44.3) | 0 | 0.0 | 0.463 | 1.566 | 1.563 | 0.156 | 0.211 / 4.79 | 0.100 | 0.100 | 0.416 | 0.345 | 1.286 |
| 0.4 | 0.0 (0.0 to 44.3) | 0 | 0.0 | 0.463 | 2.064 | 2.064 | 0.192 | 0.401 / 7.54 | 0.282 | 0.282 | 0.427 | 0.427 | 1.305 |

| edit (making at rest) | change: median of all / of what moves | made again at 0.1, % (patches, by KeptFactors itself) | rule 0.1, L2 % | oracle, L2 % | gap 1 - oracle / rule, % | L2 of the field: rule / its oracle (gap), % | oracle that knows no light (absolute change of a P), L2 % | .. relative change, L2 % | random, L2 % | patches the oracle needs for the rule's L2 | all four kept, L2 % | nothing made again (c, a of the rest pose), L2 % | no update at all, L2 % | rank agreement of the change with the true error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frame 16 | 0.0082 / 0.389 | 44.3 (3646) | 0.619 | 0.017 | 97 | 0.562 / 0.160 (72) | 0.016 | 0.619 | 0.286 | 1 of 3646 | 1.402 | 0.657 | 1.442 | 0.17 |
| frame 32 | 0.0074 / 0.389 | 44.3 (3646) | 0.864 | 0.004 | 100 | 0.614 / 0.064 (90) | 0.008 | 0.540 | 0.606 | 1 of 3646 | 2.192 | 0.889 | 2.214 | 0.46 |
| ship -5 cm | 0.0032 / 0.022 | 0.0 (3) | 0.270 | 0.071 | 74 | 1.353 / 1.180 (13) | 0.071 | 0.270 | 0.270 | 0 of 4 | 0.807 | 0.270 | 0.807 | 0.32 |
| ship +5 cm | 0.0029 / 0.022 | 0.0 (3) | 0.177 | 0.087 | 51 | 1.503 / 1.313 (13) | 0.087 | 0.177 | 0.177 | 1 of 3 | 0.575 | 0.177 | 0.575 | 0.33 |
| ship -20 cm | 0.0058 / 0.035 | 0.3 (24) | 0.480 | 0.072 | 85 | 1.985 / 1.543 (22) | 0.072 | 0.480 | 0.480 | 1 of 24 | 1.025 | 0.480 | 1.025 | 0.20 |
| ship +20 cm | 0.0055 / 0.034 | 0.3 (27) | 0.354 | 0.063 | 82 | 1.914 / 1.463 (24) | 0.063 | 0.355 | 0.355 | 1 of 27 | 1.169 | 0.355 | 1.169 | 0.12 |
| ship -50 cm | 0.0097 / 0.047 | 1.9 (152) | 0.554 | 0.069 | 88 | 2.357 / 1.504 (36) | 0.070 | 0.554 | 0.511 | 1 of 153 | 2.951 | 0.556 | 2.952 | 0.31 |
| ship +50 cm | 0.0093 / 0.045 | 1.5 (126) | 1.117 | 0.061 | 95 | 2.179 / 1.406 (35) | 0.063 | 1.119 | 1.111 | 1 of 126 | 3.780 | 1.120 | 3.781 | 0.05 |
| ship z -20 cm | 0.0055 / 0.035 | 0.9 (76) | 0.624 | 0.062 | 90 | 1.792 / 1.227 (32) | 0.067 | 0.624 | 0.619 | 1 of 76 | 2.368 | 0.624 | 2.368 | 0.27 |
| ship z +20 cm | 0.0057 / 0.033 | 1.4 (115) | 0.647 | 0.053 | 92 | 2.101 / 1.139 (46) | 0.056 | 0.647 | 0.627 | 1 of 115 | 2.982 | 0.647 | 2.982 | 0.24 |
| ship up 10 cm | 0.0053 / 0.037 | 6.6 (541) | 0.263 | 0.039 | 85 | 2.890 / 1.089 (62) | 0.043 | 0.263 | 0.252 | 1 of 540 | 0.750 | 0.269 | 0.759 | 0.20 |
| ship down 10 cm | 0.0051 / 0.034 | 5.6 (462) | 0.337 | 0.036 | 89 | 2.710 / 0.985 (64) | 0.039 | 0.337 | 0.332 | 1 of 463 | 0.929 | 0.338 | 0.928 | 0.25 |
| ship -5 deg | 0.0036 / 0.087 | 0.3 (23) | 0.293 | 0.055 | 81 | 1.476 / 1.147 (22) | 0.055 | 0.293 | 0.293 | 1 of 23 | 0.700 | 0.293 | 0.699 | 0.29 |
| ship +5 deg | 0.0035 / 0.087 | 0.1 (8) | 0.446 | 0.065 | 85 | 1.627 / 1.220 (25) | 0.065 | 0.446 | 0.446 | 1 of 8 | 2.365 | 0.446 | 2.365 | 0.32 |
| ship -15 deg | 0.0058 / 0.260 | 44.3 (3646) | 0.386 | 0.012 | 97 | 0.335 / 0.055 (84) | 0.012 | 0.386 | 0.164 | 1 of 3646 | 0.908 | 0.408 | 0.924 | 0.30 |
| ship +15 deg | 0.0055 / 0.260 | 44.3 (3646) | 0.185 | 0.002 | 99 | 0.234 / 0.040 (83) | 0.003 | 0.185 | 0.186 | 1 of 3646 | 0.928 | 0.249 | 0.955 | 0.34 |
| ship -45 deg | 0.0089 / 0.763 | 44.3 (3646) | 0.987 | 0.004 | 100 | 0.704 / 0.079 (89) | 0.005 | 0.300 | 0.325 | 1 of 3646 | 2.411 | 1.029 | 2.431 | 0.39 |
| ship +45 deg | 0.0085 / 0.763 | 44.3 (3646) | 0.703 | 0.010 | 99 | 0.533 / 0.074 (86) | 0.012 | 0.703 | 0.536 | 1 of 3646 | 1.543 | 0.764 | 1.575 | 0.34 |

| mirrored pair | rule 0.1, L2 % (the two) | apart, % of their mean |
| --- | --- | --- |
| ship -5 cm / ship +5 cm | 0.270 / 0.177 | 42 |
| ship -20 cm / ship +20 cm | 0.480 / 0.354 | 30 |
| ship -50 cm / ship +50 cm | 0.554 / 1.117 | 67 |
| ship z -20 cm / ship z +20 cm | 0.624 / 0.647 | 4 |
| ship -5 deg / ship +5 deg | 0.293 / 0.446 | 41 |
| ship -15 deg / ship +15 deg | 0.386 / 0.185 | 70 |
| ship -45 deg / ship +45 deg | 0.987 / 0.703 | 34 |

| one kind of factor of the rest pose kept on ALL patches, the others new: E off all anew, L2 %, median over the edits (largest) | c | Q | P | a | c and a | Q and P | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 0.014 (0.04) | 0.018 (0.11) | 0.917 (2.89) | 0.468 (1.12) | 0.463 (1.12) | 0.943 (2.90) | 1.306 (3.78) |

#### Dining Room (4,107 patches)

| tolerance | made again, % of the patches: median (least to most) | .. of what moves, % | .. of what stands, % | rule: E off all anew, L2 % | rule: L2 of the field (per area), % | oracle of the field at the same number: L2 of the field, % | flux % | per patch: median / ninth decile, % | oracle at the same number, L2 % | oracle that knows no light (by the change of the patch's operator a P, absolute), L2 % | .. by its relative change, L2 % | random at the same number, L2 % | rule with Q and P kept too (all four), L2 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.025 | 2.2 (1.1 to 11.5) | 100 | 0.5 | 0.123 | 0.183 | 0.111 | 0.070 | 0.060 / 0.17 | 0.087 | 0.087 | 0.136 | 1.691 | 0.382 |
| 0.05 | 1.5 (0.8 to 9.4) | 100 | 0.2 | 0.224 | 0.290 | 0.144 | 0.075 | 0.063 / 0.18 | 0.111 | 0.111 | 0.227 | 1.691 | 0.599 |
| 0.1 | 1.0 (0.4 to 8.4) | 82 | 0.1 | 0.773 | 1.230 | 0.324 | 0.109 | 0.061 / 0.18 | 0.253 | 0.254 | 0.747 | 1.691 | 1.718 |
| 0.2 | 0.5 (0.0 to 5.1) | 24 | 0.0 | 1.464 | 2.309 | 0.804 | 0.131 | 0.066 / 0.20 | 0.488 | 0.488 | 1.488 | 1.692 | 2.503 |
| 0.4 | 0.0 (0.0 to 0.9) | 0 | 0.0 | 1.593 | 2.309 | 2.286 | 0.165 | 0.072 / 0.21 | 1.493 | 1.494 | 1.593 | 1.692 | 2.690 |

| edit (making at rest) | change: median of all / of what moves | made again at 0.1, % (patches, by KeptFactors itself) | rule 0.1, L2 % | oracle, L2 % | gap 1 - oracle / rule, % | L2 of the field: rule / its oracle (gap), % | oracle that knows no light (absolute change of a P), L2 % | .. relative change, L2 % | random, L2 % | patches the oracle needs for the rule's L2 | all four kept, L2 % | nothing made again (c, a of the rest pose), L2 % | no update at all, L2 % | rank agreement of the change with the true error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frame 16 | 0.0052 / 0.212 | 8.4 (347) | 0.625 | 0.260 | 58 | 0.930 / 0.327 (65) | 0.260 | 0.923 | 5.088 | 116 of 347 | 1.761 | 5.364 | 18.047 | 0.86 |
| frame 32 | 0.0047 / 0.157 | 7.2 (296) | 1.147 | 0.231 | 80 | 1.713 / 0.320 (81) | 0.230 | 0.830 | 4.057 | 40 of 296 | 2.037 | 4.271 | 16.131 | 0.87 |
| ceramics z -6 cm | 0.0005 / 0.085 | 0.4 (15) | 1.344 | 0.476 | 65 | 2.211 / 0.916 (59) | 0.476 | 1.109 | 1.644 | 2 of 15 | 1.982 | 1.645 | 2.645 | 0.84 |
| ceramics z +6 cm | 0.0002 / 0.088 | 0.4 (16) | 1.819 | 0.478 | 74 | 2.902 / 0.881 (70) | 0.478 | 1.131 | 2.054 | 1 of 16 | 2.087 | 2.057 | 2.735 | 0.80 |
| ceramics z -18 cm | 0.0005 / 0.120 | 0.8 (32) | 1.625 | 0.287 | 82 | 2.013 / 0.523 (74) | 0.287 | 0.805 | 2.289 | 2 of 32 | 2.061 | 2.289 | 4.194 | 0.88 |
| ceramics z +18 cm | 0.0003 / 0.125 | 0.8 (34) | 2.053 | 0.230 | 89 | 2.795 / 0.406 (85) | 0.230 | 0.867 | 2.511 | 2 of 34 | 2.580 | 2.511 | 4.349 | 0.91 |
| ceramics x -12 cm | 0.0006 / 0.091 | 0.6 (26) | 0.921 | 0.311 | 66 | 1.530 / 0.528 (66) | 0.313 | 0.689 | 1.468 | 4 of 26 | 1.845 | 1.469 | 5.494 | 0.82 |
| ceramics x -60 cm | 0.0007 / 0.150 | 1.2 (51) | 0.924 | 0.353 | 62 | 1.582 / 0.510 (68) | 0.353 | 0.897 | 3.073 | 20 of 51 | 1.675 | 3.074 | 11.409 | 0.89 |
| artwork -16 cm | 0.0027 / 0.254 | 0.6 (23) | 0.386 | 0.252 | 35 | 0.426 / 0.311 (27) | 0.252 | 0.330 | 0.915 | 9 of 23 | 0.665 | 0.915 | 1.324 | 0.84 |
| artwork +16 cm | 0.0031 / 0.226 | 0.6 (26) | 0.277 | 0.254 | 8 | 0.354 / 0.301 (15) | 0.255 | 0.330 | 1.739 | 22 of 26 | 0.547 | 1.739 | 2.168 | 0.86 |
| lamp 1 -16 cm | 0.0017 / 0.153 | 2.6 (107) | 0.121 | 0.090 | 25 | 0.156 / 0.118 (24) | 0.090 | 0.339 | 0.398 | 57 of 107 | 0.269 | 0.406 | 0.499 | 0.79 |
| lamp 1 +16 cm | 0.0007 / 0.176 | 2.8 (117) | 0.118 | 0.071 | 40 | 0.142 / 0.099 (30) | 0.071 | 0.244 | 0.694 | 52 of 117 | 0.349 | 0.706 | 0.992 | 0.84 |
| lamp 2 -16 cm | 0.0011 / 0.154 | 2.9 (118) | 0.110 | 0.075 | 32 | 0.139 / 0.088 (37) | 0.075 | 0.282 | 0.539 | 50 of 118 | 0.342 | 0.544 | 0.850 | 0.84 |
| lamp 2 +16 cm | 0.0004 / 0.148 | 2.6 (106) | 0.076 | 0.052 | 31 | 0.107 / 0.069 (36) | 0.052 | 0.434 | 0.524 | 58 of 106 | 0.192 | 0.528 | 0.564 | 0.88 |

| mirrored pair | rule 0.1, L2 % (the two) | apart, % of their mean |
| --- | --- | --- |
| ceramics z -6 cm / ceramics z +6 cm | 1.344 / 1.819 | 30 |
| ceramics z -18 cm / ceramics z +18 cm | 1.625 / 2.053 | 23 |
| artwork -16 cm / artwork +16 cm | 0.386 / 0.277 | 33 |
| lamp 1 -16 cm / lamp 1 +16 cm | 0.121 / 0.118 | 2 |
| lamp 2 -16 cm / lamp 2 +16 cm | 0.110 / 0.076 | 37 |

| one kind of factor of the rest pose kept on ALL patches, the others new: E off all anew, L2 %, median over the edits (largest) | c | Q | P | a | c and a | Q and P | all four |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 0.017 (0.09) | 0.034 (0.28) | 1.731 (16.17) | 1.694 (5.36) | 1.692 (5.36) | 1.731 (16.18) | 2.690 (18.05) |

#### The first condition (R1): the oracle at the number of 0.1 against the rule

| scene | edits (counted) | gap 1 - oracle / rule at 0.1: median (largest), % | noise of two placements (median over the mirrored pairs), % | rule - oracle, L2 %, median | two makings of all factors, L2 % | patches the oracle needs for the rule's L2, share of the rule's number, median | share of the oracle's measure through c | met (gap above the noise, difference above two makings) | beside the condition: gap of the oracle that knows no light, median, % | beside the condition: gap in the L2 of the field (per area), median, %; its noise of two placements, % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Living Room 3 (7,152 patches) | 17 (17) | 62 (84) | 8 | 0.1933 | 0.0154 | 0.24 | 0.000 | yes | 62 | 57; 10 |
| Spaceship among pillars (8,228 patches) | 18 (18) | 99 (100) | 52 | 2.1529 | 0.0396 | 0.00 | 0.000 | yes | 99 | 82; 19 |
| Spaceship among pillars, floor of 0.5 (8,228 patches) | 18 (18) | 90 (100) | 41 | 0.3944 | 0.0336 | 0.00 | 0.000 | yes | 89 | 41; 10 |
| Dining Room (4,107 patches) | 14 (14) | 60 (89) | 30 | 0.4678 | 0.0452 | 0.36 | 0.000 | yes | 60 | 62; 26 |

#### Where the error of kept factors lies (medians over the edits of a scene)

| scene | share of the true error (squared, each patch kept alone) on the patches of the moved thing | .. on patches that the rule holds at 0.1 | .. in the 10 patches with most | share of the oracle's patches that the rule holds | rank agreement of the token's change with the true error | .. with the change of the patch's operator (no light) |
| --- | --- | --- | --- | --- | --- | --- |
| Living Room 3 (7,152 patches) | 0.30 | 0.20 | 0.65 | 0.47 | 0.74 | 0.31 |
| Spaceship among pillars (8,228 patches) | 0.02 | 1.00 | 0.99 | 0.58 | 0.44 | 0.80 |
| Spaceship among pillars, floor of 0.5 (8,228 patches) | 0.07 | 0.99 | 0.95 | 0.88 | 0.30 | 0.88 |
| Dining Room (4,107 patches) | 0.50 | 0.09 | 0.82 | 0.40 | 0.85 | 0.37 |

| the one patch whose kept factors leave most (medians over the edits) | its surface | its share of all area, % | its share of E squared (as flux), % | its share of the true error, % | change of its token | its own E off with a kept, % | held by the rule at 0.1 | on the moved thing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Living Room 3 (7,152 patches) | Rug (10 of 17 edits); else Floor, Sofa_0003, Sofa_0002 | 0.02 | 0.0 | 16 | 0.188 | 20.7 | 5 of 17 | 3 of 17 |
| Spaceship among pillars (8,228 patches) | Backdrop_0001 (18 of 18 edits) | 0.13 | 25.0 | 61 | 0.035 | 3.4 | 18 of 18 | 0 of 18 |
| Spaceship among pillars, floor of 0.5 (8,228 patches) | Backdrop_0001 (18 of 18 edits) | 0.13 | 11.2 | 57 | 0.013 | 1.2 | 18 of 18 | 0 of 18 |
| Dining Room (4,107 patches) | WhiteMarble (6 of 14 edits); else Ceramic_0006, Walls_0001, FrostedGlass_0002 | 0.04 | 0.6 | 25 | 0.287 | 12.6 | 4 of 14 | 6 of 14 |

### Selective update of the learned Global factors: the image (one source state for all arms, no camera noise, no Reconstructor)

#### Living Room 3 (7,152 patches): sofa -40 cm

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 7152 | 0.000 / 0.000 | 0.0000 | same | 5.283 | 3.162 | 33.486 | +0.0000 | +0.0000 | -0.0086 |
| rule 0.025 | 1453 | 0.362 / 0.345 | 0.1355 | 67.4 | 5.287 | 3.164 | 33.478 | +0.0044 | -0.0083 | -0.0042 |
| rule 0.05 | 1189 | 0.486 / 0.430 | 0.1610 | 65.9 | 5.288 | 3.165 | 33.476 | +0.0051 | -0.0100 | -0.0034 |
| rule 0.1 | 667 | 0.846 / 0.861 | 0.2031 | 62.7 | 5.291 | 3.170 | 33.474 | +0.0086 | -0.0126 | +0.0000 |
| rule 0.2 | 266 | 1.485 / 1.432 | 0.2390 | 59.7 | 5.315 | 3.202 | 33.428 | +0.0318 | -0.0586 | +0.0232 |
| rule 0.4 | 111 | 1.767 / 2.691 | 0.2798 | 57.9 | 5.323 | 3.218 | 33.413 | +0.0404 | -0.0735 | +0.0318 |
| oracle at the number of 0.1 | 667 | 0.402 / 0.378 | 0.1619 | 65.5 | 5.288 | 3.165 | 33.476 | +0.0052 | -0.0103 | -0.0033 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 667 | 1.134 / 1.478 | 0.2369 | 61.5 | 5.307 | 3.197 | 33.450 | +0.0243 | -0.0360 | +0.0157 |
| random at the number of 0.1 | 667 | 1.842 / 5.113 | 0.3991 | 54.9 | 5.318 | 3.219 | 33.419 | +0.0355 | -0.0672 | +0.0270 |
| rule 0.1 with Q and P kept too | 667 | 1.555 / 1.315 | 0.3827 | 56.1 | 5.309 | 3.191 | 33.434 | +0.0261 | -0.0526 | +0.0175 |
| nothing made again (c, a of the rest pose) | 0 | 1.925 / 5.166 | 0.4244 | 54.3 | 5.324 | 3.227 | 33.411 | +0.0414 | -0.0758 | +0.0328 |
| no update at all (all four of the rest pose) | 0 | 6.249 / 13.612 | 1.4193 | 43.8 | 5.498 | 3.493 | 33.044 | +0.2148 | -0.4423 | +0.2063 |
| all anew, composed once more | 7152 | 0.000 / 0.000 | 0.0000 | 154.2 | 5.283 | 3.162 | 33.486 | +0.0000 | -0.0000 | -0.0086 |
| all anew, another asking (source state, camera) | 7152 | 0.000 / 0.000 | 1.4060 | 46.2 | 5.280 | 3.159 | 33.489 | -0.0027 | +0.0028 | -0.0113 |
| rule 0.1, another asking | 667 | 0.846 / 0.861 | 1.4209 | 46.1 | 5.289 | 3.167 | 33.476 | +0.0059 | -0.0100 | -0.0027 |

Two askings of the rule at 0.1 differ against path tracing by 0.0027 points of L2 and 0.0026 dB. The two halves of the path-traced reference differ by 5.19 % (L2) and 0.67 % in blocks.

#### Living Room 3 (7,152 patches): table +30 deg

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 7152 | 0.000 / 0.000 | 0.0000 | same | 5.498 | 3.301 | 33.102 | +0.0000 | +0.0000 | +0.0011 |
| rule 0.025 | 112 | 0.075 / 0.120 | 0.0194 | 83.0 | 5.497 | 3.299 | 33.104 | -0.0011 | +0.0013 | -0.0001 |
| rule 0.05 | 108 | 0.092 / 0.120 | 0.0196 | 83.0 | 5.497 | 3.299 | 33.104 | -0.0012 | +0.0013 | -0.0001 |
| rule 0.1 | 102 | 0.464 / 0.120 | 0.0191 | 83.1 | 5.497 | 3.299 | 33.104 | -0.0011 | +0.0012 | +0.0000 |
| rule 0.2 | 93 | 0.536 / 0.120 | 0.0190 | 83.2 | 5.497 | 3.299 | 33.103 | -0.0010 | +0.0012 | +0.0000 |
| rule 0.4 | 90 | 0.569 / 0.120 | 0.0192 | 83.1 | 5.497 | 3.299 | 33.104 | -0.0011 | +0.0012 | -0.0000 |
| oracle at the number of 0.1 | 102 | 0.055 / 0.064 | 0.0187 | 83.3 | 5.497 | 3.299 | 33.103 | -0.0010 | +0.0009 | +0.0001 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 102 | 0.108 / 0.207 | 0.0200 | 82.7 | 5.496 | 3.299 | 33.104 | -0.0013 | +0.0016 | -0.0002 |
| random at the number of 0.1 | 102 | 0.587 / 0.597 | 0.0273 | 79.7 | 5.495 | 3.296 | 33.106 | -0.0030 | +0.0035 | -0.0019 |
| rule 0.1 with Q and P kept too | 102 | 0.524 / 0.154 | 0.0249 | 78.7 | 5.499 | 3.304 | 33.101 | +0.0013 | -0.0012 | +0.0023 |
| nothing made again (c, a of the rest pose) | 0 | 0.587 / 0.597 | 0.0275 | 79.6 | 5.495 | 3.296 | 33.106 | -0.0028 | +0.0034 | -0.0018 |
| no update at all (all four of the rest pose) | 0 | 0.920 / 0.716 | 0.0340 | 74.6 | 5.497 | 3.301 | 33.104 | -0.0009 | +0.0020 | +0.0001 |
| all anew, composed once more | 7152 | 0.000 / 0.000 | 0.0000 | 154.8 | 5.498 | 3.301 | 33.102 | -0.0000 | +0.0000 | +0.0011 |
| all anew, another asking (source state, camera) | 7152 | 0.000 / 0.000 | 1.3739 | 46.4 | 5.495 | 3.298 | 33.106 | -0.0027 | +0.0037 | -0.0016 |
| rule 0.1, another asking | 102 | 0.464 / 0.120 | 1.3741 | 46.4 | 5.494 | 3.296 | 33.107 | -0.0037 | +0.0049 | -0.0026 |

Two askings of the rule at 0.1 differ against path tracing by 0.0026 points of L2 and 0.0037 dB. The two halves of the path-traced reference differ by 5.20 % (L2) and 0.66 % in blocks.

#### Spaceship among pillars (8,228 patches): frame 16

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 8228 | 0.000 / 0.000 | 0.0000 | same | 2.113 | 0.956 | 45.039 | +0.0000 | +0.0000 | -0.0001 |
| rule 0.025 | 4093 | 0.717 / 0.011 | 0.0007 | 116.2 | 2.113 | 0.956 | 45.039 | +0.0001 | -0.0002 | +0.0000 |
| rule 0.05 | 3648 | 2.278 / 0.015 | 0.0007 | 116.0 | 2.113 | 0.956 | 45.039 | +0.0001 | -0.0002 | -0.0000 |
| rule 0.1 | 3646 | 2.278 / 0.015 | 0.0007 | 116.0 | 2.113 | 0.956 | 45.039 | +0.0001 | -0.0002 | +0.0000 |
| rule 0.2 | 3646 | 2.278 / 0.015 | 0.0007 | 116.0 | 2.113 | 0.956 | 45.039 | +0.0001 | -0.0002 | +0.0000 |
| rule 0.4 | 0 | 2.293 / 11.155 | 0.0069 | 88.2 | 2.114 | 0.956 | 45.041 | +0.0003 | +0.0017 | +0.0002 |
| oracle at the number of 0.1 | 3646 | 0.007 / 0.040 | 0.0005 | 111.2 | 2.113 | 0.956 | 45.039 | +0.0000 | +0.0000 | -0.0001 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 3646 | 0.718 / 0.011 | 0.0007 | 115.9 | 2.113 | 0.956 | 45.039 | +0.0001 | -0.0003 | +0.0000 |
| random at the number of 0.1 | 3646 | 0.747 / 6.866 | 0.0049 | 91.4 | 2.113 | 0.956 | 45.041 | +0.0002 | +0.0018 | +0.0001 |
| rule 0.1 with Q and P kept too | 3646 | 5.351 / 0.077 | 0.0025 | 106.3 | 2.114 | 0.957 | 45.038 | +0.0005 | -0.0010 | +0.0004 |
| nothing made again (c, a of the rest pose) | 0 | 2.293 / 11.155 | 0.0069 | 88.2 | 2.114 | 0.956 | 45.041 | +0.0003 | +0.0017 | +0.0002 |
| no update at all (all four of the rest pose) | 0 | 5.358 / 11.835 | 0.0096 | 86.2 | 2.114 | 0.957 | 45.039 | +0.0007 | +0.0003 | +0.0006 |
| all anew, composed once more | 8228 | 0.000 / 0.000 | 0.0000 | 175.3 | 2.113 | 0.956 | 45.039 | -0.0000 | -0.0000 | -0.0001 |
| all anew, another asking (source state, camera) | 8228 | 0.000 / 0.000 | 2.1725 | 47.6 | 2.111 | 0.934 | 45.076 | -0.0019 | +0.0364 | -0.0020 |
| rule 0.1, another asking | 3646 | 2.278 / 0.015 | 2.1725 | 47.6 | 2.111 | 0.935 | 45.075 | -0.0018 | +0.0362 | -0.0019 |

Two askings of the rule at 0.1 differ against path tracing by 0.0019 points of L2 and 0.0364 dB.

#### Spaceship among pillars (8,228 patches): frame 32

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 8228 | 0.000 / 0.000 | 0.0000 | same | 2.096 | 0.906 | 43.552 | +0.0000 | +0.0000 | -0.0003 |
| rule 0.025 | 4059 | 0.182 / 0.013 | 0.0007 | 113.6 | 2.096 | 0.906 | 43.551 | +0.0000 | -0.0001 | -0.0003 |
| rule 0.05 | 3649 | 2.846 / 0.016 | 0.0017 | 108.7 | 2.096 | 0.907 | 43.551 | +0.0003 | -0.0003 | -0.0000 |
| rule 0.1 | 3646 | 2.846 / 0.016 | 0.0017 | 108.6 | 2.096 | 0.907 | 43.551 | +0.0003 | -0.0003 | +0.0000 |
| rule 0.2 | 3646 | 2.846 / 0.016 | 0.0017 | 108.6 | 2.096 | 0.907 | 43.551 | +0.0003 | -0.0003 | -0.0000 |
| rule 0.4 | 0 | 2.864 / 10.989 | 0.0071 | 88.6 | 2.096 | 0.906 | 43.560 | -0.0003 | +0.0089 | -0.0006 |
| oracle at the number of 0.1 | 3646 | 0.007 / 0.038 | 0.0005 | 111.2 | 2.096 | 0.906 | 43.552 | -0.0000 | +0.0000 | -0.0003 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 3646 | 1.375 / 0.015 | 0.0017 | 108.7 | 2.096 | 0.907 | 43.551 | +0.0003 | -0.0004 | +0.0000 |
| random at the number of 0.1 | 3646 | 2.121 / 6.710 | 0.0051 | 91.4 | 2.096 | 0.906 | 43.559 | -0.0001 | +0.0070 | -0.0004 |
| rule 0.1 with Q and P kept too | 3646 | 7.581 / 0.076 | 0.0031 | 104.0 | 2.097 | 0.908 | 43.550 | +0.0006 | -0.0011 | +0.0003 |
| nothing made again (c, a of the rest pose) | 0 | 2.864 / 10.989 | 0.0071 | 88.6 | 2.096 | 0.906 | 43.560 | -0.0003 | +0.0089 | -0.0006 |
| no update at all (all four of the rest pose) | 0 | 7.587 / 12.450 | 0.0096 | 86.8 | 2.096 | 0.907 | 43.552 | +0.0001 | +0.0009 | -0.0002 |
| all anew, composed once more | 8228 | 0.000 / 0.000 | 0.0000 | 175.0 | 2.096 | 0.906 | 43.552 | +0.0000 | -0.0000 | -0.0003 |
| all anew, another asking (source state, camera) | 8228 | 0.000 / 0.000 | 2.1877 | 47.8 | 2.060 | 0.903 | 43.615 | -0.0358 | +0.0636 | -0.0361 |
| rule 0.1, another asking | 3646 | 2.846 / 0.016 | 2.1877 | 47.8 | 2.061 | 0.904 | 43.615 | -0.0355 | +0.0633 | -0.0358 |

Two askings of the rule at 0.1 differ against path tracing by 0.0358 points of L2 and 0.0636 dB.

#### Spaceship among pillars, floor of 0.5 (8,228 patches): frame 16

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 8228 | 0.000 / 0.000 | 0.0000 | same | 2.470 | 2.047 | 42.167 | +0.0000 | +0.0000 | +0.0003 |
| rule 0.025 | 3657 | 0.654 / 0.047 | 0.0038 | 99.1 | 2.470 | 2.047 | 42.168 | -0.0003 | +0.0007 | +0.0000 |
| rule 0.05 | 3646 | 0.654 / 0.046 | 0.0038 | 99.0 | 2.470 | 2.047 | 42.168 | -0.0003 | +0.0008 | +0.0000 |
| rule 0.1 | 3646 | 0.654 / 0.046 | 0.0038 | 99.0 | 2.470 | 2.047 | 42.168 | -0.0003 | +0.0008 | +0.0000 |
| rule 0.2 | 3646 | 0.654 / 0.046 | 0.0038 | 99.0 | 2.470 | 2.047 | 42.168 | -0.0003 | +0.0008 | +0.0000 |
| rule 0.4 | 38 | 0.669 / 10.383 | 0.0124 | 84.2 | 2.474 | 2.053 | 42.155 | +0.0046 | -0.0123 | +0.0049 |
| oracle at the number of 0.1 | 3646 | 0.017 / 0.101 | 0.0015 | 101.1 | 2.470 | 2.047 | 42.168 | +0.0000 | +0.0008 | +0.0003 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 3646 | 0.654 / 0.047 | 0.0038 | 99.1 | 2.470 | 2.047 | 42.168 | -0.0003 | +0.0007 | +0.0000 |
| random at the number of 0.1 | 3646 | 0.316 / 5.537 | 0.0089 | 88.4 | 2.474 | 2.052 | 42.158 | +0.0039 | -0.0086 | +0.0042 |
| rule 0.1 with Q and P kept too | 3646 | 1.539 / 0.048 | 0.0036 | 99.3 | 2.469 | 2.047 | 42.168 | -0.0005 | +0.0012 | -0.0002 |
| nothing made again (c, a of the rest pose) | 0 | 0.673 / 10.497 | 0.0126 | 83.9 | 2.474 | 2.053 | 42.156 | +0.0045 | -0.0114 | +0.0049 |
| no update at all (all four of the rest pose) | 0 | 1.566 / 12.572 | 0.0183 | 80.4 | 2.473 | 2.051 | 42.151 | +0.0033 | -0.0158 | +0.0036 |
| all anew, composed once more | 8228 | 0.000 / 0.000 | 0.0000 | 135.9 | 2.470 | 2.047 | 42.167 | +0.0000 | -0.0000 | +0.0003 |
| all anew, another asking (source state, camera) | 8228 | 0.000 / 0.000 | 1.4276 | 47.7 | 2.466 | 2.039 | 42.201 | -0.0039 | +0.0345 | -0.0036 |
| rule 0.1, another asking | 3646 | 0.654 / 0.046 | 1.4275 | 47.7 | 2.466 | 2.039 | 42.202 | -0.0043 | +0.0354 | -0.0039 |

Two askings of the rule at 0.1 differ against path tracing by 0.0039 points of L2 and 0.0346 dB.

#### Spaceship among pillars, floor of 0.5 (8,228 patches): frame 32

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 8228 | 0.000 / 0.000 | 0.0000 | same | 2.502 | 2.062 | 39.606 | +0.0000 | +0.0000 | -0.0003 |
| rule 0.025 | 3652 | 0.925 / 0.005 | 0.0016 | 105.9 | 2.503 | 2.063 | 39.605 | +0.0003 | -0.0005 | -0.0000 |
| rule 0.05 | 3646 | 0.925 / 0.005 | 0.0016 | 105.9 | 2.503 | 2.063 | 39.605 | +0.0003 | -0.0005 | +0.0000 |
| rule 0.1 | 3646 | 0.925 / 0.005 | 0.0016 | 105.9 | 2.503 | 2.063 | 39.605 | +0.0003 | -0.0005 | +0.0000 |
| rule 0.2 | 3646 | 0.925 / 0.005 | 0.0016 | 105.9 | 2.503 | 2.063 | 39.605 | +0.0003 | -0.0005 | +0.0000 |
| rule 0.4 | 18 | 0.937 / 8.605 | 0.0096 | 85.2 | 2.501 | 2.061 | 39.608 | -0.0012 | +0.0021 | -0.0015 |
| oracle at the number of 0.1 | 3646 | 0.005 / 0.056 | 0.0003 | 113.4 | 2.502 | 2.062 | 39.606 | -0.0000 | -0.0001 | -0.0003 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 3646 | 0.565 / 0.006 | 0.0017 | 106.0 | 2.502 | 2.062 | 39.606 | +0.0001 | -0.0003 | -0.0002 |
| random at the number of 0.1 | 3646 | 0.768 / 5.142 | 0.0095 | 86.7 | 2.500 | 2.059 | 39.614 | -0.0027 | +0.0086 | -0.0030 |
| rule 0.1 with Q and P kept too | 3646 | 2.406 / 0.008 | 0.0064 | 94.1 | 2.503 | 2.064 | 39.604 | +0.0011 | -0.0019 | +0.0008 |
| nothing made again (c, a of the rest pose) | 0 | 0.937 / 8.606 | 0.0096 | 85.2 | 2.501 | 2.061 | 39.608 | -0.0012 | +0.0021 | -0.0015 |
| no update at all (all four of the rest pose) | 0 | 2.420 / 10.892 | 0.0139 | 82.1 | 2.502 | 2.063 | 39.603 | +0.0002 | -0.0024 | -0.0001 |
| all anew, composed once more | 8228 | 0.000 / 0.000 | 0.0000 | 167.4 | 2.502 | 2.062 | 39.606 | -0.0000 | -0.0000 | -0.0003 |
| all anew, another asking (source state, camera) | 8228 | 0.000 / 0.000 | 1.4204 | 47.9 | 2.489 | 2.059 | 39.639 | -0.0132 | +0.0331 | -0.0135 |
| rule 0.1, another asking | 3646 | 0.925 / 0.005 | 1.4204 | 47.9 | 2.489 | 2.059 | 39.638 | -0.0129 | +0.0327 | -0.0132 |

Two askings of the rule at 0.1 differ against path tracing by 0.0132 points of L2 and 0.0331 dB.

#### Dining Room (4,107 patches): frame 16

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 4107 | 0.000 / 0.000 | 0.0000 | same | 5.875 | 2.932 | 40.950 | +0.0000 | +0.0000 | +0.0004 |
| rule 0.025 | 470 | 0.319 / 0.930 | 0.0021 | 96.8 | 5.875 | 2.932 | 40.948 | -0.0001 | -0.0017 | +0.0003 |
| rule 0.05 | 388 | 0.417 / 1.090 | 0.0039 | 95.0 | 5.875 | 2.932 | 40.949 | -0.0003 | -0.0008 | +0.0001 |
| rule 0.1 | 347 | 0.473 / 1.408 | 0.0046 | 94.8 | 5.875 | 2.932 | 40.950 | -0.0004 | -0.0003 | +0.0000 |
| rule 0.2 | 210 | 0.967 / 7.462 | 0.0072 | 93.3 | 5.875 | 2.932 | 40.950 | -0.0000 | -0.0004 | +0.0004 |
| rule 0.4 | 37 | 2.917 / 8.025 | 0.0174 | 88.2 | 5.878 | 2.937 | 40.948 | +0.0021 | -0.0016 | +0.0025 |
| oracle at the number of 0.1 | 347 | 0.273 / 0.191 | 0.0022 | 96.6 | 5.875 | 2.932 | 40.948 | +0.0001 | -0.0016 | +0.0005 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 347 | 0.777 / 1.756 | 0.0039 | 95.6 | 5.875 | 2.933 | 40.948 | +0.0000 | -0.0016 | +0.0004 |
| random at the number of 0.1 | 347 | 4.788 / 8.407 | 0.0225 | 87.1 | 5.879 | 2.940 | 40.948 | +0.0040 | -0.0021 | +0.0044 |
| rule 0.1 with Q and P kept too | 347 | 1.700 / 2.317 | 0.0310 | 85.3 | 5.877 | 2.938 | 40.949 | +0.0013 | -0.0005 | +0.0017 |
| nothing made again (c, a of the rest pose) | 0 | 5.149 / 8.491 | 0.0227 | 86.9 | 5.879 | 2.940 | 40.948 | +0.0040 | -0.0021 | +0.0044 |
| no update at all (all four of the rest pose) | 0 | 19.350 / 11.633 | 0.1149 | 74.3 | 5.899 | 2.983 | 40.937 | +0.0236 | -0.0132 | +0.0240 |
| all anew, composed once more | 4107 | 0.000 / 0.000 | 0.0000 | 168.9 | 5.875 | 2.932 | 40.950 | -0.0000 | +0.0000 | +0.0004 |
| all anew, another asking (source state, camera) | 4107 | 0.000 / 0.000 | 2.0981 | 52.6 | 5.704 | 2.932 | 40.948 | -0.1713 | -0.0016 | -0.1709 |
| rule 0.1, another asking | 347 | 0.473 / 1.408 | 2.0981 | 52.6 | 5.704 | 2.932 | 40.948 | -0.1717 | -0.0019 | -0.1713 |

Two askings of the rule at 0.1 differ against path tracing by 0.1713 points of L2 and 0.0016 dB.

#### Dining Room (4,107 patches): frame 32

| arm | patches made again | E as the state holds it, off all anew: flat / with directions, % | image off all anew: L2 % | dB | against path tracing: L2 % | blocks of 8 x 8, % | dB | what reuse adds: L2 against path tracing less that of all anew, points | dB | L2 against path tracing less that of the rule at 0.1, points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all four factors made anew | 4107 | 0.000 / 0.000 | 0.0000 | same | 5.820 | 2.668 | 40.887 | +0.0000 | +0.0000 | -0.0003 |
| rule 0.025 | 439 | 0.315 / 0.537 | 0.0028 | 99.7 | 5.820 | 2.668 | 40.886 | -0.0001 | -0.0006 | -0.0004 |
| rule 0.05 | 377 | 0.410 / 0.671 | 0.0031 | 99.1 | 5.820 | 2.668 | 40.886 | -0.0001 | -0.0006 | -0.0004 |
| rule 0.1 | 296 | 0.558 / 3.419 | 0.0045 | 97.2 | 5.821 | 2.669 | 40.886 | +0.0003 | -0.0009 | +0.0000 |
| rule 0.2 | 99 | 1.600 / 6.495 | 0.0092 | 94.9 | 5.821 | 2.671 | 40.885 | +0.0011 | -0.0014 | +0.0008 |
| rule 0.4 | 21 | 1.854 / 7.419 | 0.0118 | 91.6 | 5.822 | 2.670 | 40.885 | +0.0015 | -0.0012 | +0.0012 |
| oracle at the number of 0.1 | 296 | 0.252 / 0.174 | 0.0028 | 100.3 | 5.820 | 2.668 | 40.887 | -0.0000 | -0.0001 | -0.0004 |
| oracle that knows no light (relative change of a P), at the number of 0.1 | 296 | 0.642 / 1.453 | 0.0039 | 97.3 | 5.820 | 2.668 | 40.886 | +0.0001 | -0.0008 | -0.0003 |
| random at the number of 0.1 | 296 | 4.131 / 7.321 | 0.0122 | 91.2 | 5.821 | 2.669 | 40.887 | +0.0006 | +0.0001 | +0.0003 |
| rule 0.1 with Q and P kept too | 296 | 1.929 / 3.291 | 0.0127 | 89.0 | 5.821 | 2.671 | 40.883 | +0.0011 | -0.0041 | +0.0007 |
| nothing made again (c, a of the rest pose) | 0 | 4.148 / 7.447 | 0.0122 | 91.1 | 5.821 | 2.669 | 40.887 | +0.0007 | +0.0002 | +0.0003 |
| no update at all (all four of the rest pose) | 0 | 17.430 / 8.719 | 0.0536 | 79.9 | 5.831 | 2.684 | 40.880 | +0.0102 | -0.0069 | +0.0099 |
| all anew, composed once more | 4107 | 0.000 / 0.000 | 0.0000 | 169.2 | 5.820 | 2.668 | 40.887 | +0.0000 | +0.0000 | -0.0003 |
| all anew, another asking (source state, camera) | 4107 | 0.000 / 0.000 | 1.9468 | 52.6 | 5.787 | 2.689 | 40.880 | -0.0337 | -0.0063 | -0.0340 |
| rule 0.1, another asking | 296 | 0.558 / 3.419 | 1.9467 | 52.6 | 5.787 | 2.690 | 40.879 | -0.0334 | -0.0072 | -0.0337 |

Two askings of the rule at 0.1 differ against path tracing by 0.0337 points of L2 and 0.0063 dB.

### Runtime (not the selective update itself): what the tolerance costs in motion, the renderer as it is, no Reconstructor

#### Living Room 3 (7,152 patches)

| tolerance | frame at 4 samples, ms (mean; slowest) | frame at 1 sample, ms | build alone, ms | generator step of the build, ms | patches made again a frame, % (most) | peak memory, GB |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 33.77 (35.59; 57.1) | 32.03 | 26.04 | 2.38 | 3.01 (4.5) | 8.3 |
| 0.025 | 35.68 (35.79; 44.1) | 34.30 | 28.04 | 3.10 | 15.01 (16.7) | 8.3 |
| 0.05 | 34.92 (35.10; 43.6) | 33.66 | 27.32 | 2.63 | 10.61 (14.0) | 8.3 |
| 0.2 | 32.91 (33.09; 35.8) | 31.33 | 25.54 | 2.33 | 0.58 (1.4) | 8.3 |
| 0.4 | 32.72 (32.94; 36.0) | 31.19 | 25.36 | 2.29 | 0.13 (1.4) | 8.3 |
| 0 (every changed patch again) | 46.81 (47.32; 75.8) | 45.34 | 39.36 | 14.21 | 100.00 (100.0) | 8.3 |
| none ever again | 32.59 (32.86; 41.6) | 31.26 | 25.78 | 2.28 | 0.00 (0.0) | 8.3 |
| 0.1 (again) | 34.32 (34.51; 39.8) | 32.12 | 26.33 | 2.36 | 3.01 (4.5) | 8.3 |

Two measurements of 0.1 in this launch differ by 0.55 ms at 4 samples and 0.08 ms at 1. The factor step alone, at one pose, the device idle before and after (ms): tokens 1.29, Q and P 0.23, c and a of 71 0.30, c and a of 715 1.22, c and a of 7152 10.90, incident 2.50.

#### Spaceship among pillars (8,228 patches)

| tolerance | frame at 4 samples, ms (mean; slowest) | frame at 1 sample, ms | build alone, ms | generator step of the build, ms | patches made again a frame, % (most) | peak memory, GB |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 23.39 (24.06; 30.9) | 21.39 | 20.49 | 1.04 | 8.34 (19.4) | 6.2 |
| 0.025 | 27.00 (26.74; 29.0) | 25.28 | 24.62 | 5.16 | 35.59 (46.3) | 6.2 |
| 0.05 | 23.92 (24.29; 26.8) | 22.31 | 21.41 | 2.00 | 17.86 (31.0) | 6.2 |
| 0.2 | 22.20 (22.53; 26.9) | 20.66 | 19.86 | 0.24 | 3.70 (37.1) | 6.2 |
| 0.4 | 21.70 (22.07; 26.9) | 20.08 | 19.44 | 0.23 | 1.84 (34.0) | 6.2 |
| 0 (every changed patch again) | 36.03 (36.03; 36.6) | 34.39 | 33.60 | 14.03 | 100.00 (100.0) | 6.2 |
| none ever again | 21.72 (22.40; 51.3) | 20.05 | 19.32 | 0.23 | 0.00 (0.0) | 6.2 |
| 0.1 (again) | 23.04 (23.15; 24.9) | 21.25 | 20.54 | 1.05 | 8.34 (19.4) | 6.2 |

Two measurements of 0.1 in this launch differ by 0.35 ms at 4 samples and 0.14 ms at 1. The factor step alone, at one pose, the device idle before and after (ms): tokens 1.59, Q and P 0.26, c and a of 82 0.24, c and a of 822 1.30, c and a of 8228 12.31, incident 0.84.

#### Spaceship among pillars, floor of 0.5 (8,228 patches)

| tolerance | frame at 4 samples, ms (mean; slowest) | frame at 1 sample, ms | build alone, ms | generator step of the build, ms | patches made again a frame, % (most) | peak memory, GB |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 23.76 (24.34; 30.5) | 20.96 | 20.63 | 0.92 | 8.12 (23.0) | 6.2 |
| 0.025 | 26.74 (26.38; 29.5) | 25.01 | 24.37 | 4.79 | 31.59 (44.3) | 6.2 |
| 0.05 | 23.67 (24.32; 28.7) | 21.86 | 21.05 | 1.49 | 16.10 (34.8) | 6.2 |
| 0.2 | 22.63 (23.02; 27.1) | 20.94 | 20.04 | 0.24 | 3.96 (35.7) | 6.2 |
| 0.4 | 22.71 (22.76; 27.4) | 20.81 | 20.01 | 0.27 | 1.89 (32.0) | 6.2 |
| 0 (every changed patch again) | 36.23 (36.22; 37.2) | 34.60 | 33.86 | 14.15 | 100.00 (100.0) | 6.2 |
| none ever again | 21.94 (22.80; 63.4) | 20.05 | 19.44 | 0.24 | 0.00 (0.0) | 6.2 |
| 0.1 (again) | 22.95 (23.23; 25.6) | 21.15 | 20.56 | 0.84 | 8.12 (23.0) | 6.2 |

Two measurements of 0.1 in this launch differ by 0.81 ms at 4 samples and 0.19 ms at 1. The factor step alone, at one pose, the device idle before and after (ms): tokens 1.61, Q and P 0.25, c and a of 82 0.24, c and a of 822 1.34, c and a of 8228 12.50, incident 0.82.

#### Dining Room (4,107 patches)

| tolerance | frame at 4 samples, ms (mean; slowest) | frame at 1 sample, ms | build alone, ms | generator step of the build, ms | patches made again a frame, % (most) | peak memory, GB |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 14.21 (15.05; 23.9) | 13.23 | 12.92 | 1.38 | 5.37 (6.6) | 4.1 |
| 0.025 | 14.17 (14.30; 15.2) | 13.90 | 12.77 | 1.12 | 8.53 (9.2) | 4.1 |
| 0.05 | 14.18 (14.26; 15.8) | 13.70 | 12.96 | 1.36 | 7.70 (8.6) | 4.1 |
| 0.2 | 14.11 (13.96; 14.7) | 13.12 | 12.82 | 1.18 | 1.49 (2.4) | 4.1 |
| 0.4 | 13.72 (13.81; 14.9) | 13.25 | 12.55 | 1.08 | 0.12 (0.3) | 4.1 |
| 0 (every changed patch again) | 21.06 (21.19; 22.7) | 20.92 | 19.89 | 8.01 | 100.00 (100.0) | 4.1 |
| none ever again | 13.62 (13.66; 14.8) | 13.43 | 12.73 | 1.20 | 0.00 (0.0) | 4.1 |
| 0.1 (again) | 14.12 (14.26; 15.9) | 13.22 | 13.13 | 1.44 | 5.37 (6.5) | 4.1 |

Two measurements of 0.1 in this launch differ by 0.08 ms at 4 samples and 0.01 ms at 1. The factor step alone, at one pose, the device idle before and after (ms): tokens 0.76, Q and P 0.15, c and a of 41 0.24, c and a of 410 0.67, c and a of 4107 6.37, incident 0.60.

### The second condition (R2): another tolerance with an image that path tracing does not tell apart, at a lower frame time

| scene, edit | two askings of 0.1 differ by, points of L2 against path tracing | 0.025: L2 against path tracing less that of 0.1, points | 0.05: L2 against path tracing less that of 0.1, points | 0.2: L2 against path tracing less that of 0.1, points | 0.4: L2 against path tracing less that of 0.1, points |
| --- | --- | --- | --- | --- | --- |
| lr3 | sofa -40 cm | 0.0027 | -0.0042 (apart) | -0.0034 (apart) | +0.0232 (apart) | +0.0318 (apart) |
| lr3 | table +30 deg | 0.0026 | -0.0001 (within) | -0.0001 (within) | +0.0000 (within) | -0.0000 (within) |
| pillars | frame 16 | 0.0019 | +0.0000 (within) | -0.0000 (within) | +0.0000 (within) | +0.0002 (within) |
| pillars | frame 32 | 0.0358 | -0.0003 (within) | -0.0000 (within) | -0.0000 (within) | -0.0006 (within) |
| floor | frame 16 | 0.0039 | +0.0000 (within) | +0.0000 (within) | +0.0000 (within) | +0.0049 (apart) |
| floor | frame 32 | 0.0132 | -0.0000 (within) | +0.0000 (within) | +0.0000 (within) | -0.0015 (within) |
| dining | frame 16 | 0.1713 | +0.0003 (within) | +0.0001 (within) | +0.0004 (within) | +0.0025 (within) |
| dining | frame 32 | 0.0337 | -0.0004 (within) | -0.0004 (within) | +0.0008 (within) | +0.0012 (within) |

| scene | frame at 0.1, 4 samples, ms | two measurements of 0.1 differ by, ms | 0.025: frame less that of 0.1, ms | 0.05: frame less that of 0.1, ms | 0.2: frame less that of 0.1, ms | 0.4: frame less that of 0.1, ms | 0: frame less that of 0.1, ms | 1e+09: frame less that of 0.1, ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Living Room 3 (7,152 patches) | 33.77 | 0.55 | +1.91 | +1.15 | -0.86 | -1.05 | +13.04 | -1.18 |
| Spaceship among pillars (8,228 patches) | 23.39 | 0.35 | +3.60 | +0.53 | -1.20 | -1.70 | +12.64 | -1.67 |
| Spaceship among pillars, floor of 0.5 (8,228 patches) | 23.76 | 0.81 | +2.98 | -0.10 | -1.14 | -1.06 | +12.47 | -1.83 |
| Dining Room (4,107 patches) | 14.21 | 0.08 | -0.03 | -0.03 | -0.10 | -0.48 | +6.85 | -0.58 |

| tolerance | image not told apart in every edit with a reference | faster than 0.1 by more than its noise in a scene | slower in another | condition met |
| --- | --- | --- | --- | --- |
| 0.025 | no | no | yes | no |
| 0.05 | no | no | yes | no |
| 0.2 | no | yes | no | no |
| 0.4 | no | yes | no | no |
