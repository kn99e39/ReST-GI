The run with the least E among those whose median frame, denoiser included, fits into the time. Nothing is interpolated.

### 8.3 ms

| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |
| --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Dining Room | Path tracing | 8 | yes | 5.42 | 0.0164 | 0.00026 | 35.19 | 0.968 |
| Dining Room | NRC | 16 | yes | 7.29 | 0.0102 | 0.00024 | 37.23 | 0.979 |
| Dining Room | ReSTIR PT Enhanced | 4 | yes | 7.94 | 0.0302 | 0.00096 | 32.53 | 0.966 |
| Dining Room | ReSTIR PT Enhanced, averaged frames | 1 | yes | 5.09 | 0.0763 | 0.0019 | 29.00 | 0.931 |
| Dining Room | DDGI (NVIDIA's settings) | 16 | yes | 3.93 | 0.0221 | 0.0060 | 31.89 | 0.958 |
| Dining Room | DDGI (linear, no thresholds) | 16 | yes | 3.94 | 0.0213 | 0.0047 | 32.48 | 0.964 |
| Dining Room | TransGI (direct light by Mitsuba's film) | 1 | no | 7.73 | 0.2519 | 0.0077 | 20.64 | 0.556 |
| Dining Room | TransGI | 4 | no | 8.27 | 0.1495 | 0.0060 | 22.37 | 0.551 |
| Dining Room | TransGI + D3D12 direct light, put together | 4 | no | 7.47 | 0.1506 | 0.0061 | 22.36 | 0.551 |
| Spaceship | Path tracing | 16 | yes | 6.62 | 0.0156 | 0.00029 | 36.36 | 0.983 |
| Spaceship | NRC | 16 | yes | 6.72 | 0.0166 | 0.00065 | 35.14 | 0.979 |
| Spaceship | ReSTIR PT Enhanced | 2 | yes | 5.69 | 0.0699 | 0.0041 | 30.78 | 0.955 |
| Spaceship | ReSTIR PT Enhanced, averaged frames | 2 | yes | 7.02 | 0.0639 | 0.0031 | 31.10 | 0.958 |
| Spaceship, pillars | Path tracing | 16 | yes | 7.38 | 0.0088 | 0.00011 | 36.22 | 0.981 |
| Spaceship, pillars | NRC | 16 | yes | 6.63 | 0.0097 | 0.00042 | 34.84 | 0.978 |
| Spaceship, pillars | ReSTIR PT Enhanced | 2 | yes | 7.66 | 0.0370 | 0.0012 | 30.67 | 0.952 |
| Spaceship, pillars, bright floor | Path tracing | 16 | yes | 7.42 | 0.0035 | 5.8e-05 | 36.08 | 0.979 |
| Spaceship, pillars, bright floor | NRC | 16 | yes | 6.67 | 0.0039 | 0.00018 | 35.15 | 0.977 |
| Spaceship, pillars, bright floor | ReSTIR PT Enhanced | 2 | yes | 7.88 | 0.0148 | 0.00057 | 30.48 | 0.944 |
| Living Room 3 | Path tracing | 8 | yes | 8.10 | 0.0041 | 0.0023 | 32.20 | 0.952 |
| Living Room 3 | NRC | 16 | yes | 6.11 | 0.0036 | 0.0016 | 31.77 | 0.960 |
| Living Room 3 | ReSTIR PT Enhanced | 1 | yes | 5.85 | 0.0060 | 0.00075 | 30.41 | 0.918 |

### 16.7 ms

| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |
| --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Dining Room | Path tracing | 16 | yes | 9.19 | 0.0109 | 0.00017 | 36.90 | 0.976 |
| Dining Room | NRC | 32 | yes | 12.18 | 0.0069 | 0.00019 | 38.80 | 0.984 |
| Dining Room | ReSTIR PT Enhanced | 8 | yes | 11.61 | 0.0291 | 0.00087 | 32.61 | 0.966 |
| Dining Room | ReSTIR PT Enhanced, averaged frames | 4 | yes | 14.93 | 0.0336 | 0.00087 | 33.13 | 0.963 |
| Dining Room | DDGI (NVIDIA's settings) | 64 | yes | 10.41 | 0.0167 | 0.0057 | 32.48 | 0.965 |
| Dining Room | DDGI (linear, no thresholds) | 64 | yes | 10.39 | 0.0158 | 0.0044 | 33.13 | 0.970 |
| Dining Room | TransGI (direct light by Mitsuba's film) | 16 | yes | 13.37 | 0.0232 | 0.0044 | 30.77 | 0.854 |
| Dining Room | TransGI | 16 | yes | 11.97 | 0.0210 | 0.0046 | 32.67 | 0.967 |
| Dining Room | TransGI + D3D12 direct light, put together | 64 | yes | 13.94 | 0.0158 | 0.0043 | 33.27 | 0.972 |
| Spaceship | Path tracing | 32 | yes | 11.37 | 0.0098 | 0.00014 | 38.16 | 0.988 |
| Spaceship | NRC | 32 | yes | 10.89 | 0.0106 | 0.00041 | 36.74 | 0.983 |
| Spaceship | ReSTIR PT Enhanced | 4 | yes | 9.64 | 0.0463 | 0.0019 | 32.43 | 0.965 |
| Spaceship | ReSTIR PT Enhanced, averaged frames | 4 | yes | 12.17 | 0.0439 | 0.0018 | 32.69 | 0.967 |
| Spaceship, pillars | Path tracing | 32 | yes | 13.07 | 0.0055 | 5.7e-05 | 38.02 | 0.986 |
| Spaceship, pillars | NRC | 32 | yes | 10.82 | 0.0063 | 0.00032 | 36.26 | 0.982 |
| Spaceship, pillars | ReSTIR PT Enhanced | 4 | yes | 13.51 | 0.0254 | 0.00084 | 32.31 | 0.963 |
| Spaceship, pillars, bright floor | Path tracing | 32 | yes | 13.02 | 0.0022 | 3.3e-05 | 37.86 | 0.984 |
| Spaceship, pillars, bright floor | NRC | 32 | yes | 10.82 | 0.0026 | 0.00015 | 36.53 | 0.982 |
| Spaceship, pillars, bright floor | ReSTIR PT Enhanced | 4 | yes | 13.88 | 0.0105 | 0.00047 | 31.90 | 0.955 |
| Living Room 3 | Path tracing | 16 | yes | 14.70 | 0.0021 | 0.00074 | 34.74 | 0.961 |
| Living Room 3 | NRC | 32 | yes | 10.02 | 0.0035 | 0.0016 | 31.88 | 0.964 |
| Living Room 3 | ReSTIR PT Enhanced | 2 | yes | 9.90 | 0.0049 | 0.00061 | 31.43 | 0.928 |

### 33.3 ms

| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |
| --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Dining Room | Path tracing | 64 | yes | 32.22 | 0.0050 | 7.1e-05 | 40.20 | 0.986 |
| Dining Room | NRC | 64 | yes | 22.18 | 0.0048 | 0.00017 | 40.20 | 0.988 |
| Dining Room | ReSTIR PT Enhanced | 16 | yes | 18.93 | 0.0287 | 0.00079 | 32.65 | 0.967 |
| Dining Room | ReSTIR PT Enhanced, averaged frames | 8 | yes | 27.89 | 0.0244 | 0.00054 | 34.73 | 0.971 |
| Dining Room | DDGI (NVIDIA's settings) | 150 | yes | 21.96 | 0.0150 | 0.0056 | 32.76 | 0.967 |
| Dining Room | DDGI (linear, no thresholds) | 150 | yes | 21.93 | 0.0142 | 0.0043 | 33.45 | 0.973 |
| Dining Room | TransGI (direct light by Mitsuba's film) | 64 | yes | 26.22 | 0.0151 | 0.0042 | 32.71 | 0.933 |
| Dining Room | TransGI | 64 | yes | 21.16 | 0.0158 | 0.0043 | 33.27 | 0.972 |
| Dining Room | TransGI + D3D12 direct light, put together | 150 | yes | 21.26 | 0.0141 | 0.0043 | 33.48 | 0.974 |
| Spaceship | Path tracing | 64 | yes | 20.98 | 0.0063 | 7.6e-05 | 39.91 | 0.991 |
| Spaceship | NRC | 64 | yes | 19.18 | 0.0069 | 0.00026 | 38.37 | 0.987 |
| Spaceship | ReSTIR PT Enhanced | 16 | yes | 33.13 | 0.0235 | 0.00059 | 35.45 | 0.979 |
| Spaceship | ReSTIR PT Enhanced, averaged frames | 8 | yes | 22.58 | 0.0312 | 0.0011 | 34.15 | 0.974 |
| Spaceship, pillars | Path tracing | 64 | yes | 24.37 | 0.0036 | 3.3e-05 | 39.80 | 0.990 |
| Spaceship, pillars | NRC | 64 | yes | 19.25 | 0.0042 | 0.00024 | 37.68 | 0.986 |
| Spaceship, pillars | ReSTIR PT Enhanced | 8 | yes | 25.19 | 0.0182 | 0.00055 | 33.74 | 0.970 |
| Spaceship, pillars, bright floor | Path tracing | 64 | yes | 24.34 | 0.0015 | 1.9e-05 | 39.64 | 0.988 |
| Spaceship, pillars, bright floor | NRC | 64 | yes | 19.27 | 0.0018 | 0.00013 | 37.86 | 0.986 |
| Spaceship, pillars, bright floor | ReSTIR PT Enhanced | 8 | yes | 26.03 | 0.0076 | 0.00031 | 33.22 | 0.964 |
| Living Room 3 | Path tracing | 32 | yes | 27.97 | 0.0012 | 0.00014 | 37.01 | 0.968 |
| Living Room 3 | NRC | 64 | yes | 17.86 | 0.0032 | 0.0015 | 32.21 | 0.966 |
| Living Room 3 | ReSTIR PT Enhanced | 4 | yes | 17.84 | 0.0040 | 0.00054 | 32.37 | 0.938 |
