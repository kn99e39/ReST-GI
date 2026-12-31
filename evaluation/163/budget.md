The run with the least E among those whose median frame, denoiser included, fits into the time. Nothing is interpolated.

### 8.3 ms

| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |
| --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Dining Room | Path tracing | 8 | yes | 5.52 | 0.0164 | 0.00026 | 35.19 | 0.968 |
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
| Spaceship, pillars | Path tracing | 16 | yes | 7.48 | 0.0088 | 0.00011 | 36.22 | 0.981 |
| Spaceship, pillars | NRC | 16 | yes | 6.63 | 0.0097 | 0.00042 | 34.84 | 0.978 |
| Spaceship, pillars | ReSTIR PT Enhanced | 2 | yes | 7.66 | 0.0370 | 0.0012 | 30.67 | 0.952 |
| Spaceship, pillars, bright floor | Path tracing | 16 | yes | 7.49 | 0.0035 | 5.8e-05 | 36.08 | 0.979 |
| Spaceship, pillars, bright floor | NRC | 16 | yes | 6.67 | 0.0039 | 0.00018 | 35.15 | 0.977 |
| Spaceship, pillars, bright floor | ReSTIR PT Enhanced | 2 | yes | 7.88 | 0.0148 | 0.00057 | 30.48 | 0.944 |
| Living Room 3 | Path tracing | 8 | yes | 8.10 | 0.0040 | 0.0022 | 32.34 | 0.952 |
| Living Room 3 | NRC | 16 | yes | 6.12 | 0.0032 | 0.0015 | 32.01 | 0.962 |
| Living Room 3 | ReSTIR PT Enhanced | 1 | yes | 5.76 | 0.0059 | 0.00071 | 30.45 | 0.919 |

### 16.7 ms

| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |
| --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Dining Room | Path tracing | 16 | yes | 9.51 | 0.0109 | 0.00017 | 36.90 | 0.976 |
| Dining Room | NRC | 32 | yes | 12.18 | 0.0069 | 0.00019 | 38.80 | 0.984 |
| Dining Room | ReSTIR PT Enhanced | 8 | yes | 11.61 | 0.0291 | 0.00087 | 32.61 | 0.966 |
| Dining Room | ReSTIR PT Enhanced, averaged frames | 4 | yes | 14.93 | 0.0336 | 0.00087 | 33.13 | 0.963 |
| Dining Room | DDGI (NVIDIA's settings) | 64 | yes | 10.41 | 0.0167 | 0.0057 | 32.48 | 0.965 |
| Dining Room | DDGI (linear, no thresholds) | 64 | yes | 10.39 | 0.0158 | 0.0044 | 33.13 | 0.970 |
| Dining Room | TransGI (direct light by Mitsuba's film) | 16 | yes | 13.37 | 0.0232 | 0.0044 | 30.77 | 0.854 |
| Dining Room | TransGI | 16 | yes | 11.97 | 0.0210 | 0.0046 | 32.67 | 0.967 |
| Dining Room | TransGI + D3D12 direct light, put together | 64 | yes | 13.94 | 0.0158 | 0.0043 | 33.27 | 0.972 |
| Dining Room | Ours | 4 | yes | 14.89 | 0.0056 | 0.00023 | 39.04 | 0.985 |
| Dining Room | Ours, no generator | 8 | yes | 13.63 | 0.0076 | 0.0029 | 33.69 | 0.963 |
| Dining Room | Ours, OptiX instead of the Reconstructor | 8 | no | 15.69 | 0.0109 | 0.00024 | 34.32 | 0.965 |
| Dining Room | Ours, no generator, OptiX instead of the Reconstructor | 16 | no | 15.47 | 0.0104 | 0.0027 | 31.88 | 0.950 |
| Spaceship | Path tracing | 32 | yes | 11.49 | 0.0098 | 0.00014 | 38.16 | 0.988 |
| Spaceship | NRC | 32 | yes | 10.89 | 0.0106 | 0.00041 | 36.74 | 0.983 |
| Spaceship | ReSTIR PT Enhanced | 4 | yes | 9.64 | 0.0463 | 0.0019 | 32.43 | 0.965 |
| Spaceship | ReSTIR PT Enhanced, averaged frames | 4 | yes | 12.17 | 0.0439 | 0.0018 | 32.69 | 0.967 |
| Spaceship | Ours, no generator | 4 | yes | 14.40 | 0.0077 | 0.00026 | 38.69 | 0.989 |
| Spaceship | Ours, no generator, OptiX instead of the Reconstructor | 4 | yes | 14.79 | 0.0146 | 0.00046 | 35.63 | 0.983 |
| Spaceship, pillars | Path tracing | 32 | yes | 13.11 | 0.0055 | 5.7e-05 | 38.02 | 0.986 |
| Spaceship, pillars | NRC | 32 | yes | 10.82 | 0.0063 | 0.00032 | 36.26 | 0.982 |
| Spaceship, pillars | ReSTIR PT Enhanced | 4 | yes | 13.51 | 0.0254 | 0.00084 | 32.31 | 0.963 |
| Spaceship, pillars | Ours, no generator | 1 | yes | 15.40 | 0.0287 | 0.00075 | 31.25 | 0.951 |
| Spaceship, pillars | Ours, no generator, OptiX instead of the Reconstructor | 1 | yes | 16.05 | 0.0218 | 0.0014 | 32.14 | 0.967 |
| Spaceship, pillars, bright floor | Path tracing | 32 | yes | 13.25 | 0.0022 | 3.3e-05 | 37.86 | 0.984 |
| Spaceship, pillars, bright floor | NRC | 32 | yes | 10.82 | 0.0026 | 0.00015 | 36.53 | 0.982 |
| Spaceship, pillars, bright floor | ReSTIR PT Enhanced | 4 | yes | 13.88 | 0.0105 | 0.00047 | 31.90 | 0.955 |
| Spaceship, pillars, bright floor | Ours, no generator | 1 | yes | 15.31 | 0.0125 | 0.0033 | 30.49 | 0.951 |
| Spaceship, pillars, bright floor | Ours, no generator, OptiX instead of the Reconstructor | 1 | yes | 15.95 | 0.0110 | 0.0039 | 30.86 | 0.965 |
| Living Room 3 | Path tracing | 16 | yes | 14.71 | 0.0020 | 0.00069 | 34.96 | 0.962 |
| Living Room 3 | NRC | 32 | yes | 9.99 | 0.0027 | 0.0012 | 32.59 | 0.965 |
| Living Room 3 | ReSTIR PT Enhanced | 2 | yes | 9.84 | 0.0048 | 0.00063 | 31.42 | 0.928 |

### 33.3 ms

| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |
| --- | --- | --: | --- | --: | --: | --: | --: | --: |
| Dining Room | Path tracing | 32 | yes | 17.54 | 0.0073 | 0.00011 | 38.57 | 0.981 |
| Dining Room | NRC | 64 | yes | 22.18 | 0.0048 | 0.00017 | 40.20 | 0.988 |
| Dining Room | ReSTIR PT Enhanced | 16 | yes | 18.93 | 0.0287 | 0.00079 | 32.65 | 0.967 |
| Dining Room | ReSTIR PT Enhanced, averaged frames | 8 | yes | 27.89 | 0.0244 | 0.00054 | 34.73 | 0.971 |
| Dining Room | DDGI (NVIDIA's settings) | 150 | yes | 21.96 | 0.0150 | 0.0056 | 32.76 | 0.967 |
| Dining Room | DDGI (linear, no thresholds) | 150 | yes | 21.93 | 0.0142 | 0.0043 | 33.45 | 0.973 |
| Dining Room | TransGI (direct light by Mitsuba's film) | 64 | yes | 26.22 | 0.0151 | 0.0042 | 32.71 | 0.933 |
| Dining Room | TransGI | 64 | yes | 21.16 | 0.0158 | 0.0043 | 33.27 | 0.972 |
| Dining Room | TransGI + D3D12 direct light, put together | 150 | yes | 21.26 | 0.0141 | 0.0043 | 33.48 | 0.974 |
| Dining Room | Ours | 16 | yes | 21.58 | 0.0045 | 0.00021 | 39.74 | 0.987 |
| Dining Room | Ours, no generator | 16 | yes | 18.01 | 0.0073 | 0.0029 | 33.78 | 0.964 |
| Dining Room | Ours, OptiX instead of the Reconstructor | 16 | yes | 20.33 | 0.0078 | 0.00022 | 36.11 | 0.981 |
| Dining Room | Ours, no generator, OptiX instead of the Reconstructor | 16 | yes | 16.77 | 0.0099 | 0.0028 | 32.22 | 0.958 |
| Spaceship | Path tracing | 64 | yes | 21.07 | 0.0063 | 7.6e-05 | 39.91 | 0.991 |
| Spaceship | NRC | 64 | yes | 19.18 | 0.0069 | 0.00026 | 38.37 | 0.987 |
| Spaceship | ReSTIR PT Enhanced | 16 | yes | 33.13 | 0.0235 | 0.00059 | 35.45 | 0.979 |
| Spaceship | ReSTIR PT Enhanced, averaged frames | 8 | yes | 22.58 | 0.0312 | 0.0011 | 34.15 | 0.974 |
| Spaceship | Ours | 16 | yes | 29.41 | 0.0033 | 0.0001 | 41.53 | 0.993 |
| Spaceship | Ours, no generator | 16 | yes | 25.07 | 0.0033 | 0.00019 | 41.23 | 0.993 |
| Spaceship | Ours, OptiX instead of the Reconstructor | 16 | yes | 27.98 | 0.0072 | 0.00013 | 37.64 | 0.988 |
| Spaceship | Ours, no generator, OptiX instead of the Reconstructor | 16 | yes | 23.64 | 0.0073 | 0.00023 | 37.49 | 0.988 |
| Spaceship, pillars | Path tracing | 64 | yes | 24.50 | 0.0036 | 3.3e-05 | 39.80 | 0.990 |
| Spaceship, pillars | NRC | 64 | yes | 19.25 | 0.0042 | 0.00024 | 37.68 | 0.986 |
| Spaceship, pillars | ReSTIR PT Enhanced | 8 | yes | 25.19 | 0.0182 | 0.00055 | 33.74 | 0.970 |
| Spaceship, pillars | Ours | 8 | yes | 27.86 | 0.0027 | 0.00011 | 39.75 | 0.990 |
| Spaceship, pillars | Ours, no generator | 16 | yes | 29.05 | 0.0024 | 0.00069 | 39.76 | 0.992 |
| Spaceship, pillars | Ours, OptiX instead of the Reconstructor | 8 | yes | 27.55 | 0.0053 | 0.00014 | 36.51 | 0.985 |
| Spaceship, pillars | Ours, no generator, OptiX instead of the Reconstructor | 16 | yes | 27.63 | 0.0045 | 0.00071 | 36.62 | 0.987 |
| Spaceship, pillars, bright floor | Path tracing | 64 | yes | 24.46 | 0.0015 | 1.9e-05 | 39.64 | 0.988 |
| Spaceship, pillars, bright floor | NRC | 64 | yes | 19.27 | 0.0018 | 0.00013 | 37.86 | 0.986 |
| Spaceship, pillars, bright floor | ReSTIR PT Enhanced | 8 | yes | 26.03 | 0.0076 | 0.00031 | 33.22 | 0.964 |
| Spaceship, pillars, bright floor | Ours | 8 | yes | 27.71 | 0.0015 | 0.00034 | 38.19 | 0.990 |
| Spaceship, pillars, bright floor | Ours, no generator | 16 | yes | 28.87 | 0.0036 | 0.0034 | 34.59 | 0.990 |
| Spaceship, pillars, bright floor | Ours, OptiX instead of the Reconstructor | 8 | yes | 27.37 | 0.0026 | 0.00033 | 35.92 | 0.985 |
| Spaceship, pillars, bright floor | Ours, no generator, OptiX instead of the Reconstructor | 16 | yes | 27.49 | 0.0044 | 0.0034 | 33.42 | 0.986 |
| Living Room 3 | Path tracing | 32 | yes | 27.91 | 0.0010 | 0.00011 | 37.37 | 0.969 |
| Living Room 3 | NRC | 32 | yes | 9.99 | 0.0027 | 0.0012 | 32.59 | 0.965 |
| Living Room 3 | ReSTIR PT Enhanced | 4 | yes | 17.88 | 0.0040 | 0.00053 | 32.39 | 0.938 |
