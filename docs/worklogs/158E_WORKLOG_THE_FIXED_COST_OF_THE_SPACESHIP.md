# WL158E — The fixed cost of the Spaceship's frame

Append-only record. A suffix of WL158; the number is provisional, the owner classifies.

- Date: 2026-12-30, 17:27 to 19:15. Machine: the local PC only (RTX 5080 16 GB, driver 610.88, Windows 11), environment `external/8dna26/.venv-cu128`.
- Authority: the owner, 2026-12-30: "그와 동시에 Spaceship 최적화도 진행해주라. 지금으로썬 NRC 기준치에 너무 못미쳐 성능이."; then, on the selective recomposition of worklog 161 (B): "아까 네가 효용만 잰 B 방식 있잖아. 그거 착수 부탁해. NRC에 닿지 못할 수도 있지만, 우리 방식은 State Build 고정비용이 가장 크기 때문에 sample당 품질 상승치가 높은 우리 방식은 화질을 높였을 때 이길 가능성이 있어."
- **What kind of progress this is:** **Runtime Optimization**, all of it. **Global Factor Selective Reuse:** its rule is unchanged; B is not built (section 5).
- Code: canonical (`coflo/`), branch `wl158e_spaceship_frame`, from `2dbff704` to `f2fd2e95`. Not merged. **One default changes, lossy: chain surfaces hold the flux alone** (section 3).
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed by this file.
- Evaluation: `evaluation/158E/`. Scripts: `experiments/coflo158e/`, as they were run from `results/spaceship/opt/` (raw data there and in `results/spaceship/c158/`, not tracked). Generator and Reconstructor are those of worklog 158C.

## 1. Result

The Spaceship in motion, 640 x 360, means of frames 0, 16 and 32 against 32,768 path-traced samples, as shown (sRGB, white at 1), one image a frame; medians of 48 frames:

| | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| path tracing, 64 samples, OptiX denoiser | 20.7 | 40.77 | 0.00302 | 0.9921 |
| NRC, 64 samples, OptiX denoiser | 18.5 | 38.82 | 0.00391 | 0.9881 |
| ours, 4 samples, worklog 158C | 37.2 | 39.84 | 0.00308 | 0.9909 |
| **ours, 4 samples, with the generator** | **21.4** | 39.82 | 0.00310 | 0.9909 |
| ours, 8 samples, with the generator | 24.2 | 41.40 | 0.00265 | 0.9930 |
| **ours, 4 samples, no generator** | **16.2** | 39.63 | 0.00313 | 0.9907 |
| ours, 8 samples, no generator | 19.1 | 41.17 | 0.00268 | 0.9928 |
| ours, 1 sample, no generator / with it | 14.4 / 19.3 | 33.10 / 33.17 | 0.00632 / 0.00630 | 0.9674 / 0.9676 |

A sample more costs .7 ms; what a frame costs whatever its samples is now some 13.5 ms without and 18.5 with the generator. Below that time there is no image of ours: NRC with 16 samples has 35.7 dB in 6.7 ms.

Dining Room by default, the protocol of worklog 154B (80 frames): 4 samples 18.2 -> 15.95 ms, 39.67 dB as before (1 sample 14.4 ms, 36.79 dB).

## 2. Rays sorted before what follows them

The kernels with rays ran as OptiX 7 programs in Dr.Jit's context. They have a context of their own now for OptiX 8.0 (function table 87, asked from the driver; a driver without it: as before), hit objects in place of a hit program, and `gather_by`, which puts lanes side by side whose rays met alike things.

| ms, awaited | before | hit objects | sorted |
| --- | --- | --- | --- |
| camera, 4 samples, two directions | 6.68 | 6.53 | 3.90 |
| walk of the chains, 2^20 start points | 1.84 | 1.63 | 1.05 |

The material as a further key adds nothing (3.91 to 3.95). The image is the same but for sums in another order. The arrivals of the chains take their address from the hit, as the camera's read points do: .68 ms of double precision fall away.

## 3. What no camera reads

At four samples the camera reads some 740 of the 4,551 patches. 3,161 can never be read, from any view: they are chain surfaces (polished metal, glass), on which the camera goes on. They held most of what a state costs. Each step on top of those above; difference: the image without noise (64 samples, the same random numbers) against that of the step before, PSNR of frames 0, 16 and 32:

| | ms a frame, 4 samples, generator | difference, dB |
| --- | --- | --- |
| camera's rays sorted, the factors made on the tensor cores | 34.8 | |
| chain surfaces hold the flux alone: 1,619 -> 96 lobed patches, 276 -> 11 thousand numbers | 30.0 | 75, 85, 85 |
| walk sorted | 29.5 | |
| the canopy's compiled response answers flux with flux: one matrix in place of 12 M nodes | 25.6 | 66, 71, 72 |
| the sky looked at from them by one ray a field in place of four | 23.9 | not apart |
| a link to them may fill four times the solid angle: 643 -> 415 thousand links | 22.6 | 95, 98, 99 |
| addresses from the hit; the device waits less for the host; joins in fewer launches | 21.4 | |

The light of the sources that these surfaces mirror or let through sharply is not concerned: the ray records carry it. What changes is where the light that has been scattered before leaves them. **Not measured: a scene in which that light counts.** Here 1.4 % of all light is scattered twice and more; in the Dining Room, with 22.6 %, the image against path tracing is as good as before (39.67 dB), but it has few such surfaces.

Tried and dropped: the canopy in fewer direction nodes as a lobed part (4:6 and 3:3 nodes: 36.8 and 40.4 ms in place of 29.9, .2 % more light); sixteen times the solid angle (22.2 ms, .1 % of the light lost, 62 dB); a wider tolerance for the factors of these patches (2 and 4 times: .4 ms; the image does not tell here, so it was not taken).

## 4. A defect found on the way

The light of links between close things on a curved patch was laid on its cells with their sizes counted twice (since worklog 154B): on uneven charts a patch got up to four times what arrives. Found with the partition of 141B, whose Dining Room showed the teapot 1.26 times too bright; repaired in `dff1acdb` (Dining Room on the present partition 39.56 -> 39.67 dB). In the same commit `LinkCoupling.apply` clears what a state knew of the light it held (`unlit`; found by the other session).

## 5. What B could still save

Worklog 161 had 8.2 ms (Dining Room) and 16.4 (Spaceship with its generator) as the most that a selective recomposition could save, and expected 5 to 6. Most of that is gone by sections 2 and 3. Measured now (`lanes.py`): the kernels of the couplings and responses launched with only the lanes that B would leave (senders 12 %, links 36 %, receivers 36 %, answers 30 %); the images are wrong, the times are what is asked.

| ms a frame, 4 samples | whole | B at most | no lanes at all |
| --- | --- | --- | --- |
| Dining Room | 15.7 | 14.3 | 13.7 |
| Spaceship with its generator | 21.4 | 20.8 | 21.2 |

What the search for the changes costs is not taken off, and the runs differ by some .3 ms among themselves. Told to the owner before anything was built.

## 6. Limits

- One motion, three frames; the Reconstructor's weights belong to this scene, OptiX's do not.
- Steps were timed in runs at different times of the evening, the other session's tests between them; .3 ms is near their spread.
- `COARSE` (4) and the flux alone were chosen on these images.

## Tests

66 of 66 test files OK (`f2fd2e95`, on an exported copy, 19:13). New: flux answered with flux against the whole matrix; who holds the flux alone and what a domain adds there; fewer links where nobody looks, and an update against a new start; one ray a field; light on a curved patch adds up to what arrives; a state written over knows nothing of the light before.
