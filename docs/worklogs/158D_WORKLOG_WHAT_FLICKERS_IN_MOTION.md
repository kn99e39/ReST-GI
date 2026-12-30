# WL158D — What flickers in motion

Append-only record. A suffix of WL158; the number is provisional, the owner classifies.

- Date: 2026-12-30, 15:55 to 16:52. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`.
- Authority: the owner, 2026-12-30: "그렇게 되면 DIning Room 영상에서 나타났던 깜빡임이 더 심화될 것 같아서."; on the film with the same random numbers "일단 Dining Room에선 확실히 flickering이 많이 줄었네. 대신 전등에서 오류가 나는데? 원인 파악하고 개선해볼래?"; "Spaceship도 좀 부탁할게. 이건 Path Traced + Optix Reference도 같이 띄워주라"; "일단 카메라 이동도 확인하고, 괜찮으면 같은 난수로 진행하자."
- **What kind of progress this is:** image quality in motion. **Runtime Optimization:** none, no time added. **Global Factor Selective Reuse:** nothing changed.
- Code: canonical (`coflo/`), branch `wl158d_lights_that_blink`, from `1ff681bd` to `aaaf992e`. Not merged.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed by this file.
- Evaluation: `evaluation/158D/` (films as MP4). Scripts: `experiments/coflo161/` (`film_dining.py`, `film_ship.py`, `camera_film.py`, `camera_numbers.py`, `moving_patches.py`, `video2.py`, `video3.py`; as they were run from `results/coflo161/flicker/`, where the raw data lie, not tracked).

**Correction to worklog 158A.** Its film was looked at and not measured, and it was told to the owner that no flicker is seen. That was wrong: the owner saw it, and it is there.

## 1. Where it flickers

Roughness over time of a pixel, x_t - (x_(t-1) + x_(t+1)) / 2, rms, of 255; the Dining Room, 48 frames, 4 samples, five groups move, the camera stands:

| | film of 158A | code of 158C | the same random numbers at every frame |
| --- | --- | --- | --- |
| window blinds | 2.07 | 2.21 | 0.02 |
| legs of the chairs in front | 1.79 | 1.74 | 0.07 |
| floor | 0.52 | 0.52 | 0.05 |
| stripes of light, back wall | 0.66 | 0.67 | 0.29 |
| stripes of light, left wall (shadows of the lamps pass there) | 3.63 | 3.64 | 3.16 |

It lies on thin edges, and neighbours go together: blocks of 8 x 8 pixels keep about twice what independent noise would leave. The dealing of the samples over the screen (158C) does not help. The GIF of the package 158A adds flicker of its own by its 256 colours (blinds 2.07 -> 4.22): films are given as MP4 from here on (blinds 2.12 in the film for 2.21 in its frames).

## 2. The same random numbers at every frame

The noise comes from other camera rays at every frame. With the same ones an error stays where it is; an image is as good as before (Spaceship, 48 frames against 4,096 path-traced samples with the OptiX denoiser: 39.57 and 39.62 dB).

The risk is a pattern that stands on the screen while the picture passes under it. Measured with a camera that pans and glides (up to 1.6 pixels a frame) while the things move, against the same states with 64 samples a pixel:

| of 255 | Dining Room, other / same | Spaceship, other / same |
| --- | --- | --- |
| error of a frame, rms | 1.578 / 1.571 | 2.746 / 2.721 |
| change of the error from frame to frame | 2.170 / 2.089 | 3.848 / 3.747 |
| left in the mean of six frames, 5 x 5 pixels | 0.280 / 0.307 | 0.490 / 0.521 |
| so of a standing pattern | 0.13 | 0.18 |

No pattern is seen in the films, nor in the mean error of six frames enlarged twelve times. It is the default since (owner's decision): `FirstHitRenderer.image(seed=0)`. The Playground adds up its frames and keeps its sequences. Faster motion of the camera and other scenes were not tried.

## 3. A lamp that blinks

With the other flicker gone the owner saw patches of the right lampshade flash for a frame, bluish (frames 16, 18, 24, 28; up to 31 of 255 too bright). They did so before as well, with 64 samples too: it is the light of the sky on patches that move.

- *Cause.* A patch draws its rays to the sky by the shares of 512 fields. For shapes that move these shares are found anew at every build, by four rays a field. A slit of the blind is often missed; the field then keeps the share for closed ones (`open`, 0.02), and a ray that gets through counts some fifty times.
- *Repair* (`b4d71617`, `coflo/transport/sky_map.py`). A running mean of what the builds have found (memory of about 64 rays a field) makes half of the shares, the present look the other half. Only the choice of directions remembers; the light is asked at the present poses, and its mean does not hang on the shares. After a leap the variance is at most twice that of the present look alone.
- *Effect.* The light of the 298 moving patches of the Dining Room against means of 32 seeds, twelve poses, five rounds:

| | rms | 99.9 % of all below | off by more than 25 % |
| --- | --- | --- | --- |
| four rays, the same at every build (before) | 9.5 % | 139 % | 13.0 of 1,000 |
| four rays, others at every build | 5.6 % | 43 % | 8.3 |
| four rays and what was found before (now) | 3.3 % | 25 % | 1.1 |

Sixty-four rays a field at every build give 3.2 % and cost 5 ms a frame; this costs nothing. The sun is asked by its own rays and is not concerned.

A state of a moved thing now hangs on the way to its pose in its noise, no longer in nothing: a test that asked for equal bits asks for equal bits on what has not moved, and for the same light within noise on what has.

## 4. The scenes after both

| 4 samples, with the Reconstructor | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| Dining Room, 158C | 18.3 | 39.50 | 0.00569 | 0.9819 |
| Dining Room, now | 18.3 | 39.56 | 0.00568 | 0.9820 |
| Spaceship, 158C | 37.2 | 39.84 | 0.00308 | 0.9909 |
| Spaceship, now | 37.4 | 39.84 | 0.00308 | 0.9909 |

## 5. Open

- The Reconstructor has learned from single images. What flickers with moving edges is not changed by the same numbers.
- The Spaceship as a whole moves: there the same numbers change little (roughness beside the reference's own 3.08 -> 2.98 of 255; path tracing with 64 samples and OptiX 2.78).

## Tests

66 of 66 test files OK on `b4d71617` (exported copy). New: a block that goes about in a shed with a slit (spread of a patch's light 1.3 with what was found before, above 10,000 by four rays a field in the worst patch); the bound after a leap. The default of the seed came after that run; 27 of 27 tests of the first-hit renderer OK with it.
