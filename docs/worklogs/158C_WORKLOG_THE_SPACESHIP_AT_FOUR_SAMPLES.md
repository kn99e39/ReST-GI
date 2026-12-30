# WL158C — The Spaceship at four samples, with its Global generator

Append-only record. A suffix of WL158; the number is provisional, the owner classifies.

- Date: 2026-12-30, 13:47 to 15:40. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-30: "Spaceship에서 4 spp를 NRC 64 spp보다 뛰어나게 만들어. error와 PSNR 모두. 그리고 추가로, SSIM도 같이 평가해주라."; "그럼 차라리 옆 세션에서 Spaceship Generator 학습 새로 끝내면 그때 하자." The generator was there at 13:44 (worklog 140C of the session that trains the generators).
- **What kind of progress this is:** image quality at the same number of samples. **Runtime Optimization:** none; a frame takes longer than NRC's (section 1). **Global Factor Selective Reuse:** its rule is unchanged; a defect in how a learned state is put together was repaired (section 2).
- Code: canonical (`coflo/`), branch `wl158c_the_spaceship_at_four_samples`, from `3660db4a` to `07a6f0b2`. Not merged.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed by this file.
- Evaluation: `evaluation/158C/`. Scripts: `experiments/coflo158/`; raw data in `results/spaceship/` (not tracked). Generator: `results/coflo140c/spaceship/generator.pt`, sha256 `33806fbb3abf452cb46a6086eae627205170bdb6f60d14460cb68cd786ae4298`.

## 1. Result

The Spaceship in motion (640 x 360, the ship rises and turns), means of frames 0, 16 and 32 against 32,768 path-traced samples, as shown (sRGB, white at 1), one image a frame:

| | ms a frame | PSNR, dB | mean error | SSIM |
| --- | --- | --- | --- | --- |
| path tracing, 64 samples, OptiX denoiser | 20.7 | 40.77 | 0.00302 | 0.9921 |
| NRC, 64 samples, OptiX denoiser | 18.5 | 38.82 | 0.00391 | 0.9881 |
| ours, 4 samples, worklog 158 (no generator) | 22.7 | 37.29 | 0.00434 | 0.9851 |
| **ours, 4 samples, now** | **37.2** | **39.84** | **0.00308** | **0.9909** |
| ours, 4 samples, now, without the generator | 23.7 | 39.66 | 0.00313 | 0.9908 |
| ours, 4 samples, four directions in place of two | 42.6 | 40.74 | 0.00285 | 0.9920 |
| ours, 1 sample, now | 33.3 | 33.17 | 0.00628 | 0.9677 |
| ours, 8 samples, now | 41.9 | 41.43 | 0.00263 | 0.9930 |

Four samples are ahead of NRC with 64 by all three measures. Over twelve seeds of the camera at each of the three frames: 39.34 to 40.23 dB, 0.00300 to 0.00324, 0.9893 to 0.9915; the lowest of the 36 lies above NRC's mean by every measure, and in each frame every seed is ahead of NRC's image of that frame (39.39, 38.38, 38.70 dB; 0.00368, 0.00419, 0.00386; 0.9883, 0.9874, 0.9887).

**In time ours is behind:** 37.2 ms against 18.5 (the making of the denoiser's guides is not counted there). Without the generator it is 23.7 ms, and still ahead by all three measures: in this scene, where 98 % of the light is direct, the learned state buys 0.18 dB for 13.4 ms.

## 2. A defect: light that added up from frame to frame

With the generator the first build was right (light 99.0 %, median error 7.8 % at one sample), but after some seventy frames of motion the light at one and the same pose grew, to 109.5 % after ninety-four, and then to numbers that are none. The weights were not at fault, nor the order in which the device did its work: waiting for it at every frame changed nothing.

The answer to the light that stands is kept from build to build (`SplitResponse`, since worklog 154). Where a further response is added to it, it goes into a new state, whose memory is not set, and every row was written there but one kind: those of patches that hold their light by direction nodes, on which the operators of the domains write. Here these are the 77 patches of the canopy. The operator added to what the memory held, which was the state of the frame before. The kept answer itself had the same gap for the numbers of a medium.

Both are repaired (`fd888c03`), with a test that fills unset memory with a large number and asks for the sums three builds in a row. After ninety-four frames of motion the image without noise now has 43.1, 43.7 and 43.8 dB at frames 0, 16 and 32, and 99.9 to 100.0 % of the light. (Without a generator, worklog 158: 42.9 dB in the mean.)

Who was concerned: scenes with such patches and a generator at once. Lego has none (its answer is not kept; its state after 24 frames is that of the first build to 4e-8), LR3 and the Dining Room have no such patches, and without a generator nothing is added to the kept answer.

## 3. Where the noise of four samples came from

All of it came from the direct light that the camera finds itself; what it reads of the state has 61 dB. It did not come from the edges in a pixel either: with light free of noise at every place of a pixel, four places would give 39 dB. By the way of the light (frame 0, shown image, before any filter):

| | share of the squared noise, before | now |
| --- | --- | --- |
| in all | 28.1 dB | 30.9 dB |
| lamps asked from the first hit, % | 15.8 | 20.1 |
| a lamp met by the lobe of the first hit, % | 23.1 | 22.7 |
| after a reflection on polished metal, % | 15.9 | 17.7 |
| behind the glass of the canopy, % | 28.6 | 21.1 |
| maps of the sky and of the chains, % | 2.7 | 5.3 |

(The rest are products of these.)

## 4. What was done to the camera

| | noise of four samples, frame 0 | camera, ms |
| --- | --- | --- |
| as it was | 27.95 dB | 5.3 |
| stratified numbers at every hit, not at the first alone | 28.16 | 5.3 |
| both ways at the inner wall of the canopy too, not at the outer alone | 29.01 | 6.0 |
| two directions from the first narrow lobe, and two towards the lamps there (`paths=2`) | 30.65 | 8.0 |
| four (`paths=4`; here with two directions towards the lamps, now with four) | 31.93 | 12.8 |

- The canopy is a shell. At its outer wall a path went both ways since worklog 158; at the inner one a random number chose, so that one path in twenty-five or so found the lamp that this wall mirrors.
- Tried first and given up: directions that only look for a lamp and end there. Four of them cost as much as two whole paths and took less noise away (30.80 dB, 9.8 ms).
- Tried without effect: the mean over all kept directions of arrival of the chains' light in place of one of them (28.16 dB as before).
- The samples of an image are one set, dealt out over the whole screen along a curve that fills square after square (after Ahmed and Wonka 2020). In a pixel the noise is the same, in the mean of 5 x 5 pixels it falls by 0.4 to 0.6 dB, behind the Reconstructor by 0.1 to 0.2, at no cost. This holds for every scene. Images that are continued from frame to frame (`sequence=`, the Playground) keep the sequences of each pixel.
- `paths` is one by default; the Spaceship was measured with two.

The Dining Room, whose Reconstructor was not trained again, is as it was: 39.50 dB, 0.00569, 0.9819 at 18.3 ms with four samples (before: 39.45, 0.00572, 0.9820 at 18.4).

## 5. The Reconstructor

Trained anew on the Spaceship as in worklog 158A: 500 views of random poses and cameras, none of them a pose of the comparison, 40,000 steps, 15 minutes; it learns from the renderer's own state without noise, never from path-traced images. A first one, on views of the camera as it was, gave 37.67 dB, 0.00387, 0.9876 at four samples.

The second one, on views of the camera as it is now with two directions (`results/spaceship/reconstructor_paths.pt`), gives the numbers of section 1. On held-out views it takes four samples from 30.9 to 38.4 dB against the same state without noise (the first one, with its camera: 27.6 to 35.7). The same network serves one to sixteen samples, one, two and four directions, and the states with and without the generator; it was not trained for four directions.

## 6. What this rests on, and what is open

- Our Reconstructor has been trained on this scene; the OptiX denoiser has not. NRC trains on the scene as well, while it renders.
- Path tracing with 64 samples and OptiX (20.7 ms) is nearer to the reference than NRC and than ours at four samples: 40.77 dB. This scene has little light of many bounces.
- The partition is the present one. The rule for borders along mesh edges is being worked on by the other session (its worklog 141B); another partition needs another generator and another Reconstructor.
- Whether `paths=2` should be the default was not asked; no other scene was measured with it.
- The network lies in `results/` and is not the default of the scene.
- Ways of the light in section 3 were told apart on copies of the code whose kernel can leave ways out; those copies are not kept in the repository.

## Tests

66 of 66 test files OK on an exported copy of `07a6f0b2`. New: the sums of a kept answer with memory that was used before (it fails on `3660db4a`); paths along several directions give the same means with less than half of the variance; the noise of an image by itself cancels between neighbours (variance of a block of 4 x 4 pixels 0.64 of what it is with sequences of the pixels' own); the lamp that both walls of a dome mirror (0.995 of the traced light). Two tests of sequences now name the sequence that they continue.
