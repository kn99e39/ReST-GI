# WL166A — Lego and the first moving frame under the lamp light kept by default

Append-only record. A suffix of WL166: two things that worklog 166 left unmeasured (its section 5), measured on the code as it is. The owner classifies.

- Date: 2027-01-02, 19:28, to 2027-01-03, 01:18, in four attempts: two ended when the PC stopped with a blue screen (01-02, 21:32 and 22:18), the third at about 23:04 before it was committed; the fourth (01-03, from 00:38) ran what was left (the look in the other order, section 4.2, and the runs of section 4.4) and wrote sections 4.4 to 7. What was checked and taken again after the stops: section 2. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`; one program at a time through `results/coflo150a/gpu.sh`, each under a bound of 30 GB on its memory; torch may take 85 % of the card (13.5 GiB), in one run 75 %.
- Authority: the owner's directive of 2027-01-02 (`evaluation/164/sources/00_directive.txt`) and "계속 진행 부탁해" ("계속 진행해줘" for the last attempt); the item was given to this working tree by the optimisation session's controller.
- **What kind of progress this is:** a measurement of a **Runtime Optimization** that is already the default (worklog 166, commit `42bac9e5`: a scene without an environment keeps the light of its lamps). Nothing of the learned Global factors is reused more or less: their selective update is not touched; Lego has no generator at all.
- **No default changes and `coflo/` is not changed by this record** (the repair of worklog 179 in the same commit touches the choice of a representative patch only; no representative of LR3 or of Lego's kept responses changes with it).
- Code: `e1db7ce2` (on `eba26ba3`; branch `worktree-wf_ff805404-069-2`, which continues `60e1d7f8` of the branch `worktree-wf_631177d4-bb4-3`; `coflo/` is the same in both, and the log of every run names the working tree whose `coflo` it used). Evaluation: `evaluation/166A/`. Scripts: `experiments/coflo166a/`. Raw data: `results/coflo166a/` (not tracked).

## 1. The questions and what rejects

`FirstHitRenderer(sky="auto")`, the default, keeps the light past the shapes that stand (`StandingLight`, 64 passes, 8 of them at once when the division of the scene into standing and moving shapes is new) and the rays that bring it (`KeptRays`); `sky=None` asks every point anew at every build.

1. **Lego** (an area light, no environment) got the default with worklog 166 and was not measured.
2. **The first frame when a thing that stood begins to move**: the light that stands is gathered again. Worklog 166, section 5: "The cost of that first frame was not measured."

**Stated before the deciding numbers were seen** (the task's words; the readings are mine and were written to `results/coflo179/PROGRESS.md` at 19:58, before any run of this record):

- The default is a defect on Lego if it does not fit the card (no out-of-memory error with torch bound to 85 % of it), is slower than `sky=None` (the median frame in motion at 4 samples, by more than the two halves of a run differ), or differs from asking anew by more than two askings differ (the image of the default against `sky=None`, beside `sky=None` with seed 1 of the renderer against `sky=None`).
- The first moving frame is a defect if it costs more than a frame that asks everything anew: the default's first frame after a thing begins to move against the frame of `sky=None` at the same moment (the same thing beginning to move, so the same other work that is done once), and beside it against the median frame of `sky=None` in motion.

## 2. How it was measured

**Lego** (`lego_light.py`; the scene, carrier and kept responses of worklog 159B: `experiments/coflo159/lego.py`, `results/lego/kept_141b`, 8,575 patches; 512 x 512, two orders of light, no generator, no Reconstructor; chains with 2^20 paths, as `fast_lego.py`). The model rises by 0.15 and turns by 30 degrees, its base stands (8 moving shapes).

- One arm a process: `kept` (the default), `anew` (`sky=None`), `anew1` (`sky=None`, seed 1 of the renderer: what two askings differ by), and `every` (the default with `DirectSource.step` set to 1: the light kept at every point of every patch in place of a build's share of them, as worklog 166 had it in its tables). With torch bound to 75 % of the card, which is what `lego.py` sets by itself: `kept` twice and `anew` once, short runs that only say whether it fits.
- The same run in every arm: the model placed at frame 0, the renderer made, the first build; the builds of frames 0, 16 and 32 (the second to fourth); 80 frames in motion; frames 0, 16, 32 again; then the times.
- **Time:** a frame from the edit to the idle device (`place`, `update(view=)`, `image`), median of 48 frames after 12, at 4 samples and at 1; the quartiles and the medians of the two halves beside it. Also as `fast_lego.py` timed it for worklog 159B (state, then camera, 12 frames).
- **Memory:** the largest amount torch had allocated and reserved in the whole process, setup included; whether an out-of-memory error came.
- **Image among our own:** 16 x 16 samples, the same numbers of the camera in every arm, so two arms differ by their states alone. Pixels with a value over 100 or not finite in any arm are left out of the numbers that do not clip (worklog 159B, section 3: a few pixels of 1e26) and counted.
- **Image against path tracing:** the reference of worklog 159B (`C:/Projects/NRC_Scenes/Scenes/runs/reference_lego_*.npz`, Mitsuba's `volpathmis`), PSNR of the shown image on the pixels of the model, with 8 x 4 samples as in worklog 159B and with the 256.

**Living Room 3** (`first_frame.py`; the scene of worklogs 163 and 166: `scene_lr3_shelf.xml`, 7,152 patches, carrier and generator of `results/coflo140d/shelf`; 640 x 360, the generator, `clusters=True`, no Reconstructor, as worklog 166).

- All stands for 80 builds (the light is gathered: 64 passes). Then a thing begins to move and moves for 80 frames; then the next. The sofa: a centimetre a frame along z, 12 steps and back to the first; the table: turns by 2 degrees a frame, 12 steps; the lamp (the emitting sphere, the room's only light): a centimetre a frame along x. A thing that has had its turn stands again where the scene has it, and stays a moving shape for the renderer.
- **Time:** every frame from the edit to the idle device, at 4 samples and at 1. A process has one first frame a thing, so every arm, order and number of samples is a process of its own: orders sofa, table, lamp and table, sofa, lamp at 4 samples; the first order at 1 sample. The two orders are the two runs whose difference is the noise given.
- **Look** (no clock): at frames 1, 2, 8, 32 and 70 after a thing began to move, the image with 16 x 16 samples and the same numbers of the camera in the three arms, and the source state asked once more (flux a patch, as `experiments/coflo166/same_light.py`, with the chains' unread patches given to `points.add`). With `sky=None` the state is asked 24 times with other numbers: their mean is the light, and what one asking is off from the mean of the other 23 is the noise of one asking.
- An asking more is a pass more of the gathering, so the passes at every image and state are given: the image of the first frame has the 8 passes of that frame, the state asked after it has 9.
- No path-traced image of these placements was made: among our own the arm that asks every point anew is the reference, and only for what the kept light changes.
- `guarded`: a trial, after the default was found to stop when the lamp begins to move (section 4.3). Nothing of `coflo/` is changed: the script replaces `KeptRays._find` from outside by one that skips a kind of patches that has no ray to ask. It is there to see what lies behind the stop, and is no proposal.
- The look of the default was also run in the order table, sofa, lamp (section 4.2): a thing's frames have the same placements in either order, so they are held against the same images of `sky=None`. And once more with `stay` (section 4.4): the thing that moved before stays where its last frame left it; these placements got their own runs of `sky=None`.

**After the two stops of the PC** (21:32 and 22:18): every raw file of `results/coflo166a` was read again at 22:45 (json parses, npz loads whole and is finite, every log has its last line, no NUL bytes). All were whole but the log of the look of the default, which was running at 22:18. Taken again or for the first time after 22:18 (one taking of the lock, 22:53 to 22:57): the look of the default, the times and the look of `guarded`, Lego `every`, the two short runs at 75 %. The look in the other order was put into the queue at 23:01 and never ran (that attempt ended at about 23:04); it ran on 2027-01-03, 00:48 to 00:49, and the runs of section 4.4 after it. The files written between 21:20 and 21:32 (look of `anew` and `anew1`) are whole and were not taken again.

## 3. Lego

### 3.1 Memory and time

| arm | out-of-memory error | torch allocated / reserved at most, GiB (bound 13.53) | points a build | frame in motion, 4 samples, ms (the two halves) | 1 sample, ms | source state, ms | kept light and rays, MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `kept` (the default) | none | 11.69 / 13.52 | 2,149,128 of 11,113,200 | **51.8** (52.1, 51.4) | **50.7** (50.1, 50.8) | 2.7 | 54 |
| `anew` (`sky=None`) | none | 11.37 / 13.52 | 11,113,200 | 72.0 (72.0, 72.0) | 68.5 (68.6, 68.5) | 26.4 | - |
| `anew1` (`sky=None`, seed 1) | none | 11.36 / 13.52 | 11,113,200 | 69.0 (68.6, 69.3) | 68.2 (68.0, 68.5) | 26.4 | - |
| `every` (kept, every point) | none | 11.97 / 13.52 | 11,113,200 | 58.0 (57.3, 58.0) | 57.1 (56.9, 57.3) | 10.6 | 201 |
| `kept`, torch at 75 % (bound 11.94), two runs | **yes** | 10.88 / 11.83 | - | - | - | - | - |
| `anew`, torch at 75 % | **yes** | 10.88 / 11.83 | - | - | - | - | - |

- **It fits under the bound of 85 %**, as `sky=None` does. The reservation reaches the bound in every arm while the renderer is made (`Lego.lean`), before any light is asked; what the default adds is 0.32 GiB of the largest allocation (11.69 against 11.37), of which the kept light and rays are 54 MB.
- **Under 75 % of the card, which `lego.py` sets by itself, neither arm fits**: the error comes while the renderer is made (`DirectSource.__init__`, `rest_frames`), at the same place and with the same amounts in both arms. It is not the default's. Whether `fast_lego.py` as worklog 159B ran it fits today was not run.
- **The default is faster**: 51.8 ms against 72.0 and 69.0 at 4 samples (the two runs of `sky=None` are 3.0 ms apart, the two halves of a run at most 0.7), 50.7 against 68.5 and 68.2 at 1 sample. As `fast_lego.py` times it (state, then camera): 45.2 + 3.9 ms against 65.1 + 4.2.
- Of the 20 ms, 6 are the share of the points: with the light kept at every point a frame is 58.0 ms.
- **The first frames:** the first build with its image, with what is made once: 648 ms (`kept`), 679 and 699 (`sky=None`), 691 (`every`). The first frame in motion after it: 56.2 ms against 76.2 and 74.0; frames 2 to 56: 50.1 against 71.0 and 69.0. The 64 passes are gathered while the model moves (8 at the first build) and no frame of the default is slower than one of `sky=None`.

### 3.2 The image among our own

256 samples, the same numbers of the camera; against `anew`. Light: the ratio of the sums; pixels and blocks of 8 x 8: the norm of the difference over the norm of `anew`; largest block: in the shown range 0 to 1.

| | passes | `kept` / `anew`: light | pixels, % | blocks, % | largest block | `every` / `anew`: light | pixels, % | blocks, % | largest block | `anew1` / `anew`: light | pixels, % | blocks, % | largest block |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the first build, frame 0 | 8 | 1.0008 | 1.47 | 0.77 | .0130 | 1.0001 | 0.09 | 0.06 | .0048 | 0.9995 | 0.45 | 0.32 | .0104 |
| second build, frame 0 | 9 | 1.0008 | 1.47 | 0.77 | .0130 | 1.0001 | 0.10 | 0.06 | .0048 | 0.9995 | 0.45 | 0.32 | .0104 |
| third build, frame 16 | 10 | 1.0023 | 2.06 | 1.36 | .0216 | 1.0001 | 0.10 | 0.06 | .0054 | 1.0003 | 0.42 | 0.30 | .0070 |
| fourth build, frame 32 | 11 | 1.0021 | 1.97 | 1.31 | .0187 | 1.0001 | 0.09 | 0.06 | .0049 | 1.0002 | 0.45 | 0.30 | .0070 |
| after 80 frames, frame 0 | 64 | 1.0008 | 1.47 | 0.77 | .0130 | 1.0001 | 0.09 | 0.06 | .0052 | 0.9995 | 0.45 | 0.32 | .0104 |
| after 80 frames, frame 16 | 64 | 1.0023 | 2.06 | 1.36 | .0216 | 1.0001 | 0.10 | 0.06 | .0054 | 1.0003 | 0.42 | 0.30 | .0070 |
| after 80 frames, frame 32 | 64 | 1.0021 | 1.97 | 1.31 | .0187 | 1.0001 | 0.08 | 0.05 | .0044 | 1.0002 | 0.45 | 0.30 | .0070 |

- **The default differs from asking anew by more than two askings differ**: 1.47 to 2.06 % of the pixels against 0.42 to 0.45 %, 0.77 to 1.36 % of the blocks against 0.30 to 0.32 %, and it is brighter by 0.08 to 0.23 % where two askings are 0.05 % apart.
- **It is the share of the points, not the kept light**: with the light kept at every point the difference is 0.08 to 0.10 % of the pixels, below what two askings differ by. (`every` and `anew` have the same seed, so the chains and the medium draw the same numbers in both; `anew1` draws others everywhere. That is why `every` can lie below the 0.45 %.)
- The first build (8 passes) is no worse than the settled light (64): the numbers are the same to the digits given.
- 1 to 6 pixels of 262,144 were left out (a value over 100 in one arm; worklog 159B, section 3).

### 3.3 Against path tracing

PSNR of the shown image against the reference of worklog 159B, on the pixels of the model / on the whole frame, dB:

| | `kept` | `anew` | `anew1` | `every` |
| --- | --- | --- | --- | --- |
| 8 x 4 samples as worklog 159B, the first build, frame 0 | 20.40 / 27.30 | 20.40 / 27.30 | 20.39 / 27.29 | 20.40 / 27.30 |
| .. after 80 frames, frame 0 | 20.40 / 27.30 | 20.40 / 27.30 | 20.39 / 27.29 | 20.40 / 27.30 |
| .. frame 16 | 20.55 / 27.23 | 20.55 / 27.23 | 20.55 / 27.23 | 20.55 / 27.23 |
| .. frame 32 | 20.44 / 27.52 | 20.44 / 27.53 | 20.44 / 27.53 | 20.44 / 27.53 |
| 256 samples, the first build, frame 0 | 20.83 / 27.73 | 20.84 / 27.73 | 20.82 / 27.72 | 20.84 / 27.74 |
| .. after 80 frames, frame 0 | 20.83 / 27.73 | 20.84 / 27.73 | 20.83 / 27.72 | 20.84 / 27.74 |
| .. frame 16 | 21.02 / 27.70 | 21.02 / 27.70 | 21.03 / 27.71 | 21.03 / 27.71 |
| .. frame 32 | 20.85 / 27.94 | 20.86 / 27.94 | 20.86 / 27.95 | 20.86 / 27.94 |

**Path tracing does not tell the arms apart**: they lie within 0.01 dB of each other, and two askings of `sky=None` are 0.01 to 0.02 dB apart. What the share of the points changes is a fortieth of what all arms are off the reference by (about 20.8 dB on the model: the state of this scene without a generator, worklog 159B).

## 4. Living Room 3: a thing begins to move

### 4.1 The time of the frames

From the edit to the idle device, ms. "first": the first frame after the thing began to move. The order says as which thing of its run it began.

| thing | samples | arm (run) | begins as | first frame | second | frames 2 to 56, median | frames 61 to 80, median | passes: after frame 1 .. at the end | source state: first / 80th build | relation (`update`): first / 80th |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sofa | 4 | `kept` | 1st | 561.1 | 41.9 | 40.8 | 25.6 | 8 .. 64 | 128.2 / 6.8 | 321.0 / 9.0 |
| sofa | 4 | `kept` | 2nd | 536.0 | 54.6 | 41.0 | 26.2 | 8 .. 64 | 120.3 / 4.5 | 317.2 / 9.8 |
| sofa | 4 | `guarded` (the default's code while a lamp stands) | 1st | 540.7 | 42.5 | 40.6 | 25.4 | 8 .. 64 | 129.3 / 6.7 | 306.1 / 9.2 |
| sofa | 4 | `anew` | 1st | 475.7 | 61.6 | 60.2 | 59.8 | - | 70.0 / 35.5 | 345.4 / 7.5 |
| sofa | 4 | `anew` | 2nd | 445.7 | 61.5 | 60.4 | 60.4 | - | 71.3 / 35.8 | 318.0 / 7.6 |
| table | 4 | `kept` | 2nd | 548.0 | 44.7 | 40.6 | 25.7 | 8 .. 64 | 120.3 / 4.4 | 316.4 / 9.2 |
| table | 4 | `kept` | 1st | 537.3 | 43.6 | 38.3 | 21.5 | 8 .. 64 | 147.1 / 2.0 | 307.7 / 5.1 |
| table | 4 | `guarded` | 2nd | 509.1 | 55.7 | 40.1 | 25.4 | 8 .. 64 | 119.4 / 4.6 | 296.3 / 8.9 |
| table | 4 | `anew` | 2nd | 452.2 | 59.5 | 59.8 | 59.9 | - | 71.2 / 35.9 | 320.4 / 6.9 |
| table | 4 | `anew` | 1st | 435.1 | 56.8 | 56.3 | 56.1 | - | 69.7 / 35.1 | 320.5 / 3.5 |
| sofa | 1 | `kept` | 1st | 537.9 | 41.3 | 39.4 | 24.4 | 8 .. 64 | 129.0 / 6.7 | 304.7 / 8.3 |
| sofa | 1 | `anew` | 1st | 463.4 | 59.7 | 58.6 | 58.5 | - | 70.0 / 35.9 | 338.0 / 7.1 |
| table | 1 | `kept` | 2nd | 519.4 | 40.3 | 39.1 | 24.2 | 8 .. 64 | 119.4 / 6.5 | 300.0 / 8.2 |
| table | 1 | `anew` | 2nd | 447.1 | 59.9 | 58.4 | 58.4 | - | 71.4 / 35.8 | 318.7 / 7.2 |
| lamp | 4 | `kept` | 3rd | **the renderer stops** (4.3) | | | | | | |
| lamp | 4 | `anew`, two runs | 3rd | 434.4, 439.0 | 70.9, 70.6 | 70.2, 70.0 | 70.0, 70.0 | - | 71.5 / 36.1 | 299.0 / 6.4 |
| lamp | 1 | `anew` | 3rd | 434.3 | 69.5 | 68.7 | 68.7 | - | 72.0 / 36.0 | 300.6 / 6.8 |

All stands: 16.8, 16.6 and 16.5 ms a frame with the light kept (15.3 at 1 sample), 50.2 and 49.9 with `sky=None` (48.5). Torch at most: 8.7 GiB allocated with the light kept, 7.65 with `sky=None`.

The first frame of the default beside the frame of `sky=None` at the same moment (the same thing beginning to move in the same place of the same order):

| thing | samples | order | `kept`, first frame | `anew`, first frame | `kept` costs more by | of it the source state: `kept` / `anew` | `anew`, a frame in motion | `kept` is ahead in the sum of all frames from frame | 80 frames in sum, s: `kept` / `anew` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sofa | 4 | sofa, table, lamp | 561.1 | 475.7 | **+85.4** | 128.2 / 70.0 | 60.1 | 6 | 3.44 / 5.23 |
| table | 4 | sofa, table, lamp | 548.0 | 452.2 | **+95.8** | 120.3 / 71.2 | 59.8 | 7 | 3.43 / 5.18 |
| table | 4 | table, sofa, lamp | 537.3 | 435.1 | **+102.2** | 147.1 / 69.7 | 56.3 | 8 | 3.18 / 4.88 |
| sofa | 4 | table, sofa, lamp | 536.0 | 445.7 | **+90.3** | 120.3 / 71.3 | 60.4 | 7 | 3.45 / 5.23 |
| sofa | 1 | sofa, table, lamp | 537.9 | 463.4 | **+74.4** | 129.0 / 70.0 | 58.5 | 5 | 3.31 / 5.09 |
| table | 1 | sofa, table, lamp | 519.4 | 447.1 | **+72.3** | 119.4 / 71.4 | 58.4 | 5 | 3.27 / 5.06 |

- **The first frame of the default costs more than the frame that asks everything anew at the same moment: 85 to 102 ms more at 4 samples, 72 and 74 at 1.** With the two first frames of `guarded` as second readings of the default (the same code for the sofa and the table): 65 and 57 ms more.
- **Noise of a first frame:** the same thing in the same place of the same order, run twice: 561.1 and 540.7 (sofa), 548.0 and 509.1 (table), so 20 and 39 ms. The same thing in the two orders: 11 to 30 ms. The smallest difference between the arms (57 ms) is above the largest of these (39 ms).
- **Where it goes:** the source state of that build: 119 to 147 ms with the light kept against 70 to 72 with `sky=None`: the light past the shapes that stand is gathered with 8 passes at once, and the kept rays are found again. The rest of a first frame (about 300 to 345 ms of `update`, the relation made for the new division) is paid by both arms.
- Against a frame of `sky=None` in motion (56 to 60 ms) the first frame of either arm is eight to nine such frames: 536 to 561 ms with the light kept, 435 to 476 with `sky=None`.
- **After it the default is ahead at once:** the second frame 42 to 55 ms against 57 to 62; frames 2 to 56, while the passes are gathered one a build: 38 to 41 ms against 56 to 60; from 64 passes on: 21.5 to 26.2 against 56 to 60. What the first frame cost more is won back by frame 5 to 8; over 80 frames the default takes 3.2 to 3.5 s where `sky=None` takes 4.9 to 5.2.
- A frame while the passes are gathered (frames 2 to 56) costs about 15 ms more than a settled one: 40.8 against 25.6.

### 4.2 The image and the state of these frames

The image, the default against `anew`, beside `anew1` against `anew` (256 samples, the same numbers of the camera):

| thing | frame after it began | passes | `kept` / `anew`: light | pixels, % | blocks, % | largest block | `anew1` / `anew`: light | pixels, % | blocks, % | largest block |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sofa | 1 | 8 | 1.0000 | 0.04 | 0.04 | .0028 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 2 | 10 | 1.0000 | 0.04 | 0.04 | .0033 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 8 | 17 | 1.0000 | 0.04 | 0.03 | .0021 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 32 | 42 | 0.9999 | 0.04 | 0.03 | .0021 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 70 | 64 | 1.0000 | 0.04 | 0.03 | .0025 | 0.9999 | 0.04 | 0.03 | .0013 |
| table (begins second) | 1 | 8 | **1.0012** | **0.17** | **0.16** | **.0065** | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 2 | 10 | 1.0000 | 0.04 | 0.03 | .0023 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 8 | 17 | 0.9999 | 0.04 | 0.04 | .0024 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 32 | 42 | 0.9998 | 0.04 | 0.04 | .0024 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 70 | 64 | 0.9998 | 0.04 | 0.04 | .0024 | 0.9999 | 0.04 | 0.03 | .0013 |

The same frames of the default in the order table, sofa, lamp (`lr3_look_kept_B`; held against the same images of `sky=None`, whose placements are the same; two askings as above: 0.9999, 0.04, 0.03, .0013):

| thing | begins as | frame after it began | passes | `kept` / `anew`: light | pixels, % | blocks, % | largest block |
| --- | --- | --- | --- | --- | --- | --- | --- |
| table | 1st | 1 | 8 | 1.0000 | 0.02 | 0.02 | .0007 |
| table | 1st | 2 | 10 | 1.0000 | 0.03 | 0.02 | .0007 |
| table | 1st | 8 | 17 | 0.9999 | 0.03 | 0.02 | .0006 |
| table | 1st | 32 | 42 | 0.9998 | 0.03 | 0.02 | .0007 |
| table | 1st | 70 | 64 | 0.9998 | 0.03 | 0.02 | .0006 |
| sofa | 2nd | 1 | 8 | **1.0056** | **1.25** | **1.21** | **.0341** |
| sofa | 2nd | 2 | 10 | 1.0000 | 0.04 | 0.04 | .0033 |
| sofa | 2nd | 8 | 17 | 0.9999 | 0.05 | 0.04 | .0023 |
| sofa | 2nd | 32 | 42 | 0.9999 | 0.05 | 0.04 | .0023 |
| sofa | 2nd | 70 | 64 | 0.9999 | 0.04 | 0.03 | .0025 |

- **The first frame of the thing that begins second differs from asking anew, in either order, and in that one frame only**: 0.17 % of the pixels when the table begins after the sofa, 1.25 % when the sofa begins after the table, where two askings differ by 0.04 %; the largest block is .0065 and .0341 of the shown range against .0013; the image is brighter by 0.12 and 0.56 %. From the second frame on it is as two askings.
- **The thing that begins first has no such frame**: the sofa 0.04 %, the table 0.02 %, from the first frame on (8 passes). So it is not the 8 passes of the light gathered again.
- In that frame two things happen in these runs: the new thing begins to move (a new division of the scene into shapes that stand and shapes that move), and the thing that moved before goes back to where the scene has it (the sofa by 8 cm, the table by 16 degrees). Which of the two it takes: section 4.4.
- Where the difference lies in the picture (figures 05 and 07): when the sofa begins second, the sofa and the wall behind it are too bright and the floor at the left too dark, the table and the small tables beside it too bright; when the table begins second, the floor beside the table and the sofa's front.

The source state asked once more at these frames, flux a patch: one asking with the light kept against the mean of 24 askings anew; beside it what one asking anew is off from the mean of the other 23 (median, and the most):

| thing | frame | passes at this asking | what stands, 2,620 lit patches: light | `kept`, % | one asking anew, % | the thing's own patches: light | `kept`, % | one asking anew, % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sofa (250 patches) | 1 | 9 | 1.0001 | 0.47 | 0.94 (1.16) | 0.9969 | 2.82 | 0.51 (0.72) |
| sofa | 2 | 11 | 1.0000 | 0.43 | 0.94 | 0.9968 | 2.83 | 0.51 |
| sofa | 8 | 18 | 1.0000 | 0.28 | 0.94 | 0.9965 | 2.86 | 0.51 |
| sofa | 32 | 43 | 1.0000 | 0.14 | 0.94 | 0.9965 | 2.86 | 0.51 |
| sofa | 70 | 64 | 1.0000 | 0.11 | 0.94 | 0.9964 | 2.85 | 0.52 |
| table (32 patches) | 1 | 9 | 1.0001 | 0.47 | 0.94 (1.16) | 1.0072 | 2.19 | 0.37 (0.67) |
| table | 2 | 11 | 1.0000 | 0.43 | 0.94 | 1.0073 | 2.21 | 0.36 |
| table | 8 | 18 | 1.0000 | 0.28 | 0.94 | 1.0066 | 2.19 | 0.35 |
| table | 32 | 43 | 1.0000 | 0.14 | 0.94 | 1.0066 | 2.19 | 0.35 |
| table | 70 | 64 | 1.0000 | 0.11 | 0.94 | 1.0062 | 2.16 | 0.34 |

- **On what stands, the light of the first frames is the light asked anew**, and less noisy than one asking of it: 0.47 % at 9 passes, 0.11 % at 64, where one asking anew is 0.94 % off and the mean of 24 about 0.19 % (0.94 over the root of 24). The sum is right to 0.01 %.
- **On the thing that moves, one asking of the default is 2.2 to 2.9 % off where one asking anew is 0.35 to 0.52 %**, at every frame alike, and its sum is off by 0.3 to 0.7 %. A moving patch asks a build's share of its points, every build the same ones (worklog 166, section 3.2, measured this at one placement against the mean of builds: 0.63 % that does not average out). It was not separated here from the kept light by an arm that asks every point; worklog 166 did that at one placement.
- **In the image the frames of the thing that begins first are the image of asking anew** (the sofa: 0.04 % of the pixels, as two askings; the table: 0.02 to 0.03 %), from the first frame on; the sofa's largest block is .0021 to .0033 against .0013, as worklog 166 had it (.0034).
- **The state asked once more after the first frame of the second thing is not off**: in the order table, sofa, lamp, at the sofa's first frame (9 passes): what stands 1.0001 and 0.47 %, the sofa 0.9969 and 2.82 %, the table (which has had its turn and is a moving shape) 1.0078 and 2.18 %; the same numbers as at its later frames (`summary.json`, `lr3_state`). What that frame's image is off by is therefore not in the light as it is asked after the frame; where in the build of that frame it arises was not looked for.

### 4.3 The lamp: the renderer stops

When the lamp, the room's only emitter, begins to move, `FirstHitRenderer.update` raises `ZeroDivisionError` at that frame, in all five runs of the default that came to it (two at 4 samples, one at 1 sample, the look in both orders):

```
coflo/transport/direct_source.py:275 ahead -> kept_rays.py:133 start -> kept_rays.py:103 follow -> kept_rays.py:84 _find
    for part in some.split(max(1, LANES // each)):      # each = points.cells // step ** 2 * (suns + skies)
```

`follow` finds the rays that bring the light of the emitters that stand. With the only emitter among the moving shapes no emitter stands, a point asks no ray (`suns + skies` is 0), and `_find` divides by that number. `sky=None` renders these frames: 70 ms a frame. The tests have a scene of two emitters with one of them among the moving shapes (worklog 166, section 5); none where no emitter stands.

The trial `guarded` (the kinds of patches without a ray to ask are skipped, from outside; section 2), to see what lies behind the stop:

| | first frame, ms | second | frames 2 to 56 | frames 61 to 80 | source state: first / 80th build |
| --- | --- | --- | --- | --- | --- |
| `guarded`, the lamp begins to move (third), 4 samples | 497.9 | 74.0 | 65.5 | 40.1 | 101.1 / 11.3 |
| `anew`, two runs | 434.4, 439.0 | 70.9, 70.6 | 70.2, 70.0 | 70.0, 70.0 | 71.5 / 36.1 |

| lamp, `guarded`: frame | passes | image / `anew`: light | pixels, % | blocks, % | shown, dB | largest block | `anew1` / `anew`: pixels, % | largest block | state, what stands: light | %, one asking | one asking anew, % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | **1.0468** | **5.39** | **5.36** | 36.8 | .0458 | 0.04 | .0012 | 0.9993 | 3.28 | 0.94 |
| 2 | 10 | 1.0014 | 0.16 | 0.15 | 65.7 | .0033 | 0.04 | .0012 | 0.9993 | 3.27 | 0.94 |
| 8 | 17 | 1.0010 | 0.13 | 0.12 | 67.1 | .0032 | 0.05 | .0013 | 0.9994 | 3.23 | 0.94 |
| 32 | 42 | 1.0010 | 0.13 | 0.12 | 67.1 | .0032 | 0.05 | .0013 | 0.9994 | 3.23 | 0.94 |
| 70 | 64 | 1.0012 | 0.15 | 0.14 | 66.3 | .0032 | 0.05 | .0013 | 0.9994 | 3.21 | 0.94 |

- With the guard the renderer runs, and the first frame costs 59 to 64 ms more than that of `sky=None`; a frame is then 65.5 ms, and 40.1 once the passes are gathered, against 70.
- **The image of its first frame is 4.7 % too bright** (5.4 % of the pixels, 36.8 dB). From the second frame on it is 0.13 to 0.16 % of the pixels off, three to four times what two askings differ by, and stays so.
- The state on what stands is 3.2 % off at one asking and does not fall with the passes: with no emitter standing nothing is gathered, and every patch asks a build's share of its points.
- So the guard is not a repair of the stop: behind it lies a first frame with too much light.

### 4.4 Does that frame need the thing that moved before to change its place?

List i: the order table, sofa with `stay` (`first_frame.py`): the table stays where its last frame left it (turned by 16 degrees) when the sofa begins, so nothing but the sofa changes its place in the sofa's first frame. Three arms (`kept`, `anew`, `anew1`), since these placements had no image. Written to `results/coflo179/PROGRESS.md` before the run: if that frame needs a moving shape that changes its place together with the new division, the sofa's first frame is as two askings here (about 0.04 % of the pixels); if the new division alone makes it while a shape already moves, it stays near 1 %. A check of the run: the table's frames are those of the other order's look.

Ran 2027-01-03, 01:14 to 01:16, one taking of the lock. The default against `sky=None`, beside `sky=None` with seed 1 against `sky=None`, all three at these placements (256 samples, the same numbers of the camera):

| thing | begins as | frame after it began | passes | `kept` / `anew`: light | pixels, % | blocks, % | largest block | `anew1` / `anew`: light | pixels, % | blocks, % | largest block |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| table | 1st | 1 | 8 | 1.0000 | 0.02 | 0.02 | .0007 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 1st | 2 | 10 | 1.0000 | 0.02 | 0.02 | .0007 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 1st | 8 | 17 | 0.9999 | 0.03 | 0.02 | .0006 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 1st | 32 | 42 | 0.9998 | 0.03 | 0.02 | .0007 | 0.9999 | 0.04 | 0.03 | .0013 |
| table | 1st | 70 | 64 | 0.9998 | 0.03 | 0.02 | .0006 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa, the table stays turned | 2nd | 1 | 8 | **1.0056** | **1.23** | **1.19** | **.0341** | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 2nd | 2 | 10 | 1.0000 | 0.04 | 0.04 | .0033 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 2nd | 8 | 17 | 0.9999 | 0.04 | 0.03 | .0021 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 2nd | 32 | 42 | 0.9999 | 0.04 | 0.04 | .0021 | 0.9999 | 0.04 | 0.03 | .0013 |
| sofa | 2nd | 70 | 64 | 0.9999 | 0.04 | 0.04 | .0025 | 0.9999 | 0.04 | 0.03 | .0013 |

- The check of the run holds: the table's five frames of this run against those of the look in the order table, sofa, lamp (section 4.2) differ by 0.0002 to 0.002 % of the pixels: the same run, made again.
- **The frame is off all the same: 1.23 % of the pixels with the table staying where it was, 1.25 % with the table going back** (light 1.0056 and largest block .0341 in both). It does not take the thing that moved before to change its place. It comes when a thing begins to move while another shape is already among the moving ones: a second new division of the scene. This is the second of the two outcomes written down before the run.
- Its size goes with the thing that begins: the sofa (250 patches) 1.23 and 1.25 %, the table (32 patches) 0.17 %.
- What bounds the place where it arises, without finding it: the first new division (all stood before) has no such frame; the light that stands has 8 passes in the frames that are off and in those that are not; the source state asked once more after the frame is not off (section 4.2); the second frame is as two askings. The build of that one frame was not taken apart. `sky=None` has no such frame by its making: it keeps nothing between builds.
- Figures 07 (the table goes back) and 08 (the table stays): the same picture of the difference.

## 5. Verdict

Against the condition of section 1, reading by reading.

**Lego: is the default a defect?**

| reading of the condition | met | numbers | noise beside them |
| --- | --- | --- | --- |
| does not fit the card (torch bound to 85 %) | no | no out-of-memory error; 11.69 GiB allocated at most, 0.32 more than `sky=None` | - |
| is slower than `sky=None` | no | 51.8 ms against 72.0 and 69.0 at 4 samples; 50.7 against 68.5 and 68.2 at 1 | halves of a run: at most 0.7 ms; two runs of `sky=None`: 3.0 ms |
| differs from asking anew by more than two askings differ | **yes** | 1.47 to 2.06 % of the pixels, 0.77 to 1.36 % of the blocks, +0.08 to +0.23 % of the light | two askings: 0.42 to 0.45 % of the pixels, 0.30 to 0.32 % of the blocks, 0.05 % of the light |

By the condition as it was written **the default is a defect on Lego in the third reading**, and in no other. Two facts stand beside that reading; they do not change it:

- The difference is that of the share of its points which a patch that moves asks at a build, not of the kept light: with the light kept at every point it is 0.08 to 0.10 % of the pixels, below what two askings differ by, at 58.0 ms a frame.
- Path tracing does not tell the default from `sky=None`: 20.83 against 20.84 dB on the model with 256 samples at the first build, within 0.01 dB at every frame looked at, where two askings are 0.01 to 0.02 dB apart.

**The first frame when a thing begins to move (LR3): is it a defect?**

| reading of the condition | met | numbers | noise beside them |
| --- | --- | --- | --- |
| costs more than the frame of `sky=None` at the same moment | **yes** | +85 to +102 ms at 4 samples (four readings: two things in two orders), +72 and +74 at 1 sample; 536 to 561 ms against 435 to 476 | the same first frame run twice: 20 and 39 ms; the same thing in the two orders: 11 to 30 ms |
| costs more than a frame of `sky=None` in motion | **yes**, as the first frame of `sky=None` does | 536 to 561 ms against 56 to 60 | - |

**The first moving frame is a defect by the condition**: it costs 72 to 102 ms more than the frame that asks everything anew at the same moment, which is above what two runs of one first frame differ by. What it costs more is the source state of that build (119 to 147 ms against 70 to 72). Beside it: from the second frame on the default is ahead (42 to 55 ms against 57 to 62), and the sum of the frames is lower from frame 5 to 8 on.

**Beyond the condition: one frame whose image is off.** The first frame of the thing that begins to move second differs from asking anew by 0.17 and 1.25 % of the pixels (largest block .0065 and .0341 of the shown range), where two askings differ by 0.04 % (.0013); the frames before and after it do not (section 4.2). It does not take the earlier thing going back in that frame (section 4.4: 1.23 % with it staying): it comes when a thing begins to move while another shape already moves. Its cause was not found. It is held against `sky=None` at the same placement, not against path tracing.

**Beyond the condition: the renderer stops** (`ZeroDivisionError`) at the first frame in which the room's only emitter is among the moving shapes (section 4.3), in all five runs of the default that came to it. `sky=None` renders these frames. A guard patched in from outside lets it run and shows a first frame that is 4.7 % too bright.

## 6. Limits

- One scene of each kind, one motion a thing, one camera, one seed of the camera's numbers. Lego at 512 x 512, LR3 at 640 x 360.
- Lego: what moves is the model without its base (8 shapes, the motion of `lego.py`: it rises and turns), not a single group of bricks. One run of `kept` and one of `every`; the noise of the frame time is that of the two halves of a run and of the two runs of `sky=None`, which have two seeds. Lego has no generator and no Reconstructor was used; the chains have 2^20 paths.
- The bound on the card is torch's own (85 % of what the driver gives, 13.53 GiB); the reservation reaches it in every arm, so "fits" says that no error came, not how much room is left. The card was also the display's.
- A process has one first frame a thing. The readings of a first frame are: two orders (4 samples), one order (1 sample), and the two first frames of `guarded`, which is the default's code while a lamp stands. No first frame was run three times.
- The first frame of either arm holds what is made once for a new division of the scene into standing and moving shapes (about 300 to 345 ms of `update`); no arm separates it. The comparison is between the two arms at the same moment, so it is in both.
- No path-traced image of the LR3 placements was made. Among our own the arm that asks every point anew is the reference, and only for what the kept light changes; which of the two is nearer to path tracing at a first frame was not measured.
- The state of the moving thing (2.2 to 2.9 % off at one asking) was not separated into the share of the points and the kept light; worklog 166 did that at one placement.
- The times are without the Reconstructor (`reconstructor=None`), as in worklog 166: a frame of the default configuration costs its time more in both arms.
- The one frame whose image is off was seen in three runs of one scene (two orders, and the order table, sofa with the table staying), with two things; a third thing to begin, other things, other scenes and Lego were not run for it.
- `guarded` is a trial made from outside the package to see what lies behind the stop. It is no arm of the renderer and no proposal.
- Every run had the card alone (the lock), but the arms of a comparison were not always in one taking of the lock. LR3: `kept` and `anew` of one order and number of samples ran one after the other in one taking; `guarded` ran two hours later (22:55). Lego: `kept` at 20:34, `anew` and `anew1` at 21:14 and 21:15 (one taking), `every` at 22:56. What the display or another program of the PC did to a frame between these times is not in the noise given; the two runs of `sky=None` on Lego, one taking, are 3.0 ms apart.

## 7. Not done

- The stop when the only emitter moves was not repaired: this record changes nothing in `coflo/`. No test was added for a scene in which no emitter stands.
- What the 4.7 % of the guarded first frame are (section 4.3) was not looked for.
- The cause of the one frame that is off when a second thing begins to move (sections 4.2 and 4.4) was not looked for beyond the runs of section 4.4; nothing was repaired and no test was added for it.
- Why a patch that moves asks a share of its points where the light is kept, and what that costs in the image against path tracing on a scene where it can be told apart, is worklog 166's; here only its size on Lego (section 3.2).
- `fast_lego.py` was not run as worklog 159B ran it (torch at 75 %: neither arm fits today, section 3.1).
- BMW27 and the three Spaceship scenes were not measured for a first moving frame; the Dining Room has an environment.
- A first frame at other sizes of the image, with the Reconstructor, or with more than one thing beginning to move in the same frame.
- `docs/Architecture.md` and `docs/heuristics.md` are the controller's. No hand-set value is new in this record.

## 8. Files

- `experiments/coflo166a/`: `lego_light.py` (an arm of Lego), `first_frame.py` (LR3: times and look), `report166a.py`, `batches.sh` (the lists of runs), `many.sh` (several runs under one taking of the lock), `first.py`, `run.sh`.
- `results/coflo166a/` (not tracked): `lego_*.json`, `.npz`, logs; `lr3_time_*.json`, `lr3_look_*.json`, `.npz`, `_states.npz`, logs (`_B`: the order table, sofa, lamp; `_stay`: section 4.4); `lists/` (a to i: the runs of each taking of the lock).
- `evaluation/166A/`: figures, `index.html`, `index.pdf`, `summary.json`, `manifest.json`.
