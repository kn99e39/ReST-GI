# WL165 — What the states of chain surfaces and the links to them cost the image

Append-only record. A new number: the first check that worklog 164 (section 4.4) named. The owner classifies.

- Date: 2027-01-02, 15:27 to 16:10. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`; torch may take 13.5 GB (`COFLO158_DEVICE=.85`), one program at a time through `results/coflo150a/gpu.sh`.
- Authority: the owner, 2027-01-02: "code 변경, 실험, commit 금지는 이제 없앤다 ... 이제 실제로 가설을 구현하고 검증할 차례다", after the review of worklog 164, in which the owner's external reviewer put this check first.
- **What kind of progress this is:** a measurement of fidelity. No default changes. `coflo/` gets one switch for comparisons, `FirstHitRenderer(unread=)` with `SplitResponse(every=)`; `"flux"`, the default, is the code as it was.
- Code: `42bac9e5`; the runs were made on its `coflo/` as a working tree on `235e05ed`. While the runs went, the changes of worklog 166 (light in two parts without an environment) entered the tree: the arms of the pillar scene ran before them, the others after. These scenes have an environment, which that change leaves alone: the default arm of the pillar scene, run once before and once after, agrees to 1.2e-7 at every pixel.
- Evaluation: `evaluation/165/`. Scripts: `experiments/coflo165/`. Raw data: `results/coflo165/` (not tracked).

## 1. The question

With a price and chains, the canonical renderer treats the chain surfaces (polished metal and glass, whose state no camera reads) in two ways of their own (`docs/heuristics.md` 3.14, 3.15):

- their patches hold the flux alone, whatever the price's rule would say, and answer like a diffuse patch of their mean albedo; the boundary of a compiled dielectric answers flux with flux;
- a link to them may fill four direction bins in place of one (`COARSE`).

Both were chosen in worklog 158E on the original Spaceship, where 1.4 % of the light is scattered twice or more, by comparing our own images before and after. The claim to test: **what these states send in a wrong direction does not show.** Scenes: the Spaceship among pillars (12.2 % of such light) and on the floor of reflectance 0.5 (17.9 %), and the original beside them.

**Stated before the runs** (worklog 164, 4.4, commit `235e05ed`): the claim is rejected if the finer arm is nearer to path tracing, by more than seeds differ, and the difference lies where chain surfaces send their light.

## 2. How it was measured

- Scenes and carriers of worklog 162 (`experiments/coflo162/three.py`: 4,516 patches, 8,228 with pillars; 3,078 patches on chain surfaces), 640 x 360, frames 0, 16 and 32 of the measured motion, against 32,768 path-traced samples.
- **Every order composed** (`explicit_total`, 16 orders), so that no generator is in the images: the generators were trained on links with `COARSE` = 4, and without one the default composition sends nothing on from chain surfaces at all.
- Images without noise: 16 x 16 samples, no Reconstructor. **All arms share every random number** (camera, source points, chains), so two arms differ by their states alone. One arm repeats the default with seed 1 of renderer and camera: what two runs of one arm differ by.
- Arms, state and link:

| arm | states on chain surfaces | a link to them may fill |
| --- | --- | --- |
| flux, 4 | the flux alone (**the default**) | 4 bins |
| flux, 1 | the flux alone | 1 bin |
| rule, 4 and rule, 1 | what the price says, as on every other patch | 4 and 1 |
| x0.01, 4 and x0.01, 1 | the rule at a hundredth of the price on these patches | 4 and 1 |
| x0.001, 1 | the rule at a thousandth | 1 |
| metal, 4 | the metal its flux alone, the canopy its directions | 4 |
| canopy, 4 | the canopy flux with flux, the metal by the rule | 4 |
| dark, 4 | they answer nothing to the light of the state | 4 |

- Numbers: light = sum of an image over the sum of the other, less one; L2 = relative L2 of the pixels; blocks = the same of means over 8 x 8 pixels; all as means of the three frames. Pixels are sorted by what their middle shows first: ground within 6.1 of the ship, ground further out and backdrop, pillars, the ship where a state is read, the ship's chain surfaces.

**What differs from the plan of worklog 164, and when it was decided.**
- *No arm holds every direction.* `unread="all"` needs 3 GiB more at 10.9 GB in use already (original Spaceship); it does not fit this card under explicit composition. Its place is taken by the rule at a hundredth and a thousandth of the price. Decided after the probe that failed, before any image was compared; the probe had printed the light of frame 0 of the default and of the rule's arms (1.0000 and 0.9998).
- *The arms metal, canopy and dark were added after the first tables were read*, to say which of the two kinds of surface the difference belongs to and how much light is at stake. They are not part of the stated rule.
- *Not compared:* the incident and outgoing states of the receivers behind chain surfaces. Only images, by kind of pixel.

## 3. What the states hold, and what it costs

| | numbers held | of them on chain surfaces | patches with directions | torch at most, every order composed |
| --- | --- | --- | --- | --- |
| flux | 8,622 | 0 | 88 | 5.6 GB |
| rule | 278,300 | 269,678 | 1,627 | 6.2 |
| x0.01 | 1,600,368 | 1,591,746 | 3,046 | 10.0 |
| x0.001 | 3,086,664 | 3,078,042 | 3,079 | 12.8 (original); does not fit among pillars |
| all | | | | does not fit |

A frame in motion at 4 samples with the scene's generator, no Reconstructor, from the edit to the idle device, medians of 48 frames:

| | pillars, ms | GB | original, ms | GB |
| --- | --- | --- | --- | --- |
| flux, 4 (the default) | **22.5** | 6.2 | **17.5** | 4.3 |
| flux, 1 | 24.0 | 6.3 | 18.0 | 4.4 |
| rule, 4 | 32.8 | 8.5 | 27.2 | 6.6 |
| rule, 1 | 34.2 | 8.6 | 27.6 | 6.7 |
| metal, 4: the canopy holds directions | 27.9 | 7.0 | | |
| canopy, 4: the metal by the rule | 27.4 | 7.6 | | |

The treatments save 11.7 ms of 34.2 among pillars: the links about 1.4, the metal's states 4.8, the canopy's 5.3 (each measured by itself).

## 4. The image

### 4.1 Against our own finest arm that fits (x0.01, 1)

Light % / L2 %, then blocks %:

| | all pixels | ground near | pillars | ship, read | ship's chain surfaces | blocks |
| --- | --- | --- | --- | --- | --- | --- |
| **pillars:** flux, 4 | -0.06 / 0.35 | +0.02 / 0.03 | -0.02 / 0.05 | +0.15 / 0.22 | -0.30 / 0.65 | 0.35 |
| flux, 1 | -0.06 / 0.35 | +0.02 / 0.03 | -0.02 / 0.05 | +0.17 / 0.22 | -0.29 / 0.65 | 0.34 |
| rule, 4 | +0.02 / 0.10 | +0.01 / 0.01 | +0.03 / 0.04 | -0.02 / 0.08 | +0.02 / 0.18 | 0.10 |
| rule, 1 | 0.00 / 0.00 | | | | | 0.00 |
| metal, 4 | +0.01 / 0.10 | +0.01 / 0.02 | +0.01 / 0.04 | +0.11 / 0.20 | +0.01 / 0.18 | 0.09 |
| canopy, 4 | -0.05 / 0.35 | +0.02 / 0.03 | -0.01 / 0.02 | +0.02 / 0.11 | -0.29 / 0.65 | 0.35 |
| the default, seed 1 | -0.08 / 3.65 | 0.00 / 1.31 | -0.02 / 0.94 | -2.45 / 39.2 | -0.41 / 5.25 | 0.78 |
| **floor of 0.5:** flux, 4 | +0.03 / 0.30 | +0.10 / 0.11 | -0.02 / 0.08 | +0.03 / 0.48 | -0.28 / 0.86 | 0.28 |
| rule, 4 | +0.02 / 0.08 | +0.01 / 0.02 | +0.05 / 0.07 | -0.10 / 0.25 | +0.02 / 0.21 | 0.07 |
| metal, 4 | +0.03 / 0.08 | +0.03 / 0.04 | +0.04 / 0.07 | -0.06 / 0.39 | +0.01 / 0.21 | 0.08 |
| canopy, 4 | +0.02 / 0.29 | +0.07 / 0.09 | 0.00 / 0.05 | -0.01 / 0.36 | -0.27 / 0.86 | 0.27 |
| the default, seed 1 | +0.01 / 2.30 | +0.08 / 1.14 | -0.01 / 0.80 | -2.10 / 35.9 | -0.37 / 4.97 | 0.52 |
| **original:** flux, 4 | +0.01 / 0.08 | +0.02 / 0.02 | | +0.05 / 0.14 | +0.01 / 0.11 | 0.09 |
| rule, 4 | 0.00 / 0.02 | | | -0.04 / 0.04 | +0.01 / 0.03 | 0.02 |
| x0.001, 1 | 0.00 / 0.00 (140 dB) | | | | | 0.00 |

- **The price's rule is converged:** the rule itself, a hundredth and (in the original) a thousandth of the price give the same image. More directions than the rule asks for change nothing.
- **The links:** 4 bins against 1 change the image by 0.1 % among pillars (65.6 and 66.8 dB) and 0.02 % in the original.
- **The states:** flux alone against the rule: 0.35 and 0.30 % among pillars, 0.08 % in the original. **Nearly all of it is the canopy's part** (canopy, 4 is as far off as the default; metal, 4 as near as the rule with 4 bins). The metal's flux alone changes the image by 0.1 %.
- On the ground and the pillars, which is where chain surfaces send light, the default is 0.03 to 0.11 % off. The rest lies on the ship's chain surfaces themselves, that is, in what the camera sees in and through them.

### 4.2 Against path tracing

Light % and blocks %, all pixels:

| | pillars | floor of 0.5 | original |
| --- | --- | --- | --- |
| flux, 4 (the default) | -1.07, 1.21 | -2.08, 2.74 | -0.02, 1.02 |
| x0.01, 1 | -1.02, 1.20 | -2.11, 2.78 | -0.03, 1.02 |
| the default, seed 1 | -1.10, 1.24 | -2.10, 2.77 | -0.02, 1.03 |

**No arm is nearer to path tracing than another by more than two seeds of one arm differ.** The 1 to 2 % of light that our composition of every order lacks among pillars is not the chain surfaces' treatment.

### 4.3 Where the arms differ to the eye

Pixels at which the default and x0.01, 1 differ by more than 0.005 of the shown range: 0.4 to 2.0 % of the picture among pillars (0.01 to 0.2 % in the original), the cabin seen through the canopy (`evaluation/165/01_`, `02_`). There:

| | pillars, frames 0 / 16 / 32 | floor of 0.5 |
| --- | --- | --- |
| largest difference over 8 x 8 pixels, shown range | 0.022 / 0.038 / 0.030 | 0.023 / 0.040 / 0.033 |
| light against path tracing, the default, % | -5.2 / -9.0 / -2.0 | -5.4 / -6.9 / -2.6 |
| .. the default with seed 1 | -7.5 / -4.9 / -6.7 | -7.3 / -5.7 / -5.9 |
| .. x0.01, 1 | +3.6 / +1.7 / +7.9 | +0.1 / +1.9 / +4.6 |
| mean absolute error, the default | .0142 / .0173 / .0191 | .0180 / .0172 / .0221 |
| .. x0.01, 1 | .0139 / .0148 / .0186 | .0152 / .0170 / .0223 |
| two seeds of the default apart, mean absolute | .0144 / .0175 / .0196 | .0124 / .0126 / .0174 |

In the cabin the default is 2 to 9 % too dark, with either seed; the finer arm is 0 to 8 % too bright. In mean absolute error the finer arm is lower in five of six frames, by .0002 to .0028, which is less than two seeds differ by (.012 to .020).

### 4.4 How much light is at stake

With the chain surfaces answering nothing to the state's light (dark, 4), against the default, light % / L2 %:

| | all pixels | ground near | pillars | ship, read | ship's chain surfaces |
| --- | --- | --- | --- | --- | --- |
| pillars | -0.22 / 0.46 | -0.12 / 0.12 | -0.16 / 0.17 | -1.35 / 0.67 | -0.60 / 0.85 |
| floor of 0.5 | -0.42 / 0.71 | -0.36 / 0.35 | -0.38 / 0.39 | -2.72 / 1.40 | -1.21 / 1.90 |
| original | -0.12 / 0.28 | -0.07 / 0.06 | | -0.81 / 0.38 | -0.28 / 0.38 |

**All the light that the state carries over chain surfaces is 0.1 to 0.4 % of the image**, also in the scenes where 12 and 18 % of the light is scattered twice or more: that light goes from ground to pillar and back, not over the ship.

## 5. Verdict by the stated rule, and what it does not say

- **Not rejected.** In these three scenes the finer arms are not nearer to path tracing by more than seeds differ, neither over the picture nor where the arms differ.
- The rule was the one of worklog 164. What it leaves open is stated next, as facts of this record; the reading of them is in section 6.
  1. The scenes cannot show much: 0.1 to 0.4 % of their image passes over chain surfaces in the state.
  2. Of that light the default moves about as much as there is: the image changes by 0.35 % (pillars) where taking all of it away changes it by 0.46 %. The amount is kept (-0.06 % of the image), the places are not.
  3. The part that shows is the canopy's, in the cabin: up to 0.04 of the shown range over a block of pixels, a shift of the cabin's light by some 9 points.
  4. The metal's flux alone and the wider links are each worth 0.1 % of the image here.

## 6. Own assessment (not a verdict)

- The external reviewer's concern was that an operator whose output no camera sees still feeds the next one. Section 4.4 and 5.2 say that it is right in kind: flux alone is a poor stand-in for the light it treats. It is harmless here because that light is small, and it would not be in a scene where much scattered light passes over a mirror or through glass before it is read (a mirror wall lit from the side, a glazed cabinet).
- The three treatments are not alike. The metal's flux alone and `COARSE` cost 0.1 % each and save 4.8 and 1.4 ms; the canopy's flux with flux costs 0.3 % and a visible shift in the cabin, and saves 5.3 ms. If one of them were to go, the record points at the canopy's.
- A number that says when the treatment is safe exists now and is cheap: the dark arm. It needs two compositions of a scene, no reference.

## 7. Limits

- Three scenes of one family, one ship; frames of one motion; one seed pair. No Dining Room, LR3 or BMW27: none of them has many chain surfaces.
- Our own finest arm is the rule at a hundredth of the price, some 500 numbers a chain patch, not every direction; that the rule is converged (4.1) is shown for the price, not for the forms the rule can choose from, nor for the 16 segments of a link.
- Every order composed is the diagnostic arm, not the production composition. With a generator the images were not compared: it was trained on links with 4 bins.
- The class "ship, read" is 0.6 % of the pixels and mostly edges: its L2 against path tracing (40 to 60 %) is of pixels whose middle shows another thing than their filter.
- Frame times of section 3 are of one run each.

## 8. Files

- `coflo/rendering/first_hit.py` (`unread=`), `coflo/transport/split_states.py` (`SplitResponse(every=)`).
- `experiments/coflo165/`: `arms.py` (the arms), `table.py`, `times.py`, `report165.py`, `run.sh`.
- `results/coflo165/` (not tracked): `arms_*.npz` and `.json`, `dark_*`, `parts_*`, `times_*.json`, `where_they_differ.json`, logs; `probe_original*.log` with the two arms that did not fit.
- `docs/heuristics.md` 3.14 and 3.15 carry the result.

## Added 2027-01-02, 18:00: the owner's decision

Asked whether the canopy's flux with flux stays: "결정 자체는 성능을 더 중시하도록 해. 네 목표는 결국 동시간대에서 baseline 대비 더 뛰어난 품질을 얻는거니까." The three treatments stay as they are: none of them is further from path tracing than the finer arms by more than seeds differ, and together they are 11.7 ms of a frame. `docs/heuristics.md` 3.15 says so.
