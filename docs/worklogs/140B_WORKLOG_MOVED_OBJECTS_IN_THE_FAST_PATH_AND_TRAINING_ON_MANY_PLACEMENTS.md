# 140B — A moved object's learned light in the pipeline of WL146 to 154, and training on many placements (LR3, BMW27)

Provisional number (the owner decides the classification; my reading: a follow-up of 140A, section 10).

- Owner's order, 2026-12-28/29: whether what 140A found (a moved object's light fails, above all in BMW27) also happens in the CoFLO that has got to WL154; review of the code first, then "좋아. 순차적으로 한번 69번에서 진행해보도록 해." Added during
  the run: the patch partition before and after the move is rendered with the pictures that follow the training.
- Machine: LabServer69 (RTX 3090 24 GB, driver 550.54.15, torch 2.3.1, Mitsuba 3.5.1, Dr.Jit 0.4.6). Nothing on the owner's RTX 5080.
- Code: canonical `a124b8bb` with the uncommitted files of worklog 140A on top (`COMMIT`, `SHA256_OVERLAY` in the tree). Nothing of `coflo/` is changed for this batch. Scripts: `experiments/coflo140b/`. Raw data: LabServer69 `~/rest_coflo140/dev/at154`.

## 1. What was known before

- 140A, 10.2: generators trained on one arrangement of a scene, inputs and light by rays and packets. BMW27, one car moved by 1 % of its length: error of the generated light per patch 6.3 -> 60.8 % for the generator with position octaves and without sight, the kind that
  WL150 to 154 use (4.3 -> 60.7 with sight). With the octaves held where the patches stood: 5.7 %.
- `coflo/transport/generator.py` and `coflo/training/` are the same in `7d155a09` and `a124b8bb`. What WL151 to 154 changed is the relation, the couplings, the source state and the camera.
- The Dining Room (WL150) was trained on 1,500 placements. There moved objects are no worse than the rest (9.8 against 13.5 %, `results/coflo150c/NOTES.md`; another session's measurement).

So two things differ between the scene that fails and the one that does not: the scene, and the number of placements in the training.

## 2. Protocol

Written 2026-12-29, 00:35 on the PC's clock (00:32 on the server's). At that time the first step was done on LR3 (section 3 holds its numbers), BMW27 was being set up, and no generator had been trained. No threshold below is taken from a result of the second step.

**Step 1.** The generators of 140A that were trained on one arrangement (`*_light3`: octaves, places, no sight, 3,000 steps; `canonical_*_few`: no octaves) in the fast path: `FirstHitRenderer(clusters=True)`, factors kept with tolerance 0.1, the source state from points, everything on the
kernels. From the scene at rest one object is moved (tests of `moves.json`, the moves of 140A). Truth: the light traced by packets at the same pose in 140A (two halves of 8 launches; noise-free relative L2 of the flux per patch of S E against b_3 + .. + b_14).

- Q1: the failure is there in the fast path as well. Yes if on BMW27, car moved by 1 %, the error of the car's light with all factors made anew is at least five times that of the whole scene at rest.

**Step 2.** The same generator, trained in the way of WL150: 1,500 placements drawn at random (LR3: table, sofa, vase, picture, plant, all at once; BMW27: one car, shifts of up to 1 unit = 17 % of its length and turns of up to 25 degrees), four steps each, 6,000 steps, the settings of
`experiments/coflo150/train.py`; two seeds. Inputs as the fast path makes them. Targets traced by packets as in 140A (one launch of 4.2 million a record), not composed as in WL150: so only the number of placements differs from what 140A did, and BMW27's states do not
have to fit beside the training. **Control:** the same training on 64 records of the scene at rest, one seed. The tests are not among the placements; one test per scene lies outside the drawn range.

- Q2: training on many placements removes the failure. Yes for a scene if at every test inside the range, for both seeds, the error of the object's light is lower than the control's, and on BMW27 at most a third of it.
- Q3: what it costs where nothing moves: the error at rest, many placements against the control. Reported.
- Q4: whether factors become reusable: the share of the moved object's patches whose c and a are made again, many placements against the control. Reported.
- Q5: outside the drawn range. Reported.

Pictures: first-hit images by the fast path against path tracing of the moved scene (140A's references), the light that the patches send, and the patch partition before and after the move.

### 2.1 Amendment 1 (2026-12-29, 00:41 on the PC's clock, before any training and before any number of a moved car in the fast path)

- **Q1 cannot be read from the generator of 140A alone.** On BMW27 that generator is 67 % off in the fast path with nothing moved (6.3 % in 140A's own path): the first number of the first step, before the run stopped for lack of memory. A rule that compares with the error at rest says
  nothing then. Q1 is therefore asked of the control of step 2 as well, which is trained on the fast path's own inputs; the rule stays. Which input makes the generator of 140A fail at rest is looked for by putting the inputs of the two paths in for each other
  (`swap_inputs.py`).
- **The light S E is summed as in the training** (`placements.Factors`: the rule of `KeptFactors`, the responses summed per direction bin) and not read from the renderer's states: beside the states, 4.2 GB each in BMW27, the kept factors did not fit on the card. On LR3 both are
  measured and compared.
- BMW27 runs with `small=0.04` (9,851 of 17,797 patches hold the flux alone); with all patches as their responses say a state takes about 7 GB. The trainings read the form factors that the renderer with this setting makes.

## 3. Step 1: generators trained on one arrangement by 140A, in the fast path

2026-12-29, 00:24 to 00:43 of the server's clock. `moved.py` (raw: `out/step1b_lr3.json`, `out/step1b_bmw27.json`); all rays on the kernels, no Mitsuba and no Dr.Jit in a build. Errors in %, noise-free relative L2 of the flux per patch of S E against the light traced at the same pose. *New*: all
factors made anew. *Kept*: by the rule of `KeptFactors` from the scene at rest. *Held*: the position octaves read where the patches stood. *Around*: standing patches of which more than 2 % of what they see (form factors) is something else.

LR3, 7,052 patches, octaves and no sight: at rest **3.9** (2.4 in 140A's own path).

| move | patches of the object | its traced light changes | object: as at rest / new / kept / held | around: as at rest / new | c, a made again on it |
| --- | --- | --- | --- | --- | --- |
| table 2 cm | 90 | 0.7 | 4.0 / 6.3 / 5.1 / 4.1 | 4.4 / 7.8 | 12 % |
| table 5 cm | 90 | 0.5 | 4.1 / 6.5 / 5.2 / 4.1 | 4.1 / 6.5 | 19 % |
| table 50 cm | 90 | 5.1 | 5.1 / 7.7 / 7.2 / 5.1 | 6.9 / 4.5 | 33 % |
| table turned 30 degrees | 90 | 3.9 | 6.0 / 7.6 / 7.6 / 4.3 | 5.3 / 4.9 | 100 % |
| sofa 5 cm | 914 | 3.9 | 7.7 / 11.9 / 12.6 / 7.1 | 6.2 / 6.1 | 55 % |
| sofa 6 cm | 914 | 4.8 | 8.2 / 15.6 / 15.5 / 7.2 | 6.7 / 4.9 | 61 % |
| sofa 7 cm | 914 | 5.5 | 8.6 / 21.6 / 21.7 / 7.3 | 7.3 / 6.4 | 64 % |
| sofa 40 cm | 914 | 16.3 | 17.7 / 13.6 / 14.3 / 8.7 | 10.7 / 5.1 | 71 % |
| vase 30 cm | 40 | 43.1 | 46.8 / 19.8 / 19.8 / 20.5 | 23.0 / 11.0 | 60 % |
| picture 10 cm | 90 | 0.6 | 4.7 / 13.4 / 13.0 / 10.7 | 25.9 / 11.3 | 40 % |
| plant 30 cm | 229 | 15.3 | 19.5 / 19.9 / 14.9 / 15.1 | 8.2 / 4.0 | 45 % |

Without octaves (`canonical_lr3_few`): at rest 7.3; sofa 5 / 6 / 7 / 40 cm 10.2 / 10.1 / 10.0 / 9.8 (new); c, a made again on the sofa 6 / 7 / 10 / 33 %.

BMW27, 17,797 patches, `small=0.04`, the car with 6,534 patches:

| | at rest | car 1 % of its length: as at rest / new / kept / held | 10 % | turned 15 degrees | c, a made again on the car (1 %, 10 %) |
| --- | --- | --- | --- | --- | --- |
| octaves, no sight | **67.1** (6.3 in 140A's own path) | 68.5 / 78.0 / 78.0 / 68.2 | 61.1 / 76.7 / 76.7 / 60.3 | 71.2 / 101.7 / 101.7 / 78.9 | 45, 82 % |
| no octaves | 67.2 (45.2) | 67.6 / 66.9 / 67.2 / - | 62.5 / 59.7 / 60.6 / - | 68.5 / 87.7 / 87.7 / - | 1, 5 % |

- **LR3: the failure is the same in the fast path.** The sofa's light is up to 21.6 % off after 7 cm, where the traced light has changed by 5.5 %; with the octaves held 7.3 %. The renderer's own states and `KeptFactors` give the same numbers to the last digit shown (`--states`).
- **BMW27: the generator of 140A does not work in the fast path at all, with nothing moved.** What does it is the form factors (`swap_inputs.py`, at rest, everything else as in 140A):

| inputs | LR3 | BMW27 |
| --- | --- | --- |
| all of 140A | 2.7 | 6.3 |
| but the form factors of the relation | 4.1 | **57.6** |
| but the open share of the patches (1 less the sum of the form factors) of the relation | 3.0 | **40.9** |
| but the source light's moments from points | 2.8 | 6.3 |
| but positions, normals, tangents or areas of the relation | 2.7 | 6.3 |
| all of the fast path | 3.9 | 67.1 |

  The two paths see the same scene with other form factors: half the sum of the differences of a patch's row is 0.068 in the median on BMW27, where the noise of 140A's 4,096 rays explains 0.026, and up to 0.90 (LR3 0.108, up to 0.60). The open share differs by up to 1. Where the difference comes
  from was not looked for here (candidates: covered parts of patches, which the relation leaves out and 140A's rays do not; links between clusters). For a generator that was trained on one sample of the form factors it does not matter: it has never seen others.
- A mistake of mine without effect: the response of the logo's blue (144 patches, no light to speak of) was compiled too dark (albedo 0.17 for 0.60). All other materials agree with 140A's within 0.003 in albedo.

## 4. Step 2: how it was run

2026-12-29, from 00:44:55 of the server's clock, one detached chain (`step2.sh all`, `after.sh`).

- Placements: `placements.drawn`, a random generator seeded by the set and the index. LR3: table x -0.6 .. 0.6, z -0.5 .. 0, turned by -45 .. 45 degrees; sofa z -0.45 .. 0.1; vase x -1.2 .. 0.35; picture x -0.3 .. 0.3, y -0.2 .. 0.2; plant x -0.25 .. 0.25, z -0.35 .. 0 (metres), all five at once. BMW27:
  one car x -1 .. 1, z -0.6 .. 0.6 (units; the car is 5.9 long), turned by -25 .. 25 degrees. Objects may touch or cut into each other at the ends of these ranges; that was not prevented. The tests lie inside, but none of them is drawn; `table 90 cm` and `one car 25 % of its length` lie outside.
- Light: packets as in 140A (`targets.probe_states`, population 4.2 million, up to 14 events), one launch a placement; the scene at rest 64 launches, one a record; 8 held placements with two halves of 8 launches.
- Inputs: `fast.Lean`, the renderer's relation and source points without its states. On LR3 its form factors agree with the renderer's to 9e-8 and the moments of the source light to 1.7 % (one ray a point in place of 16 on glossy patches).
- **The renderer's update is slow in these scenes for one reason**: where a lamp is a mesh, `scene_exposure` takes the ray test on tensors (`SceneCover`) for the covered parts of patches, 405 of the 429 ms of an update in LR3. The kernels (`ShapeCover`), asked without the lamp, give the same form factors (8e-8) in 64 to 169 ms
  for all inputs. The trainings use them (`Lean(quick=True)`); the renderer was not changed.
- On the way: two tracing programs stood still when the card was full (Dr.Jit 0.4.6, `jitc_malloc`; worklog 140, 5.5), found after 65 s and ended. The chain now ends and restarts a program without a new record for five minutes.

## 5. Step 2: results

### 5.1 LR3

Trainings 00:55 to 01:34 of the server's clock beside BMW27's tracing (12 to 13 minutes each, 7.5 GB). On the eight held placements, all five objects somewhere else (flux per patch, all / the objects): control 4.2 / 14.2 %, many placements **2.2 / 4.9** and **2.1 / 4.7** %.

The tests (`out/step2_lr3.json`), error of the object's light in %, factors made anew; in brackets as `KeptFactors` keeps them:

| move | control: one arrangement | many placements, seed 1 | seed 2 | octaves held: control / seed 1 / seed 2 | c, a made again on the object: control / seed 1 / seed 2 |
| --- | --- | --- | --- | --- | --- |
| table 2 cm | 4.1 (4.1) | **5.0** (5.3) | 3.7 (3.8) | 1.9 / 3.5 / 3.7 | 16 / 21 / 13 % |
| table 5 cm | 5.8 (5.1) | 4.4 (4.4) | 3.5 (3.7) | 1.9 / 3.6 / 3.8 | 19 / 7 / 10 |
| table 50 cm | 7.4 (7.0) | 5.0 (5.2) | 4.1 (4.1) | 3.9 / 4.0 / 4.4 | 50 / 57 / 71 |
| table turned 30 degrees | 6.0 (6.0) | 4.2 (4.2) | 3.0 (3.0) | 4.7 / 3.5 / 4.0 | 100 / 100 / 100 |
| sofa 5 cm | 8.6 (8.5) | 4.3 (4.4) | 4.3 (4.6) | 5.0 / 5.1 / 4.4 | 42 / 6 / 10 |
| sofa 6 cm | 11.5 (11.4) | 4.2 (4.4) | 3.9 (4.0) | 5.6 / 5.1 / 4.3 | 70 / 29 / 35 |
| sofa 7 cm | 11.1 (10.9) | 4.1 (4.4) | 4.0 (4.1) | 6.1 / 5.3 / 4.4 | 76 / 37 / 42 |
| sofa 40 cm | 13.2 (13.2) | 3.8 (4.0) | 4.0 (4.0) | 12.4 / 6.0 / 5.4 | 82 / 53 / 61 |
| vase 30 cm | 20.1 (20.1) | 15.1 (15.1) | 18.0 (17.9) | 21.2 / 12.9 / 15.3 | 60 / 65 / 75 |
| picture 10 cm | 15.3 (15.2) | 6.8 (6.6) | 7.8 (7.7) | 8.0 / 8.9 / 9.4 | 44 / 46 / 51 |
| plant 30 cm | 12.7 (12.8) | 10.8 (10.9) | 12.5 (12.5) | 11.4 / 11.2 / 13.2 | 25 / 14 / 13 |
| *outside the drawn range:* table 90 cm | 5.0 (4.8) | 4.6 (4.6) | 4.1 (4.1) | 8.7 / 5.4 / 6.0 | 43 / 72 / 88 |
| at rest, the whole scene | 1.4 | 2.3 | 2.2 | | |

- **Q2, LR3: no, by the letter of the rule.** Of the 22 comparisons one fails: the table moved by 2 cm, seed 1 (5.0 against 4.1 %). The other 21 hold, the sofa's by a factor of 2 to 3.5.
- Q3: with nothing moved the generator of many placements is worse than the control (2.3 and 2.2 against 1.4 %). That is also why the table moved by 2 cm, whose light hardly changes, fails the rule.
- Q4: small moves of the sofa leave more of its factors valid (5 cm: 6 and 10 % of its patches lose c and a, control 42 %); for large moves and for the small objects there is no clear change.
- Q5: the table 30 cm beyond the drawn range is no worse than inside.
- The octaves are no longer what fails: holding them helps the control (sofa 5 cm: 8.6 to 5.0) and does not help the generators of many placements (4.3 to 5.1, 4.3 to 4.4).
- What is left on the vase and the plant (11 to 18 %) is not the octaves' either; not looked into.

**Pictures of LR3** (`pictures.py`, first hit, 640 x 360, two halves of 64 samples; error of the whole image in blocks of 8 x 8 pixels, free of noise, against path tracing of the moved scene; standard error 0.24 %):

| | at rest | sofa 7 cm | sofa 40 cm | table 50 cm |
| --- | --- | --- | --- | --- |
| control: one arrangement | 7.1 | 7.2 | 7.4 | 7.1 |
| many placements, seed 1 | 7.0 | 6.9 | 6.9 | 7.0 |
| without a generator | 48.7 | 48.7 | 48.9 | 48.8 |

- On the screen the difference is small, 0.1 to 0.5 points: the image reads the generator's light after one more coupling, as 140A found.
- **Most of the 7 % is not the generator's.** Both have the same dark bands on the wall above the skirting board and around the shelves and the picture, where other surfaces lie on the wall. 140A's own path had 4.9 % at the first hit (states from traced coupling). It is the first time that LR3 is drawn by the pipeline of
  WL146 to 154; which of its steps makes the bands was not looked into.
- Patch partition before and after the moves (`partition.py`): 7,052 patches with the same areas; 16 points on each of the moved patches, carried along with the object, have the patch that they had (all of them).

### 5.2 BMW27

Trainings 01:50 to 02:59, one after the other alone on the card (20 to 23 minutes each, 15.4 GB). On the eight held placements (all patches / the car): control **66.1 / 68.5** %, many placements **6.7 / 6.7** and **6.4 / 6.3** %.

The tests (`out/step2_bmw27.json`), error of the moved car's light in %, factors made anew; in brackets as `KeptFactors` keeps them:

| move of one car | control: one arrangement | many placements, seed 1 | seed 2 | octaves held: control / seed 1 / seed 2 | c, a made again on the car: control / seed 1 / seed 2 |
| --- | --- | --- | --- | --- | --- |
| 1 % of its length | **46.2** (46.2) | 5.1 (5.4) | 4.9 (5.2) | 3.9 / 4.7 / 5.3 | **95 / 0.4 / 0.4 %** |
| 10 % of its length | **64.9** (64.9) | 4.6 (6.2) | 4.9 (7.8) | 15.8 / 13.3 / 14.2 | 99.5 / 13 / 14 |
| turned 15 degrees | **57.5** (57.5) | 5.0 (5.1) | 5.9 (6.0) | 10.2 / 8.3 / 8.2 | 100 / 100 / 100 |
| *outside the drawn range:* 25 % of its length | 73.4 (73.4) | 11.9 (11.9) | 10.7 (10.7) | 31.1 / 27.6 / 27.1 | 99.6 / 63 / 70 |
| at rest, the whole scene | 4.8 | 6.0 | 5.7 | | |

- **Q1: yes.** The control, trained on the fast path's own inputs, has the failure: 46.2 % after 1 % of the car's length, 9.6 times its error at rest, while the traced light has not changed measurably. With the octaves held it is 3.9 %. So the failure comes with the training on one arrangement, in the fast path as in 140A's, and
  the position octaves carry it.
- **Q2, BMW27: yes.** At all three tests inside the range and for both seeds the error is lower than the control's, by factors of 8 to 11 (kept factors) and 9 to 14 (made anew). The rule asked for 3.
- Q3: with nothing moved 6.0 and 5.7 against 4.8 %.
- **Q4: the factors of the moved car become reusable.** After 1 % of its length 0.4 % of its patches lose c and a, the control's 95 %; after 10 % it is 13 and 14 against 99.5 %. What the kept ones cost: 1.6 and 2.9 points of error at 10 % (tolerance 0.1), 0.3 at 1 %. A turn makes all of them again, as before: the directions of the bins turn.
- Q5: beyond the drawn range (1.5 units, drawn up to 1) the error doubles to 11.9 and 10.7 %, and does not fail as the control does.

### 5.3 Reading (own, apart from the verdicts)

- What 140A's section 10 saw is a property of the training, not of the pipeline and not of the generator's form: the same network with the same octaves follows a moved car when it has seen the car in other places. The Dining Room had shown this for WL150's training; here one factor alone is changed.
- On LR3 the gain is smaller (a factor of 2 to 3.5 on the sofa) and the rule fails at one test of eleven for one seed. LR3's control was never as bad: 20 % at worst (the vase).
- Reuse of the learned factors, the owner's question of 12-26, had looked like a loss with octaves (half to all factors of a moved object made again without a physical reason). With many placements in the training most of that is gone for shifts of a large object. For the small objects of LR3 (table, vase, picture) there is no clear change.
- Limits: one lighting; one object group of BMW27; placements from the same ranges in training and tests but for one test a scene; two seeds against one of the control; tests by the summed responses (LR3: equal to the renderer's states).

### 5.4 Where the form factors of the two paths differ (BMW27 at rest)

Half the sum of the differences of a patch's row, weighted by the squared light that the patch sends: 0.22 on patches of which another surface covers a part (68 % of the weight), 0.09 on all others. The relation leaves the covered part of a patch out (WL146E), 140A's rays start there too. In the headlights, which send three
quarters of the squared light of the third bounce and later, 13 to 30 % of the bright patches is covered: their rows differ by 0.2 to 0.5, and their open share rises from 0.19 to 0.30 in the mean. So the first candidate of section 3 is what makes most of it. Which of the two is nearer to what the light does was not asked: a generator
that is trained on either learns the scene.

### 5.5 The slow test for covered parts, BMW27

`same_inputs.py bmw27 0.04`: all inputs of a placement take 1.9 to 2.1 s with the renderer's own test (`SceneCover`) and 0.10 to 0.17 s with the kernels (first one 0.44 s); form factors off by 4e-4 from each other (LR3: 8e-8), moments by 1e-7. The trainings used the kernels. Told to the session that owns `exposure.py`; nothing was changed there.

### 5.6 Pictures of BMW27, and the partition

First hit, 640 x 360, two halves of 64 samples, `small=0.04`; error of the whole image as in 5.1, %, against path tracing of the moved scene (standard error 0.09, 0.08, 0.10, 0.19):

| | at rest | 1 % of its length | 10 % | turned 15 degrees |
| --- | --- | --- | --- | --- |
| control: one arrangement | 1.61 | 1.63 | 1.70 | 2.00 |
| many placements, seed 1 | 1.54 | 1.63 | 1.70 | 1.99 |
| without a generator | 1.57 | 1.66 | 1.73 | 2.01 |

- As in 140A, the picture of BMW27 does not tell the generators apart: their light is 0.10 to 0.13 % of it. The failure and its cure are in the state, seen patch by patch (headlights: 78 % off with 140A's generator, 46 with the control, 5 with many placements, car moved by 1 %).
- It is the first time that BMW27 runs in the pipeline of WL146 to 154. It took 23.0 of the card's 25.8 GB, and only with the source state let go as soon as it is answered and the form factors after the tokens (`pictures.py`, `frugal`, `Frugal`; the images at rest are the same to 1e-9 with and without). One picture's build took
  2.5 to 3.8 s on the 3090 with this memory saving; no frame time is claimed.
- Three attempts at these pictures ran out of memory before that (03:05, 03:08, 03:12).
- Patch partition (`partition.py`): 17,797 patches with the same areas after every move; of 104,544 points on the car, carried along with it, all have the patch that they had after both shifts, all but one after the turn.

The last program on LabServer69 ended at 03:15:21 of its clock (start 00:21:27). Package: `evaluation/140B/`. Not kept elsewhere: the traced light of the placements (38 GB, `light/` on LabServer69), which the seeds make again in about 1.5 hours.
- Two errors of the pictures of BMW27 are the pipeline's, not the generators': the same in all three rows of the table. (1) Small bright specks on the floor, 712 of its 80,233 pixels (more than 15 % of the image's mean above their neighbourhood; path tracing has 45), 0.3 % of the floor's light. They are in L1, the camera's direct
  light with the light through chain surfaces (`delta_chains`), and at the same places in both halves. (2) The red reflection of the car in the floor before it is too weak. Neither was looked into.

### 5.7 Afterwards: the dark bands and the later code (2026-12-29, 05:05 on the PC's clock; nothing was measured here)

- Worklog 154A (local `Canonical_CoFLO`, `3b677cb2` and `8e9d7520`, record `bb943f56`) found what makes the dark bands of LR3 (5.1) and mended it. The test for covered parts did not find closed meshes that stand on a patch, and since WL154 the links between clusters laid their light evenly on all sixteen cells of a patch, on
  covered and shaded ones too. Its numbers, for order n = 2 without a generator: 13.1 -> 7.8 % off path tracing, on the walls 9.7 -> 4.5 %. The whole pictures of 5.1 were not made again.
- The slow test of 5.5 is gone there as well: an update of LR3 258 -> 44 ms by 154A, BMW27 not measured.
- **The numbers of this record hold for `a124b8bb`.** From `3b677cb2` on, a patch of which a closed mesh covers a part has other form factors (`enclosed` in `exposure.cu`; the relation leaves the covered cells out). On such patches the generators of section 5 then read other inputs than they were trained with. What this does to them
  is not measured, neither in LR3 nor in BMW27. That it can matter: section 3, 140A's generator in BMW27, 6.3 -> 57.6 % by the form factors alone, most of it on partly covered patches (5.4).
- The programs of `experiments/coflo140b` that made these numbers stay as they ran. On the later code `fast.py` stops at `KeptFactors(..., wait=True)`, an argument that `c6614ab1` took away, and its way around the slow test (`quick`) has no use any more.

### 5.8 The generators on the code of worklog 155 (2026-12-29, 14:18 to 14:55 on the PC's clock; measured, development, no verdict)

The owner asked what a merge of the present generator would do to the CoFLO of worklog 155. Trial merge outside of the repository: `Canonical_CoFLO` at `25c5a0fe` with the 99 files of 140A and 140B on top; nothing was merged or committed. Machine: the owner's RTX 5080 alone. Scripts and raw numbers: `results/coflo140b/merge155/` (not tracked).

**The code.**

- No file is changed on both sides (99 here, 271 there). All 64 test files pass (57 of Canonical, 7 of 140A). `test_coflo_playground_rooms` and `test_coflo_package` first failed or skipped parts, because the exported copy had no stored results; with these files both pass and skip nothing.
- The merged `coflo/` is the same, file by file, as the code that worklogs 150 to 155 ran: they put the ten files of 140A on top of the committed package. Without them the committed package cannot load the generator of the Dining Room (`GlobalGenerator` does not know `octaves`), nor run `experiments/coflo150/train.py`. A merge changes nothing in the numbers of these worklogs.
- A generator from before 140A (the Playground's for glass) gives the same output before and after the merge, 5e-8 apart (relative L2, CPU, random geometry).
- The final generators of 140A, with `sight`, stop with an error in the fast path (`head_a`: 147 inputs for 179), as in 140A, 10.1.
- `experiments/coflo140b/fast.py` still asks for `KeptFactors(wait=True)` (5.7); nothing else here calls what changed there.

**The weights of this record** (section 5), made on `a124b8bb`. Error of the light S E per patch as in 5.1, %, at `a124b8bb` (repeated on the RTX 5080; the numbers of section 5 come back within 0.1) and at `25c5a0fe`:

| | control: one arrangement | many placements, seed 1 | seed 2 |
| --- | --- | --- | --- |
| LR3 at rest | 1.4 -> 10.1 | 2.2 -> 10.0 | 2.2 -> 10.0 |
| of these, patches that the camera sees (1,116 of 7,052) | 2.0 -> 6.0 | 3.6 -> 5.1 | 3.5 -> 5.5 |
| LR3, sofa 5 cm, the sofa | 8.6 -> 13.2 | 4.2 -> 8.3 | 4.3 -> 9.2 |
| LR3, sofa 40 cm, the sofa | 13.3 -> 16.5 | 3.9 -> 6.6 | 4.0 -> 7.5 |
| LR3, picture 10 cm, the picture | 15.3 -> 26.1 | 6.7 -> 25.0 | 7.8 -> 25.0 |
| BMW27 at rest | 4.8 -> 19.9 | 6.0 -> 28.9 | 5.7 -> 28.5 |
| of these, patches that the camera sees (3,360 of 17,797) | 4.5 -> 20.7 | 5.9 -> 30.6 | 5.1 -> 28.3 |
| BMW27, car 1 % of its length, the car | 46.2 -> 44.5 | 5.1 -> 28.9 | 4.9 -> 28.7 |
| BMW27, car 10 %, the car | 64.9 -> 63.3 | 4.6 -> 28.1 | 4.9 -> 29.2 |
| BMW27, car turned 15 degrees, the car | 57.5 -> 58.3 | 5.0 -> 28.2 | 5.9 -> 29.3 |

- **The weights do not carry over to the later code: they have to be trained again on its inputs.** What changed is the form factors on patches of which a closed mesh covers a part (5.7): 667 patches of LR3 and 1,360 of BMW27 are newly covered; on 9.8 and 10.5 % of all patches the row of F differs by more than 0.02. In LR3 two thirds of the squared error lie on the newly covered patches; in BMW27 97 % lie on 50 patches, mostly
  reflectors of the headlights.
- The cover test finds what it should. Asked with Mitsuba's rays, none of the 814 patches of LR3 that it calls covered over half has free sight on more than half of its rays, one of 1,352 in BMW27. In LR3 they are closed-in places: inside the sofa, behind the picture and the shelves. I had first
  suspected false finds, because some of these patches are among the brighter ones of their surface.
- In LR3 some light does arrive in such places (2.4 % of all traced light on the patches now covered over half), and the relation no longer brings it. The camera sees 19 of these 557 patches, on 0.7 % of its pixels.
- What many placements had brought stays: a move inside the drawn range adds nothing to the error at rest in BMW27 (28 to 29 %; 32 % outside), and c and a are made again on 0.3 % of the car's patches after 1 % of its length (12 to 13 % after 10 %).

**The picture of LR3** (`pictures.py` unchanged, as in 5.1; standard error 0.12 to 0.20), %:

| | at rest | sofa 40 cm |
| --- | --- | --- |
| control: one arrangement | 7.1 -> 5.7 | 7.4 -> 5.3 |
| many placements, seed 1 | 7.0 -> 5.0 | 6.9 -> 4.3 |
| without a generator | 48.7 -> 47.7 | 48.9 -> 47.9 |

- The picture gets better although the generator gets worse: 154A's mend of the light beside things on a wall weighs more there. BMW27 was not drawn (its states do not fit on this card); its generator gives 0.1 % of the light of its picture (5.6).
- Not measured: how good a generator trained on the new inputs is. The traced light of the 1,500 placements does not depend on the relation and can be used again (LabServer69, `light/`, 38 GB); the trainings took 12 to 13 minutes a seed on LR3 and 20 to 23 on BMW27 (RTX 3090).

**Raw data removed on 2026-12-30, by the owner's decision as another session reports it, without a comparison with copies.** LabServer69 `~/rest_coflo140/dev/at154/light`: the traced light of the 1,500 placements of LR3 and BMW27 (`many`), and of BMW27's whole floor (`wide`, worklog 160A). So it can no longer be used again, as is said above; `targets.py` traces it from the same seeds (17 and 55 minutes, RTX 3090). Left: the light of the held placements and of the scenes at rest, the weights, the results. Lists: `results/cleanup_20261230/` on the owner's PC (untracked).
