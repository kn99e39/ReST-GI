# 160 — A Global generator that reads no position (LR3, BMW27, Dining Room, Spaceship)

**Split on the owner's order of 2026-12-30 (about 13:27).** This work was kept in one draft called 140C until then; it was never committed under that name. The sections keep their numbers and their text; code, scripts and folders keep the old number (`experiments/coflo140c`, `results/position_free`).

| record | what | sections of the draft |
| --- | --- | --- |
| [140C](140C_WORKLOG_TRAINING_THE_SPACESHIP_ON_MANY_PLACEMENTS.md) | the present kind of generator on many placements: the Spaceship; the scenes on the repaired cover test | 5.14 |
| [160](160_WORKLOG_A_GLOBAL_GENERATOR_THAT_READS_NO_POSITION.md) | the generator without position: design, trial in four scenes, draft of the confirmatory protocol | 1 to 5.8, 5.10, the second half of 5.12 (`bodyd`), 5.13, 5.15 to 6 |
| [160A](160A_WORKLOG_TRAINING_OVER_THE_WHOLE_FLOOR.md) | training with the distance to the light varied (BMW27) | 5.9, 5.11, the first half of 5.12 |

Status: **development, in progress**. Every number below is of one training (seed 1) and was seen while the design was still changing: none is a confirmatory result.

- Owner's order, 2026-12-29 about 16:12: "해당 의존성을 없애면서도 현재 품질과 성능을 해치지 않는(개선은 되면 좋고) 선에서 해결책을 찾아봐." About 16:25: "학습은 69번 서버에서 진행해줘. 렌더링은 이제 성능도 봐야 하니 5080에서 진행하고."
- Machines: trainings and tests of the light on LabServer69 (RTX 3090 24 GB); pictures and times on the owner's PC (RTX 5080 16 GB, torch at most 75 % of it, alone on the card by the lock of worklog 150A).
- Code: trainings on canonical `dd79ac4f`; pictures and times on `e6f78182` (branch `generator_without_position`), and once on `670e6621`. Trial code `results/position_free/generators.py`, copy in `experiments/coflo140c/`. Raw data: LabServer69 `~/rest_coflo140/dev/free`, `results/position_free/out`.

## 1. The dependence, and what counts as solved

`GlobalGenerator` reads where every patch stands now: position (with ten octaves), normal, tangent. Its factors c, Q, P, a are therefore functions of the arrangement in absolute coordinates. 140B found what follows: outside the placements of its training it fails (BMW27, car moved by half its length: 35 %
off; turned by 180 degrees: 52 %), and inside them up to all factors of a moved object are made again.

Criteria, told to the owner before the first training: (1) no present position in the inputs; (2) inside the trained range the quality is not below that of the present generator; (3) no collapse at moves and turns that no training saw; (4) a frame does not take longer (whole frame on the 5080). All four, on LR3, BMW27
and the Dining Room.

## 2. Candidates that were tried and left

Errors in %, noise-free relative L2 of the flux per patch of S E against packet tracing, as in 140B. *Open*: patches of which more than half is bare.

| candidate | what it reads and does | why it was left |
| --- | --- | --- |
| labelled | the present network, but it reads where a patch stood when the scene was loaded | BMW27, held placements 13.0 against 6.5 |
| local | labelled, directions only in the patch's own frame | LR3 as labelled; not taken further |
| carried | light by the form factors alone, 16 channels a patch | LR3 stalled at 7 to 8 against 2.4 |
| joined, relayed | light by the form factors and one common latent for all patches, with labels | LR3, sofa turned by 30 degrees: 22.6 against 13.1; the common latent keeps giving light to patches that the turn has closed; 47 against 22 ms in BMW27 (3090) |
| alone6 | light by the form factors, one number a colour and patch, patches more than half covered left out | patches of the headlights that the camera sees are among those: 27.7 against 4.4 |
| relay | as alone6, but the light a patch receives is multiplied by a learned function of its bare share; only patches with less than 2 % bare are left out | see 3 |

## 3. The relay

The light goes from patch to patch by the relation's form factors, six hops. Learned: what comes back of the sources' light (`first`: material, direction in the patch's frame), of light from other patches (`again`: material), how arriving light lies on a patch (`lay`) and a factor for what the relation misses
(`gain`), both from what the patch carries with it (label, area, response), the gain also from its bare share. No factor is ever made again after an edit.

**LR3** (light, moved object, open patches): inside the trained range 4.1 on average against 5.9 for the present generator, outside 6.0 against 8.1. Pictures on the 5080, 128 samples a pixel, error in blocks of 8 x 8 pixels against path tracing (standard error 0.13 to 0.18; on the object 0.2 to 0.5):

| placement | whole picture: present / relay | moved object's pixels: present / relay |
| --- | --- | --- |
| at rest | 4.48 / 4.62 | - |
| sofa 40 cm | 3.88 / 3.66 | 4.77 / 4.50 |
| sofa turned 30 degrees, outside | 4.51 / 4.35 | 5.36 / 4.97 |
| sofa 90 cm, outside | 4.43 / 4.18 | 6.83 / 6.58 |
| table turned 30 degrees | 4.49 / 4.62 | 4.41 / 4.39 |
| table 50 cm | 4.53 / 4.61 | 5.27 / 5.13 |

Over all patches of LR3 the relay is 7.7 % off at rest and the present generator 2.5: patches of which less than 2 % is bare are given no light. Neither the camera nor another patch sees them; the light traced on them is 7 % of the norm. On the patches that the camera sees: 3.9 and 3.7.

Frame with the sofa moving, 4 samples: 63.1 / 62.2 ms. On the form factors of `670e6621` (worklog 154B), not trained again: at rest 4.51 / 4.73, sofa 40 cm 3.90 / 3.88, table 50 cm 4.56 / 4.73.

**BMW27** (light, all patches; at rest, car moved by 1 %, 10 %, turned by 15 degrees | outside: 25 %, 50 %, turned by 60, 180 degrees):

| | rest | 1 % | 10 % | 15 deg | 25 % | 50 % | 60 deg | 180 deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| present | 4.8 | 4.5 | **4.7** | **5.4** | 11.2 | 35.2 | 48.0 | 51.9 |
| relay | 4.7 | 4.4 | **6.5** | **7.0** | 11.2 | 15.0 | 19.1 | 7.6 |

So criterion 2 is **not** met: inside the range, with the car moved, the relay is behind. 88 % of its squared error there lies in 100 of the 17,797 patches, the chrome inside the headlights, where it matters from which direction light came; a form factor does not know that. The present generator has learned these
values place by place.

A control in the generator's place that composes the Global state order by order with the renderer's own S and C (no learning) was tried as an upper bound for LR3 and is of no use as one: 9 % of the light is missing in its pictures (error 11.2 at rest). It is not used.

## 4. A defect of the relay, and its cure

With sixty hops in place of six the relayed light of LR3 does not settle: it grows by 1.39 to 1.45 a hop (weights trained with 6 hops) and 1.10 to 1.13 (12 hops), between two patches of the sofa's cushions that face each other. `again` had no upper bound; for some materials it gave back up to 27 times the light that
came. Few hops had hidden it.

- **Bound.** Of the light that arrives on a patch no more than 98 % may reach other patches in the next hop: `again` is held to 0.98 over the patch's column sum of the relation. The light then gets less from hop to hop in every arrangement, whatever has been learned (the same weights: 0.84 to 0.87 a hop). A stricter
  form, `again` itself below one, was stopped after 2,000 steps: 4.3 against 3.5 on open patches of LR3. The relation loses a part of the light on its way (median of the column sums 0.71), and that form cannot make up for it.
- **Tail.** The hops after the last one are summed as a geometric series. Before any training, distance from eighty hops: 6 hops 15.7 %, with the tail 1.5; 4 hops with the tail 3.8; 12 hops without 3.0.

## 5. Bodies: learned factors within, the relation between

How a rigid body passes light on within itself does not change when it moves. So the low-rank factors c, Q, P, a come back, but the latent is summed over the patches of one rigid body alone (what stands is a body too), and they read only what a patch carries with it and directions in its own frame. Light goes from one
body to another by the bounded relay alone (4 hops and the tail). `RelayBody`, trial name `body`.

Checked before training (LR3): the sofa turned by 30 degrees changes the tokens and the factors' inputs by exactly 0; light of one body alone gives other bodies' latents exactly 0; the runtime of `experiments/coflo140c/run.py` and the form that is trained differ by 4e-6. Time on the 5080, untrained weights (time does
not depend on them), sofa moving, 1 / 4 samples: present 60.8 / 62.2 ms, body 61.1 / 62.3; table turning 60.4 / 61.7 and 60.5 / 61.6; the generator's stage 4.9 and 4.6 ms; memory of torch 6.8 and 7.0 GB; factors made again 152 of 914 and 0.

### 5.1 Results of `body` (seed 1)

Light, held placements, %: LR3 patches that the camera sees 2.7 (present 3.5, relay 3.5), all light per patch and place 3.87 (present 5.79, relay 5.35; four placements). BMW27 all patches 7.5 (present 6.5, relay 7.8).

LR3 tests: seen patches at rest 3.2 (present 3.7, relay 3.9); moved object, open patches, mean inside the range 4.8 (5.9, 4.1), outside 6.8 (8.1, 6.0). **Worse than the present generator on the sofa when it is moved:** 40 cm 4.7 against 3.7, 90 cm (outside) 11.7 against 6.1.

BMW27 tests, all patches (rest, 1 %, 10 %, 15 degrees | outside 25 %, 50 %, 60, 180 degrees): 4.6, 4.0, **6.7**, **6.3** | 11.6, 15.1, 23.8, 6.7; the present generator 4.8, 4.5, 4.7, 5.4 | 11.2, 35.2, 48.0, 51.9. The bodies did not cure the headlights.

Pictures of LR3 (5080), the same samples for all, squared error against that of the present generator with 95 % intervals of a paired bootstrap over blocks (`paired.py`):

| placement | relay | body |
| --- | --- | --- |
| at rest | +5.1 % (-1.2 .. +10.4) | **+10.2 % (+5.4 .. +15.3)** |
| table turned 30 degrees | +4.9 (-1.3 .. +10.1) | **+9.6 (+4.9 .. +14.7)** |
| table 50 cm | +2.4 (-3.9 .. +7.7) | **+7.6 (+3.1 .. +12.7)** |
| sofa 40 cm | -9.8 (-16.6 .. -4.4) | -0.8 (-5.1 .. +4.7) |
| sofa turned 30 degrees, outside | -6.9 (-12.2 .. -1.8) | -0.1 (-4.2 .. +4.1) |
| sofa 90 cm, outside | -10.7 (-16.2 .. -6.5) | -0.4 (-4.2 .. +4.6) |

So in pictures `body` is behind the present generator where the sofa stands at its place (4.57 -> 4.80 % at rest), although its light per patch is nearer to the truth. The error map shows where: the wall beside the sofa and the floor below its front are about 12 % too dark. How light lies on a patch (`lay`, a) is learned
from the label alone, a mean over the placements of the training; that the sofa hides a half of a patch now does not come in. Without any learned light the picture is 47.7 % off and holds 51 % of the light: LR3's pictures do tell generators apart.

BMW27's pictures do not: two generators whose light differs by several percent give pictures that differ by 0.02 %. It is judged by its light. (Four pictures of the relay in BMW27 were made with wrong labels, normals and tangents of `PatchGeometry`'s constructor in place of the renderer's `patch_frames`, and were
thrown away.)

### 5.2 Places that follow the event before (`follow`)

The coupling has just laid the light of the second event on the patches when the learned state is added. Its share on each of 4 x 4 places of a patch, to a learned power, moves the learned light between the places; the sum over a patch stays. 0.3 ms a frame. Put on trained generators afterwards it brings little (relay 5.35 -> 5.16
at power 0.5, body 3.87 -> 3.96): their mean shadows are in them already. **Trained with it (`bodyf`) the pictures get worse:** at rest 4.57 -> 6.13 % (present generator to `bodyf`, paired), light per patch as without it. The wall above the sofa is given all of its light on the part that is seen; light of many
bounces does reach the gap behind the sofa, that of the second event hardly does. Dropped.

### 5.3 What holds the headlights back

- **A test that could not tell.** Within a direction bin the light of a lamp comes from one direction; the present generator could learn it from the position, the new one could not. But functions of the mean direction inside the bin (from the source state's first moments), up to fourth order, do not help a fit: 13.9 -> 14.1 to
  14.4 % (against light traced once, noise included). At first I took this for a refutation. It is none: of these 14 % nearly all is the noise of the tracing (next point), and a plain fit can guess the car's place from the moments anyway.
- **What the inputs hold.** Fits for the 523 patches of the headlights, tested on the eight held placements, free of the tracing's noise: a plain linear map from the source moments in the patches' own frames, no position, 5.8 / 4.9 / **4.3 %** with 200 / 400 / 800 training placements; a kernel on the car's place and turn 3.2 %
  (800); the present generator 5.7, relayed 7.2, relay 7.4, body 7.5.

So a map that reads no position can be better than the present generator, as the reason for the bodies says (section 5), and the trained networks do not get there. One small network has to make the factors of 17,797 patches from their labels; the light in the headlights is a matter of a hundred of them. Hence `bodye`: every patch
has a learned vector of its own (128 numbers, added to its token), and rank 64 in place of 24. That is possible because the factors belong to the patches and not to places. Training started 22:14 of the server's clock.

### 5.4 Vectors for every patch (`bodye`), gains that follow the view (`bodys`)

`bodye` (128 numbers a patch, rank 64), BMW27, all patches, held placements 6.9 % (present 6.5, body 7.5). Tests (rest, 1 %, 10 %, 15 degrees | outside): **3.2, 3.0**, 6.5, 5.8 | 12.4, 15.9, 20.1, 6.6; present 4.8, 4.5, 4.7, 5.4 | 11.2, 35.2, 48.0, 51.9. At 10 % all four generators without position (relayed 6.0, relay, body,
bodye) stop near 6.5: something is missing in what they read.

`bodys`: `bodye`, and the two gains of a patch also follow how much of its view every body fills now (row sums of the form factors, body by body) and how much is open. LR3, light: seen patches, mean of the 17 tests, 2.95 (present 3.79, relay 3.84); moved object inside the range 3.7 (5.9, 4.1), outside 5.4 (8.1, 6.0); still
behind on the moved sofa, 4.6 against 3.7 at 40 cm and 11.7 against 6.1 at 90 cm. Pictures: with the sofa at its place still behind (at rest 4.57 -> 4.92 %, squared error +15.6 %, 95 %: +9.1 .. +22.5), with the sofa moved no difference. Frame with the sofa moving, 4 samples, 65.4 and 65.5 ms.

### 5.5 Why the wall is too dark while the sofa stands at its place

The light on the wall patches around the sofa is 3 to 8 % too low in sum; it is not how it lies on them (5.1 supposed that, wrongly). It jumps: with the sofa 5 cm further the same generators give 7 % more, the traced light 1 % less. Looked for with `jump.py`:

- **Not** because covered patches send nothing, as I supposed next: with all of them sending, the jump stays (they receive nothing either).
- With the sofa 5 cm off the wall the relay gives the wall 8 to 10 % too much: the wall patch and the back of the sofa hand light to and fro as if the narrow dark gap between them were as bright as the whole patch is on average. The learned gain takes that off. When the sofa touches, its back is covered, the exchange
  is gone, and the gain takes off too much.
- What tells the two apart is the view counted by the bare parts of what fills it: 0.21 of the wall's view is bare sofa while it touches, 0.38 at 5 cm. The view as `bodys` counts it is 0.377 and 0.378. Hence `by_bare`.

### 5.6 The direction within a bin: at every build (`sharp`), or in the table (`hats`)

`sharp`: c and `first` are read at the mean direction of the light in its bin, from the first moments of the source state; a small network runs for every lit bin of every patch at every build. In the Dining Room, where the sky lights many bins, a frame of 4 samples gets 1.6 ms longer than now (17.7 -> 19.3 ms), so it fails
criterion 4 as it is. `hats`: the kept table c has five weights per bin (flux, and first moments of the two coordinates on the patch and the two in the bin), and all five were positive: light could count more towards the one end of a bin and never less. Nine positive numbers, one for the flux and one for each end of the four
coordinates, make a table of five that can fall as well. No cost at a build, linear in the light as before.

Times of a frame in the Dining Room on the 5080 (`dining_frame.py`: the moving room of worklog 152, untrained weights), 1 / 4 samples: present 16.4 / 17.7 ms, `bodys` 15.2 / 17.0, `sharp` 17.9 / 19.3; the generator's stage 2.5, 1.85, 4.0; factors made again 230 of 4,055, 0, 0. With the weights of worklog 150 the script gives
31.7 dB at 4 samples without the Reconstructor (worklog 156A: 31.5).

Running since 23:05 of the server's clock: the Dining Room (present, `bodys`), then BMW27 and LR3 with `by_bare` and `hats` (`bodyh`), then BMW27 with `sharp` (`bodyq`).

### 5.7 The Dining Room, `bodyh`, `bodyq`, `bodyp` (seed 1 each)

- **Dining Room**, `bodys` against the present generator trained on the same placements, eight held placements: light per patch 7.7 against 6.6 %, per direction bin 8.4 / 8.6, per place 10.3 / 11.5. Pictures (frames 0, 16, 32, 8,192 samples of reference, without noise): 40.17 and 40.16 dB; 4 samples without the Reconstructor 31.73 and
  31.73. Frame, 4 samples, everything moving: **16.6 against 17.4 ms**; factors made again 0 against 289. Without any learned light the pictures have 39.44 dB and lack 1.1 % of the light: this scene tells generators apart by 0.7 dB at most.
- **The present generator as it runs.** All numbers of it above are with every factor made anew. In a frame they are kept (tolerance 0.1), and that costs light: BMW27, held placements, 7.08 % (6.51 anew; 6,316 patches made again), at 10 % of the car's length 7.5 (4.7 anew). LR3 2.34 (2.39). `kept_test.py`.
- **BMW27**, held placements, all patches: `bodye` 6.92, `bodyh` 7.06, `bodyq` 6.90. So neither `hats` nor `sharp` helps, and the supposition of 5.3 and 5.6, that the direction within a bin is what is missing, is refuted by trainings with little noise in the comparison. Against the present generator as it runs the new ones are level on
  average, better on six of eight placements and behind on two; the worst (10.8 against 6.2 %) stands at the edge of the trained range, its light too high in the chrome of the headlights by 12 %.
- **LR3**, seen patches at the held placements: `bodyh` 2.55, `bodyp` (`spots`: the view also says on which of 4 x 4 places the light lies) 2.51, present 3.54. Pictures at rest: 4.94 and 4.91 % against 4.57; with the sofa moved no difference. Neither `by_bare` nor `spots` mends the wall beside the sofa.

### 5.8 The wall beside the sofa: four suppositions, one of them right

LR3 at rest. The light traced on the wall patches there is even over each patch (64 records, noise 0.6 % per place), and the learned light on them is only 5 % low, while the picture is 10 % too dark.

1. The light lies wrongly on the patches: no (it is even; 5.7, `spots`).
2. The form factors of the training differ from those of the renderer: no, the same numbers to the digit (`inputs_check.py`).
3. **Covered patches.** I gave patches of which less than 2 % is bare no light and left them out of the training, "since neither the camera nor another patch sees them" (section 3). That is wrong: the camera reads the learned light after one more bounce, and the wall sees the covered back of the sofa through the form factors and the
   coupling. Split by senders (`gather.py`), 15 % of the learned light that should arrive on the darkest wall patch is missing, all of it from five covered patches of the sofa. Given the present generator's light, these patches mend the place: wall 0.90 -> 0.98 of the traced light, floor below the sofa 0.96 -> 1.03.
4. I had first thrown 3 away, since the error of the whole picture did not get better (4.91 -> 4.97 %). It does not because the wall just above the sofa, which is 11 to 13 % too bright with the present generator already, is 17 to 21 % too bright with the new one, and gets brighter still. Why the new one adds 5 to 8 % there is open.

Next: `bodyc`, the same design with the covered patches trained as all others (`whole`).

### 5.10 Covered patches with their light (`bodyc`), LR3

`whole`: covered patches are trained and lit as all others. Held placements, seed 1: all patches **2.00 %** (present 2.39, `bodyp` 5.26), seen patches 2.52 (3.54, 2.51), moved object inside the range 3.7 (5.9), outside 5.5 (8.1); on the moved sofa still behind (40 cm 4.7 against 3.7, 90 cm 11.8 against 6.1). Frame with the sofa
moving, 4 samples, 63.5 against 63.4 ms.

The places of 5.8, picture over path tracing: wall left of the sofa 0.99 to 1.02 (`bodyp` 0.90 to 0.95, present 0.98 to 0.99); floor below the sofa 1.02 (0.96, 1.04); **wall just above the sofa 1.11 to 1.18 (1.10 to 1.19, 1.08 to 1.13).** Whole picture at rest 4.84 % against 4.57 (squared error +11.8 %, 95 %: +6.0 .. +18.6);
with the sofa moved no difference.

- *Is the present generator only better by an error that cancels the renderer's?* No. With the light of either generator brought to the traced sum on every patch (`ratios.py`, `Scaled`) both pictures are 4.53 and 4.54 % off. That is the floor of this renderer here; the present generator (4.48 in this run) stands on it, `bodyc`
  (4.76) does not.
- *Where the rest comes from* (`gather2.py`): what arrives too much at that wall, 4.4 %, comes from four patches of the sofa's back that are 19 to 21 % bare: they have 1.21 to 1.39 times their traced light. The gain by the bare share has nine marks, and a sofa that just touches the wall is rare in the training, so the marks in
  between are hardly taught. Next: three marks (`bodyd`).

### 5.12, second half: three marks

`bodyd` (LR3, three marks of the bare share in place of nine): **worse.** The four patches of the sofa's back get 2.7 to 3.5 times their traced light (`bodyc` 1.21 to 1.39, present 1.00 to 1.03), the partly covered patches together are 59.6 % off (11.1, 6.5). The mark at 0 belongs to patches that are covered altogether, whose
light nearly nobody sees and whose gain is therefore free; with three marks the patches that are up to half covered take a part of it. Next (`bodyg`): covered patches have a gain of their own (`apart`), the others three marks.

### 5.13 `bodyg`, and what was wrong at the sofa's back all along

`bodyg` (covered patches with a gain of their own, the others three marks): the four patches of the sofa's back get 1.52 to 1.88 times their traced light (`bodyc` 1.21 to 1.39). Worse again. Neither has a cause in the number of marks:

- **The traced light of these patches does not depend on the bare share** (`touch.py`): .16 with the sofa 45 cm before the wall, .14 where it was loaded, .11 pushed 10 cm further; the bare share goes from 1 to 0 between 2 cm before and 2 cm behind the loaded place. `touch2.py`: with 80 % counted as covered the light lies evenly on all of
  the patch.
- **They are not covered** (`arrivals.py`, packets followed back): the wall is 23 cm away, and the light comes from it.
- The renderer's cover test (`coflo/transport/exposure.cu`) has a rule for things that stand on a surface without a gap: a point is covered when everything met along the normal and in sixteen directions around it, within twice the size of the patch, is met from within. It assumes that a room's walls are further away than that. The
  patch is .22 m wide, the wall .235 m away. In LR3 the sofa's back before the wall (36 patches), its underside 12 cm above the floor (40) and the picture before the wall (25) are counted so (`enclosed.py`).

What follows from it: the state's flux is laid on the bare fifth and divided by its share, a strip five times too bright just below the wall that every generator had too bright (5.8, 5.10). My four suppositions of 5.8 and the designs `bodyc`, `bodyd`, `bodyg` treated the consequences: the gains by the bare share were asked to undo an
input that was wrong. The present generator hides it better, since it knows the place.

Test (LabServer69, a copy of 7aa8f57f, the rule within half a patch size and nothing else changed; weights as trained before; picture at rest, 2 x 64 samples, standard error .17 to .20):

| | present | `bodyc` | `bodyh` |
| --- | --- | --- | --- |
| rule as it is | 4.50 | 4.70 | 4.81 |
| rule narrowed | **3.98** | **3.93** | **3.92** |
| wall above the sofa, picture over path tracing, as it is | 1.05 .. 1.13 | 1.05 .. 1.18 | 1.02 .. 1.19 |
| the same, narrowed | 1.01 .. 1.02 | .975 .. .98 | .975 .. .98 |

So 5.10's "floor of this renderer" of 4.53 % was this defect. The file belongs to the other session, which has the finding (2026-12-30 04:46); half a patch size is a length again and only a test of the cause. 

The other session confirmed the defect (worklog 154A's) and repaired it on a branch (`wl158b_what_covers_a_thing`, db8bd77c, not merged; the owner has not been asked yet): a closed mesh covers only what lies in its box, and nothing of a surface whose box lies in it altogether. Against that rule my trial value took away too much, the cover
inside of things as well (385 patches of LR3 differ by more than .05 of their bare share; the old rule 100 to 152). The trainings on my trial value (`fixplain`, `fixc`) were stopped after 7 minutes and are not used; both generators are trained again on the repaired rule (`ruleplain`, `rulec`, chain26b), since the bare share and the form
factors are inputs. These are trials: no final weights before the repair is in the canonical code.

### 5.15 LR3 on the repaired cover test

Both generators trained again (`ruleplain`, `rulec`; seed 1; the design is that of `bodyc`: a vector of its own for every patch, rank 64 within the bodies, gains that follow the view by bare parts, light that never grows on its way, covered patches trained and lit). A trial on a branch that is not merged.

| | present kind | without position |
| --- | --- | --- |
| reads the present place or pose of a patch | yes | no |
| light at the 8 held placements, all patches | 2.10 % | **1.74 %** |
| the same, patches that the camera sees | 3.12 | **2.60** |
| the same, patches of the moved objects | 4.7 | 4.6 |
| picture at rest (standard error .17 to .20) | 4.19 | 4.25 (squared error +1.0 %, 95 %: -2.9 .. +6.1, on LabServer69) |
| sofa 40 cm / table 50 cm / table turned 30 degrees | 3.95 / 4.22 / 4.20 | 3.93 / 4.25 / 4.24 |
| outside the range: sofa 90 cm / sofa turned 30 degrees | 4.35 / 4.50 | 4.41 / 4.49 |
| wall above the sofa, picture over path tracing | .99 to 1.00 | .98 |
| frame, 4 samples, sofa moving (three runs by turns) | 62.0, 62.7, 62.4 ms | 62.7, 62.0, 62.9 ms |
| frame, 4 samples, table turning | 62.2, 62.2, 62.4 | 62.5, 62.7, 62.6 |
| patches whose factors are made again a frame | 104 and 19 | 0 |

RTX 5080, code 422d9d56 with `experiments/coflo140c`, 2 x 64 samples. In all six arrangements the pictures are level; the frame is level with the sofa moving and .3 ms longer (.5 %) with the table turning.

Where the new design is behind, in the light on patches, not in the pictures: the sofa moved by 40 cm (5.6 against 3.7 %), by 90 cm, outside of the range (12.6 against 5.5), the picture on the wall moved by 10 cm (7.5 against 6.1). It is ahead for the table (.7 to 1.3 against 3.0 to 4.2), the plant (2.0 against 11.8, outside of the
range 3.3 against 14.0) and the turned sofa outside of the range (7.7 against 9.2).

The runtime and the trained form agree to 1.1e-4 of the added state (largest 6.8e-4 of the largest value); earlier variants agreed to about 5e-6. Why this one less is open; it is far below what a picture shows.

### 5.16 Two surfaces in one place in LR3

With the sofa moved by 40 and 90 cm (`where.py`) both generators are wrong on the same patches by the same amount: WhitePaint_0001 676 (.040 and .044 in place of .096), Walls 5740 and 5738 (+15 to +25 %). A quarter of the present kind's squared error lies on ten such patches. The cause is the scene: these faces of the Walls and of
WhitePaint_0001 lie at z = 0 exactly and overlap (`coplanar.py`). Which of the two a ray meets is a tie, and the traced light has two values: over 375 training placements patch 676 has 25 to 35 or 90 to 100 (in 1e-3, 58 times the high one), and what it gains, +64, three wall patches behind it lose (-32, -17, -15; `who676c.py`). No
generator can learn that from its inputs, and the pictures show it with every generator (5.15's rest of the error on WhitePaint_0001 and the Walls). The scene was not changed.

What is the new design's own: the moved sofa is 5 % too bright as a whole at 40 cm and 12 % at 90 cm (present kind -1, -2 %), most of it on a few patches (982, 985, 1060).

### 5.17 The Dining Room on the repaired cover test

The repaired rule changes the bare share of 52 of the 4,055 patches here (form factors 9.9 % off), so both generators were trained again (`ruleplain_1`, `rulec_1`, seed 1, the settled design). RTX 5080, code 422d9d56; frames 0, 16 and 32 of the moving scene.

| | present kind | without position | no learned light |
| --- | --- | --- | --- |
| light at 8 placements not trained on: per patch / direction bin / place, % | 6.6 / 8.7 / 11.6 | 7.3 / 8.1 / 9.9 | |
| picture as it is, 4 samples: mean of three frames | 31.41 dB, .00975, SSIM .9519 | 31.42 dB, .00973, .9521 | |
| picture as shown by default, through the Reconstructor (its network was trained with the present kind) | 39.51 dB, .00554, .9820 | **39.53 dB, .00552, .9821** | |
| picture without noise, error in blocks of 8 x 8, frames 0 / 16 / 32, % | 4.66 / 6.05 / 4.95 | 4.65 / 6.03 / 4.93 | 5.12 / 6.67 / 5.39 |
| frame, 4 samples, as it is, two runs by turns | 18.21, 18.13 ms | **17.42, 17.55 ms** | |
| generator's stage | 2.6 ms | 1.9 ms | |
| patches whose factors are made again a frame | 283 to 285 | 0 | |

The generator is worth little in this scene's pictures (no learned light at all: 1.4 % of the light and half a point of block error), so this says that the new design costs nothing here, not that it is better.

### 5.18 The Spaceship, first look

RTX 5080, code 422d9d56, partition of 4,551 patches, canopy in the transport, WL158's motion; `rulec` of the Spaceship, trained on the traced light of 5.14's placements (6,000 steps, seed 1). Mean of frames 0, 16 and 32 against 32,768 path-traced samples.

| | no learned light | without position | present kind |
| --- | --- | --- | --- |
| light at 16 placements not trained on, per patch: surfaces that the camera reads / chain surfaces / canopy / stand, % | | 13.6 / 12.4 / 7.9 / 44.1 | 11.8 / 15.3 / 6.2 / 18.9 |
| picture without noise | 42.95 dB | 43.31 dB | 43.30 dB |
| of it through the canopy | 33.56 dB, light 98.0 % | 34.21 dB, 99.2 % | 34.20 dB, 99.2 % |
| the rest | 45.29 dB | 45.43 dB | 45.43 dB |
| frame, 4 samples (two runs by turns, a renderer of its own for each) | 23.0 ms | **36.1, 35.9 ms** | 37.2, 36.9 ms |
| the generator's stage | | 3.9 ms | 4.5 ms |
| patches whose factors are made again a frame | | 0 | 88 |

Pictures level, frame 1 ms shorter. In the light on patches the present kind is ahead on the read surfaces, the canopy and most of all the stand: there the place of the ship says on which patch the light comes down, which the form factors of patches of 5 x 5 do not. A renderer that is given another generator in this scene shows NaN from
then on (not looked into; every measurement above has a renderer of its own).

The stand's 44 % lie on the one to three patches of 5 x 5 below the ship (`spots.py`): about 195 of 1,370 units of the light of the third and later events come down there by way of the ship's mirrors, and go over to the next patch as the ship moves. The pictures do not show it (rest of the picture: better than without).

### 5.19 BMW27 on the repaired cover test

The repaired rule changes the bare share of up to 797 of the 17,797 patches, so both generators were trained again on the former range (`ruleplain_1`, `rulec_1`, seed 1). Light of all patches in % (`tests.py`; the present kind as it runs, factors kept at tolerance .1):

| | present kind | without position |
| --- | --- | --- |
| 8 held placements, all factors made anew | 6.7 | 7.2 |
| at rest / car by 1 % / 10 % of its length / turned 15 degrees | 5.4 / 4.6 / 4.7 / 5.8 | 4.4 / 3.9 / 6.8 / 6.2 |
| outside: car by 25 % / 50 % / turned 60 / 180 degrees | 10.4 / 33.8 / 48.0 / 51.9 | 12.9 / **16.2 / 21.5 / 7.0** |
| picture at rest / 1 % / 10 % / 15 degrees (RTX 5080, price 4e-4, standard error .13 to .17) | 3.26 / 3.27 / 3.47 / 3.22 | 3.26 / 3.27 / 3.47 / 3.22 |
| the same without any learned light | 3.25 / 3.26 / 3.47 / 3.21 | |

In this scene the pictures cannot tell generators apart (learned light: .1 % of the picture's light); the light on the patches does, and outside of the range it is the present kind that collapses.

**Frame times** (LabServer69, RTX 3090, 4 samples, two runs by turns; on the RTX 5080 the present kind's kept factors do not fit beside the states). By default (price 4e-5) 626 and 629 ms against 627 and 627 with the car moving, 626 and 629 against 629 and 631 with the car turning; of these 395 ms are the source state. With states of price 4e-4 the
generator shows: 120.9, 121.3 ms against 119.3, 120.0 with the car moving, **1.2 % longer**. What it costs there is reading the form factors (1.3 GB) once for every product with them. The product for the view of the bodies now goes along in the first hop's (`Bodies.incident`, `Runs.relay(beside=)`), which changes no result (the
agreement with the trained form in LR3 is 1.0e-4 as before): **119.0, 119.6 ms against 119.1, 119.7** with the car moving, **119.9, 120.1 against 121.4, 121.7** with the car turning. The times of 5.15, 5.17 and 5.18 were taken
before this change. LR3 after it, on LabServer69 (RTX 3090): 83.3, 84.7 ms against 85.6, 85.8 with the sofa moving, 84.3, 84.4 against 85.0, 85.1 with the table turning.

### 5.20 Where the trial stands (2026-12-30, 07:55)

On the repaired cover test, one seed, in LR3, BMW27 and the Dining Room: no present position in the inputs; pictures level in all arrangements in and outside of the range; outside of the range the light holds where the present kind's collapses (BMW27); frames as long or shorter. The Spaceship agrees. This is development, not the
confirmatory result of section 6: that needs the repair in the canonical code, three seeds and the frozen protocol.
Behind the present kind, in the light on patches: the moved sofa of LR3 (5.6 against 3.7 %), the car of BMW27 by 10 % of its length (6.8 against 4.7), the stand of the Spaceship (44 against 19).

## 6. Protocol of the confirmatory runs: DRAFT, not frozen

Written 2026-12-30 at 06:49, before the trainings of BMW27 on the repaired rule and of the present kind in the Spaceship had ended. It is frozen when the repair of the cover test is in the canonical code; the commit is filled in then, and nothing else is changed without an amendment.

- **Question.** Does the Global generator without position (`relay_body`, settings `own_of`, `RHO` 64, `sees`, `by_bare`, `bounded` "flow", `whole`; 4 hops with the closed tail) take the place of the present kind without loss?
- **Scenes.** LR3, BMW27 (former range), the Dining Room decide. The Spaceship is reported beside them.
- **Arms.** Present kind and the kind without position, each trained on the same records with the same settings: LR3 and BMW27 1,500 placements, 4 steps a record; the Dining Room 750 placements, 8 steps a record; 6,000 steps. Seeds 1, 2, 3 of the weights and of the order of the records, all from new on the frozen commit; the weights of section 5 are
  not used.
- **Pictures.** RTX 5080, renderer as it is by default but `reconstructor=None`, 2 x 64 samples, squared error in blocks of 8 x 8 pixels free of noise, against the path-traced references that exist. In the range: at rest and the moved arrangements of the tests (LR3: sofa 40 cm, table 50 cm, table turned 30 degrees; BMW27: car by 1 and 10 % of
  its length, turned 15 degrees; the Dining Room: frames 0, 16, 32). Outside: LR3 sofa 90 cm, sofa turned 30 degrees.
- **Decisions, each for every scene.**
  1. *No position:* the generated light does not change by one bit when the present positions, frames and bin directions in its inputs are replaced by random ones, with form factors, bare shares, open shares and moments held.
  2. *Quality in the range:* the squared picture error over the present kind's, pooled over arrangements and seeds, has a 95 % upper bound of at most 1.05 (bootstrap over blocks and seeds).
  3. *Outside of the range:* the same for the outside arrangements of LR3, at most 1.05. Collapse is an error of the light on the moved object above three times its value in the range.
  4. *Time:* median frame at 4 samples, five runs of each by turns, at most 1.01 times the present kind's.
- **Reported, not decisive.** Light per patch at placements not trained on (all, seen, moved objects); the picture through the Reconstructor; the whole floor of BMW27; factors made again; the runtime against the trained form; the coincident faces of LR3 (5.16) with and without.
- **Verdict.** SUPPORTED when all four hold in all three scenes; otherwise the failing ones are named. A bound that is not reached for lack of precision is reported as PRECISION_LIMITED, not as passed. No threshold is moved afterwards.

## 7. State of the decision (2026-12-30, 13:30)

The owner was asked at 07:56 whether light may go from body to body by the form factors (learned: what a patch gives back, how the light lies on it and how strong it is, and the passing on within a body), since `Architecture.md` forbids "replacing the required learned transport with explicit physical GI". The owner, about 13:18: "form
factor 관련해선 좀 더 생각을 해봐야 할 것 같아." So the protocol of section 6 is not frozen and no confirmatory run is started.

Set against the manuscript (d03b7e2) for the owner: the learned part of the higher orders gets smaller (the Method section says that the form factor of the generator does not take the place of the coupling); between bodies the light of these orders is one number a patch and colour, without its direction (part of C1); of C3 nothing learned
is left to be renewed, which saves 0 to 2 ms a frame; new is that the light holds outside of the trained placements. How much the learned parts give on the repaired cover test has not been measured (without any learning BMW27 was 53 % off on the old one).

**Addendum, 2026-12-30, 15:15.** The control of section 3 that composes the Global state order by order (error 11.2 at rest, 9 % of the light missing) was wrong: it wrote over a source state of which the renderer keeps parts. With the package's `explicit_total` LR3 is 6.4 % off at rest and has 98 % of the light (141B, sections 3 and 4).

**Correction, 2026-12-30, 17:40: the Dining Room's trainings of this worklog had wrong answers.** `teach.taught` (`experiments/coflo150/teach.py`) composes the orders over one incident state. Since the package marks the patches that the sources leave without light (`unlit`, after worklog 150), the mark of the source state stayed on that state, and from the third order on these patches sent nothing. Frame 16, light of the orders 3 to 6: 14.9, 3.7, 1.0, 0.3 in place of 19.9, 6.8, 2.5, 1.0; the answers S E* held 19.9 to 21.3 where 30.1 is right.

- **Concerned:** every training of the Dining Room here (sections 5.6, 5.7, 5.17: the present kind and those without position alike). Seen in the renderer: the learned light of `ruleplain_1` is a third too low, all light 3.2 % (that of worklog 150's weights 0.0 %).
- **Not concerned:** LR3, BMW27 and the Spaceship, whose light is traced; frame times; the composed controls (`explicit_total` takes a new state for every order).
- **What is left of the comparison in the Dining Room** (39.51 against 39.53 dB; light per patch 6.6 against 7.7 %): both kinds learned the same wrong answers, so it says that they learn equally well, not how good either is there. Not trained again for the kind without position.
- Mended for the trainings that follow by clearing the mark after every coupling; the answer then equals the sum of separately composed orders to 0.00 % a patch. Found while the partition of worklog 141B was judged.
