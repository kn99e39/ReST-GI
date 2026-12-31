# 140E — Generators for the three Spaceship scenes of the comparison

Follow-up of [140C](140C_WORKLOG_TRAINING_THE_SPACESHIP_ON_MANY_PLACEMENTS.md), on the partition of [141B](141B_WORKLOG_PATCH_BORDERS_THAT_DO_NOT_FOLLOW_MESH_EDGES.md). Begun 2026-12-30, 20:55, ended 2026-12-31, 12:35. Status: weights of all three scenes for the ship in motion made; they hold.

- **Authority.** The owner chose three scenes with more and more indirect light for the comparison with NRC (to the session of WL158E, about 17:27), gave their trainings to this session (about 17:43, "그렇게 해주렴"), and the order of work (about 18:01): where only quality without motion is judged, train on one placement first, quickly; when that holds, on many placements, and let things move.
- **Scenes.** *original* `datasets/Spaceship`; *pillars* and *floor* `datasets/SpaceshipPillars` (a ring of 16 coloured pillars; the same with floor and backdrop of reflectance .5). Of the light in the picture 1.4, 12.2 and 17.9 % was scattered twice and more.
- **Carriers** cut by the session of WL158E on `40042147` (surface budget 256): 4,516, 8,228, 8,228 patches; sha256 f9f5a046.., 0b088e64.., ae5f9220... The floor's patches are 5 m wide, the pillars' .25 m.
- **Code.** `experiments/coflo140e`; trainings on LabServer69 (`~/rest_coflo140/dev/at140e`, RTX 3090) on the code of `40042147`, inputs of the present renderer; pictures on the owner's PC (RTX 5080). References: path tracing, 32,768 samples, 640 x 360.

## 1. First stage: the ship standing at frame 0

64 records of one placement, each with packets of its own, traced in two parts as in 140C (near: packets that the lamps send towards the ship; rest: all others, among them the light that comes by way of floor and pillars). 3,000 steps, seed 1. One held record in two halves of twelve traces.

Judged by the picture, before any of them was seen: the generator should come to what composing every order gives (16 orders by repeated coupling, `explicit_total`), which is what the renderer can do with right light on every patch.

Frame 0, 256 samples, no Reconstructor; error in blocks of 8 x 8 pixels (relative L2, all of the picture), of the shown image, and light against the reference:

| | original | pillars | floor |
| --- | --- | --- | --- |
| no learned light | 1.44 %, 39.36 dB, 99.6 % | 3.06 %, 37.66 dB, 97.7 % | 5.71 %, 33.45 dB, 95.1 % |
| **generator** | **.97 %, 39.71 dB, 100.1 %** | **1.30 %, 38.94 dB, 99.8 %** | **2.53 %, 37.85 dB, 100.3 %** |
| every order | .93 %, 39.68 dB, 99.9 % | 1.43 %, 38.85 dB, 98.8 % | 2.87 %, 37.50 dB, 97.9 % |
| training | 4.6 minutes | 11.5 minutes | 10.7 minutes |
| light per patch on the held record: all / ship, where the camera reads it | 2.7 / 6.9 % | 2.0 / 19.7 % | 1.4 / 15.6 % |
| noise of that record: all / ship | 2.4 / 5.1 % | 3.3 / 10.9 % | 1.2 / 7.1 % |

- **All three hold.** The cabin, the pillars and the backdrop, too dark without learned light, are filled. In the two pillar scenes the generator is ahead of every order composed: it has learned from traced light, and brings back what the renderer's coupling loses.
- **Under the ship the generator is too bright** in the two pillar scenes, more than every order composed. Its light lies nearly even on a floor patch of 5 m, so that the ship's shade is lost in it.
- **The ship's own patches are still 20 and 16 % off in the two pillar scenes**, original 7. The picture does not show it; part of it is that light which comes to the ship by way of the pillars is carried by few packets. For the second stage these packets (`LIGHT_REST`) are to be more.
- **Not the generator's:** with every order composed the floor scene keeps a dark band at the foot of the pillars, stripes of 1 to 2 % along patch borders on them, and too much light under the ship. The session of WL158E tries the floor in patches of 2.5 and 1.25 m.

Weights (sha256): original b53ddcd4.., pillars 1edd7699.., floor b4eba520.. (`results/coflo140e/trained`).

## 2. What the second stage waits for

- **The form factors change** with the repair of WL158F (things that lie in one another: the pillars reach 3.6 cm into the floor): by 6.6 to 7 % in these three scenes, by the measurement of its session. Weights made before it do not belong to the renderer after it; the traced light stays valid, as it depends on the carriers alone. Merged on 2026-12-31 (`27b14141`); the first stage is made again on it (section 3).
- **The size of the floor's patches** (5 m now). Measured by the same session on the repaired code: frame 0, every order composed, 256 samples, no Reconstructor; the time is that of a frame in motion at four samples on `27b14141`, without generator, with the Reconstructor.

| | patches | image | error in blocks | time |
| --- | --- | --- | --- | --- |
| original, 5 m / 2.5 m | 4,516 / 6,886 | 39.73 / 39.80 dB | 1.29 / 1.26 % | 13.9 / 14.8 ms |
| pillars, 5 m / 2.5 m | 8,228 / 10,598 | 38.90 / 39.12 dB | 1.28 / .96 % | 17.3 / 19.1 ms |
| floor, 5 m / 2.5 m | 8,228 / 10,598 | 37.70 / 38.63 dB | 2.73 / 1.80 % | 17.5 / 19.1 ms |

  The times first given for this table (16.8 / 19.7, 23.9 / 28.0, 24.0 / 28.1 ms) were wrong for the purpose: they were taken in the first 56 builds of a renderer, while the light past the standing shapes was still being gathered. 2.5 m costs .9 to 1.8 ms, not 3 to 4.

  1.25 m does not fit the 12 GB that a program may take on the owner's PC; 2.5 m needs 11.6 of them with every order composed. Another size means other carriers (at hand: `results/spaceship/three/*_fine2`), and with them new light. The owner, 2026-12-31: both sizes are values set by hand; then, to the session of WL158F, before the times were put right: the present sizes stay for now ("일단 A로 두고"), and what refining the light by an error bound at every build could bring is estimated there, not built. The second stage goes on with 5 m. (The error in blocks of the original scene, 1.29 % here and .93 % in section 1, differs by the script that measures it, not by the code.)

## 3. The first stage again, and the light of the second

Code `27b14141`, the same carriers and, for the first stage, the same light; LabServer69 from 08:49 on (its clock), `worker.sh` and `second.sh`.

**Where the noise is** (`parts.py`, two placements of the training, one trace of each part): on the patches of the ship, original scene, packets that the lamps send towards the ship 15 and 12 %, all others 8 and 8 %; pillars 8 and 7 against **29 and 24 %**; floor 5 and 5 against **17 and 17 %**. In the scenes with pillars 36 to 41 % of the ship's light comes by way of pillars and floor. The second stage therefore traces the others three times a placement there, once in the original scene. A trace takes 2.0 to 2.9 s with three programs beside each other.

**The first stage on `27b14141`** (weights trained again, 3,000 steps, seed 1; pictures as in section 1):

| | original | pillars | floor |
| --- | --- | --- | --- |
| no learned light | 1.44 %, 39.36 dB, 99.6 % | 2.93 %, 37.74 dB, 97.7 % | 5.58 %, 33.62 dB, 95.1 % |
| **generator** | **.98 %, 39.71 dB, 100.1 %** | **1.11 %, 39.01 dB, 99.9 %** | **2.23 %, 38.29 dB, 100.4 %** |
| every order | .93 %, 39.67 dB, 99.9 % | 1.25 %, 38.89 dB, 98.9 % | 2.71 %, 37.75 dB, 97.9 % |
| light per patch on the held record: all / ship, where the camera reads it | 2.8 / 6.7 % | 2.0 / 19.6 % | 1.5 / 15.6 % |

The repair of WL158F shows at the feet of the pillars, whose dark band is all but gone; the generator is .4 dB better in the floor scene. Under the ship the floor stays too bright with the generator (floor patches of 5 m). Weights: `results/coflo140e/trained/*_rest_2.pt` (sha256: original 06814913.., pillars 009ad0ea.., floor 5b257220..).

## 4. Second stage: 1,500 placements

Shifts of +-1 in x and z, rise 0 to .6, any turn (seed 1601); 8 held placements in two halves of twelve and more traces (seed 1602); 6,000 steps, four a record, seed 1. The motion of the comparison (rise up to .3, turn up to 30 degrees) lies inside.

| light per patch, held placements | original | pillars | floor |
| --- | --- | --- | --- |
| ship, where the camera reads it | 12.6 % | 13.0 % | 23.3 % |
| chain surfaces / canopy | 16.3 / 6.2 % | 17.2 / 7.7 % | 24.1 / 11.3 % |
| floor, backdrop / pillars | 18.7 % / none | 9.4 / 2.9 % | 2.7 / 3.3 % |
| light in all | 1.022 | 1.001 | 1.010 |
| training, beside the light of the next scene | 11 minutes | 27 minutes | 21 minutes |

(Original scene in worklog 140C, former partition and form factors: 11.7, 15.3 / 6.2, 18.8 %.)

Pictures (`moments.py`): frames 0, 16 and 32 of the motion one after the other in one renderer, 256 samples, no Reconstructor, against path tracing with 32,768 samples:

| original | frame 0 | frame 16 | frame 32 |
| --- | --- | --- | --- |
| no learned light | 1.44 %, 39.36 dB | 1.01 %, 39.09 dB | .98 %, 39.43 dB |
| **generator** | **.98 %, 39.71 dB** | **.96 %, 39.21 dB** | **.93 %, 39.53 dB** |
| every order | .93 %, 39.67 dB | .96 %, 39.18 dB | .92 %, 39.51 dB |

| pillars | frame 0 | frame 16 | frame 32 |
| --- | --- | --- | --- |
| no learned light | 2.93 %, 37.74 dB | 2.49 %, 37.95 dB | 2.52 %, 38.05 dB |
| **generator** | **1.10 %, 39.01 dB** | **1.07 %, 38.81 dB** | **.98 %, 38.74 dB** |
| every order | 1.25 %, 38.89 dB | 1.25 %, 38.57 dB | 1.15 %, 38.74 dB |

| floor | frame 0 | frame 16 | frame 32 |
| --- | --- | --- | --- |
| no learned light | 5.58 %, 33.62 dB | 5.43 %, 33.85 dB | 5.40 %, 34.03 dB |
| **generator** | **2.25 %, 38.23 dB** | **2.02 %, 38.48 dB** | **2.00 %, 37.61 dB** |
| every order | 2.71 %, 37.75 dB | 2.85 %, 37.25 dB | 2.58 %, 37.55 dB |

(Original scene on the RTX 5080, the two others on the RTX 3090 of LabServer69; frame 0 without learned light gives the same numbers on both.)

- **All three hold at all three moments.** At frame 0 the weights of 1,500 placements give what those of the single placement gave (.98, 1.10, 2.25 against .98, 1.11, 2.23 %): one set of weights for the whole motion costs nothing that shows. In the two pillar scenes the generator is ahead of every order composed throughout; in the original one, which has little indirect light, level with it.
- **What stays wrong:** the floor under the ship is too bright with the generator, most where the ship stands lowest (frame 32, floor scene). Its light lies nearly even on floor patches of 5 m, the ship's shade is smaller. The bright floor as a whole is up to about .01 too bright in the shown image.
- **The ship's patches are 23 % off in the floor scene**, 13 in the others, and the pictures do not show it. The noise of the traced light is not the reason (4 to 5 % there, less than in the others). A guess, not tested: the training weighs by light, and there nearly all of it lies on floor and backdrop.
- Placements outside of the trained range were not tried. One seed.

Weights (sha256): `results/coflo140e/trained/original_many_1.pt` 1f04cd72.., `pillars_many_1.pt` 271a514a.., `floor_many_1.pt` eaea453e... They belong to the carriers f9f5a046.., 0b088e64.., ae5f9220.. (floor patches of 5 m) and to the form factors of `27b14141`. None is a default of the renderer.

Reviewer package: `evaluation/140E` (`experiments/coflo140d/report140.py --only 140E`), both stages.
