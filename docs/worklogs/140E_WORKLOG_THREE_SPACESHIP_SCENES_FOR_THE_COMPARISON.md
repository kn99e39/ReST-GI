# 140E — Generators for the three Spaceship scenes of the comparison

Follow-up of [140C](140C_WORKLOG_TRAINING_THE_SPACESHIP_ON_MANY_PLACEMENTS.md), on the partition of [141B](141B_WORKLOG_PATCH_BORDERS_THAT_DO_NOT_FOLLOW_MESH_EDGES.md). Begun 2026-12-30, 20:55. Status: first stage done, it holds in all three scenes; to be repeated on the form factors of the next merge (section 2) before the second one begins.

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

- **The form factors change** with the repair of WL158F (things that lie in one another: the pillars reach 3.6 cm into the floor): by 6.6 to 7 % in these three scenes, by the measurement of its session. Weights made before it do not belong to the renderer after it; the traced light stays valid, as it depends on the carriers alone. Merged on 2026-12-31 (`27b14141`); the first stage is made again once the patches are settled.
- **The size of the floor's patches** (5 m now). Measured by the same session on the repaired code: frame 0, every order composed, 256 samples, no Reconstructor; the time is that of a frame in motion at four samples without generator and Reconstructor.

| | patches | image | error in blocks | time |
| --- | --- | --- | --- | --- |
| original, 5 m / 2.5 m | 4,516 / 6,886 | 39.73 / 39.80 dB | 1.29 / 1.26 % | 16.8 / 19.7 ms |
| pillars, 5 m / 2.5 m | 8,228 / 10,598 | 38.90 / 39.12 dB | 1.28 / .96 % | 23.9 / 28.0 ms |
| floor, 5 m / 2.5 m | 8,228 / 10,598 | 37.70 / 38.63 dB | 2.73 / 1.80 % | 24.0 / 28.1 ms |

  1.25 m does not fit the 12 GB that a program may take on the owner's PC; 2.5 m needs 11.6 of them with every order composed. Another size means other carriers (at hand: `results/spaceship/three/*_fine2`), and with them new light. The owner, 2026-12-31: both sizes are values set by hand; neither is chosen, and the second stage waits for that question. (The error in blocks of the original scene, 1.29 % here and .93 % in section 1, differs by the script that measures it, not by the code.)

Reviewer package of the first stage: `evaluation/140E` (`experiments/coflo140d/report140.py`).
