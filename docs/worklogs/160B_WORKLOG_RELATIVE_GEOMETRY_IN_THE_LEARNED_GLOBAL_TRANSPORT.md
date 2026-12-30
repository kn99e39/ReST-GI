# 160B — Relative geometry in the learned Global transport

Follow-up of [160](160_WORKLOG_A_GLOBAL_GENERATOR_THAT_READS_NO_POSITION.md), on the partition of [141B](141B_WORKLOG_PATCH_BORDERS_THAT_DO_NOT_FOLLOW_MESH_EDGES.md). Begun 2026-12-30, 15:30. Status: ended by its own criteria (section 6); the present generator stays canonical.

- **Authority.** The owner, 2026-12-30: the learned Global transport keeps its part, only the absolute position goes; about 15:20 "좋아. 그렇게 진행해보자" to the order: the partition of 141B, then this trial in LR3 and BMW27 beside the present generator, a stop with a report if the two old failures stay. The present generator stays canonical.
  The relay by form factors of worklog 160 is not developed further.
- **Kind of progress:** what the learned factors may be used for after an edit (outside the placements of the training); not run time.
- **Partition.** Light and weights of this worklog stand on the partition with the fitted averaging length, which 141B took out again afterwards (its section 6.1). They compare the three kinds with each other and fit no carrier of the present code.
- **Code.** `Relative` in `experiments/coflo160b/generators.py` (trial, with the scripts and the results of the tests); LabServer69 `~/rest_coflo140/dev/at160b` (tree: `dd79ac4f` + the exposure rule of WL158B + the partition of 141B). Trainings and light on LabServer69 (RTX 3090).

## 1. What changes, and what does not

As in the present generator: tokens by three rounds of messages, one common latent for all patches, the factors c, Q, P, a from a patch's token and the directions of its bins, rank 24, linear in the light. Also the inputs of the renderer, the loss, the 1,500 placements, the steps.

| | present | relative |
| --- | --- | --- |
| what tells a patch from others | where it stands now (ten octaves), normal, tangent | its label: where it stands on its own body (as it was loaded); no edit changes it |
| directions of the bins in c and a | in the world | on the body |
| a message to patch p | sum of F_pj v_j | the same, and for 16 of the numbers v also where p sees them: sum of F_pj v_j (x_j - x_p), in p's own frame, over s_p |
| scale | - | s_p, the root of the sum of F_pj \|x_j - x_p\|^2; its logarithm is an input |
| columns that F is multiplied with, a round | 128 | 128 (64 + 16 + 48) |
| parameters | 894,657 | 876,209 |

The sum over pairs falls apart, F (v x) - (F v) x_p, so no pass over pairs is needed. Checked on made-up patches (`relative_test.py`): everything shifted and turned together changes the tokens by 9e-8, one body alone does change them; both sums agree with those over pairs to 1e-7.

Controls: the present kind on the same partition and light, and the label alone (`labelled` of worklog 160: the same without distances and directions). One seed each.

## 2. Light on the new partition

The held placements were traced with the packets of 140B on both partitions (`same_light.py`). LR3: the light of every surface agrees to 0.004 %. BMW27: to 0.09 to 0.52 %, and this stopped the chain, whose limit was 0.5 %. The limit was wrong, not the light: the noise of these traces, from their two halves, is
0.30 to 0.75 % (0.01 to 0.02 % in LR3), the totals lie on both sides of each other (0.998 to 1.001), and 69 % of the squared difference is the chrome of the headlights, where a packet's way depends on every digit (`same_light_parts.py`). The tracing was taken up again.

## 3. What is judged, written before any result

Errors as in 140B and 160: relative L2, free of the tracing's noise, of the flux per patch.

1. **Inside the trained range** (held placements, all patches; BMW27 also the car moved by 1 % and 10 % and turned by 15 degrees): not behind the present kind by more than a tenth of its error.
2. **The two old failures.** BMW27, held placements: `labelled` had 13.0 % against 6.5. LR3, sofa turned by 30 degrees (outside), all patches of the sofa: `labelled` had 25.4 % against 13.4.
3. **Outside the range** (BMW27 25 %, 50 %, 60 and 180 degrees; LR3 sofa 90 cm): better than the present kind.

If 2 is not mended, the trial ends there and is reported. If 1 to 3 hold: frame times and pictures on the RTX 5080, then the other scenes.

## 4. LR3 (seed 1)

6,000 steps, 13.5 minutes each, RTX 3090. Held placements (eight, inside the range; mean), light per patch, %:

| | present | relative | label alone |
| --- | --- | --- | --- |
| all patches | 2.16 | **2.00** | 2.08 |
| patches of the movable objects | 4.94 | **3.67** | 4.14 |
| patches that the camera sees | 3.28 | **2.95** | 2.99 |

Tests (`tests.py`), light on the patches of the object that is moved, %; the share of its patches whose c and a would be made again (tolerance 0.1):

| | present | relative | label alone | made again: present / relative / label |
| --- | --- | --- | --- | --- |
| table 50 cm | 4.5 | 3.9 | 4.4 | 80 / 10 / 4 |
| sofa 5 cm / 40 cm | 4.4 / 3.8 | 2.9 / 3.1 | 3.3 / 3.2 | 9, 43 / 1, 28 / 3, 19 |
| table turned 30 degrees | 3.3 | 3.2 | 2.7 | 100 / 37 / 7 |
| vase 30 cm | 13.9 | **23.4** | 10.5 | 97 / 47 / 39 |
| picture 10 cm | 6.5 | 4.3 | 6.0 | 46 / 27 / 19 |
| plant 30 cm | 10.8 | 11.2 | 10.8 | 15 / 8 / 1 |
| *outside:* sofa turned 30 degrees | 10.3 | **6.5** | 8.8 | 100 / 43 / 32 |
| sofa 90 cm | 5.6 | 6.0 | 6.1 | 84 / 42 / 31 |
| table 90 cm | 4.4 | 6.8 | 7.8 | 74 / 33 / 30 |
| table turned 90 degrees | 4.5 | 6.9 | 7.8 | 100 / 62 / 39 |
| plant 80 cm | 13.4 | 11.7 | 11.5 | 32 / 42 / 7 |

Over all patches the three lie within 0.2 points in every test but the sofa's turn (3.1, 2.7, 3.1).

- **The old failure of LR3 is gone** (6.5 % against 10.3 for the present kind). But not by the relative geometry in the first place: the label alone had 25.4 % and has 8.8 now. What changed for it are the cover test (WL158B: the sofa's back was counted as covered) and the partition.
- Inside the range criterion 1 holds on the held placements. One test speaks against it: the vase, 23.4 against 13.9.
- Outside, criterion 3 does not hold in LR3: the sofa at 90 cm is level, the table at 90 cm and at 90 degrees is behind.
- What distances and directions add to the label is small here, and one seed does not separate it from chance. BMW27 has to tell: there the label alone was at 13.0 % against 6.5.

`tests.py` first ended with an error: it made an input that only the kind `follow` of worklog 160 reads, and that asks a lobed patch for its flux. The line was taken out; nothing else of the test changed.

### 4.1 The vase (the owner's question, 16:40)

`vase.py`: the vase at seven places along x, its light traced at each (two halves, noise 1 to 3 %), light per patch on its 36 patches, % off:

| x, m | -1.10 | -.80 | -.50 | -.20 | 0 | +.15 | +.30 | mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| present | 18.7 | 19.6 | 22.1 | 17.5 | 19.0 | 20.7 | 14.1 | 18.8 |
| relative | 20.0 | 21.4 | 14.8 | 18.9 | 19.0 | 28.3 | 23.4 | 20.8 |
| label alone | 20.6 | 17.6 | 12.3 | 11.3 | 13.2 | 11.1 | 10.8 | 13.8 |

- Nothing breaks at +.30: all of the range (-1.2 to .35) is badly learned, by the present kind too, and the test stands where the present kind is at its best.
- The sum of its light is nearly right (relative 0.84 to 1.05 times, at +.30 1.05), its share among the sides is not: at +.30 the side towards +x has 1.28 to 1.34 times its light, that towards +z 0.86 to 0.89.
- The vase is dark: a patch of it gets 0.00044 of light, the mean patch of the scene 0.0186. The loss divides by a patch's own light plus 5 % of the scene's mean, 0.00093, so an error on the vase counts about a tenth of the same relative error on a bright patch. Its error is 0.04 % of all squared error (present 0.01 %).
- Open: why the label alone is better here than both others. It has the same loss. One seed.
- The run took memory from the Dining Room's training of 141B on the same card, which ended for want of it after five minutes and began again.

## 5. BMW27 (seed 1)

6,000 steps, 24 minutes each, 17,860 patches; read 2026-12-30, 18:58. Light per patch, %, all patches:

| | present | relative | label alone |
| --- | --- | --- | --- |
| held placements | **6.8** | 9.8 | 13.6 |
| at rest | 6.2 | **5.5** | 6.7 |
| car 1 % of its length | 5.7 | 6.2 | 7.4 |
| car 10 % | **5.2** | 8.1 | 11.5 |
| car turned 15 degrees | 5.7 | 6.1 | 9.2 |
| *outside:* car 25 % | **10.7** | 15.3 | 20.1 |
| car 50 % | 40.4 | **22.9** | 30.5 |
| car turned 60 degrees | 50.6 | **37.5** | 78.6 |
| car turned 180 degrees | 57.0 | 21.6 | **17.3** |
| c and a made again on the car: 10 %, 15 degrees | 19, 100 | 8, 11 | 5, 3 |

Error on the held placements during the training, at 1,000 .. 6,000 steps: present 23.0, 18.8, 13.2, 14.8, 9.6, 6.8; relative 58.8, 26.6, 15.9, 19.2, 11.4, 9.8; label alone 60.4, 30.4, 18.9, 20.7, 14.8, 13.6. The relative kind starts later and is behind at every mark.

## 6. Against the criteria of section 3

1. **Inside the range: not met.** LR3 holds (2.00 against 2.16 %). BMW27 does not: held placements 9.8 against 6.8, car at 10 % 8.1 against 5.2.
2. **The two old failures: one is gone, one stays.** LR3, sofa turned by 30 degrees: 6.5 against 10.3 (section 4: mostly not by the relative geometry). BMW27: the label alone is where it was (13.6, then 13.0); distances and directions take away a good half of its distance to the present kind (13.6 -> 9.8, present 6.8), not all of it.
3. **Outside the range: half.** BMW27 better at 50 %, 60 and 180 degrees, worse at 25 %; LR3 level or worse (section 4). At 180 degrees the label alone is better than both.

By the rule set before the first result the trial ends here and is reported: no pictures, no frame times, no further scenes. The present generator stays canonical.

What this shows, one seed: relative geometry carries a part of what the absolute position tells (BMW27: 13.6 -> 9.8 %), and fewer factors are made again after an edit (turned by 15 degrees: 11 % of the car against 100 %). Not known: whether more steps close the rest, since the relative kind learns more slowly and was still falling; how much another seed moves these numbers.
