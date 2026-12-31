# 140D — LR3 and BMW27 trained on the merged partition

Follow-up of [140B](140B_WORKLOG_MOVED_OBJECTS_IN_THE_FAST_PATH_AND_TRAINING_ON_MANY_PLACEMENTS.md), on the partition of [141B](141B_WORKLOG_PATCH_BORDERS_THAT_DO_NOT_FOLLOW_MESH_EDGES.md) (`40b54bcc`). Begun 2026-12-30, 20:44. Ended 2026-12-31, 00:10. Status: weights of both scenes made; WL158F was merged on 2026-12-31 (`27b14141`), and on that code the held placements give the numbers of section 4 again: LR3 2.12 and 2.10 %, BMW27 7.07 %.

- **Authority.** The owner, about 20:55: "그렇게 해보렴", to making the weights of LR3 and BMW27 again on the new partition while the Spaceship's carriers were waited for.
- **What is made:** the present kind of generator (canonical), nothing new about it: weights that belong to the carriers of the present code. The Dining Room's were made in worklog 141B.
- **What is different from 140B and 160B:** the inputs of the training come from the present renderer (`train.Inputs`): its links between clusters of patches, wide links to the surfaces whose states nobody looks at (worklog 158E). Before, they came from the code of `dd79ac4f` with the exposure rule of WL158B.
- **Code.** `experiments/coflo140d`; LabServer69 `~/rest_coflo140/dev/at140d` (RTX 3090); pictures on the RTX 5080. 1,500 placements, one launch each, four steps a record, 6,000 steps, seed 1.

## 1. Light

Traced anew for the new patches (7,152 and 17,757) with the packets of 140B. Held placements against the partition before, light of every surface: LR3 within .001 % (noise of the traces .01 to .02 %), BMW27 below its own noise at all eight placements (`same_light.py`).

## 2. LR3

| light per patch, held placements | all patches | movable objects |
| --- | --- | --- |
| **now** | **2.09 %** | **4.8 %** |
| worklog 160B (fitted partition, inputs of the former code) | 2.16 % | 4.9 % |

Form factors of the present renderer against those of the former code: 2.3 % apart (relative L2; source moments .03 %).

Pictures on the RTX 5080, `f090410f`, no Reconstructor, two halves of 64 samples, error in blocks of 8 x 8 pixels free of noise (standard error .1): at rest **3.56 %** (light 100.4 %), sofa moved by 40 cm **3.51 %**, on the sofa 4.86. Without learned light 47.8 and 48.0 %. In worklog 160 the present kind had 4.19 % at rest; since then partition, weights and the light of links on curved patches have changed, and what each of them brought is not told apart.

Weights: `results/coflo140d/lr3/generator.pt`, sha256 325739f3..98af95.

## 3. BMW27

**The set-up did not end** (code of `f090410f`, LabServer69, RTX 3090, driver 550.54.15): GPU at 100 % for 14 minutes, no error. Cause, found on 2026-12-30 between 22:45 and 23:17:

- The launch of `see` (`coflo/transport/cluster_relation.cu`: the sixteen segments of each link) never ends as soon as one certain link is in it, alone or among others: patches 10644 and 10625. Six of its segments are traced; another one, face to face, is .114 mm long, less than twice the distance by which rays start off a surface, and passes without a trace (`far <= 2 * lift || passes(..)`). A traced segment and after it such a short one: the launch hangs. Without the short one it ends, the short one alone ends too.
- Not the cause, each tried: the lobes of the surfaces, the wide links of WL158E, the way of tracing through OptiX 8, a compacted structure, which bodies a ray asks, the flags of the ray, a cell number out of range, something written over the structure.
- The source is right as it stands; this driver's compilation of the branch around a trace is taken for the reason. Not tried on another driver.
- **Cure:** no branch. A short segment sends a ray that asks nothing. On 196,608 links on which the old kernel ends the results are the same to the bit; 262,144 links take 2 ms; the set-up of BMW27 goes through, and the inputs of a placement take 40 ms. `experiments/coflo140d/fixed.py`; the file belongs to the session of WL158F, which has the patch.

## 4. Both scenes on the repaired form factors

WL158F (`5ffea39f`, waiting for the owner) covers what lies inside another thing and counts the bare part of partly covered cells: by its session's measurement LR3's form factors change by 12.0 % (relative L2, over .5 % on 581 of 7,152 patches), the Dining Room's by 6.1 % (650 of 4,107). There the weights at hand still serve (39.62 to 39.68 dB at four samples, by the same session). BMW27 and LR3 are trained on the inputs of that code with the cure above (`train_repaired.sh`), so that the weights fit the renderer after the merge; without the merge they do not count.

| light per patch, held placements | all patches | movable objects | training |
| --- | --- | --- | --- |
| **LR3**, weights of section 2 on the repaired inputs | 2.12 % | 4.9 % | none |
| **LR3**, trained on them | 2.10 % | 4.7 % | 12 minutes |
| **BMW27**, trained on them | **7.1 %** | 7.0 % | 21 minutes |
| BMW27, worklog 160B (fitted partition, former code) | 6.8 % | | |

Pictures on the RTX 5080, code of `1cccfc34` (WL158F with the cure of section 3), no Reconstructor, two halves of 64 samples, error in blocks of 8 x 8 pixels free of noise (standard error .1):

| | at rest | moved |
| --- | --- | --- |
| LR3 on `f090410f`, weights of section 2 | 3.56 % | sofa 40 cm: 3.51 % (on the sofa 4.86) |
| LR3 repaired, the same weights | 3.39 % | 3.38 % (4.54) |
| LR3 repaired, new weights | 3.37 % | 3.35 % (4.46) |
| BMW27 repaired, new weights, price 4e-4 | 3.27 % | car by 10 % of its length: 3.44 % (on the car 1.98) |
| BMW27, worklog 160, former partition and weights, price 4e-4 | 3.26 % | 3.47 % (2.05) |

- **The repair makes LR3 better by itself; training again adds nothing beyond the noise.** The weights of section 2 stay good after the merge.
- **BMW27's learned light does not show in its pictures:** without any of it the errors are the same to .01 %. It is judged by its light on the patches.

## 5. BMW27's pictures were made with states that are too coarse

With the defaults BMW27 does not fit the 12 GB that a program may take on the owner's PC (an allocation of 1.01 GiB fails at 11.2 GiB, while the first build composes its source). All its pictures of this worklog and of worklog 160 were therefore made at ten times the default price of a number in the state (`--price 4e-4`, factors made anew). On LabServer69 (24 GB), at rest, same code, weights and samples (`price.sh`):

| price | error | light | memory at most |
| --- | --- | --- | --- |
| 4e-4, as before | 3.27 % | 99.1 % | 10.9 GB |
| **4e-5, the default** | **1.68 %** | 99.4 % | 14.2 GB |

The coarse states were what made the car's paint too bright in large areas and took most of its red reflection from the floor. Not cured by the default: part of that reflection, and small bright specks on the floor, a few pixels each. They are in the pictures of the former partition as well, and there without learned light: neither partition nor generator makes them. Their cause is not known.

## 6. What is left

- Weights: LR3 `results/coflo140d/lr3/generator.pt` (325739f3..) or `repaired_1.pt` (5cb16529..), BMW27 `results/coflo140d/bmw27/repaired_1.pt` (da4c70e5..). None is a default of the renderer.
- BMW27 at its default states needs less memory before it can be shown, or timed, on the owner's PC.
- One seed each. The Reconstructor has no weights for these scenes.

## 7. Added 2026-12-31: LR3's shelf lies in the plane of the wall

Asked by the session of worklog 163: the back of the shelf (`WhitePaint_0001`, z -0.1971 to 0) and the wall share the plane z = 0, so renderers show either of the two. May the shelf stand some millimetres before the wall with the weights as they are? `shelf.py`, LabServer69, code `27b14141`, weights `repaired_1.pt`; the generated light per patch against light traced at that very place (two halves of six traces):

| shelf | all patches | shelf (410) | walls (3,204) | form factors against at rest |
| --- | --- | --- | --- | --- |
| at rest, in the plane of the wall | 2.10 % | 5.5 % | 1.6 % | |
| 1 mm into the room | 3.06 % | 12.7 % | 2.1 % | 9.8 % |
| .2 mm into the room | 3.37 % | 15.0 % | 2.1 % | 15.7 % |
| 1 mm into the wall | 4.02 % | 5.3 % | 4.1 % | 20.2 % |

The traced light itself changes (on the shelf by 9.9 % at 1 mm): where the planes coincide, light lands on the one or the other. **No shift leaves the weights as good as they are.** A scene with the shelf apart wants its own carrier and weights: traced light 17 minutes and training 12 for LR3. A kept carrier does not notice another scene file: with it the kernels would go on drawing the shelf at its old place.

**Carrier and weights for the shelf 1 mm before the wall** (`shelf.sh`, LabServer69, 19:40 to 20:05 by its clock; scene of worklog 163, `scene_lr3_shelf.xml`, sha256 ef7ec8fd.., that shape moved by z -0.001 and nothing else). The carrier was cut anew: the same 7,152 patches, the 410 of the shelf moved by 1 mm (to 1e-9), all others where they were. Light of 1,500 placements traced on it, then the training of section 4 word for word (6,000 steps, seed 1):

| in that scene | held placements: all / movable objects | at rest: all / shelf / walls |
| --- | --- | --- |
| weights of section 4 | 3.08 / 4.7 % | 3.06 / 12.7 / 2.1 % |
| **weights made for it** | **1.89 / 4.5 %** | **1.79 / 3.6 / 1.4 %** |

They are better there than the former ones are in the former scene (2.10 %, shelf 5.5): with the planes apart it is settled which surface gets the light. Files: `results/coflo140d/shelf/generator.pt` (sha256 912349d8..), `results/coflo140d/shelf/lr3/lr3_carrier.pt` (8ad2be96..). For that scene file alone; for `scene_local.xml` those of section 4 stay. One seed. No picture was made (the RTX 5080 was in use).

Reviewer package: `evaluation/140D` (`experiments/coflo140d/report140.py`).
