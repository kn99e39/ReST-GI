# 141B — Patch borders that do not follow mesh edges

Follow-up of [141A](141A_WORKLOG_UV_INFORMED_SURFACE_PARTITIONING.md), section 15. Dates: 2026-12-30, from 13:43. Status: both exceptions are gone (section 6); a fitted averaging length was tried as a default and taken out again (6.1).

- **Authority.** The owner about 13:32, after Lego (WL159, section 5): are the exceptions in the partition rule, which I had put there, at work in the Spaceship too; and about 13:43 "그렇게 해주라" to: cut the scenes again without both exceptions and compare borders and pictures. The owner to the session of WL159, about 13:47, as that session
  reports it: what concerns the partition is to be done here. Lego was added for that reason. About 15:20 the owner agreed ("좋아. 그렇게 진행해보자") to this proposal: both exceptions go and the averaging length is fitted, provided that Lego's picture is not worse than with the exceptions merely off (22.06 dB); then it becomes the default.
- **Kind of progress:** the partition. Nothing here is a reuse of learned factors.
- **Code.** `experiments/coflo141b/`: `recut.py`, `meshlines.py`, `views.py`, `orders.py`, `dining_exact.py`, `ship_plain.py`, `spots.py`, `lego_fit.py`, `fit/` (the atlas with the third way below). Renderer `8cd6aad7` = `coflo/` of `3660db4a`. Machines: LabServer69 (RTX 3090); Lego's tables and medium
  kernel on the RTX 5080 with the scripts of branch `wl159a_borders_off_mesh_edges`. Raw data: LabServer69 `~/rest_coflo140/dev/b141`, `results/position_free/{out,data/b141,view}`, `results/lego141b`.

## 1. Three partitions

The lines between charts (flat against curved, one normal class against another) are level lines of averages over the surface, and triangles are split along them. `AtlasOptions.line_piece` = 1 leaves smooth pieces of surface below one patch area uncut, `line_edge` = 1 triangles with an edge longer than a patch. There the lines follow
mesh edges. 141A gives a reason for the second (such a mesh does not resolve the line), none for the first.

- *now*: both exceptions. *both off*: `line_piece` = 0, `line_edge` without a bound (and *piece off* alone).
- *fitted*: both off, and the averages behind the lines no longer than `line_fit` radii of the smooth piece they lie on (its area over the integral of its normal's turn per length). Tried because of the Dining Room, see below. .25 is used; .1 and .5 give nearly the same.

## 2. The lines

A line along a mesh edge is no harm where the smooth line would run there as well (a mesh as regular as the shape). Harm are teeth and stars, so what counts is how a line turns: the length of the pieces of line beside a turn of more than 30 degrees (`meshlines.py`; rest frame; smooth surface only).

| jagged length (of all lines) | now | piece off | both off | fitted |
| --- | --- | --- | --- | --- |
| Lego | 938 (1,250) | | 33 (286) | 36 (321) |
| BMW27 | 259 (826) | 178 | 120 (779) | 113 (781) |
| Dining Room | 210 (858) | 267 | **243** (921) | 107 (869) |
| Spaceship | 72 (323) | 35 | 35 (291) | 24 (296) |
| LR3 | 30 (215) | 29 | 4.6 (196) | 2.1 (194) |
| patches: Lego / BMW27 / Dining Room / Spaceship / LR3 | 8,693 / 17,797 / 4,055 / 4,551 / 7,052 | | 8,575 / 17,757 / 4,107 / 4,516 / 7,152 | 8,114 / 17,860 / 4,106 / 4,562 / 7,133 |

In the Dining Room the exceptions hid something: the legs of the chairs are thinner than the length over which normals are averaged (a tenth of a patch of .8), and there the average says nothing. The fitted length mends that. Below a twentieth of the nominal area lie 280 / 327 / 322 patches of LR3 (now / both off / fitted), 778 / 814 / 798 of
the Dining Room, 965 / 944 / 947 of the Spaceship, 3,047 / 3,036 / 3,115 of BMW27.

## 3. Pictures

Every order of the light by repeated coupling (`compose.explicit_total`, 16 orders), no generator, so that nothing has to be trained for a partition; noise-free error in blocks of 8 x 8 pixels, or dB; against path tracing. Intervals: 95 %, blocks drawn again.

| | now | both off | fitted |
| --- | --- | --- | --- |
| Lego, frames 0, 16, 32, on the model, 2 orders | 20.24 dB | **20.54 dB** | 20.48 dB |
| Lego, 16 orders | 21.33 dB (21.31, 21.29, 21.37) | **22.06 dB** (21.90, 22.13, 22.16) | **22.06 dB** (21.90, 22.13, 22.16) |
| LR3, squared error over that of now: rest | 6.36 % | -2.5 % (-3.8 .. -1.4) | -2.5 % (-3.7 .. -1.4) |
| LR3, sofa 40 cm / table 50 cm / table turned | 6.35 / 6.45 / 6.35 % | -1.7 / -2.5 / -2.6 %, none of the intervals holds 0 | -1.6 / -2.4 / -2.5 %, the same |
| BMW27 at rest (price 4e-4) | 3.25 % | +1.4 % (-3.2 .. +9.6) | +23.5 % (-3.9 .. +79); without one block -2.3 % (-4.4 .. -.6) |
| Dining Room, three frames | 6.8, 8.2, 6.5 % | +7.6 % (-2.7 .. +21.9) | +5.3 % (-10.7 .. +21.6) |
| Spaceship, three frames | 43.51 dB | 43.38 dB, +3.0 % (-1.1 .. +7.7) | 43.32 dB, +4.4 % (-6.6 .. +19.1) |

- **Lego:** the stars around the studs of the bucket are gone (figure `view/b141_lego_pictures.png`). The total light falls from 87.7 to 85.9 and 85.7 %. That both off and fitted have the same error to a hundredth of a decibel is chance: the two pictures differ by more than 1 % in three quarters of the pixels. The present partition gives the same 20.24 and 21.33 dB on the RTX 3090 as on the RTX 5080. The new one does not fit into the 12 GB that a run may take on the RTX 5080 (three runs out of memory).
- **BMW27, the one block:** a bright spot on the car beside the headlight, of the light that the chrome throws (n = 1, ray records). It comes with one of five draws of the rays with the fitted partition, and a weaker one with one of five on the present partition: a draw's, not the partition's (`spots.py`). Such spots also make most of the
  Spaceship's differences.
- The canopy's response was compiled anew on LabServer69 for all three partitions of the Spaceship; with the other PC's file the present partition gives the same.

**Not measured here:** any partition with a generator trained on it (worklog 160B begins that).

## 4. A wrong number that was given to the owner

"Every order by repeated coupling is 11.2 % off in LR3" (worklog 160, section 3, and an answer of 2026-12-30 about 13:35) came from a control of mine that wrote over a source state of which the renderer keeps parts from build to build. With the package's own function it is **6.4 %** (light 98 %); a trained generator is 4.2 % off. The
statement in 160 that such a control is of no use as an upper bound rests on the wrong number.

## 5. What the change asks for

Another partition is another carrier. Kept carriers with their weights still load and work as they are. A carrier that is cut anew needs traced light, compiled glass and medium, and generators made for it.

## 6. The default

(As it was first made; section 6.1 takes the fitted length out again.) `AtlasOptions.line_piece` and `line_edge` are gone and `line_fit` = 0.25 is new (`coflo/geometry/atlas.py`; `surface_average` in `lines.py` takes a length for every triangle, `split_triangles` has no `longest`). The condition was met: Lego 22.06 dB.

- **The same charts as in the trial:** every chart of LR3, BMW27, the Dining Room and the Spaceship made again by the new code, 18,880 tensors compared, none differs in a bit (`same_charts.py`).
- **The same light:** the held placements of LR3 traced on both partitions with the same packets: the light of every surface agrees to 0.004 % (`same_light.py`, worklog 160B).
- **Tests.** Of the atlas tests the two that held the exceptions in place are replaced: pieces below a patch are split like all others; triangles larger than a patch are split too; on a ring of radius .02 and thickness .006 at patches of .25 the lines are .53 long with the fitted length, .71 without it, .76 along the edges of the triangles.
  The whole suite (65 files, RTX 5080, 2026-12-30, 15:47 to 16:02) passes; `playground_rooms` was run again after the untracked data it reads had been copied into the worktree (all five of its tests, that with the cushion's mesh among them).
- **The Dining Room by default** (`experiments/coflo155a/default.py`, three frames, with the Reconstructor), first with the weights in use, which were trained on the partition before (`results/coflo150/train_1`):

| samples a pixel | 1 | 2 | 4 | 8 | 16 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| before, dB | 36.63 | 38.49 | 39.46 | 39.93 | 40.08 | 40.12 |
| now, old weights, dB | 36.28 | 37.97 | **38.83** | 39.24 | 39.36 | 39.39 |

  More than all of the loss lies in 20 blocks of 8 x 8 pixels, on the teapot, which gets too bright. With every order composed and no generator the teapot is as far off on both partitions (mean squared error x 1000 there: 4.06, 8.47, 7.57 before; 4.43, 8.71, 7.88 now), with the old weights it is not (2.25, 3.47, 3.40; 5.70, 12.0, 7.57). So the weights do not
  fit the new patches, and the partition was not merged before the generator had been trained on it. Whole frame, five groups moving, 1 / 2 / 4 samples: 16.49 / 17.09 / 18.33 ms before, 16.57 / 17.20 / 18.46 ms now; memory of torch 4.45 and 4.66 GB.
- **Trained on the new partition** (LabServer69, seed 1, `dining_new.sh`), beside the working branch after WL158D (2dbff704): 39.56 -> **39.20 dB** at 4 samples (median error 1.03 -> 0.95 %, blocks 5.64 -> 6.90 %; 18.43 -> 18.60 ms). Below the bar of 39.4 dB set before, so not merged. Without the 20 worst blocks, nearly all on the teapot, the new partition is ahead: 40.19 -> 40.53,
  40.17 -> 40.50, 40.07 -> 40.41 dB. What I had written above, that old weights are the cause, is only a part of it. Two causes, found by exchange (`results/position_free/default141b`):
  1. **The teapot: how the last coupling lays light on curved patches** (`fans`, worklog 153). Frame 16, light of the teapot's pixels over the reference: new partition 1.26 with it, 1.08 without; before 1.12 and 1.07. Not the learned light: with the outgoing states put to those of 16 composed orders on every patch it stays at 1.24. The jug needs the fans on both partitions (squared error 7.3 without, 3.2 with).
     Handed to the session of WL153.
  2. **The answers of the training were a third too low** (correction at the end of worklog 160), on either partition: all light 3.3 % low. Trained again with right answers and 1,500 placements of four steps, as in worklog 150 (`dining_right.sh`; the trainings before had 750 of eight).
- **With the repaired fans and right answers** (dff1acdb of the session of WL153 merged into the branch: the sizes of a patch's cells had been counted twice, on both partitions, more where a chart is uneven). The owner agreed to merge partition and repair together if all tests pass and the Dining Room is at the bar, 39.67 dB. Two controls tell the partition's part from the training's (all with 1,500 placements of four steps):

| 4 samples, three frames, with the Reconstructor | partition before | now |
| --- | --- | --- |
| weights in use (worklog 150) / trained here, first seed | 39.67 dB | 39.44 dB |
| trained here, first seed / second seed | **39.68 dB** | **39.44 dB** |
| light per patch on held placements, trained here | 2.9 % | 3.0, 3.4 % |
| whole frame (two runs each, quiet PC) | 18.31, 18.29 ms | 18.53, 18.50 ms |

  So the .23 dB are the partition's: neither the training nor the seed moves the picture by more than .01. All of it lies on the things on the table (squared error of the shown image, sum over the picture, mean of the frames: 21.98 -> 27.24 there, 62.69 -> 62.24 in the rest of the room): cups, teapot, jug, which get too bright on single patches. With every order composed and no fans both partitions are level on teapot
  and cups. Why the new cut of these round things is worse to the fans is open.
- **Tests on 143e2d1f:** 66 of 66 files. `transport_b1` failed once: its Lambert test drew without a seed and passes its limit of 3 % once in ten to twenty runs on any branch; it has a seed now.

### 6.1 The fitted length goes again

The cells of a patch (4 x 4) show why. The fans give each cell a share of a link's light and are right where the cells are alike in area, no help or harm where they are not (table of the session of WL153: `results/coflo161/fans/traced2.npz`). `cells.py`, 4,096 points a patch, weighted by area:

| | partition before | exceptions off | and fitted |
| --- | --- | --- | --- |
| teapot: largest cell over the mean / cells nearly empty | 1.50 / 1 % | 1.54 / 2 % | **2.36 / 17 %** |
| jug | 1.46 / 3 % | 1.46 / 3 % | 1.56 / 6 % |
| three cups | 1.71 to 1.79 / 14 to 15 % | 1.70 to 1.74 / 7 to 11 % | 1.62 to 1.82 / 0 to 1 % |
| the Dining Room by default, 4 samples | 39.68 dB | 39.57, 39.59 (weights of the two others) | 39.44 |
| squared error on the table / in the rest | 21.98 / 62.69 | 22.56 / 64.19, 22.63 / 63.90 | 27.24 / 62.24 |

The radius of the fitted length was that of a whole smooth piece, its area over the turn on it. Handle and spout make that small for the whole pot, its averages get short, and two of its large patches fill half of their cells. The cups are not explained by this table.

So only the two exceptions go: no constant is new, `split_triangles` has no `longest`, `surface_average` is as it was. Lego has 22.06 dB with this partition as well, LR3 the same 2.5 % less squared error. What the fitted length had been brought in for stays: on the chairs' thin legs the borders of the Dining Room are a little more jagged than before (243 against 210; fitted 107); the pictures with every order do not tell them apart. The charts of the code are those of the trial (LR3 and the Dining Room: 4,864 tensors, none differs).

**Weights made for this partition** (`dining_nofit.sh`, first seed, 2.8 % per patch on held placements), on the working branch after WL158E (66f49087): **39.67 -> 39.62 dB** at 4 samples (1: 36.79 both; 2: 38.51, 38.49; 64: 40.30, 40.27), median error 1.03 both, blocks 5.96 -> 5.82 %; squared error on the table 21.98 -> 22.28, in the rest 62.84 -> 63.48. Whole frame 16.12, 16.44 -> 16.19, 16.40 ms. The .05 dB are more than two seeds
differed by (.00 to .01) and below the bar of 39.67, so the owner was asked again.

**Decision.** The owner, about 20:43, after the gains and losses had been put side by side (Lego without stars and .73 dB better, LR3 2.5 % less squared error, two constants fewer, meshes no longer decide borders; against .05 dB of the Dining Room, more jagged borders on its chairs' legs, Lego beyond the 12 GB that a run may take on the RTX 5080, and weights of the other scenes to be made again): "그렇게 하자." So it is merged below
the bar of 39.67 dB by the owner's word, not because the bar was met.

Weights that belong to this partition: the Dining Room (`results/coflo141b/dining_nofit_1/generator.pt`, sha256 2cb1847c..3bd6). The light and the weights that worklog 160B made for LR3 and BMW27 stand on the fitted partition and do not fit this one. LR3, BMW27 and the Spaceship are still to be made.

Reviewer package: `evaluation/141B`.
