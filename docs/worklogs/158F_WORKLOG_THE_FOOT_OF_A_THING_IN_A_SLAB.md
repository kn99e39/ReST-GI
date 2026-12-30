# WL158F — The foot of a thing in a slab

Append-only record. A suffix of WL158 (after 158B, what covers a thing); the number is provisional, the owner classifies.

- Date: 2026-12-30, 21:04 to 23:06. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`.
- Authority: the comparison of the three Spaceship scenes (the owner, 2026-12-30: "원본, A4, A4 + 바닥 0.5의 세 장면으로 진행할까요?" — "그래도 좋아."), in whose first images the defect showed.
- **What kind of progress this is:** a defect repaired. No runtime optimisation, nothing about the reuse of learned factors.
- Code: canonical (`coflo/`), branch `wl158f_sunk_in_a_thing` from `f090410f`. Not merged.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed by this file.
- Scripts: `experiments/coflo158f/` (raw data in `results/spaceship/three/`, not tracked).

## 1. What was seen

In the Spaceship among pillars with a floor of reflectance 0.5 a dark band lay at the foot of every pillar, as high as the lowest row of its patches (0.25 m), 10 to 14 % under path tracing. My first reading, that the orders above the second were missing (there was no generator yet), was wrong: the other session composed 16 orders and the band stayed (`results/coflo140e/pictures/floor_orders.png`). Its guess, patches of 5 m on the floor, was wrong too: with 2.5 m the band is the same.

## 2. The cause

The floor of this scene is no plane but a closed slab, 61 m wide, from y = -0.009 to +0.036. The pillars stand at y = 0, so 14.5 % of their lowest patches lie in the slab, where no light comes.

1. **`Exposure` did not see that.** A point counted as covered when something lay close over it along the normal, or when all that it met around the normal was met from within. Along the normal of a pillar's side the way out of the slab is 30 m. So the dark strip was spread over the whole patch.
2. **Light from close by was not laid on the bare part of a cell.** Links from far weigh each of the 4 x 4 cells of a patch by its bare share. The entries close by went to the cells that are more than half bare, each in full, and to the others nothing. The lowest cells here are 42 % bare: they got no light from the floor beside them.

## 3. The repair

1. A closed mesh that a ray meets first from within holds the ray's begin: that is certain, whatever the direction. A point is covered, now also, when a closed mesh is met so on both sides at right angles to the normal, each within the length that the rule before had (`AROUND`, twice the size of the patch), under its conditions (the point in the thing's box, the patch's surface not altogether in it: a room covers nothing that stands in it). Whether a mesh is closed is read off its edges once (`KernelScene.closed`). No new number.
2. Every segment counts for the bare share of its own cell, and for those of the cells beside it that send no ray themselves, in equal shares (`cluster_relation.cu`, `Bare`). For patches without a cover nothing changes.

One pillar of the same size on such a slab, every order, 256 samples, ours / traced by the height above the slab's top (`one.py`):

| height, m | 0.21 | 0.18 | 0.16 | 0.13 | 0.10 | 0.08 | 0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| before | .965 | .946 | .932 | .929 | .933 | .941 | .945 |
| with the cover alone | .984 | .974 | .967 | .967 | .972 | .980 | .984 |
| with both | 1.003 | 1.000 | 1.001 | 1.004 | 1.009 | 1.017 | 1.021 |
| a pillar that stands on the slab | 1.003 | 1.003 | 1.003 | 1.006 | 1.011 | 1.018 | 1.022 |

## 4. In the scenes

Frame 0, 640 x 360, every order composed (16), 256 samples, no Reconstructor, against 32,768 path-traced samples (`orders_fine.py`):

| | PSNR, dB | error in blocks of 8 x 8 | foot of the left pillar, ours / traced | above it |
| --- | --- | --- | --- | --- |
| pillars, floor of 0.5, before / now | 37.46 / **37.70** | 2.90 / 2.73 % | .889 / .950 | .970 |
| pillars, before / now | 38.87 / **38.90** | 1.46 / 1.28 % | .957 / .986 | .990 |
| original Spaceship, before / now | 39.74 / 39.73 | 1.29 / 1.29 % | | |

By the protocols of worklogs 158E and 154B, `f090410f` / this branch: the Spaceship without a generator 16.2 / 16.4 ms at 4 samples, 39.63 dB both. The Dining Room by default (weights of worklog 141B, made before the repair) 16.11 / 16.29 ms at 4 samples, 39.62 / 39.68 dB; at 64 samples 40.27 / 40.33 dB. The points that lie in the box of another mesh are asked by more rays; that is the .2 ms.

Whether what is covered now lies in a closed mesh, by winding numbers (the solid angles of all its triangles; `winding.py`): of 4,000 newly covered points in the floor scene all, in LR3 99.6 %, in the Dining Room all 122. Of the points that stay bare .8, .4 and .2 % lie in one (before 1.3, .9 and .2 %).

## 5. What it changes for the generators

The covered share and the form factors are inputs of the Global generator. At the pose where each renderer starts:

| | patches | covered part another one on | F by more than 5 % on | all of F, relative L2 |
| --- | --- | --- | --- | --- |
| Spaceship among pillars (both floors) | 8,228 | 399 (by .10 in the mean) | 1,371 | 6.6 % |
| Spaceship, original | 4,516 | 207 (.06) | 1,171 | 7.0 % |
| LR3 | 7,152 | 154 (.30; cushions in the sofa) | 470 | 12.0 % |
| Dining Room | 4,107 | 2 | 425 | 6.1 % |

The change sits on the patches with a covered part. The generators of the three Spaceship scenes are trained after the repair (the other session waits for it); whether those of LR3 and BMW27 still serve is open.

## 6. Limits

- A thing whose mesh is not closed covers by the rule before alone.
- The size of the floor's patches is a matter of its own: with every order the scene with the bright floor has 37.46 dB with 5 m and 38.28 dB with 2.5 m (before this repair), at 23.5 and 27.6 ms a frame (4 samples, no generator, no Reconstructor). Not decided here.
- Stripes of 1 to 2 % along the borders of the pillars' patches, where the near floor lights them: not looked into.

## Tests

66 of 66 test files OK (`5ffea39f`, on an exported copy, 22:54). New: the foot of a pillar in a slab is covered, by as much as lies in it, and the light on its bare part is that of a pillar that stands on the slab (1.005; without the repair .75); a slab with a side missing is not closed.

## Added at 23:27: a launch that never ended

The other session found that the set-up of BMW27 stands still in the kernel `see` on LabServer69 (RTX 3090, driver 550.54.15): a link of whose 16 segments one is shorter than a ray can be. The source let such a segment pass without a trace; a launch that traces in an earlier turn of the loop and not in that one never came back there, even with one lane. The logic is right, so it is taken for the driver's compilation of the branch. Its patch, taken over here: such a segment sends a ray that asks nothing. The other session's check: BMW27's set-up goes through, 196,608 links as before to the bit. Here, on the 5080: the 1.55 million links of the Spaceship among pillars are the same to the bit at three poses (`links.py`).

Floors of 2.5 m in place of 5 m, on the repaired code (frame 0, every order; ms: a frame at 4 samples, no generator, no Reconstructor):

| | 5 m | 2.5 m |
| --- | --- | --- |
| original | 39.73 dB, 1.29 %, 16.8 ms | 39.80 dB, 1.26 %, 19.7 ms |
| pillars | 38.90 dB, 1.28 %, 23.9 ms | 39.12 dB, 0.96 %, 28.0 ms |
| pillars, floor of 0.5 | 37.70 dB, 2.73 %, 24.0 ms | 38.63 dB, 1.80 %, 28.1 ms |

## Added on 2026-12-31, 00:00: LR3 and BMW27, measured by the other session

On `1cccfc34`, no Reconstructor, 2 x 64 samples, error in blocks of 8 x 8 free of noise (standard error .1 %), before -> now:

- LR3 with the weights that it had (made on `f090410f`): at rest 3.56 -> 3.39 %, sofa moved by 40 cm 3.51 -> 3.38 %, on the sofa 4.86 -> 4.54 %; light per patch at held placements 2.12 % (2.09 on the former inputs). These weights still serve, which section 5 left open.
- BMW27 with weights trained on the repaired inputs: at rest 3.27 %, car moved by 10 % of its length 3.44 % (3.26 and 3.47 % on the former partition). With `price` 4e-4 and factors made anew: by default its first build does not fit into 12 GB.
