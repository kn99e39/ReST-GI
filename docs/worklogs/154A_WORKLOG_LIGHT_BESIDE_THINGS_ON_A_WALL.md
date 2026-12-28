# WL154A — The light beside things that stand on a wall or hang there

Append-only record. A suffix of WL154, whose links between clusters laid the light wrongly; the number is provisional, the owner classifies.

- Date: 2026-12-29, 02:30 to 05:05. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Occasion: a message of the session that trains the generators on LR3 and BMW27 (its worklog 140B, 5.1): LR3 drawn through links between clusters had dark bands on the wall over the skirting board, around the shelves and the picture, whatever the generator; and an update of these scenes was slow for one reason, the test for covered
  parts. Nobody asked for this batch; it repairs what WL154 made, under the standing autonomy of the owner's direction of 2026-12-26.
- **What kind of progress this is:** the image of the states, and Runtime Optimization on scenes whose lamp is a mesh. Selective reuse of the learned Global factors: the rule is as before; the form factors that the generator reads change on patches of which a closed mesh covers a part (section 4).
- Code: canonical (`coflo/`), branch `wl154a_covered_parts`, measured commit `8e9d7520` against `50e5cb58`. Options: `clusters=True`, `small=0.04`, in the Dining Room also `sky="points"`: all off by default.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/154A/`. Scripts: `experiments/coflo154a/`; trials and raw data in `results/lr3_bands/` (not tracked).

## 1. Result

| LR3, 640 x 360, 7,052 patches: the light scattered twice (order n = 2, no generator), without noise, against 2,048 path-traced samples | before | after |
| --- | --- | --- |
| relative L2 of blocks of 8 x 8 pixels, % | 13.08 | 7.82 |
| the same on the walls alone, % | 9.72 | 4.48 |
| light of the image, % | 97.90 | 100.52 |
| an update after the sofa has moved by a centimetre, ms (no generator) | 258 | 44 |

| Dining Room with its learned state, without noise, frames 0, 16, 32 against 8,192 path-traced samples, the scene's pixel filter | before | after |
| --- | --- | --- |
| PSNR, sRGB, white at 1, dB | 40.64 | 40.86 |
| median pixel, % of the image mean | 0.92 | 0.91 |
| relative L2 of blocks, % | 5.48 | 5.22 |
| relative L2 of the pixels, % | 11.89 | 11.68 |
| light, % | 99.79 | 100.09 |

| Dining Room, all five groups move, ms a frame (medians of 80, nothing awaited inside) and PSNR of images of a frame (sRGB, white at 1, eight a frame) | before | after |
| --- | --- | --- |
| 4 samples a pixel | 19.04 ms, 31.56 dB | 19.20 ms, 31.60 dB |
| 4 samples, with the Reconstructor of WL155 | 19.72 ms, 38.97 dB | 19.83 ms, 39.11 dB |
| 1 sample a pixel | 17.64 ms, 25.66 dB | 17.66 ms, 25.66 dB |
| 1 sample, with the Reconstructor | 18.19 ms, 35.99 dB | 18.22 ms, 36.06 dB |

The error of the whole picture of LR3 with a trained generator (7.0 % in 140B) was not measured again: the generators of 140B lie on another machine.

## 2. What was wrong

Followed on one patch of the wall, 25 cm high, 71 % of it behind the skirting board: true light over the board 0.18, read 0.05 (`results/lr3_bands/patch_look.log`).

1. **What covers a part of a patch was not found.** The test looks 3 % of the patch's size up (7.5 mm there). A box or a sphere in closed form knows its inside; a mesh does not. The board is a closed mesh with its back in the wall and its front 19 mm away. So the state of the patch was the mean of a lit and a dark part.
2. **The light from far away was laid wrongly** (WL154). A link between clusters passes by the share of its sixteen segments that arrive, for that patch about a quarter. The light was then laid evenly on all sixteen cells of the patch: also on those behind the board, and on those in the shade of a shelf or the picture. With 1. alone mended the wall read 0.09.

## 3. What was done

1. `coflo.transport.exposure`: with the scene for kernels a point also counts as covered where the first thing over it is met from within, and in sixteen directions around the normal, too, a side is met from within before the way is twice the patch's size long. Which side is which is told by the hit (`Hit.back`) and the sign of the volume that a mesh encloses. In a room the walls are met from within as well, but further
   away. The test runs on kernels where a lamp is a mesh, too: the update of LR3 took 258 ms, mostly for this test on tensors.
2. `cluster_relation.cu`: the rays that every patch sends around itself know which of its cells see past what is near, direction bin by direction bin (`clear`). Light from far away goes to these cells alone, taken so that the link brings as much as it says (`lay_out`), and to a covered cell as much as is bare. From frame to frame it is made again for the clusters with a patch that sees otherwise than before: some
   500 of 8,057 nodes, 0.04 ms.
3. A patch that the coarse grid of the cover test finds covered all over is not asked on the fine one.

In a test room where everything but the things on the floor and the wall is equally bright, the light that arrives is 5 % off what rays count (11 % before), on patches in a thing's shade 17 % (38 % before).

## 4. What this does not do

- The light lies on 4 x 4 cells of a patch. Within a cell beside the picture it is still too even: a thin dark line stays there.
- A closed mesh whose triangles go round the other way is found but for a strip where it stands flush with another surface.
- Things whose front is met from outside through a gap wider than 3 % of the patch's size are not covers; what lies behind them is treated as shade, by the cells.
- **For generators trained on form factors of this relation:** on patches of which a closed mesh covers a part the form factors are now those of the bare part, others than before. In the Dining Room, whose generator was trained on the links of WL150, nothing got worse. On LR3 and BMW27 (trained by 140B on `a124b8bb`) it is not measured.

## Tests

57 files OK, none not (every test file of the package, on an exported copy of the measured commit). New: closed meshes on a floor and a wall, as they are and with their triangles turned; the light against rays; the sides of a hit; an update against a new start holds for the new numbers to the last bit.
