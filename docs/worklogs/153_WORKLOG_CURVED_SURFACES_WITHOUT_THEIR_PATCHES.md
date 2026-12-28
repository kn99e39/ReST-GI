# WL153 — Curved surfaces without their patches

Append-only record. A new number, since it changes how the camera sees the state on every curved surface; the number is provisional, the owner classifies. (152 is kept, also provisionally, for the running work on the time of a state build.)

- Date: 2026-12-28, afternoon. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-28, with a picture of the Dining Room at one sample: "조명이랑 주전자를 보면 Patch Boundary가 나타나버리는데. 이건 어떻게 못해?"
- **What kind of progress this is:** image quality. Not runtime (a frame takes 1.9 ms more with the smallest patches flat, 2.6 as it is), and nothing about the reuse of the learned Global factors.
- Code: canonical (`coflo/`), branch `wl153_light_on_curved_patches`, commit `b3096fc9`. On by default: `FirstHitRenderer(curved=True)`; `curved=False` is what was before. The training, the generator with position octaves and the Dr.Jit camera are the ten uncommitted files of worklog 140A, used as a copy, unchanged.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/153/`. Scripts: `experiments/coflo153/`; trials and raw data in `results/coflo153/` (not tracked).

## 1. Result

How much the light of the state jumps from one pixel to the next where two patches of one surface meet, beyond how it changes inside of the two (root mean square over the pairs of pixels in frames 0, 16 and 32, % of the image mean):

| % | smallest patches flat: before | now | as it is: before | now |
| --- | --- | --- | --- | --- |
| lamp shades | 13.1 | 3.3 | 12.3 | 3.3 |
| chairs | 18.4 | 12.8 | 18.7 | 12.5 |
| ceramics | 56.8 | 38.1 | 55.9 | 37.7 |
| walls, floor, table | 3.0 | 2.9 | 3.0 | 2.9 |

The figures 01 and 02 show the lamps, the jug, the teapot and two chairs from the camera's eye, three to four times enlarged, before, now and path traced. On these views (`results/coflo153/left_over.py`) the jumps between two large patches fall from 67 to 12 and from 48 to 8 % of the view's mean on the two lamps, and from 177 to 66 % on the jug and the teapot. Where one of the two patches is a strip or a small part (a rim, a spout, a handle) they are nearly as they were: ceramics 273 to 272 %, chairs 73 to 66 %. That is most of what the table has left.

The images without noise (256 samples; frames 0, 16, 32) against 8,192 path-traced samples:

| % | smallest patches flat: before | now | as it is: before | now |
| --- | --- | --- | --- | --- |
| median pixel, of the image mean | 1.01 | 1.01 | 1.01 | 1.01 |
| relative L2 of 8 x 8 blocks | 6.62 | 6.32 | 6.68 | 6.37 |
| relative L2 of the pixels | 18.5 | 18.0 | 18.6 | 18.1 |
| light | -0.24 | -0.23 | -0.22 | -0.21 |

| ms a frame, all five groups move, one sample (medians of 40 frames, each stage awaited) | smallest patches flat: before | now | as it is: before | now |
| --- | --- | --- | --- | --- |
| whole frame | 62.7 | 64.6 | 124.5 | 127.1 |
| link update | 17.6 | 17.5 | 17.7 | 17.9 |
| coupling | 15.8 | 17.4 | 47.3 | 50.7 |
| joins of the read state | 0.4 | 1.1 | 4.5 | 3.0 |

## 2. What was wrong

Three things, found one after the other on near views of frame 0 (`results/coflo153/near.py`, `across.py`) and on a bench without the GPU (`cpu_borders.py`, `cpu_final.py`: the jug, a lamp and a chair alone, under a light that is known).

1. **A link's light lay evenly on its receiver.** An entry of the link relation is one number for a patch or a quarter of it. On these surfaces a patch is large for its bend: the normals turn by 90 to 150 degrees over the patches of the jug, the lamps and the chairs. So the light had no shape inside of a patch, and the next patch began with another light.
2. **A surface that holds two kinds of states was not joined at all.** The assembled readout joins the nodes of two patches that are one point with one frame, but only on a mesh of which all patches hold the same. With the smallest patches flat (WL150B) the lamps, the chairs and the ceramics have patches with the flux alone beside patches with the light by direction: also their nodes that match were left apart. This is a defect of that option that was not
   noticed then.
3. **Most borders of curved surfaces have no matching nodes.** Each chart has a lattice and a tangent of its own (jug: 4 of 384 border nodes match one of another patch).

With the light of patches without direction (a trial) all borders vanished once 1 and 3 were cured; with direction they did not, until the directions were turned from the frame of one patch into that of the other.

## 3. What was built

1. **The fan of an entry** (`coflo.transport.links_kernels`, `fans`). The coefficient of a link is the mean over sixteen segments, which start in the 4 x 4 cells of the receiver's element, with the normal that the surface has there, and pass or do not. These sixteen numbers are now kept with the entry (a byte each) where the receiver bends. No ray and no link is added, and the coefficients are the same.
2. **The coupling whose result is looked at** (`coupling_kernel`, `LinkCoupling.apply(seen=True)`) lays the light of an entry on the 4 x 4 cells of the receiver's patch by its fan. A patch that holds the light by direction keeps the directions of the whole element; the amount at every node is taken by the ratio of the light that lies there to the light that would if it lay evenly. The first coupling, whose
   result is only passed on, is as before.
3. **The borders** (`coflo.transport.borders`). At a border every patch that meets there says something about the point, and the common value is their mean, each by the mass of its hat, and less with its distance. A node takes the mean of the common value over its hat along the outline of its patch, twice. Nodes that are one point are joined as before. Numbers of directions are turned about the common normal first: waves in azimuth by
   their phase, direction nodes by a shift. At a crease (normals more than 0.15 rad apart) nothing is joined. All of it is found once for a surface and holds no pose.
4. **Links from patches without light are passed over** (`SplitField.unlit`): a patch that the sources do not reach sends nothing in the first coupling, one that reflects nothing never does. This changes no result; it takes time off both arms of the tables above (the frame before this record: 64.6 and, two commits earlier, 135.2 ms).

## 4. On the way

- Links with a slope over the receiver (closed form at four places; `results/coflo152/NOTES.md`, not merged) had cured the step on the lamp and halved that on the jug, at 10 ms a frame. The segments know more (they are sixteen, and know what stands in between), and to ask them costs no ray.
- The first form of the borders weighed a patch by the inverse of its size, as an interpolation between the two centroids would: the thin strips at the rims of the chairs then threw their light a quarter of a patch inwards. By the mass of the hats the small patch follows the large one.
- The first form took the common value at the node's own point. A chart with a round outline begins with a point, and where a third patch begins, a node beside it did not know of it. Means over the outline need no such cases (bench, jump on the jug: 29.2 % without, 22.1 % by points, 16.1 % by means, 13.1 % by means taken twice).
- A third round of means blurs more than it joins (bench, error at the borders of the jug: 28.6, 30.2, 31.6 % after one, two and three; 29.2 % before).
- Two dark spots came up on the back of a chair: its shell has two layers a few millimetres apart, and the back of the inner one, which is dark, has the normal of the outer one's front. Only patches that have a triangle or a vertex in common, on the same side, are joined now; a test holds two such layers apart.
- What it cost: the first version took 5.9 ms a frame with the smallest patches flat. An entry gave to sixteen cells that the entries beside it gave to as well; now the entries are gathered receiver after receiver (`lie`), and the sums over the numbers of a node are split among lanes.

## 5. What this does not do

- The light that a glossy patch mirrors still comes from one direction for the whole element of a link. The reflection of the painting on the lamp is there, in the resolution of a quarter of a patch.
- The ceramics are still too dark by a few percent (`results/coflo152/NOTES.md`): this is not a matter of the borders.
- The states that are coupled on are as they were. Grid partitions of meshes and dense states are joined as before.
- At strips and small parts the jumps are nearly as before (section 1). The surface turns there within a pixel or two, and the light with it; how much of the jump is right was not found out. (Path tracing gave no number to compare with: where our direct light is taken from its image, what is left at the edges of the sun's stripes jumps some ten times as much.)


## Tests

All 53 test files of the package hold: 52 on an exported copy of the measured commit, the 53rd (tests/test_coflo_first_hit_renderer.py) after its comparison by hand was given the same options as the renderer now has. New: tests/test_coflo_borders.py (7 tests), and one or two in the files of the links, the split states and the first-hit tracer.
