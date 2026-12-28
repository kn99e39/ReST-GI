# WL154 — Links between clusters of patches, rays for what is near

Append-only record. A new number, since it changes how the relation among the surfaces is made; the number is provisional, the owner classifies.

- Date: 2026-12-28, 16:00 to 19:00. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-28, 15:58, "진행해줘." to the question whether links between clusters of far-away patches should be built as an option of Canonical CoFLO and measured on the local 5080, time and error. It serves the owner's target of 2026-12-27 for the whole frame ("적어도 20ms까진 확보해줘").
- **What kind of progress this is:** Runtime Optimization. The relation of the geometry is kept through an edit further than before (section 2); the reuse of the learned Global factors is what it was.
- Code: canonical (`coflo/`), branch `wl154_cluster_links`, measured commit `b892f8dd`. An option, off by default: `FirstHitRenderer(clusters=True)`. The training, the generator with position octaves and the Dr.Jit camera are the ten uncommitted files of worklog 140A, used as a copy, unchanged. The generator is that of WL150, not trained again.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/154/`. Scripts: `experiments/coflo154/`; trials and raw data in `results/coflo154/` (not tracked).

## 1. Result

| ms a frame, all five groups move, one sample (medians of 40 frames, each stage awaited) | smallest patches flat: links | clusters | as it is: links | clusters |
| --- | --- | --- | --- | --- |
| whole frame | 64.7 | 41.4 | 126.6 | 84.2 |
| relation brought to the new poses | 17.6 | 5.7 | 17.8 | 5.9 |
| coupling | 17.5 | 6.2 | 50.0 | 20.8 |
| form factors and inputs of the generator | 1.1 | 0.9 | 1.1 | 0.9 |
| light from the sources | 9.0 | 9.0 | 21.1 | 21.2 |
| chains | 6.5 | 6.5 | 6.6 | 6.6 |
| responses | 3.6 | 3.6 | 12.9 | 11.9 |
| generator | 3.3 | 3.3 | 8.3 | 8.4 |
| joins of the read state | 1.1 | 1.1 | 3.0 | 3.0 |
| camera pass and state read | 4.0 | 3.9 | 4.3 | 4.2 |
| whole frame, nothing awaited inside | 64.5 | 40.7 | 125.9 | 83.2 |
| device memory of torch at most, GB | 5.9 | 4.8 | 12.0 | 10.9 |

The images without noise (256 samples; frames 0, 16, 32) against 8,192 path-traced samples, both with the scene's pixel filter (section 5):

| % | smallest patches flat: links | clusters | as it is: links | clusters |
| --- | --- | --- | --- | --- |
| median pixel, of the image mean | 0.90 | 0.92 | 0.90 | 0.92 |
| relative L2 of 8 x 8 blocks | 5.67 | 5.50 | 5.73 | 5.51 |
| relative L2 of the pixels | 11.98 | 11.93 | 12.06 | 11.95 |
| light | 99.79 | 99.78 | 99.81 | 99.79 |

The same with the camera's own pixel filter, as worklogs 150 to 153 measured:

| % | smallest patches flat: links | clusters | as it is: links | clusters |
| --- | --- | --- | --- | --- |
| median pixel, of the image mean | 1.01 | 1.02 | 1.02 | 1.02 |
| relative L2 of 8 x 8 blocks | 6.18 | 5.82 | 6.22 | 5.83 |
| relative L2 of the pixels | 18.10 | 17.89 | 18.18 | 17.91 |
| light | 99.79 | 99.78 | 99.82 | 99.79 |

| jump of the state's light at the borders of patches, % of the image mean (rms) | smallest patches flat: links | clusters | as it is: links | clusters |
| --- | --- | --- | --- | --- |
| lamp shades | 3.4 | 3.2 | 3.5 | 3.2 |
| chairs | 13.0 | 10.0 | 12.7 | 10.0 |
| ceramics | 39.1 | 57.4 | 38.9 | 57.6 |
| walls, floor, table | 3.0 | 3.0 | 2.9 | 3.0 |

The jumps on the ceramics are larger. They lie where the spout of the teapot leaves its body (`results/coflo154/jump_where.py`): the spout now takes the light of the sunlit jug beside it, and is brighter than the body behind it. How much brighter it should be was not measured.

## 2. What was built

1. **Clusters** (`coflo.transport.clusters`). The patches of every surface in a binary tree. For every patch as a member of every cluster above it, and for 16 x 16 directions, the area that it shows to somebody outside of the cluster's ball past the surface's own mesh. Found once by rays (1.0 s, 65 MB, 34 thousand rows); no pose, light or arrangement is in it, so it holds when the object or the lamp is turned
   (the owner's rule of the same day).
2. **Far** (`coflo.transport.cluster_relation`). A pair of clusters stands as one link when the one that sends fills no more than one direction bin as the other one sees it, the one that receives no more than four, and all pairs of their patches are as far apart. A receiving cluster is no larger than the patches on which half of the scene's area lies (0.56 m here), so that a wall keeps the resolution of its patches.
   A link has one direction, one distance and the share of sixteen segments that pass.
3. **Near.** Every patch looks around with 1,024 rays, one from each of its 4 x 4 cells in every direction bin. What the sixteen rays of a bin meet on one patch that is too close for a link is one entry, with a note of the cells that see it.
4. **What is kept.** Between shapes that never moved, links, the segments that pass and the ends of the rays are found once. At an update a link or a ray asks the moving shapes, and these alone, if its way meets the box of one; links and rays of the moving shapes are made anew. This is the division of WL151 for the light of the sources, now for the relation. A frame of all five groups: 1,066,078 of
   1,263,149 links kept, 282,512 asked with up to sixteen rays each, 356,960 rays from patches. (Links of every two patches: 17,928,994, of which 2.3 M were made anew at every frame.) After an update links and entries are those of a start at the same poses, to the last bit.
5. **The coupling** reads 539,906 entries in place of 9,448,130, and takes the links in four steps: what each patch sends in the directions of the map, what each cluster shows of it, the links, and what the clusters receive onto their patches by what these show. The same is written on tensors for dense states; the tests compare the two.
6. The generator gets form factors between patches as before: links are dealt out to the pairs of their patches.

## 3. What had to be right (frame 16; steps in `results/coflo154/NOTES.md`)

- The accuracy was tried before any kernel was written: the entries of far pairs in the relation of now were replaced by what a pair of clusters would bring. With one visible share for all the state lost 9 % of its light. The cause was not the size of the clusters but patches that their own object hides: the inner layers of the chairs' shells and the insides of the ceramics count as seen, and hold another light. With what
  each patch shows past its own mesh the loss was 0.7 %.
- To take a link apart wherever its segments pass in part is as exact, and spares only 23 % of the entries: most pairs in a furnished room see each other in part.
- What was left then were the links between close patches, 3.2 M entries, most of them from a sixteenth of a patch and less. Coarser splits blow the light up (the shares of a patch's directions sum to more than one). Rays from the patches need a seventh of the entries, their shares cannot sum to more than one, and the error was as small.
- Two losses of the first version: the ends of the segments came from a table of directions that had none at grazing angles (6 % of the state's light), and what is read between the directions of a map is too small by one percent for a cosine. Both are cured.

## 4. How far is far

| limit of what is far, direction bins | links | median % | 8 x 8 blocks % | light % | update ms | coupling ms |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 1.96 M | 0.97 | 5.87 | 99.89 | 6.8 | 6.8 |
| 0.7 | 1.59 M | 0.99 | 5.92 | 99.85 | 6.1 | 6.6 |
| 1 (used) | 1.26 M | 1.03 | 5.98 | 99.76 | 5.5 | 6.3 |
| 1.5 | 0.94 M | 1.07 | 5.99 | 99.71 | 5.2 | 6.4 |
| 2 | 0.76 M | 1.10 | 6.00 | 99.67 | 5.7 | 6.4 |
| 3 | 0.56 M | 1.26 | 6.12 | 99.65 | 4.8 | 6.1 |
| 4 | 0.45 M | 1.37 | 6.25 | 99.62 | 4.7 | 6.1 |

(Three frames, 96 samples, the camera's own pixel filter; links of every two patches: 1.02, 6.33, 99.77.) The time hangs little on the number of links.

## 5. The pixel filter

The path-traced references of this scene were made with the filter of its file, a tent two pixels wide; the first-hit camera has a box of one pixel. Found by the session "Projects 폴더 접근 권한" on the same day and checked here: at the edges of things this difference counted as our error in worklogs 150 to 153. `experiments/coflo154/clusters.py` renders 4 x 4 sub-pixels and weighs them with either filter. Comparisons
between two of our settings are hardly touched; the camera was not changed.

## 6. What this does not do

- It needs the scene for kernels, with surfaces that are meshes in atlas charts with tables, or rectangles. Everything else keeps the links.
- The median error is higher by 0.02 % of the image mean. Rays from close by are a fixed pattern of sixteen a bin. With the contrast turned up they leave blotches of 3 to 4 % of the image mean on the wall beside the sunlit corner, as large as the bands along the patches that the links leave there (`results/coflo154/blotches2.png`); in the image neither is seen.
- Some updates take 8 to 11 ms. That is the cover of the patches (`coflo.transport.exposure`), which computes the grid of a patch when a shape first comes near it, as before.
- A glossy receiver takes the light from afar in one local direction for the whole patch (with links: for a quarter of it).
- A shape that moves for the first time leaves what stands, and the kept part is made anew once: 25 to 34 ms in place of 5 to 6 (`results/coflo154/stand_time.py`).
- The frame is at 41.4 ms, not at 20. What it has left: light from the sources 9.0, chains 6.5, coupling 6.2, relation 5.7, camera 3.9, responses 3.6, generator 3.3.

## Tests

54 files OK, none not (every test file of the package, on an exported copy of the measured commit)
