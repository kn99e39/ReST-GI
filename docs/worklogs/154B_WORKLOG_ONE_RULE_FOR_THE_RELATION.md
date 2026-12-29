# WL154B — One rule for the relation among the surfaces, by default

Append-only record. A suffix of WL154, whose option becomes the default here in a simpler form; the number is provisional, the owner classifies.

- Date: 2026-12-29, about 19:15 to 20:07. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6).
- Authority: the owner, 2026-12-29: "clustering은 휴리스틱이라고 했었나?", "애초에 clusters 옵션을 contribution으로 내세울 생각은 없었어. 내 말은, 이걸 정당화 시킬 수 있느냐야."; and after the answer of section 2: "방금 얻어낸 방식을 기본값으로 하게끔 해."
- **What kind of progress this is:** Runtime Optimization, by a known technique, and a simpler method to describe. It is no contribution of the paper by itself, and nothing about the reuse of the learned Global factors.
- Code: canonical (`coflo/`), branch `wl154b_clusters_by_default`, measured commit `cc36f82c`; the trial of section 2 on the code before, `e6f78182`.
- Development measurements. No protocol was frozen and no verdict is given. The default is adopted by the owner's words above; nothing else is closed or adopted by this file.
- Evaluation: `evaluation/154B/`. Scripts: `experiments/coflo154b/`, `experiments/coflo155a/default.py`; raw data in `results/cluster_rule/` (not tracked).

## 1. Result

| Dining Room, 512 x 512, all five groups move, nothing asked of the renderer | before: links between every two patches | now: one rule |
| --- | --- | --- |
| ms a frame with the Reconstructor, 1 sample a pixel | 40.8 | 16.8 |
| ms a frame with the Reconstructor, 2 samples a pixel | 41.6 | 17.4 |
| ms a frame with the Reconstructor, 4 samples a pixel | 42.9 | 18.2 |
| PSNR with the Reconstructor, sRGB, white at 1, dB, 1 sample a pixel | 36.14 | 36.22 |
| PSNR with the Reconstructor, sRGB, white at 1, dB, 2 samples a pixel | 37.92 | 38.03 |
| PSNR with the Reconstructor, sRGB, white at 1, dB, 4 samples a pixel | 38.99 | 39.13 |
| PSNR without the Reconstructor, dB, 1 sample a pixel | 25.69 | 25.71 |
| PSNR without the Reconstructor, dB, 4 samples a pixel | 31.49 | 31.53 |
| PSNR without the Reconstructor, dB, 64 samples a pixel | 35.34 | 35.44 |
| device memory of torch at most, GB | 5.5 | 4.6 |

"Before" is worklog 151A.

## 2. Which values of worklog 154 are needed

Worklog 154 joined two clusters by one link where the one that sends fills no more than one direction bin as the other one sees it. That limit follows from the state, which does not tell the directions within a bin apart. Two more values had been chosen by hand: a receiver could fill four bins, and a receiving cluster could be as large as the patches on which half of the scene's area lies. The second hangs on the whole scene, as `small` did (worklog 156). Both were varied on the code before the change:

|  | Dining Room: ms a frame, 1 sample, without the Reconstructor | without noise, dB | blocks of 8 x 8 pixels off path tracing, % | LR3, n = 2: blocks off, % | an update, ms |
| --- | --- | --- | --- | --- | --- |
| links between every two patches | 40.1 | 40.68 | 5.28 | no room in 12 GB | no room in 12 GB |
| worklog 154: receiver 4 bins, largest receiving cluster by half of the scene's area | 15.5 | 40.85 | 5.19 | 7.61 | 48.4 |
| .. receiver 1 bin | 15.7 | 40.84 | 5.17 | 7.67 | 48.3 |
| .. receiver 2 bins | 15.6 | 40.86 | 5.18 | 7.64 | 48.2 |
| .. receiver 8 bins | 15.7 | 40.85 | 5.30 | 7.61 | 49.0 |
| .. largest receiving cluster x 0.5 | 16.2 | 40.85 | 5.12 | 7.61 | 49.0 |
| .. x 2 | 15.4 | 40.39 | 5.25 | 8.89 | 46.2 |
| .. of any size | 17.3 | 39.19 | 5.48 | 18.80 | 54.9 |
| a patch alone receives, 4 bins | 16.3 | 40.85 | 5.13 | 7.61 | 49.2 |
| a patch alone receives, 2 bins | 16.2 | 40.86 | 5.11 | 7.64 | 48.7 |
| the rule: a patch alone receives, 1 bin | 16.2 | 40.85 | 5.10 | 7.67 | 48.7 |

- **The receiver's four bins do nothing:** from one to eight bins the image stays the same in both scenes.
- **The size limit matters only because clusters receive.** Without it the light on walls loses the resolution of their patches (LR3: 18.8 % off in place of 7.6). If no cluster receives, no limit is needed, for 0.6 ms a frame.
- So the rule is: *one link where neither end fills more than one direction bin as the other one sees it, rays for what is closer.* A patch receives; a patch or a cluster sends.
- Links between every two patches are no nearer to path tracing in the Dining Room. In LR3 they did not find room within the 12 GB that a run may take.
- The borders of the patches on the ceramics jump more with links from clusters (worklog 154: 57 against 39 %). That is no larger error: against path tracing at frame 0 the ceramics are 10.9 % off (relative L2 of the pixels) with 100.1 % of the light, with links between every two patches 10.7 % and 96.7 % (`ceramics.py`, 1,012 pixels; clusters as in worklog 154).

**Prior work** (abstracts and search results of 2026-12-29; the papers were not read, to be checked before a quotation). Links between the levels of a hierarchy: Hanrahan, Salzman, Aupperle 1991. Clusters of objects: Smits, Arvo, Greenberg 1994, who keep a bound of the error; Sillion 1995. Nearest to ours in form: Christensen 2008, *Point-Based Approximate Color Bleeding*: near surfels by rays, far ones by clusters under a limit of their solid angle. Links that an edit touches: Drettakis, Sillion 1997.

## 3. Another scene

The light scattered twice (n = 2), by default, without a generator, against 2,048 path-traced samples:

|  | patches | blocks of 8 x 8 pixels off, % | light, % | an update after a thing has moved by a centimetre, ms | device memory, GB |
| --- | --- | --- | --- | --- | --- |
| LR3 | 7,052 | 7.67 | 100.68 | 43.1 (table) | 6.5 |

BMW27 (17,797 patches) was started too and did not find room: at the first build an outgoing state asked for 1.2 GB more with 10.8 of the 12 GB taken that a run may take (`results/cluster_rule/final/bmw27.log`). So it is not known how the rule does there.

## 4. What changed

- `FirstHitRenderer(clusters="auto")` is the default: the rule where the kernels trace the scene, all surfaces are meshes in atlas charts or rectangles, the patches are 32,768 at most, the source state does not come from the relation and the generator reads form factors; else links between every two patches as before, and `renderer.unclustered` says why. `clusters=False` asks for those, `clusters=True` or a dict of settings refuses with the reason where it cannot be had.
- When an emitter is edited so that the kernels no longer know the scene, the relation is made anew as links between every two patches.
- `ClusterRelation`: `eps_r` is 1, the size limit is gone, links arrive at patches alone. The code by which clusters received is taken out (what arrives is held for patches, not for all nodes).
- The scripts of worklogs 150 to 155A that name `small` get `clusters=False` unless they ask for clusters.
- What a generator reads changes in value, not in kind: its form factors come from this relation now, in every scene where it is on. The Dining Room's generator was trained with links between every two patches and was not trained again.

## 5. Limits

- The rule gives no bound of the error. That it is as good as links between every two patches is measured, with the whole image in one scene.
- Not varied: the sixteen segments of a link, the 16 x 16 directions in which it is known what a cluster shows, one ray from each of 4 x 4 cells in every bin.
- Scenes with glass, media, analytic shapes or materials that the kernels do not know (the Spaceship's canopy, the Playground's spheres) keep links between every two patches.

## Tests

64 of 64 test files pass on cc36f82c (exported copy, four processes side by side, 2026-12-29 19:57 to 20:07). The later commit of this record changes no code of the package.
