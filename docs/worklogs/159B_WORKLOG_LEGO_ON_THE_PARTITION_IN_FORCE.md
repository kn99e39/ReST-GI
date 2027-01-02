# WL159B — Lego on the partition in force

Append-only record. A suffix of WL159; the number is provisional, the owner classifies.

- Date: 2027-01-02, 14:39 to 15:25. Machine: the local PC (RTX 5080), environment `external/8dna26/.venv-cu128`; `coflo/` of `1622738e`, unchanged.
- Authority: the owner, 2027-01-02, on a picture of worklog 159A: "별 모양 남아있는 걸 보니 예전 Partition 썼나본데. 이런 식으로 이미 deprecate시킨 것의 결과를 들고 오면 내가 곤란해."
- **This takes the place of the pictures and numbers of worklog 159A**, which were made on the carrier of worklog 144 (8,693 patches, borders along mesh edges), given up with worklog 141B.
- **Runtime Optimization:** the walks through the medium by the kernels (worklog 159A), now on this partition. **Global Factor Selective Reuse:** nothing; there is no generator for Lego.
- Evaluation: `evaluation/159B/`. Scripts: `experiments/coflo159/`. Raw data: `results/lego/kept_141b`, `results/lego/sss_fast/now_141b`.

## 1. Result

512 x 512, two orders of light, no generator, no Reconstructor; 32 samples; PSNR on the pixels of the model, shown image; the time with 4 samples, median of 12 frames in motion.

| | frame 0 | frame 16 | frame 32 | mean | ms a frame |
| --- | --- | --- | --- | --- | --- |
| partition in force, 8,575 patches | 20.40 dB | 20.55 | 20.44 | **20.46 dB** | 66.2 |
| worklog 141B, the same partition, RTX 3090 | | | | 20.54 | |

- The stars around the studs of the bucket are gone.
- 67 million walks and the node kernel for the 2,687 yellow patches: 8 s.
- The picture is still far from the reference: red has 65 % of its light, green 84 %, blue 97 %. Two orders are not enough for this scene.

## 2. What had to be done

- **The partition.** `specs.py` and `charts.py` cut the meshes by the atlas as it is (19 minutes on 4 processes); `lego.py` reads that carrier alone and no longer the one of worklog 144.
- **Memory.** Worklog 141B had this partition beyond the 12 GB that a run may take on the RTX 5080. Two things bring it under: the medium's kernel is fitted in a run of its own (`kernel.py`), and the charts' own tables for looking up a place go to the host once the kernels have theirs (`Lego.lean`, 1.1 GB). On the old carrier the picture with and without the second is the same number for number.
- **A material that answered nothing.** The first picture had 19.0 dB: the state of the sand-coloured plate was zero. `MaterialGroups.representatives` chooses one patch for a material, and the response compiled at patch 3984 was zero; nothing says so. `lego.py` now takes the next patch and stops if none answers. The cause in `coflo/physical/mesh_scene.py` is left to the session that has `coflo/` at present. In the kept responses of the three Spaceship scenes, LR3, BMW27 and the Dining Room only materials of reflectance 0 are zero.

## 3. Open

- One pixel of frame 16 and three of frame 32 have a red value of 1e26 and more, on the old partition too. PSNR, which clips, does not show it. Cause not looked for.
- One fit, one seed; no comparison of speed or quality with other fits is made here.
