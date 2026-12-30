# WL159 — Media in the first-hit renderer, and the first Lego

Append-only record. The number is provisional, the owner classifies.

- Date: 2026-12-30, 01:55 to 03:05, partition 13:15 to 13:30; merged at 13:30. Machine: the local PC only (RTX 5080), environment as in worklog 158A.
- Authority: the owner, 2026-12-30: "SSS는 왜 또 안받니? Canonical CoFLO는 SSS도 받잖아"; "2, 3 진행해줘." (01:53) to connecting media to the fast path; "1, 2 승인, 3은 일단 현행 Patch Partition 결과를 렌더링해서 나한테 보여줘." (13:14) to the merge.
- **Runtime Optimization:** scenes with a medium, or with glass that absorbs, by the kernels. **Global Factor Selective Reuse:** nothing measured; there is no generator that this renderer can load for Lego.
- Code: canonical, branch `wl159_media_in_the_fast_path`, `37ec6b7c` to `8cd6aad7`, in `Canonical_CoFLO` as `f03698fa`.
- Development measurements, no verdict. Nothing is closed by this file. Evaluation: `evaluation/159/`. Scripts: `experiments/coflo159/`; raw data in `results/lego/` (not tracked).

## 1. Why

States, compositions and `TransportCamera` have known media since worklogs 139 and 144. `FirstHitRenderer`, the entry point that worklogs 145 to 158 made fast, refused them: on the boundary of a medium the camera needs the order n = 1 from the state, which it did not keep. An answer to the owner had put this as "the renderer does not take this material".

## 2. What was done

- **The order n = 1 on the boundary.** What the medium sent at the first response is added to the read state there. The camera then reads one state, as everywhere.
- **Through a thin medium** the camera goes on without a collision, with the transmittance of the way, to what lies behind.
- **The scene for kernels** knows the boundary of a medium (`scene_kernel.cuh`, BODY) and glass that absorbs inside, in the camera and in the chains. Both used to send a scene to Mitsuba.
- **A node kernel's response as products of matrices** (`medium_nodes.CompiledNodes`): a few numbers a node for the light that arrives and that leaves (Lego: 6 and 51), between them a sparse matrix of the positions (13.5 million entries) and one of the light that crosses without a collision (10.0 million). That light leaves where it does, but with the directions of what is scattered there.

## 3. Checks

| | |
| --- | --- |
| kernels against Mitsuba, one state, thin medium and absorbing glass | light 0.04 %, blocks 0.2 % of the camera's part and 0.1 % of the state's: noise |
| a thick ball between lamps against volpath | light +1.9 %, blocks 15 % (patches three quarters of the radius wide, a kernel of 8 million walks) |
| matrices against the sampled operator | light -0.3 %, blocks 2.6 % |
| Dining Room | images the same but for rounding, 18.4 -> 18.5 ms |

A thin ball (1 to 2.4 mean free paths of radius) is up to 1.6 times too bright on its lit side: the node kernel leaves out where light came from. That is a limit of the kernel (worklog 144), not of the connection.

## 4. Lego in motion

8,693 patches, 2,601 of them on the yellow parts, 3 million triangles, 10.4 GB of the 12 that a run may take. No generator, no Reconstructor; 512 x 512; frames 0, 16 and 32.

| | |
| --- | --- |
| a state in motion | 68 ms: source 28, relation 18, responses 11, couplings 7, chains 3 |
| an image of one sample | 1.2 ms |
| two orders of light, 32 samples | 75 % of the light, 20.2 dB on the model |
| 16 orders by repeated coupling, 32 samples | 88 %, 21.3 dB |
| reference point: path tracing, 8 samples, OptiX | 27.1 ms, 25.2 dB |

So the bar is not met, and a generator alone would not meet it: 21.3 dB is about what the state is worth with no order missing. A state of worklog 144 took about 350 seconds on an RTX 3090, with sampled operators.

**Where the picture is lost** (`flux.py`, `nodes.py`). What arrives at the yellow parts is right (101.6 % of the traced light), and what they send is about right in all. But seen by the camera the order n = 1 is 75, 72 and 56 % (red, green, blue) of a physical walk's. With the exits of physical walks laid on the same 5 x 5 nodes a patch it is 88, 83 and 65 %. So the light lies in the wrong places: more than half of the loss comes with the nodes and directions of the state, the rest with the kernel's positions.

## 5. The partition

Shown to the owner on request (figures 3 to 5). Patches follow the faces of the parts, median size 0.033 on the yellow ones, 0.2 at most. A first explanation given to the owner, that patches are wider than the parts, was wrong.

The studs of the bucket own star-shaped pieces of the flat face around them, and the stars are seen in our picture. The owner: "내가 저런 거를 걱정했기 때문에 Patch Partition 시 Mesh Edge 따라가지 말라고 했던건데". The atlas splits triangles along the lines between patches since worklog 141A, with two exceptions whose values an agent chose: smooth pieces of surface below one patch area are not cut (`line_piece`), and edges longer than a patch are not split (`line_edge`). There the lines follow mesh edges. The bucket alone, cut again without the first exception, has no stars and as many patches (381). What that is worth in the picture is not measured. The default was not changed: another partition asks for another medium kernel here, and for other generators elsewhere.

## 6. Limits

- One scene with a medium, one motion. The scene's own numbers of Lego (sections, node masses) are made once by `sections.py` and `masses.py`.
- The light of the crossing keeps its place but not its direction among the surfaces; for the camera it is exact.
- The time of the state was not worked on.

## Tests

66 of 66 test files OK (`8cd6aad7`, on an exported copy). New: `tests/test_coflo_medium_first_hit.py`.
