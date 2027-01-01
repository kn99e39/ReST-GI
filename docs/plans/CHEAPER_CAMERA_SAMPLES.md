# Cheaper camera samples: two ways that use what the state knows

Status: **exploratory qualification.** The camera contract is in [Architecture](../Architecture.md), under *Camera readout*. The [timing probe](../../experiments/camera_sample_cost/profile_shadows.py) measures the existing `first_hit` and `unhidden` kernels. The [emitter-guide pilot](../../experiments/camera_sample_cost/emitter_guide.py) and [visibility and branch pilots](../../experiments/camera_sample_cost/state_camera_trials.py) provide Full HD controls. Qualification at equal quality and across scenes remains open.

## 1. The question

Our image needs few samples, but each of them is dear. The state replaces light that was scattered twice or more. The light that comes straight from the emitters, and every path through glass or off a polished surface, the camera traces itself, sample by sample, as a path tracer does.

What one more sample a pixel costs, from the slopes of recorded frame times:

| ms a sample | ours | path tracing | NRC | from |
| --- | --- | --- | --- | --- |
| Dining Room, 512 x 512 | .52 | .48 | .31 | worklog 158E; denoised runs of 2026-12-30 |
| Spaceship, 640 x 360, no generator | .75 | .30 | .25 | worklog 162 |
| Spaceship, 1920 x 1080, no generator | 7.2 | 1.6 | 1.7 | worklog 161B, section 5 |

At 640 x 360 the fixed cost of the state hides this. At high resolution, or with many samples, it decides the frame.

**Aim:** the same image for less time a sample (way A), or with fewer samples (way B). Our own advantage is that before the camera sends a ray, every patch has already been asked what light reaches it. A path tracer has no such knowledge.

## 2. Way A: no shadow ray where its answer is known

**Idea.** At a read point the camera sends rays towards the emitters: four towards the sun and the lamps at every sample where the environment has a sun, two where it has none. Most of them ask what is already settled. Where a whole cell of a patch sees an emitter, or none of it does, the ray can be left out: the light is taken as arriving, or as nothing. Rays are sent at the borders of shadows alone. These stay as sharp as they are, since the camera goes on finding them itself.

**What is there already.**

- The points of the source state, up to 36 x 36 cells a patch, send rays to the emitters. On patches that stand, the light past the standing shapes is gathered over 64 passes and kept (`coflo/transport/standing_light.py`).
- What the moving shapes take of it is asked at every build. The test whether a moving shape's box lies on a way exists (`coflo/physical/movers.cuh`, `on_its_way`).

**What is missing.** The kept numbers are sums of light. They do not say how many rays towards an emitter got through and how many did not. That count, for each cell and emitter, has to be recorded first.

**Rule to be tried.** A cell is *open* to an emitter if every ray got through, *dark* if none did, *mixed* otherwise. A shadow ray is left out in open and dark cells, unless the box of a moving shape lies on the way. Mixed cells, cells with too few rays, and patches of moving shapes send rays as now.

**What it can bring at most.**

| scene, 4 samples | the rays in question | source |
| --- | --- | --- |
| Spaceship, 640 x 360 | camera 8.0 ms, 4.0 without any shadow ray | trial of 2026-12-29 |
| Dining Room, 512 x 512 | 2.2 ms for the 16 rays a pixel towards the sun | worklog 152, comment in `sky_map.py` |

The first line is older than the sorting of rays (worklog 158E), which made the camera faster. The share of today is not known.

**Risks and open points.**

- *Thin things.* Blinds, twigs and chair legs can pass between the rays of a cell. An open cell would then lose a shadow. How many rays make a cell safe has to be measured, not chosen by eye.
- *Chain surfaces.* On polished metal and glass nobody reads the state, and their patches may be asked by few rays or none. Many of the Spaceship's light samples start there. Way A does not reach these without new rays.
- *Large patches.* On the floor of the Spaceship scenes a patch is 5 m wide. Its cells are coarse, so more of them are mixed. That costs savings, not sharpness.
- *Several emitters.* Today each light sample draws one emitter. The count has to be kept for each emitter, or for groups of them.

## 3. Way B: samples where the noise is

**Idea.** What is read from the state is almost free of noise (61 dB in the Spaceship, worklog 158C). The noise comes from the direct light at shadow borders, from lamps mirrored in glossy surfaces, from glass, and from edges. Pixels without any of these need one sample. The others get more.

**What was tried** (Dining Room, commit `1dd2ae47` in a copy; one sample for every pixel, then more where the 3 x 3 neighbours differ):

| | even, 4 samples | dealt, 4 in the mean |
| --- | --- | --- |
| no denoiser | 32.0 dB | 37.1 dB |
| OptiX denoiser, RTX 5080, right guides | 36.1 dB | 38.6 dB |
| whole frame, RTX 3090 | 35.4 ms | 38.2 ms |

A mean of 3 dealt samples gave 38.0 dB with that denoiser (guides of the first run) at 36.7 ms, against 36.0 dB and 35.4 ms for 4 even ones. A sample on a noisy pixel costs about 1.8 times as much as an average one, since such pixels show blinds, legs and china. On the 5080 it was never timed.

**What would be new.** The trial had to look at a first sample to find the noisy pixels. That sample stays in the mean, so the image is biased, by a small amount and mostly at edges. The state can name most of these pixels beforehand: mixed cells from way A, glossy materials, glass in the way. Then the choice does not depend on the sample, and this bias does not arise. Edges within a pixel still have to be found from the first hits.

**Risks and open points.**

- *The Reconstructor.* It learned from images with the same number of samples in every pixel. **Dealt samples have never been run with it.** The gain above is with OptiX, and may be smaller here, because the Reconstructor already makes 39.6 dB of 4 even samples. It would have to be told the number of samples of each pixel and be trained again, scene by scene.
- *Motion.* Flicker was not looked at. A number of samples that jumps from frame to frame may show.
- *Code.* The patch of the trial (`results/state_numbers/walls/dealt_camera_1dd2ae47.patch`, with `adaptive3.py`; notes in `HANDOVER_WL132.md` there) no longer applies to the present camera. It has no tests, and its scene filter is not in it. It serves as a description.
- *Memory.* The light samples of all launches are kept until the device has been waited for (worklog 161, addendum). Uneven numbers need a bound of their own.

## 4. How the two belong together

Both need the same label for each cell and emitter: open, dark or mixed. Way A makes a sample cheaper where the label is certain. Way B sends the samples that this frees to where it is not. So the label comes first and is judged on its own.

The gains must not be added up. Way B moves samples to exactly those pixels where way A saves nothing.

## 5. Order of work

1. **Count, without changing the renderer.** In the Dining Room, the original Spaceship and the Spaceship among pillars, time the two camera kernels and count queued visibility queries, including the sky-map corrections. Then count how many shadow rays start in open, dark and mixed cells and on chain surfaces, and measure how often a held-out camera ray disagrees with the source-cell label. Read both results together to decide whether way A is worth building.
2. **Way A as an option**, off by default. Compared with the present camera at the same random numbers: time, light of the whole image, and the pixels where a shadow was lost.
3. **Way B on the same label**, first without a filter, then with the Reconstructor as it is, then with one trained on dealt samples.
4. **At 1920 x 1080 as well as at the present sizes**, against path tracing and NRC at equal time. That is where the cost of a sample decides.

## 6. Conditions

- **Review and approval.** Run the first trials of the agreed hypotheses in sequence. Preserve negative evidence and propose a concrete revision after the comparison. Obtain the owner's approval before testing a revised candidate.
- **Path ownership stays.** The camera goes on owning every path of one scattering. Way A only leaves out rays whose answer the points of the source state have given, as the maps of the sky do.
- **No stale light.** Labels are made from the present poses at every build, or kept only for standing shapes with the moving ones tested. The owner refuses light that lags behind, and shading at half resolution.
- **Hand-set values** (rays a cell needs, extra samples a pixel can get) go into [heuristics](../heuristics.md) with the commit that brings them.
- **Reports** keep runtime optimisation apart from the reuse of learned Global factors. Nothing here concerns the latter.
- **Coordination.** Before changing the camera or Reconstructor, coordinate work with the session responsible for those components. The owner decides worklog classification.

## 7. Candidate revisions for owner approval

1. Move the guided emitter choice for diffuse read points into a separate kernel using the existing hit addresses. Keep the current sampling path for glossy and chain hits. Run the same separated path with native and State-based emitter probabilities to isolate the benefits of the table from the cost of the split.
2. Use the [deferred visibility probe](../../experiments/camera_sample_cost/deferred_visibility.py) as the control. Test a conservative moving-bound check once per stationary cell and emitter, rather than for every camera query. Where the whole bundle is clear, use a cached eligibility flag before enqueueing visibility work. Where the bundle can cross a mover or its envelope is unknown, keep the original tracing path. Measure the classification and queue costs, issued visibility work, held-out errors and complete frame time. Compare an unbiased check of uncertain predictions if the sampled classifications cannot support the accuracy requirement.
3. Use the first of the fixed number of camera samples as the guide for the later samples. Preserve the first sample's weight and use independent draws for the subsequent branch choices. Keep deterministic glass splitting in the first comparison and vary the second narrow-glossy direction. Compare camera-only features with State features at the same secondary-branch budget, scoring moving sequences against the native camera.
