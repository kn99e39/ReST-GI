# WL147A — Frame time: the glass object inside the recorded loop; what a frame costs now

Append-only record. Follow-up of WL147 (frame time of the first-hit readout): its open part was the camera pass of
`glass`, whose walk through the sphere ran in rounds of its own.

- Date: 2026-12-25. Machine: the local PC only (RTX 5080), environment as in WL146H.
- Authority: the owner's order quoted in [WL146H](146H_WORKLOG_RAY_RECORDS_OF_LIGHT_THROUGH_DELTA_EVENTS.md): go on, and take the cost of the state build as the aim
  once the frame time is judged sufficient. The judgement is mine (section 4).
- Code: canonical (`coflo/rendering/transport_camera.py`, `coflo_playground/backend_coflo.py`); it is in the commit of WL146H (`9f464e5b`),
  because both changes touch the same pass.
- Development measurements, 256 x 256, 16 samples a pixel (1,048,576 paths a pass) unless said otherwise. No protocol was
  frozen and no verdict is given.
- Evaluation: `evaluation/147A/`, which also covers WL147 (it had no package). Every number below is read from its
  `numbers.json`; sources (not tracked): `results/coflo145/first_hit_dev/camera_pass_with_records/`.

## 1. What changed

- *Events on a dielectric boundary are steps of the recorded loop* (`TransportCamera._loop_pass`). A lane keeps which object
  it is inside of and how many events it had there; reflection or refraction is drawn from the object's own BSDF, the
  absorption on the way inside is applied, and the whole excursion counts as one depth, by the rules of
  `coflo.physical.tracing.dielectric_walk`. Before, a pass with a dielectric object ran depth by depth and every walk was
  up to 32 kernels.
- *The loop also runs in `area` and `glass`.* The fixtures of these scenes switch Dr.Jit's loop recording off for their own
  tracers. The backend now runs the camera pass with recording on (`dr.scoped_set_flag`). WL147, addendum, left open
  whether that works for `area`: it does.
- *Stratified numbers at the glass.* The choices between reflection and refraction where a path enters the object and
  where it first meets the boundary from inside follow a (0, 2)-sequence over the samples of a pixel; the point on the
  lamp keeps its own sequence at the first hit off ideal delta events (before: at depth zero only).

## 2. Camera pass

Three rounds of ten passes in turn in one process (`passes_*.log`); GPU time from Dr.Jit's kernel history.

| scene | depth by depth (ms) | one recorded loop (ms) | loop without ray records (ms) | GPU time of the loop's kernels (ms) |
|---|---|---|---|---|
| `glass` | 33.1 / 31.0 / 31.0 | 9.5 / 9.3 / 9.2 | 8.1 / 8.2 / 8.0 | 0.7 |
| `near` | 49.9 / 46.8 / 46.5 | 19.1 / 18.8 / 19.6 | 15.3 / 16.0 / 15.8 | 1.5 |
| `area` | 15.4 / 15.4 / 16.2 | 9.5 / 9.4 / 9.5 | 8.2 / 8.2 / 8.2 | 1.0 |
| `sss` | 15.1 / 15.4 / 15.2 | 10.5 / 10.4 / 10.5 | the same (no such light) | 0.6 |
| `cushion` | 6.7 / 5.9 / 5.9 | 6.2 / 6.3 / 5.9 (ends at the first depth) | the same | 0.8 |

- The GPU works for 0.6 to 1.5 ms of a pass of 6 to 19 ms. The rest is the recording of the kernel in Python, which every
  pass repeats and which does not depend on the number of samples (WL147, section 26).
- The ray records of WL146H cost 1.2 (`glass`), 1.3 (`area`) and 3.4 ms (`near`) of recording.

Noise in the sphere of `glass`, 1,024 samples against the reference by owner (`loop_noise_glass.py`):

| | pass (ms) | direct light on the sphere: rms / mean | lamp seen in and through the sphere: rms / mean |
|---|---|---|---|
| depth by depth, independent numbers | 32.2 | 2.51 / -0.02 % | 198 / -7.9 % |
| one loop, stratified numbers | 9.1 | 1.46 / -0.04 % | 119 / -0.6 % |

Off the sphere the means of both agree with the reference within 0.01 %. The lamp's image in the sphere covers few pixels, so its rms
stays large at any sample count used here, and the -7.9 % is within that noise.

## 3. Frames

Camera pass + state read, median of six (`frames_and_noise.log`; start: `frame_and_build_times/base_*.log` and WL147, section 23).

| scene | start of WL147 (ms) | end of WL147 (ms) | now (ms) | one frame against the reference: rms / mean | four frames |
|---|---|---|---|---|---|
| `glass` | 51 + 35 = 86 | 31 + 6 = 38 | 10 + 6 = 17 | 22.22 / +0.47 % | 13.44 / +0.43 % |
| `near` | 31 + 50 = 81 | 15 + 8 = 23 | 19 + 8 = 27 | 4.30 / -1.37 % | 2.78 / -1.37 % |
| `area` | 9 + 34 = 43 | 13 + 6 = 20 | 10 + 6 = 16 | 17.74 / +0.11 % | 8.76 / +0.08 % |
| `sss` | 20 + 59 = 79 | 10 + 12 = 22 | 10 + 12 = 22 | 2.64 / -1.95 % | 2.56 / -1.96 % |
| `cushion` | 5 + 335 = 340 | 6 + 32 = 38 | 6 + 34 = 41 | 2.03 / -0.69 % | 1.23 / -0.70 % |

## 4. Judgement: the frame time is sufficient for now

A frame of a million camera samples takes 16 to 41 ms in all five scenes, and one frame already has the state's part at its final
quality (it carries no sampling noise; what falls from one to four frames is the grain of the camera's own part). A state build takes
0.8 to 5.4 s without an edit before it, 20 (`cushion`) to 245 times (`sss`) a frame. After an edit the build is therefore what the viewer waits for.
The aim moves to the state build: WL148.

What would still lower the frame, not done here: the recording of the kernel on every pass (Dr.Jit 0.4.6 has no way to keep a recorded
function; newer versions do), and the chart lookup of points on mesh surfaces, 25 % of the records and most of the read in `cushion`.

## 5. Tests

Those of WL146H: all 36 files pass with this code. `test_the_walk_through_glass_inside_the_loop_is_the_stepwise_walk` compares the two ways
in a closed room with a glass ball.
