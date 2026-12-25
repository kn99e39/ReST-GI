# WL148A — State build: what the host did, and a build without waits for it

Append-only record. Follow-up of [WL148](148_WORKLOG_STATE_BUILD_COST_AND_WHAT_AN_EDIT_LEAVES.md) (suffix): the same aim, the time of a
state build after an edit. WL148 left out the work whose result an edit does not change. This one deals with what remained and
was not work on the light: Python recording kernels, and host and GPU waiting for each other.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`
  (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's order quoted in [WL146H](146H_WORKLOG_RAY_RECORDS_OF_LIGHT_THROUGH_DELTA_EVENTS.md) (take the cost of the state build as the aim once the frame
  time is judged sufficient).
- Code: canonical (`coflo/`, `coflo_playground/`), commit `ef1fa8f8` on top of `005ebe37`. Every time and image of this file was measured
  with that commit. The commit that carries this file adds one repair (section 8, item 1), which changes none of them.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/148A/` (five figures, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`).
  Numbers are read from `numbers.json` or from the logs in `results/coflo148a/` and `results/coflo148/a_host/` (not tracked)
  that the text names.

## 1. Result

State build after a rigid edit, draft state, 256 x 256 viewport, first-hit readout. The code of WL148 (commit `005ebe37`) and the
present one in turn on the same GPU, eight edits in a row with a camera frame after each, the same random moves for both, to
poses that no run had before. "After an edit" is the median of the second to fourth, "later" of the fifth to eighth.

| scene | patches | after an edit, WL148 (ms) | now (ms) | ratio | later, WL148 | now | no edit, WL148 | now | first build of a session, WL148 | now | with no compiled kernels on disk | device memory reserved, WL148 (GB) | now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `near` | 1,306 | 122 | **67** | 1.8 | 124 | 67 | 70 | 54 | 2,433 | 2,296 | 3,743 | 5.2 | 5.7 |
| `sss` | 1,274 | 79 | **43** | 1.8 | 75 | 44 | 53 | 42 | 9,623 | 9,438 | 10,568 | 2.8 | 2.7 |
| `area` | 608 | 66 | **31** | 2.1 | 66 | 31 | 31 | 22 | 1,088 | 937 | 2,391 | 2.4 | 2.3 |
| `glass` | 608 | 62 | **25** | 2.5 | 61 | 24 | 20 | 11 | 3,216 | 3,347 | 4,501 | 1.3 | 1.3 |
| `cushion` | 285 | 63 | **13** | 4.8 | 65 | 12 | 26 | 5 | 1,233 | 1,019 | 2,624 | 1.3 | 0.9 |

- Median over a long series of edits (60 in `near` and `sss`, 20 in `area` and `glass`, 40 in `cushion`): 67.7, 43.8, 31.2, 24.6 and 12.9 ms, the
  shortest builds 64.5, 41.9, 30.0, 23.5 and 10.0 ms (`more_timings.txt`).
- WL148 is measured again here, so its numbers differ from those of its own record: 122, 79, 66, 62, 63 ms now against 131, 73, 64, 62, 51 there.
  The builds of `cushion` scatter most, 10 to 16 ms with the present code and 56 to 73 ms with that of WL148.
- The first build of a session is as long as before. It makes what belongs to the surfaces and objects (WL148, section 2). With no compiled
  kernels on disk, after an installation or a change of a kernel, it takes 1.1 to 1.6 s more.
- The time of a frame has not changed. From the change of a pose to the finished frame of 16 samples a pixel, that is the edit of the
  scene on the host, the build, camera pass and state read:

| edit + build + frame (ms) | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| WL148 | 19 + 122 + 21 = 162 | 15 + 79 + 18 = 111 | 6 + 66 + 13 = 85 | 6 + 62 + 12 = 79 | 5 + 63 + 30 = 98 |
| now | 13 + 67 + 21 = 101 | 13 + 43 + 19 = 75 | 6 + 31 + 12 = 49 | 5 + 25 + 12 = 42 | 3 + 13 + 29 = 46 |

## 2. What held a build up

With WL148 the GPU had work in 16 % (`cushion`) to 57 % (`sss`) of the time of a build. The rest was host work of two kinds.

- *Recording.* Dr.Jit 0.4.6 cannot keep a recorded kernel. Python records it again at every launch: 68 us for the smallest one
  (`launch_cost.log`), 9 to 13 ms for the large ones. In `near` the kernels of the light through delta events took 27 ms of host time, those of
  the link relation 11, those of the couplings 16, of 117 ms (`recording_cost_near.log`).
- *Waits.* A torch operation whose result has a size of its own (a mask that becomes a list), a number that is read back, a tensor
  that is made from Python numbers: each lets the host wait until the GPU has done everything before it, and leaves the GPU without
  work until the host has caught up. There were 83 to 110 such operations in a build, and a synchronisation at the end of every stage for
  the stage times.

Each of the two hides the other. Taking away the synchronisations of the stages alone had brought nothing in WL148 (section 7
there), because the other waits did the same.

## 3. What was changed

### 3.1 Kernels in CUDA C++ (`coflo/physical/cuda_kernel.py`, `*.cu` beside the modules)

- The kernels of a build that need no scene material are written in CUDA C++: link relation (`links_kernels.cu`), coupling
  (`coupling_kernel.cu`), covered parts (`exposure.cu`), records of light through delta events from the arrivals on (`delta_chains.cu`),
  source state from the asked points on (`direct_source.cu`).
- The compiler is NVRTC, which comes with torch. Nothing has to be installed. A program is compiled when it is first asked for and
  kept on disk by its text, compiler and device (`%LOCALAPPDATA%/coflo/kernels`, or the folder in `COFLO_KERNELS`).
- A launch is checked against the declaration in the source: a tensor of another type, on another device or not contiguous is an
  error in Python, not a crash of the GPU. A launch costs the host 11 us with 3 arguments and 14 us with 25; a torch operation costs 7 us.
- What stays in Dr.Jit is what samples the scene's own materials along rays: the pass that follows the source's light through delta
  events, the next-event estimate at the source points, the camera.

### 3.2 Rays against meshes (`coflo/physical/ray_kernel.py`)

Links and covers ask whether a segment meets a mesh. The same CUDA source is compiled once more as the ray generation program of an
OptiX pipeline, with the context and functions that Dr.Jit has opened. The triangles of a mesh go to the ray tracing units once, in the mesh's
own frame, so an edit changes a matrix. What this saves is on the host: in `cushion` it recorded the visibility kernel for 8.5 ms in every
build (`recording_cost_cushion.log`) and waited to learn how many links there are. On the GPU the rays of a build now take 4.3 ms instead of
3.3 (`rays_*_cushion.json`): how many links are asked is not known at the launch, so more lanes are launched than there are links. A software tree
over the triangles took 41.5 ms on the GPU and was dropped.

### 3.3 What moves together (`coflo/physical/shapes.py`)

Surfaces and blockers that have made the same rigid motion since the last build are one body, all that stand still are another.
Between two surfaces of a body no link changes, whatever the body did. Before, links between the surfaces of a moved object were made
again. New links an edit: cushion 263 k -> 164 k, cube of that room 129 k -> 100 k, sphere of `near` 830 k -> 738 k. The form factors
that the generator reads and the covered points follow the same rule.

### 3.4 Nothing is read back that is known

- Sizes of buffers and launches come from bounds that hold always (the number of start points, the number of patches that can have
  a grid of a level), not from counts of the GPU.
- Lists that never change (patches of an object, group of a patch, rows that lie together) are fetched once and kept on the host.
- The light through delta events is traced after the first coupling is under way: the host records its one Dr.Jit kernel while the GPU
  works.
- A stage lies between two marks on the GPU's queue (`coflo/physical/stages.py`), so its time is measured without a wait. A wait of the
  GPU for the host now counts for the stage in which it falls.

What is left are four waits, whose numbers steer the host: how many links the update made (twice, in the relation), which patches a
moved surface covers, and which patches receive light at all.

## 4. What limits a build now

| build after an edit, WL148 / now | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| time (ms) | 125 / 67 | 76 / 46 | 66 / 33 | 63 / 25 | 51 / 13 |
| of it the GPU works (ms) | 63 / 57 | 43 / 40 | 27 / 25 | 19 / 16 | 8 / 6 |
| share | 50 % / 85 % | 57 % / 88 % | 41 % / 76 % | 30 % / 62 % | 16 % / 43 % |
| of it rays traced by OptiX (ms) | 2.2 / 2.3 | 0.3 / 0.2 | 1.8 / 1.7 | 3.6 / 3.4 | 3.3 / 4.3 |
| kernels, copies and fills | 1,948 / 643 | 1,498 / 558 | 1,362 / 429 | 1,516 / 403 | 2,230 / 268 |
| torch operations for which the host waits | 109 / 4 | 110 / 4 | 82 / 4 | 86 / 4 | 106 / 4 |

The time in which the GPU works is the union of all its kernels, copies and fills on the profiler's time line, and the launches of the ray tracing
units, which that time line does not show and which are timed by marks on the GPU's queue (`rays.py`). Both come from builds of their own; the time
of the build is measured without either. `near`, `sss` and `area` are now limited by the GPU's own work for the most part. In `glass` four tenths and in
`cushion` more than half of a build are still the host's.

| stage, WL148 / now (ms) | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| relation of the coupling | 26 / 4 | 23 / 5 | 18 / 2 | 18 / 2 | 37 / 5 |
| light through glass and mirrors | 32 / 12 | 0 / 0 | 18 / 7 | 25 / 13 | 0 / 0 |
| source state | 6 / 2 | 5 / 1 | 4 / 2 | 4 / 2 | 3 / 2 |
| surface, medium and glass responses | 24 / 21 | 25 / 20 | 13 / 11 | 3 / 3 | 2 / 0 |
| coupling | 18 / 14 | 11 / 4 | 6 / 4 | 6 / 1 | 20 / 4 |
| generator and its inputs | 11 / 9 | 8 / 7 | 6 / 4 | 5 / 3 | 0 / 0 |
| rest | 5 / 3 | 7 / 6 | 1 / 1 | 1 / 1 | 2 / 1 |

A frame of the camera (16 samples a pixel; camera pass + state read, ms):

|  | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| WL148 | 17 + 5 = 21 | 10 + 8 = 18 | 10 + 3 = 13 | 9 + 3 = 12 | 6 + 24 = 30 |
| now | 16 + 4 = 21 | 11 + 8 = 19 | 9 + 3 = 12 | 9 + 3 = 12 | 6 + 24 = 29 |

## 5. What is computed differently

The composition is the same, the rules of the relation, the coupling and the records are the same. These details are not:

- *Covered points.* The segment that asks what covers a point starts at .001 of the patch's edge length above it (before: 0.2 mm in
  every scene), and a point inside a sphere or box that stands on the surface counts as covered without a ray. In rooms with a mesh,
  flat patches are now asked on the full grid, not on a scouting grid first. With the shapes in closed form and by the scene's own ray
  test the covered points are the same in all five rooms (`step3/cover_rooms.log`, `cover_cushion.log`).
- *Start points of the light through delta events.* How many of the 4.2 M points a patch gets follows its light at the 36 x 36 source
  points (before: 64 pilot points a patch), and the numbers add up to the count exactly.
- *Direction of arrival of a cell.* It is drawn from the cell's arrivals as before, with other random numbers.
- *Sums on the incident nodes* are added up in 16 parts and are more precise: largest difference to the double-precision sum in
  `glass` 5.6e-6 of the largest value (before 1.6e-4).

Against the recorded kernels the grids of the records are the same in every patch, the irradiance within 2.5e-7 in the mean
(`step5/chains_compare.log`).

## 6. Images

256 x 256, 64 camera samples, draft state, seed 100; rms and mean of the difference to the path-traced reference in per cent of its
mean. References, poses of the edit and images of the former code are those of WL148.

| scene | start pose, WL148: rms / mean | now | without the largest 1 % of the pixels, WL148 / now | after the edit, updated state | built from nothing | updated against built from nothing: rms / largest pixel |
| --- | --- | --- | --- | --- | --- | --- |
| `near` | 2.79 / -1.40 | 2.79 / -1.40 | 2.42 / 2.43 | 2.91 / -1.21 | 2.91 / -1.21 | 0.000 / 0.00 |
| `sss` | 2.53 / -2.00 | 2.53 / -2.00 | 2.42 / 2.42 | 2.41 / -1.78 | 2.41 / -1.78 | 0.030 / 0.69 |
| `area` | 8.76 / -0.03 | 8.76 / -0.03 | 0.86 / 0.86 | 10.39 / +0.03 | 10.39 / +0.03 | 0.000 / 0.00 |
| `glass` | 13.43 / -0.40 | 13.43 / -0.40 | 0.73 / 0.73 | 13.73 / -0.49 | 13.73 / -0.49 | 0.000 / 0.00 |
| `cushion` | 1.24 / -0.71 | 1.24 / -0.71 | 1.02 / 1.02 | 1.19 / -0.63 | 1.19 / -0.63 | 0.000 / 0.00 |

- The images are those of WL148: they differ from them by at most 0.02 % rms. What stays of the difference to the references is described
  there (sections 5 and 11).
- An updated state is the state built from nothing at the same poses, up to single precision: relative L2 of the read states 4.4e-07 in `near`, 3.7e-04 in `sss`, 3.5e-07 in `area`, 3.5e-07 in `glass`, 1.6e-07 in `cushion`. In `sss`
  the response of the medium is made at another pose and with other random numbers, as in WL148 (3.7e-4 there).
- Another seed or a larger packet budget changes the read state by at most 3.5e-07 (relative L2), the same as the same seed twice.

## 7. What an edit keeps

Random moves of one object at a time, eight a scene:

| moved object | links | kept | asked again (visibility) | new | entries of the coupling | kept |
| --- | --- | --- | --- | --- | --- | --- |
| `near`: boxA | 5.43 M | 88 % | 6 % | 6 % | 7.70 M | 81 % |
| `near`: boxB | 5.43 M | 90 % | 5 % | 5 % | 7.70 M | 85 % |
| `near`: sphere | 5.43 M | 82 % | 5 % | 14 % | 7.70 M | 82 % |
| `near`: light0 | 5.43 M | 100 % | 0 % | 0 % | 7.70 M | 100 % |
| `sss`: boxA | 5.24 M | 88 % | 7 % | 5 % | 7.46 M | 82 % |
| `sss`: boxB | 5.24 M | 93 % | 4 % | 3 % | 7.46 M | 89 % |
| `sss`: sphere | 5.24 M | 81 % | 6 % | 14 % | 7.47 M | 81 % |
| `sss`: light0 | 5.24 M | 100 % | 0 % | 0 % | 7.47 M | 100 % |
| `area`: object | 1.57 M | 81 % | 4 % | 15 % | 2.51 M | 83 % |
| `area`: light0 | 1.57 M | 97 % | 3 % | 0 % | 2.51 M | 92 % |
| `glass`: object | 1.33 M | 83 % | 5 % | 12 % | 2.23 M | 84 % |
| `glass`: light0 | 1.33 M | 97 % | 3 % | 0 % | 2.23 M | 93 % |
| `cushion`: cushion | 0.58 M | 60 % | 12 % | 28 % | 0.77 M | 54 % |
| `cushion`: cube | 0.58 M | 67 % | 15 % | 18 % | 0.77 M | 63 % |

## 8. Defects found on the way, corrected

1. *The end line of a mesh patch* (`coflo/geometry/mesh.py`, `atlas.py`; found by the link tests on Linux). A patch of a mesh is swept from its first to
   its last vertex. At the end (u = 1) the sweep parameter could round one digit beyond the last vertex, and an edge that lies on that line was
   divided by 1e-300: the corner points of the patch were thrown far away, and its links at the coarsest level were lost. If the vertices of the last row lie on one
   line but for rounding, all points of the end line fell onto the outermost of them. The points at u = 0 and u = 1 are now taken a billionth
   inside. In the test room 1 of 38 patches of the ball was affected (2.6 % of its surface), in a test sphere another 1 of 63. In
   `cushion`, the only room here with meshes, none is: its images before and after the repair differ by 1.3e-7 (relative L2). Rooms with other meshes made
   before this repair can have such patches. `mesh_columns.py`, which a parallel session keeps, falls back to the repaired rule.
2. *Rays kept at a domain's boundary, state in host memory* (`compose._couple`; found by the parallel session that works on WL140 and
   WL144). Such a state is drawn once for all launches, but the rays kept for a domain that takes rays were divided by the number of
   launches as well. The composition refuses domains on host-resident states, so no result of the records went through it. Now one number
   serves all places, with a test for both kinds of states.
3. *Kernel files in an installed package.* `pyproject.toml` did not name the `.cu` and `.cuh` files. A checkout is not affected.
4. *Measurement scripts of WL145* that imported removed helpers of the relation import again (`experiments/coflo145/links_fused.py`).
5. *Defects inside this work, found before use:* a buffer that OptiX wrote beyond its end (it returns the length of the whole text), an
   array of torch memory that Dr.Jit 0.4.6 cannot hand back, single-precision sums of the incident nodes (section 5).

## 9. Measured and not used

- One thread of a kernel per matrix column instead of per number in `mix`, and leaving out zero coefficients: no gain.
- A box test before the ray test of a mesh: no gain, the units do it.
- Deciding a link's visibility by its first split alone: no time saved, single patches up to 24.5 % too dark.
- Tensor cores (float32 products in TF32) for the angular operators: the read response of `near` 4.71 -> 4.37 ms, `area` unchanged. The
  time there is memory traffic, not arithmetic (`tensor_cores.py`).
- Python's garbage collector: no measurable share of a build.

## 10. Side effects

- `coflo_total` and `explicit_total` trace the records of the light through delta events themselves (`chains=`), and return their stage
  times as a `Stages` object that waits for the GPU when it is read.
- `Exposure` is made by `scene_exposure(adapter, carrier)`; `occluder` of the link relation only says whether meshes hide anything.
- *Linux.* The servers of this project run Linux. In WSL (the same versions of torch, Mitsuba, Dr.Jit) the kernels compile, and
  what does not trace rays gives the results of the tests: 10 of 11 in `test_coflo_cuda_kernel`, 12 of 12 in `test_coflo_split_states`, 18 of 21 in `test_coflo_links`. The
  other four trace rays, and WSL has no OptiX. Rays against meshes, the light through delta events and the camera have therefore not been run on Linux.
- `area` is shown with an exposure taken from the pixels that see no lamp. The figures of WL146H to WL148 took the lamp's own
  brightness as white and showed that room too dark; the numbers there are not affected.

## 11. Tests

All 43 files `tests/test_coflo_*.py` pass on Windows with the code of this commit, each in a process of its own: 332 tests, and the 8 functions of
`test_coflo_readout.py`, called one by one (`tests_final/`). New with this work: `test_coflo_cuda_kernel.py` (launches and their checks,
compiled programs on disk, order with torch, rays against a mesh, shapes and what has moved, stage times), bodies and covers in `test_coflo_exposure.py` and `test_coflo_links.py`, rays kept at a boundary with the state in
host memory in `test_coflo_transport_b2e.py`, the ends of mesh charts in `test_coflo_atlas.py`.

The self-check of the Playground (128 x 128, no browser) passes in all five rooms with the code of this commit (`logs/selfcheck/`). The second-hit readout still runs through the same
composition: after the edit its images are within 0.04 % (`area`), 1.0 % (`near`) and 0.06 % (`cushion`) rms of those of WL148, with other random numbers in the light through delta events.

## 12. Open

- Where the GPU limits a build, the largest part is the response of the patches that keep a direction (`near`, `area`) and the response of the medium (`sss`). In
  `glass` it is the light through delta events, traced again after every edit, in `cushion` the host's own time and the rays against meshes.
- In `near` and `sss` 13 ms of an edit are spent before the build, in the scene's own in-place editor on the host (`apply_scene`; outside
  `coflo/`).
- The open points of WL148 (section 11 there) stand, except for the recording of kernels in a build. A camera frame is still
  recorded.
- The Playground was driven through its backend, not looked at in the browser.
