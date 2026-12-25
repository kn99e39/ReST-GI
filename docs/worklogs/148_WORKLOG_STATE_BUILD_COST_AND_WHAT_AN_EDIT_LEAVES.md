# WL148 — State build: what it cost, what belongs to the objects, what an edit leaves as it is

Append-only record. A new number because the aim changes: WL146 and WL147 dealt with the image and the frame time of the
first-hit readout, this one with the time of a state build after an edit.

- Date: 2026-12-25 and 26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment
  `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's order quoted in [WL146H](146H_WORKLOG_RAY_RECORDS_OF_LIGHT_THROUGH_DELTA_EVENTS.md): once the frame time is judged sufficient, take the cost of the
  state build as the aim, tied to the reuse of the Global factors. The judgement is in [WL147A](147A_WORKLOG_FRAME_TIME_GLASS_IN_THE_RECORDED_LOOP.md), section 4.
- Code: canonical (`coflo/`, `coflo_playground/`), on top of `b60de2bf`; the commit that carries this file.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/148/` (four figures, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`).
  Numbers are read from `numbers.json` or from the logs in `results/coflo148/` (not tracked) that the text names.

## 1. Result

State build after a rigid edit, draft state, 256 x 256 viewport, first-hit readout, both codes in turn on the same GPU. Eight
edits in a row, a camera frame after each, the same random moves for both codes, to poses that no run had before. "After an
edit" is the median of the second to fourth (the first compiles kernels), "later" the median of the fifth to eighth.

| scene | patches | after an edit, before (ms) | now (ms) | ratio | later, before | now | no edit, before | now | first build of a session, before | now | device memory reserved, before (GB) | now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `near` | 1,306 | 4,076 | **131** | 31 | 13,849 | 121 | 2,714 | 73 | 4,598 | 3,063 | 10.2 | 4.6 |
| `sss` | 1,274 | 6,676 | **73** | 91 | 8,668 | 75 | 5,442 | 53 | 6,912 | 10,178 | 9.7 | 2.8 |
| `area` | 608 | 1,242 | **64** | 19 | 1,254 | 64 | 787 | 30 | 1,706 | 1,105 | 5.3 | 2.4 |
| `glass` | 608 | 2,806 | **62** | 45 | 2,800 | 60 | 1,688 | 19 | 2,327 | 3,141 | 5.1 | 1.3 |
| `cushion` | 285 | 1,558 | **51** | 30 | 1,539 | 52 | 839 | 19 | 1,614 | 982 | 3.0 | 1.3 |

- The outgoing light of the whole scene is composed again after every edit, as before. What fell away is work whose result an
  edit does not change.
- The first build of a session takes longer than before in `sss` (10.2 against 6.9 s) and `glass` (3.1 against 2.3 s): the response of the medium and
  of the glass sphere is made there, once. In the other three scenes it is shorter.
- With the code before WL148 the builds of `near` and `sss` became slower after about five edits in a row, up to 22 and
  14 s. No other job ran. Why was not looked into. The present code keeps its times over 60 edits (`gc/long_*.log`).
- A frame of 16 samples a pixel became shorter as well, by sections 3.1 and 3.7 (camera pass + state read, ms):

|  | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| WL147A | 19 + 8 = 27 | 10 + 12 = 22 | 10 + 6 = 16 | 10 + 6 = 17 | 6 + 34 = 41 |
| now | 16 + 4 = 20 | 10 + 8 = 17 | 9 + 3 = 12 | 9 + 3 = 12 | 6 + 24 = 30 |

## 2. What a build did, and what of it an edit can change

One build is s (light of the sources) -> q = S s -> E1 = C q -> E = generator(s) -> q + G = q + S (E1 + E + c) -> C (q + G) -> read
state: two applications of the surface response S, two of the coupling C, one of the generator, one read response, and
the light c through delta events.

| part | what it depends on | before WL148 | now |
|---|---|---|---|
| angular operators, spatial weights, read response, joins between patches | materials and surfaces | weights sampled again, operators multiplied out in full, every build | made once per scene |
| response of a medium or of a glass object, boundary to boundary | the object | sampled again for every state (3.8 to 4.0 s in `sss`, 1.3 s in `glass`) | made once per object |
| points at which the light of the sources is asked | surfaces | packets traced from the lamps | made once, asked again after an edit (one kernel) |
| links between patches: visibility, form factor, bins | pairs of patches | updated in part since WL146B, 0.4 to 1.0 s; in `glass` built again from nothing, 0.8 s | updated in part, in kernels, 17 to 31 ms: only links of the moved object or that it blocks |
| form factors and patch geometry for the generator | pairs of patches | traced again every build | sums over the links |
| covered parts of patches | pairs of surfaces | every patch sampled again | patches near the moved object |
| light through glass, mirrors, narrow lobes | the pose | traced again | traced again, one pass |
| states s, E1, E, q + G, read state | everything | composed, in host memory for `near` and `sss` | composed on the device |

This is the answer to the question of reuse that came with the order. The factors of the composition (S, the medium's and the
glass's response, the links of C) belong to objects or to pairs of patches. Written in the frames of the patches they
hold no pose, so an object takes its own along when it moves, and of the pairs only those are new that the object takes part in or
blocks. Share of the relation that an edit keeps (`final/kept_*.json`, means over the edits of each object):

| moved | links | kept | asked again for visibility | new | entries of C | kept |
| --- | --- | --- | --- | --- | --- | --- |
| `near`: boxA | 5.52 M | 88 % | 6 % | 6 % | 7.70 M | 81 % |
| `near`: boxB | 5.52 M | 90 % | 5 % | 5 % | 7.70 M | 85 % |
| `near`: sphere | 5.53 M | 80 % | 5 % | 15 % | 7.70 M | 82 % |
| `near`: light0 | 5.53 M | 100 % | 0 % | 0 % | 7.70 M | 100 % |
| `sss`: boxA | 5.33 M | 88 % | 7 % | 5 % | 7.46 M | 82 % |
| `sss`: boxB | 5.33 M | 93 % | 4 % | 3 % | 7.46 M | 89 % |
| `sss`: sphere | 5.33 M | 79 % | 5 % | 15 % | 7.47 M | 81 % |
| `sss`: light0 | 5.33 M | 100 % | 0 % | 0 % | 7.47 M | 100 % |
| `area`: object | 1.61 M | 79 % | 4 % | 17 % | 2.51 M | 83 % |
| `area`: light0 | 1.61 M | 97 % | 3 % | 0 % | 2.51 M | 92 % |
| `glass`: object | 1.37 M | 81 % | 4 % | 14 % | 2.23 M | 84 % |
| `glass`: light0 | 1.37 M | 97 % | 3 % | 0 % | 2.23 M | 93 % |
| `cushion`: cushion | 0.58 M | 43 % | 12 % | 45 % | 0.77 M | 53 % |
| `cushion`: cube | 0.58 M | 63 % | 15 % | 22 % | 0.77 M | 63 % |

The states themselves cannot be kept: light reaches every patch from every other, so every number of them changes a
little. Composing them again takes what is left of the time in section 1.

For the learned Global part this leaves: its inputs (response features, form factors, patch geometry) are kept or are sums
over the kept links, its evaluation runs again on the new s. Inputs and evaluation together take 11 ms of 131 in `near`, 8 ms of 73 in `sss`, 6 ms of 64 in `area` and 5 of 62 in `glass` of
the build. A generator whose own factors could be kept through an edit would save at most that in these scenes.

## 3. What was changed

### 3.1 No direction where the response has none (`coflo/transport/split_states.py`)

A diffuse response counts the flux that arrives, the same from every direction, and sends the same radiance in every
direction. The 64 direction bins with their 49 or 121 nodes hold nothing that is ever used on such a patch. A split state
keeps there the flux per spatial node alone (exact, not a reduced basis) and the full functional state on the others. Which
patches these are is measured on the compiled operators (largest singular value of K - rho m 1^T at most .01 rho), not
read from a material name. With direction are 358 of 1,306 patches in `near`, 72 of 1,274 in `sss`, 144 of 608 in `area`,
32 of 608 in `glass` and none of 285 in `cushion` (`final/seeds_*.json`). The states of all scenes now fit on the device.

The compiled diffuse operators carry the pattern of their samples over the directions. Leaving the direction out removes it.

### 3.2 Operators through the directions they tell apart

On patches with direction a glossy operator is applied through its largest singular directions, those above .01 of its
albedo. What is left out is mostly the operator's own sampling noise: against an independent half of the samples
(`lowrank/noise_near.log`)

| `near` | error of a half, all 3,136 directions | error of the half cut at .01 | directions kept (of the whole operator) |
|---|---|---|---|
| glossy floor | 1.600 % | 0.939 % | 47 |
| rough metal | 0.701 % | 0.705 % | 318 |

For the floor under the light of the lamp itself, which comes from few directions, the half's error falls from 10.46 to
2.73 % (`noise_near_source.log`; the whole operator's noise there is 7.40 %). A near mirror needs nearly all directions and
is applied by azimuth frequency. In `near` one S on the incident state takes 13.0 ms (28.2 before), the read response 7.4
(20.5) (`lowrank/old_new_near.log`).

### 3.3 The medium's and the glass's response, made once

- *Scattered light of the medium* (`medium_factor.py`). After a collision light has forgotten where it came in. The response is
  therefore state -> first collisions -> last collisions -> state: the outer steps are geometry, the middle one is a matrix
  between 991 lattice points in the medium, fitted to the learned kernel. Made in 8.9 s, 374 MB. Against walks through the
  medium the flux that leaves a patch is off by 0.29 and 0.59 % for two incident states (the sampled operator: 0.33 and 0.58 %;
  `domain/check_f_per_address_4.log`).
- *Light that crosses the medium without a collision* and *the glass object* (`state_matrix.py`, `domain_factor.py`). Paths are
  followed once from every node of the incident state; where each comes out is an entry of a sparse matrix. Compared by the
  difference the choice makes in the read state (`domain/in_state2.log`, `medium/in_state.log`, diffuse patches):

| | difference in the read state | time of one application |
|---|---|---|
| glass, sampled again (2^19 atoms) | 0.243 to 0.292 % | 138 ms |
| glass, kept, 1 path x 2 ends a node, 99 MB | 0.297 to 0.492 % | 1.8 ms |
| **glass, kept, 2 x 2, 174 MB (used)** | 0.183 to 0.358 % | 2.6 ms |
| glass, kept, 2 x 4, 324 MB | 0.186 to 0.316 % | 3.9 ms |
| crossing of the medium left out | 0.490 % | |
| crossing, sampled again (2^17 atoms) | 0.134 / 0.139 % | |
| **crossing, kept, 137 MB (used)** | 0.145 % | 2.3 ms |

  A kept matrix has the same noise in every build, a sampled one new noise after every edit.
- The sampled glass response, still used where nothing is kept, went from 1,015 to 141 ms: Russian roulette for weak paths,
  stratified starts, an end to orders that carry nothing (`domain/glass_orders.log`, 2^20 and 2^19 atoms).

### 3.4 Light of the sources asked at the receivers (`direct_source.py`)

36 x 36 points on every patch ask the lamps with the camera's own next-event estimate; on patches with direction each
sees 16 points of an area lamp. The points and their weights belong to the surfaces; the lamp sequence is the same in every
build, so where an edit changes nothing of the light, s keeps its values. Error of s against 2 x 48 x 4 M packets, patches
without / with direction (`checks/source_accuracy.log`):

| | points | time | 1 M packets (draft before) | time | 32 M packets | time |
|---|---|---|---|---|---|---|
| `near` | 0.38 / 2.99 % | 5.2 ms | 7.32 / 17.81 % | 44.5 ms | 1.35 / 3.25 % | 943 ms |
| `area` | 2.36 / 6.77 % | 15.6 ms | 8.49 / 32.26 % | 41.8 ms | 1.57 / 5.94 % | 789 ms |

### 3.5 The link relation in kernels (`links_kernels.py`)

- A lane of the kernel follows a pair of patches down its tree of splits by itself: one kernel for the geometry of the links, one
  for their visibility and entries, one that asks after an edit which links are touched. The tensor relation of WL145 stays
  as the reference; in double precision the two agree in every link and bin, coefficients within 4e-5 relative
  (`relation/tensor_double_*.log`).
- Single precision. Against the double-precision build `near` has 7,365 more and 58 fewer of 7.69 M entries and the form
  factors differ by 0.025 % (`relation/fused_near.log`).
- An update equals a build from nothing in all five scenes: the same entries, largest coefficient difference 3.3e-7
  (`checks/fresh_*.log`).
- *What made the kernel slow.* It took 7.3 ms for the links that a box touches in `near`, and 1.7 ms without the atomic
  counter that hands out rows for its results (`relation/see_private.log`). The number of requests does not explain it: a
  quarter of a million requests cost 0.1 to 0.3 ms in a kernel that does nothing else (`inc_cost.log`). My explanation, not proven: a
  lane that stops for the counter inside the nested loops falls out of step with the 31 lanes it runs with. Every lane now has eight
  rows of its own and asks for more only when they are used up; that is 2.9 ms (`see_blocks_boxA.log`; 99.2 % of the lanes
  need no more than eight).
- The same relation gives the generator its form factors and patch geometry: 0.3 to 1.5 ms in place of 58 to 158 ms of
  tracing (`form/*.log`). Against the mean of 32 traced seeds the generated state is off by 0.12 (`area`), 0.17 (`glass`), 0.16 (`near`) and
  0.62 % (`sss`), with one traced seed as before by 0.56 to 0.84 %. The form factors of whole patches are used: with the covered
  share taken out `near` was further off (0.35 %).

### 3.6 Covers, coupling, light through delta events, reading

- *Covers* (`exposure.py`): one kernel samples the patches that a moved surface can lie on; 5 to 9 ms in place of 12 to 25 in
  `near` (`exposure/same.log`). The covered points are the same except on one patch in each room, where a cover smaller than a
  scouting cell (5 points of 12,793 in `near`, 6 of 5,709 in `sss`) is now found.
- *Coupling* (`coupling_kernel.py`): C on split states is one kernel over the entries: 10.8 ms in place of 28.5 ms on tensors in `near`,
  6.3 of 9.2 in `sss`, 4.8 of 10.1 in `area`, 3.5 of 5.1 in `glass`, 2.0 of 1.8 in `cushion` (`response/coupling_kernel_*.log`), with the same result
  within 1e-6. Surfaces that the camera never reads (it continues its path there) get no light in the last coupling and no read
  rows: about 20 ms in `near`, 26 in `area` (`response/unread_*.log`).
- *Light through delta events* (`delta_chains.py`): one pass, arrivals added where they fall: 27 ms in place of 32 ms in
  `near`, 19 of 21 in `area`, 25 of 29 in `glass` (`checks/chains_same.log`).
- *Reading* (`readout.py`, `split_states.py`): the joins between the bins of a patch are part of the kept read response;
  only the joins between patches run after an edit.

### 3.7 What Python does

In `near` about half of a build is host work: Python issues 6,890 torch operations and records Dr.Jit's kernels, which
version 0.4.6 cannot keep (`profile/busy_near.log`: kernels of the GPU 68 ms of 137, measured with the profiler on). Two things in the library cost more
than they have to, and are replaced at run time by this project's own functions (the installed package is not touched):

- *Numbers in recorded kernels* (`coflo/physical/recording.py`). An operation between an array and a Python number went through a general
  search for a common type, 4 to 5 us each time. The usual case now takes the short way. The kernels are the same
  (equal hashes in all five scenes, `checks/same_kernels_*.log`); a build is about 5 ms shorter, a frame of `near` 2 to 3 ms.
- *Arrays from torch* (`coflo/physical/interop.py`). Every hand-over left a reference cycle that held the torch memory until
  Python's collector happened to run: after a build of `near` up to 1.2 GB of old states. Now 1.38 GB are in use after every build
  (1.38 to 2.57 before), and 4.7 GB reserved in place of 5.5 (`gc/before_near.log`, `gc/after_near.log`). The build time does not change.

The order of a torch and a Dr.Jit kernel on the same memory needs no synchronisation (`checks/race.log`, 0 of 36 wrong;
now also a unit test).

### 3.8 The state no longer depends on the seed

With the defaults (first-hit readout, link coupling, source points, kept responses) no packet is traced in a build. The same seed,
another seed and 32 times the packet budget give the same read state within 4.5e-7 relative L2 in all five scenes
(`final/seeds_*.json`), the rounding of single-precision sums on the GPU. A refine round draws only the points on the lamps again and
changes the state by at most 3.2e-4; a state summed on the host equals the one summed on the device within 5e-7
(`checks/host_and_rounds*.log`).

### 3.9 A generator that starts from E1

`coflo_total` accepts a generator that asks for the explicit first flight E1 in place of s (attribute `start = "E1"`), for dense
states. WL144 needs it for its relation generator; the default is unchanged.

## 4. Where the time goes now

One typical build of section 1 (the middle one of the second to fourth edit), before / now (ms):

| stage | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| relation of the coupling | 1,024 / 28 | 845 / 21 | 420 / 17 | 794 / 18 | 725 / 31 |
| light through glass and mirrors | 92 / 34 | 0 / 0 | 46 / 18 | 213 / 25 | 0 / 0 |
| source state | 67 / 6 | 84 / 5 | 48 / 4 | 116 / 4 | 61 / 2 |
| surface, medium and glass responses | 993 / 25 | 4,085 / 23 | 437 / 12 | 1,356 / 4 | 528 / 1 |
| coupling | 320 / 21 | 325 / 11 | 120 / 6 | 111 / 5 | 203 / 16 |
| generator and its inputs | 298 / 11 | 356 / 8 | 132 / 6 | 177 / 5 | 0 / 0 |
| rest | 1,281 / 5 | 981 / 6 | 39 / 2 | 39 / 1 | 42 / 2 |
| whole build | 4,076 / 131 | 6,676 / 73 | 1,242 / 64 | 2,806 / 62 | 1,558 / 51 |

What the backend holds on the device after a build and a frame (MB), and to what it belongs. The peak during a build is 3.7 GB in
`near` and `sss` (12.6 and 13.3 before).

| part | belongs to | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- | --- |
| learned operators as loaded | materials | 117 | 137 | 98 | 98 | 20 |
| responses and spatial weights | materials and surfaces | 94 | 36 | 37 | 17 | 8 |
| carrier (patches, addresses) | surfaces | - | - | - | - | 107 |
| read response and joins | materials and surfaces | 4 | - | - | - | - |
| response of the medium or the glass | the object | - | 511 | - | 174 | - |
| generator features | materials | - | - | - | - | - |
| source points | surfaces | 59 | 57 | 27 | 27 | 13 |
| relation of the coupling | pairs of patches: only links of the moved object, or that it blocks, are made again | 506 | 493 | 171 | 155 | 125 |
| covers of resting objects | pairs of surfaces: only those near the moved object | 1 | 1 | - | - | 3 |
| ray records | the pose: traced again | 46 | - | 38 | 45 | - |
| read state | the pose: composed again | 567 | 319 | - | - | - |
| torch memory in use |  | 1,384 | 1,549 | 402 | 544 | 259 |

The first edit of a kind in a session still compiles kernels, because Dr.Jit orders a kernel by the age of its variables: in `near` 0.28 s
in the build and 0.34 s in the frame after it for the first move of an object, as much again for the first move of the lamp; in `sss`, `area` and `glass`
0.22 to 0.23 s in the frame after the first move (in `sss` again for the lamp), in `area` once more 0.09 s at the third, in `cushion` nothing (`final/compiles_*.log`). After that a move
compiles nothing, of a lamp either; before, every new position of a lamp compiled kernels, because its values were constants in them.

## 5. Images

| scene | start pose, WL146H | start pose, now | rms without the largest 1 % of the pixels, WL146H / now | after the edit, updated | after the edit, built from nothing |
| --- | --- | --- | --- | --- | --- |
| `near` | 2.78 / -1.37 | 2.79 / -1.40 | 2.41 / 2.42 | 2.91 / -1.21 | 2.91 / -1.21 |
| `sss` | 2.56 / -1.96 | 2.53 / -2.00 | 2.45 / 2.42 | 2.41 / -1.78 | 2.41 / -1.78 |
| `area` | 8.76 / +0.08 | 8.76 / -0.03 | 0.88 / 0.86 | 10.39 / +0.03 | 10.39 / +0.03 |
| `glass` | 13.44 / +0.43 | 13.43 / -0.40 | 1.12 / 0.73 | 13.73 / -0.49 | 13.73 / -0.49 |
| `cushion` | 1.23 / -0.70 | 1.24 / -0.71 | 1.01 / 1.02 | 1.19 / -0.63 | 1.19 / -0.63 |

- 256 x 256, 64 camera samples, draft state, seed 100; rms / mean of the difference to the path-traced image, mean over RGB, in % of its
  image mean. References of the start pose as in WL146H; those after the edit are path traced at the edited poses with the same samples
  and path depth.
- The edit moves (and turns) every object and the lamp of a scene at once.
- *The state after an edit is the state built from nothing.* The images agree in `near`, `area`, `glass` and `cushion` (largest pixel
  difference 0.0001 %). In `sss` they differ by 0.03 % rms, largest pixel 0.69 %: the kept paths through the medium were drawn at
  another pose, whose numbers round differently. Read state, relative L2: `near` 5.6e-7, `sss` 3.7e-4, `area` 4.3e-7, `glass` 4.3e-7, `cushion` 2.0e-7 (`final/updated_same_*.log`).
- The radial streaks that WL146H had on the back wall of `sss` and `glass` are gone, with the sampled operators and packets that this work replaced.
- *Why `near` is darker than its reference.* The whole difference is in the state's part (`final/parts_of_the_difference.log`; the camera's part
  agrees within 0.01 %). The reference of `near` ends after six events, the learned Global part of this checkpoint was trained on five, as WL146C
  found for `sss`. State's part against the reference's light of two and more events, rms / mean in % of it, also against a second reference
  that follows 24 events (`checks/near_generator_or_flight.log`, `near_strip.log`; explicit orders: every path order from the one before it with the
  same S and C):

|  | start pose, six events | after the edit, six events | after the edit, 24 events |
| --- | --- | --- | --- |
| learned Global part | 5.38 / -3.33 | 6.10 / -2.97 | 9.33 / -7.71 |
| explicit orders 2 to 5 | 4.62 / -2.66 | 5.08 / -2.20 | 8.54 / -6.98 |
| explicit orders 2 to 6 | 3.96 / +1.36 | 4.65 / +1.17 | 5.55 / -3.78 |
| explicit orders 2 to 20 |  |  | 3.77 / -0.25 |

  At the checkpoint's own depth the learned part is 0.7 % below the explicit orders at the start pose and 0.8 % after the edit. With enough
  orders S and C agree with the deep reference in the mean within 0.3 %; what the learned part lacks against it is the light beyond its five orders.
- *The red strip in the map of `near` after the edit* is the side of box A that the near-mirror panel shows. The reference's six events include those
  on the panel, the orders of the state do not count them. Against 24 events the learned state is -2.3 % off there, against six +35.7 %.

## 6. Defects found on the way, corrected

1. *Material of a point where two surfaces touch.* The fixtures of `near` and `sss` look a material up with a short ray from
   1 mm above the point; where a box or the sphere stands on the floor that ray meets the other surface, and the floor took its material. Parts
   that are now kept through edits would have held the contacts of the first pose: images after an edit differed by up to 0.43 % (`near`)
   and 1.07 % (`sss`) of the image mean in single pixels. The Playground now looks materials up at the surface's own
   point (`scenes.TourScene.group_scale`).
2. *Lamps did not block links* in `area` and `glass` (`form/light_blockers.log`). A lamp with a surface is now among the blockers.
3. *Segments that only touch a blocker* were decided by rounding. Blockers are taken 1e-5 of their size smaller.
4. *Defects inside this work, found by its tests before use:* correlated lamp samples in `direct_source.py` (16 seeds together were off by
   0.43 % and are now by 0.06 %, `source/panel_bias.log`), two deviations of the short way of section 3.7 from the library, the relation's
   gather for a choice of patches, an update without any link.
5. *Errors of my own measurements, found before this record:*
   - The code before WL148 holds numbers of the pose in its kernels, so every new pose compiles some. Dr.Jit keeps compiled kernels on disk. A first
     batch of timings repeated the poses of earlier runs and was too fast for that code (`near`: 0.28 s for the update of the relation in place
     of 0.85 to 1.02 s). The batch of section 1 uses moves that no run had before.
   - In `cushion` the runs of the former code had loaded today's `coflo` modules: a library of that room puts the main checkout in front of the
     search path. Its relation had another number of entries, which gave it away. `final/timing.py` now loads `coflo` first and checks where
     every module came from. The other four rooms were not affected. Section 1 agrees with the first measurement of the evening
     (`profile/base_cushion.log`, 1.50 to 1.58 s).
   - The first reference of `near` after the edit followed paths up to 24 events, the one of the start pose six. The image seemed to become
     darker by the edit (-3.2 against -1.4 %); at equal depth it does not (-1.2 %).

   The wrong runs are kept (`final/repeated_poses/`, `final/mixed_code_cushion/`, `final/edit_ref_near_24_events/`).

## 7. Measured and not used

- One kernel for the geometry and the visibility of the links: 32 to 33 ms for a box in `near` where the two kernels take 23 to 25
  (`relation/fused_near.log`, `two_kernels_near.log`).
- Leaving out the synchronisations between the stages of a build: 119.8 against 122.8 ms in `near` (`checks/nosync_near.log`).
  They stay, because the stage times come from them.
- Dr.Jit's loop optimisation: no gain.
- *A coarser direction lattice on the glossy floor of `near`.* With 4 incident and 6 outgoing nodes a bin axis in place of 7 and 11
  the floor's operator changes by 0.0078 of its albedo, about the noise of a compiled diffuse operator (0.0061); the rough metal and the
  panel need the present lattice. From the share of the floor in the state's rows this would take `near` from about 119 to
  about 95 ms. An estimate; not built. (The script, `lattice/coarse.py`, belongs to an earlier form of the split and no longer runs.)

## 8. Statements to put right

Short progress notes to the owner during this work said some things that later measurements changed:

- The row counter's cost was first described as the latency of each request. Section 3.5 has what was measured.
- "34/30/45 ms" for the relation update of `near`, and 45 ms for the cube of `cushion`, before one of the changes were sums of partial
  timings, not one direct measurement.
- "10.5 % -> 2.7 %" for the floor under the lamp's light is the error of an operator from *half* of the samples; the noise of the
  whole operator there is 7.4 % (section 3.2).
- 22 ms for the sampled crossing of the medium were measured with a synchronisation around every part.
- The covers were called "the same"; section 3.6 has the difference.
- The slow later edits of the former code were first put down to another session's CPU tests. They repeat without any other job.

## 9. Side effects

- `FirstHitRenderer` takes the light of the sources from points on the receivers by default. Its adapter's Mitsuba scene must
  therefore stand at the poses of the carrier; before, only the carrier had to be moved (`source=` keeps the former ways).
- With the defaults the presets of the Playground (packet budgets) change nothing any more.
- Scripts of WL145 to WL147 that import the inner parts of the earlier relation (`experiments/coflo145/links_fused.py`,
  `links_blocks.py`, `links_fused_profile.py`, `links_scale.py`, `fast_edit.py`) run with their own commits only.
- In `glass` the first camera frame of a process takes the depths one by one and draws other random numbers for the sphere than the
  later ones with the same seeds. Means agree within the noise. Images that are compared pixel by pixel take one frame before.
- The `glass` room is edited in place now (it was rebuilt before). With `--readout second` its camera part after such an edit equals that
  of a room built at the new poses, the state's part agrees within its sampling noise (`checks/second_readout_glass.log`). The self-check of
  the Playground passes in all five rooms (`final/selfcheck/`).

## 10. Tests

All 42 test files that touch this code pass on the local PC: 315 tests, and the eight functions of `tests/test_coflo_readout.py`, which are
written for pytest and were called one by one (it is not installed in this environment). New files:
`tests/test_coflo_{split_states,state_matrix,direct_source,recording,interop,playground_rooms}.py`.

One comparison in `tests/test_coflo_delta_chains.py` failed in the full run by its tolerance, 2e-6 of the largest value. Sums of the same
split state differ from each other by up to 2.0e-6 when they are formed again, and from the dense one by 1.9 to 3.1e-6 with a mean of
-1e-8 (`checks/repeatable.py`). The tolerance is now 1e-5. The numbers above are those of a second full run, on the code as committed.

## 11. Open

- Differences to the references that stay: the light beyond the fifth order in `near` and `sss`, which their checkpoints were not trained on
  (section 5), a spot in `sss` at the foot of the box that is too bright after the edit, the caustic of `glass` (WL146H).
- The third class of patches of section 7.
- The recording of kernels in Python on every build and frame (Dr.Jit 0.4.6). Newer versions can keep a recorded function;
  not tried.
- The first build of a session takes 10 s in `sss`, 9 of them for the medium's response. It could be kept on disk; not done.
- The Playground was driven through its backend, not looked at in the browser.
