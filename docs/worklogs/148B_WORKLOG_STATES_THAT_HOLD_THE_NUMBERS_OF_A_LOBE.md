# WL148B — States that hold the numbers of a lobe

Append-only record. Follow-up of [WL148A](148A_WORKLOG_HOST_WORK_OF_A_STATE_BUILD.md) (suffix): the same aim, the time of a state build after an edit. WL148 left out work whose result an edit does not
change, WL148A the waiting of host and GPU for each other. This one makes the light on glossy and mirroring patches smaller, in memory and in every step that moves it.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's order quoted in [WL146H](146H_WORKLOG_RAY_RECORDS_OF_LIGHT_THROUGH_DELTA_EVENTS.md) (the cost of the state build as the aim), and the owner's word of 2026-12-26, about 07:41: "148B도 일단 진행은 시켜. 빠르면 좋지."
  Work on it had begun that morning and was stopped at about 06:25 in favour of the selective update of the Global factors ([WL149](149_WORKLOG_SELECTIVE_UPDATE_OF_THE_GLOBAL_FACTORS.md), section 0). It went on beside WL149A.
- **What kind of progress this is:** runtime optimisation. It makes the full composition of a state faster. It adds nothing to what is kept through an edit; that is the subject of WL149 and WL149A.
- Code: canonical (`coflo/`, `coflo_playground/`), commit `55fb0daf` on top of `4c1a0cc1`.
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/148B/` (five figures, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`). Numbers are read from `numbers.json` or from the logs in `results/coflo148b/` (not tracked) that the text names.

## 1. Result

State build after a rigid edit, draft state, 256 x 256 viewport, first-hit readout. The code before (commit `4c1a0cc1`) and with this batch in turn on the same GPU, two runs a code of twelve random edits with a camera frame after each,
the same moves for both, to poses that no run had before. Medians without the first three edits of a run.

| | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| after an edit, before / now (ms) | 66.2 / **41.8** | 42.8 / 44.2 | 31.9 / **22.7** | 27.6 / 25.3 | 13.2 / 13.6 |
| the two runs, before | 66.2, 66.1 | 42.5, 44.0 | 31.4, 33.3 | 26.3, 27.8 | 13.1, 13.3 |
| the two runs, now | 41.8, 41.7 | 44.4, 44.0 | 22.5, 23.4 | 25.1, 26.8 | 13.6, 13.4 |
| the GPU works on kernels (ms) | 54 / 27 | 38 / 39 | 22 / 14 | 11 / 11 | 1 / 1 |
| without an edit (ms) | 51 / 23 | 39 / 37 | 20 / 13 | 7 / 10 | 8 / 5 |
| largest memory of the tensors in a build (GB) | 3.9 / 2.3 | 2.3 / 2.3 | 1.9 / 1.5 | 0.9 / 0.9 | 0.6 / 0.6 |
| first build of a session (s) | 2.26 / 3.04 | 9.80 / 9.81 | 1.12 / 1.59 | 3.54 / 3.69 | 1.02 / 1.03 |

`near` and `area` have glossy and mirroring surfaces; the other three rooms have none, their times are the same within the scatter of the runs. Images and states are the same (section 5).

## 2. What held these builds up

A state held 3,136 direction nodes at each of the 49 spatial nodes of a glossy or mirroring patch (outgoing: 7,744 at 25), 1.8 and 2.3 MB a patch. Every step moved all of them. The response had been using less since WL148: a product with the operator's largest singular
directions, those above 1 % of the albedo, 47 for the glossy floor of `near` and 318 for its rough metal. These numbers were formed inside each response from the direction nodes and written out as direction nodes again, for the next step to read. In `near` the responses took 22 ms of a build.

A mirror tells nearly all directions apart, so there nothing can be left out of the state. But its response wrote what it sends in all 7,744 directions of the outgoing lattice, and the link entries read some percent of that.

## 3. What was changed

### 3.1 Two forms of an operator (`coflo/transport/lobes.py`, `lobes.cu`)

- `Columns`: K = D E^T with the singular directions above the same 1 % as before. A state holds z = E^T x, the numbers that K tells apart, at each spatial node.
- `Mirror`: an operator that needs more than 800 numbers. A state holds its direction nodes. For every cell of outgoing directions there is a list of the numbers it takes light from: the incident nodes around the mirror direction, and a smooth rest of a few columns under the same tolerance. In
  the mean 48 numbers for the near-mirror of `near`, 97 for the floor of `area`.
- K commutes with turns about the normal by whole azimuth sectors, so both forms are written down for one sector and turned for the others.

The dividing number was measured (`forms.log`, 72 patches, lobes cos^p of 67 to 3,071 numbers): the products on the patches cost the same near 750 numbers, 1.9 to 2.1 ms in the mirror form whatever the lobe. The narrower the lobe, the shorter the mirror's lists. In `near` the
rough metal as a mirror makes a build 9 ms longer, the glossy floor as a mirror nine times as long (`most_near.log`), because the lists of a wide lobe hold most of the directions.

### 3.2 Three kinds of patches (`coflo/transport/split_states.py`)

| patch | incident state per spatial node | |
| --- | --- | --- |
| flat: diffuse response | the flux | as before |
| lobed: glossy response or mirror | the numbers of its operator, one part for each operator it has or is read with; the flux as well where a diffuse group shares the patch | new |
| full: boundary of a medium or of glass | 3,136 direction nodes; the domain operators work on them | as before |

Light reaches the numbers in one of three ways: from the source points, the records of light through delta events and the link entries by direction into a buffer that a matrix product then takes to the numbers; from the generator's modes straight, by their numbers; from a response without any step, because
an outgoing state holds the same numbers with the material's spatial weights applied.

### 3.3 The coupling reads one direction at a time (`coflo/transport/coupling_kernel.py`, `.cu`)

An entry adds up the list of its direction. 92 % of the entries that leave lobed patches in `near` and 72 % in `area` leave a cell wider than the node spacing, the whole patch or a quarter of it. What `Columns` send from these five cells is written down for all directions before the entries (0.2 ms for
256 patches); the other entries, and all of a mirror's, use the lists.

### 3.4 The read state

The joins between patches and the correction for covered parts are the same for every direction, so they act on the numbers. The direction nodes that the camera reads are written once, at the end.

## 4. What a state holds now

| | `near` | `area` |
| --- | --- | --- |
| glossy patches x numbers | 256 x 47, 72 x 318 | - |
| mirror patches x numbers | 30 x 3,136 | 144 x 3,136 |
| diffuse patches x 1 | 948 | 464 |
| incident state, before / now | 661 / 76 MB | 266 / 266 MB |
| outgoing state, before / now | 832 / 39 MB | 335 / 136 MB |

The read state that the camera uses keeps its direction nodes and its size.

## 5. Is it the same light?

- *States.* The assembled read states of both codes at a million random points (start pose, then three single edits): relative rms difference at most 4.3e-5 in `near`, 1.3e-4 in `area`, 3.7e-7 in the other rooms (single precision). Two approximations are new: a mirror's lists leave out what is below the
  tolerance, and the three colours of an operator are taken as one where they differ by less than a tenth of it.
- *Images*, 256 x 256, 64 samples, against the code before: rms 0.0034 % (`near`) and 0.0006 % (`area`) of the image mean at the start pose, 0.0093 and 0.0007 % after the edit of WL148, largest pixel 0.052 %. The errors against path tracing are the same to the second digit.
- *The representation.* The operators and what they leave out are those of WL148. No later step uses anything of the light on a lobed patch but these numbers, so the state holds less than the functional state there and nothing that is used is lost. A new response on such a patch, a material edit for
  instance, needs a new state; a rigid edit does not. Whether this counts as the same functional representation is for the owner to judge; `docs/Architecture.md` describes it as it is now.

## 6. Where the time is now

| stage after an edit, before / now (ms) | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| relation of the coupling | 4.7 / 4.9 | 4.7 / 4.9 | 2.2 / 2.1 | 1.8 / 1.8 | 5.8 / 5.6 |
| light through glass and mirrors | 12.5 / 12.6 | - | 7.4 / 7.3 | 13.1 / 13.0 | - |
| source state | 2.4 / 3.0 | 1.4 / 1.3 | 2.0 / 1.8 | 1.9 / 2.0 | 1.8 / 1.7 |
| surface, medium and glass responses | 22.1 / 2.8 | 20.7 / 20.5 | 11.5 / 1.5 | 3.2 / 2.7 | 0.6 / 0.6 |
| coupling | 13.4 / 11.2 | 5.1 / 5.5 | 3.6 / 4.2 | 1.1 / 1.1 | 3.0 / 3.8 |
| generator and its inputs | 6.9 / 4.9 | 4.7 / 4.7 | 4.0 / 4.7 | 2.9 / 3.0 | - |
| rest | 4.2 / 2.3 | 6.3 / 7.3 | 1.2 / 1.1 | 3.5 / 1.7 | 2.1 / 1.9 |

In `near` the GPU works on kernels for 27 of 42 ms, in `area` for 14 of 23 (rays not counted). The largest stage of `near`, `area` and `glass` is now the light through glass and mirrors, that of `sss` the medium.

## 7. Trials that were not kept

- *All directions of the outgoing lattice written down for the entries* (the first version): in `near` a build took 1.3 ms longer, some 0.6 of it by the slower material weights below, and 0.4 GB more (`table_or_lists_near.log`, three runs in turn).
- *All entries by lists*, nothing written down: the two passes over the entries took 2.7 and 4.5 ms in `near` instead of 2.4 and 2.6 (development runs of one build each). Most entries read the same few cells of the rough metal, each time a sum of 318 numbers.
- *The material weights as a kernel of its own*: 2.3 ms for the floor of `area`; leaving out the zeros of the weights changed nothing. One matrix product a patch, the weights of the three colours interleaved, takes 0.9.

## 8. Limits

1. The first build of a session takes 0.8 s (`near`) and 0.5 s (`area`) longer: it makes the lists of the mirrors and decides which colours are the same.
2. A lobe that is wide but so noisy in its compiled operator that it needs more than 800 numbers would become a mirror with very long lists: right, but slow. None of the present materials is of that kind.
3. Mirrors keep 3,136 numbers a node. `area` gains from the coupling alone.
4. A surface with several glossy groups holds one part for each. Tested on small scenes; no Playground room has one.
5. Not measured: scenes with many more patches. Not run: Linux.

## 9. Checks

- 350 tests in 45 files and the 8 functions of `test_coflo_readout`: no failure (`results/coflo148b/logs/tests_1/`; the new file `tests/test_coflo_lobes.py`, 9 tests, was run by itself). After the last change of texts and of the dividing number: `test_coflo_lobes`, `test_coflo_split_states`, `test_coflo_kept_factors`
  again (29 tests).
- The tests compare every step with dense states: packets, light gathered by direction, both forms of the response, the learned state, the coupling with covered parts and on mesh charts, patches with two operators, the read state, the whole composition.
- The Playground's self-check ends without an error in `near` and `area`. A build that keeps its running state in host memory gives the same state (4.0e-7).
