# WL148C — The response of a medium on the numbers it tells apart

Append-only record. Follow-up of [WL148B](148B_WORKLOG_STATES_THAT_HOLD_THE_NUMBERS_OF_A_LOBE.md) (suffix): the same aim, the time of a state build after an edit, for the part that WL148B left as it was, the boundary of a medium.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's word of 2026-12-26, about 14:05, after the question why the responses of `sss` had not become faster in WL148B: "총합 44.2ms인데, 어디를 말하는건진 잘 알진 못하겠다만 일단 진행은 해봐도 좋을 것 같은데. 네가 우선권을 가져."
  The last sentence settled an agreement between two sessions to leave the states on the boundaries of media as they are; the other session was told and had no objection.
- **What kind of progress this is:** runtime optimisation. It makes the full composition of a state faster. It adds nothing to what is kept through an edit; that is the subject of WL149 to WL149B.
- Code: canonical (`coflo/`, `coflo_playground/`), commit `081a2cf0` on top of `5ff5e564`. One sentence in the text of `medium_factor.py` was corrected afterwards (section 5).
- Development measurements. No protocol was frozen and no verdict is given. Nothing is closed or adopted by this file.
- Evaluation: `evaluation/148C/` (six figures, `index.html`, `index.pdf`, `numbers.json`, `summary.json`, `manifest.json`). Numbers are read from `numbers.json` or from the logs in `results/coflo148c/` (not tracked) that the text names.

## 1. Result

State build after a rigid edit, draft state, 256 x 256 viewport, first-hit readout. The code before (commit `5ff5e564`) and with this batch in turn on the same GPU, two runs a code of twelve random edits with a camera frame after each, the same moves for both, to
poses that no run had before. Medians without the first three edits of a run.

| | `near` | `sss` | `area` | `glass` | `cushion` |
| --- | --- | --- | --- | --- | --- |
| after an edit, before / now (ms) | 40.2 / 41.0 | 41.8 / **22.1** | 21.4 / 22.1 | 23.1 / 21.3 | 13.2 / 13.2 |
| the two runs, before | 39.6, 40.4 | 41.2, 42.7 | 21.4, 21.5 | 24.1, 22.3 | 13.2, 13.2 |
| the two runs, now | 41.1, 40.9 | 22.2, 21.7 | 22.1, 22.0 | 21.9, 20.9 | 13.2, 13.1 |
| surface, medium and glass responses (ms) | 2.7 / 2.7 | 19.9 / **2.9** | 1.4 / 1.4 | 2.7 / 1.1 | 0.6 / 0.6 |
| without an edit (ms) | 25 / 22 | 36 / 14 | 13 / 13 | 7 / 6 | 5 / 5 |
| first build of a session (s) | 2.99 / 2.99 | 9.50 / 10.91 | 1.47 / 1.41 | 3.23 / 3.23 | 0.90 / 0.92 |

`sss` is the room with the medium. In `glass` the kept paths through the sphere use the new kernel of section 3.3. The other three rooms run the same steps as before; their differences, up to 0.8 ms, are those of the runs. A frame of 16 samples after the build takes 17.3 ms in `sss` (19.5 before) and 11.9 in `glass` (11.5).

## 2. What held these builds up

Three applications of the medium's response took 19.2 of the 44 ms of a build in `sss` (`results/coflo148b/logs/medium_steps_sss.log`). Of one application of 7.1 ms

| | ms |
| --- | --- |
| light at 3,136 direction nodes of 72 x 49 points of the boundary -> first collisions in the medium | 3.4 |
| first -> last collisions: the learned matrix, 991 x 991 a colour | 0.03 |
| last collisions -> 7,744 direction nodes of 72 x 25 points | 1.7 |
| light that crosses the medium without a collision | 1.9 |

The learned part was free. The time went into states that hold every direction on both sides of it. WL148B had made such states small where a response acts at the point where light arrives. A medium is not of that kind: light that enters at one point leaves all over the boundary.

## 3. What was changed

### 3.1 The numbers of a node (`coflo/transport/medium_factor.py`, `lobes.Columns`)

Where light collides first in the medium says little about the direction it came from. How little, the response itself says: over all points of the boundary, the singular directions of the whole response (light in, collisions, light out) in the L2 norm of radiance. Their values fall to 1 % of the first
one after 43 directions coming in and 38 going out (`results/coflo148c/dev/settings1.log`). Kept are those above 0.5 %: 66 numbers a node for what arrives, 58 for what leaves. The going-out ones are taken by azimuth frequency, the form that the link entries and the camera's
state read since WL148B. A split state holds these numbers on the boundary; the direction nodes are not formed any more on the way.

### 3.2 The parts of a patch

Of all the light on a patch, 49 nodes x 66 numbers, the medium tells 127 parts apart, and it sends 120 (singular values above 0.1 % of the largest one of the whole response). So the way to the first collisions and the way from the last ones are products of small matrices, 240 MB in all, in place of two sparse
matrices with 46 million entries. The learned matrix between them is the same.

### 3.3 Light that crosses without a collision (`lobes.Nodes`, `state_matrix.py`, `.cu`)

It keeps its direction, so it is a part of the state for itself, on direction nodes. These have 4 (in) and 6 (out) nodes along an axis of a direction bin in place of 7 and 11. The narrower hats of the functional states are exact parts of the wider ones, so nothing is lost when light is brought to them but resolution. The
kept paths are applied by a kernel that goes through the outgoing nodes that have entries, in place of torch's sparse product. With both one application takes 0.19 ms (1.94 before). The same kernel serves the glass sphere, on the lattices it had.

### 3.4 The camera's state on the boundary

The camera reads the scattered light there from direction nodes, for the first order and for the others. These are written once at the end, from the numbers, after the joins between patches. The join at the poles of the sphere needs the directions and comes after that (0.8 ms a state, the largest part of this step).

## 4. Where the time of the medium is now

| ms a build in `sss` | before | now |
| --- | --- | --- |
| its response, three applications | 19.2 | 1.8 |
| bringing light to its numbers | in the steps that write the state | 2.3 |
| direction nodes for the camera, two states | in "rest" | 2.2 |

(`results/coflo148c/final/medium_now.json`, every step awaited.) The other stages of `sss`: coupling 6.3 ms, the relation 4.8, the generator and its inputs 4.3, the source state 2.3.

## 5. Is it the same light?

- *Rooms without a medium or glass:* the read states differ by less than 4e-7 (relative rms at a million random points, start pose and three edits).
- *`sss`, read state.* Against the code before 0.15 % rms. Against a response made much finer (176 and 106 numbers, 307 and 290 parts, twelve drawn paths a node):

| rms (%), largest of four poses | before | now |
| --- | --- | --- |
| surfaces of the room | 0.10 | 0.12 |
| boundary of the medium | 0.06 | 0.18 |

  What changes on the surfaces is the noise of the drawn paths. On the boundary it is what the numbers and parts leave out. The fit of the learned matrix itself is off by 0.3 to 0.6 % in the flux of a patch (WL148).
- *The two lattices of the crossing light.* Four draws of each with two paths a node: 0.117 % (7 and 11 nodes, 11.0 M entries) and 0.111 % (4 and 6 nodes, 3.6 M entries) on the surfaces, the noise of the reference 0.03 % (`final/crossing_draws.json`). They err the same. A first comparison of one draw each had suggested that the wider ones err less, and the text of the module said so in
  commit `081a2cf0`; that was not right and has been corrected. With an extinction of 2 in place of 12, a thin medium, one draw each gave 1.22 % and 0.90 % (`dev/logs/product.log`).
- *Images*, 256 x 256, 64 samples: against path tracing 2.53 % rms before and now at the start pose, 2.40 % after the edit of WL148. Between the codes 0.09 and 0.12 %, single pixels 1.6 % of the image mean, on the floor beside the ball, where the crossing light arrives. In `glass` 0.05 and 0.04 %: its paths are drawn with other numbers now.
- *Light below zero.* The former form cut the scattered radiance off at zero, the new one cannot. In `sss` 1e-5 of the light of the first order is below zero, on the dark side of the ball, at most 2.6 % of the mean radiance there; the state of the other orders is positive everywhere (`dev/logs/neg_new.log`).

## 6. Trials that were not kept

- *Narrower or wider tolerances*, `sss` start pose, boundary of the medium against the finer response (`dev/settings1.log`): 1 % and 0.1 % (43 and 38 numbers) 0.25 %, 0.5 % and 0.05 % 0.14 % at 0.64 ms an application in place of 0.45, 1 % and 0.2 % 0.32 %. More paths of the crossing light (four a node) change nothing.
- *Tensors in torch's sparse format on the wider lattices*: 0.67 ms an application.

## 7. Limits

1. Making the response takes 1.4 s longer at the first build of a session (10.9 s in all, 8.9 of them the fit of WL148).
2. The form is that of WL148: isotropic scattering, a kernel in product form, not more than 24 mean free paths. Another medium keeps its sampled operator and all direction nodes.
3. A glass boundary keeps all direction nodes.
4. Not run: Linux. Not measured: a medium with a larger boundary than 72 patches.
5. Whether states that hold these numbers count as the same functional representation is the question that WL148B left to the owner. It now concerns the boundary of a medium as well.

## 8. Checks

- 46 test files, no failure (`results/coflo148c/logs/tests_1/`), before the commit. New: `tests/test_coflo_medium_numbers.py` (8 tests): the response, the coupling from and to the boundary, the read state with and without the crossing light, and the whole composition on the numbers against the dense states.
- The dense states take the same response (their light is brought to the numbers and back), so both paths of the composition agree.
