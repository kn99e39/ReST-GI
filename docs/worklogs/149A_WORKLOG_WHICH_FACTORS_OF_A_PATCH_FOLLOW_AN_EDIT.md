# WL149A — Which of a patch's learned factors have to follow an edit

Append-only record. Suffix of WL149: the same question, one level finer, on the same generators and rooms.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`
  (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's direction of 2026-12-26 (WL149, head), which asks to tell apart invalidation that the physics needs and invalidation that
  the architecture or its update rule causes.
- Code: canonical (`coflo/transport/kept_factors.py`). The measurement scripts are in `experiments/coflo149a/`; they use `experiments/coflo149/lib149.py`.
- Sections 1 to 4 were written before the confirmatory runs and are frozen with the commit that adds this file. Results follow after them.

## 1. What WL149 left open

The rule of WL149 keeps or renews the four factors of a patch (c, Q, P, a) together, and it renews every patch of a moved object. Two things about it were
assumed and not measured: that the four factors go out of date together, and that a patch that has moved needs new factors. In WL149 about half of
the patches made again belonged to the moved object.

A patch has 66,816 numbers in its factors. c (15,360) and a (49,152) are made for every direction bin; Q and P (1,152 each) are one matrix a patch and cost next to nothing.

## 2. Development measurements (`validity.py`, seed 9105, ten random edits of objects a room; not evidence of the frozen questions)

The learned incident Global state E after an edit, with all factors new, against E with some of them kept from the start pose. Distances of the patch fluxes over all patches, in %, median / largest over the edits:

| kept from the start pose, on all patches | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| c only | 0.000 / 0.002 | 0.001 / 0.002 | 0.013 / 0.044 | 0.000 / 0.000 |
| Q only | 0.024 / 0.210 | 0.029 / 0.145 | 0.031 / 0.093 | 0.039 / 0.143 |
| P only | 0.180 / 0.937 | 0.366 / 1.785 | 0.040 / 0.158 | 0.215 / 0.758 |
| a only | 0.165 / 0.755 | 0.156 / 0.741 | 0.122 / 0.492 | 0.005 / 0.016 |
| all four | 0.296 / 1.419 | 0.533 / 2.655 | 0.157 / 0.586 | 0.211 / 0.782 |

- *The factors do not go out of date together.* c holds nearly everywhere after every edit. Of the small ones P is the one that an edit changes most. a depends on the edit: turned objects need new ones.
- *The renewed share at hand, but Q and P new everywhere:* the deviation falls from 0.043–0.212 to 0.023–0.126 % (`near`), 0.096–0.524 to 0.025–0.154 (`sss`), 0.059–0.240 to 0.046–0.185
  (`area`) and 0.084–0.372 to 0.001–0.005 (`glass`).
- *Which patches are chosen is not the limit.* With 10 % of the patches made again, choosing them by the distance of the tokens, by a distance weighted with the generator's own derivatives, or by an oracle that
  knows what every patch is really off by gives nearly the same deviation of E: the token's distance is at most 7 % of that deviation behind the oracle in the median of a room and 12 % at a single edit, although it orders
  the patches only loosely (rank agreement with the true error 0.32 to 0.89, the weighted distance 0.63 to 0.98).
- *A patch that has moved without turning is not special.* Moves of 2 to 20 cm change the tokens of the moved patches by 0.008 to 0.10 of their length. Carried along with the object, their factors give an E on them that is
  0.5 to 5 % off, while the explicit transport to these patches changes by 0.4 to 9 %. Turns of 11 to 25 degrees change the tokens by 0.2 to 1.1, and carried factors are 7 to 41 % off. To renew every translated patch is an
  invalidation that the rule of WL149 causes; neither the physics nor the generator asks for it.

## 3. The rule (`coflo/transport/kept_factors.py`)

After every change of the relation the tokens of all patches are computed anew, as before. Then

- Q and P are made anew for all patches;
- c and a, the functions of the token and of the world directions of the bins, are made again on the patches whose token is further than the tolerance from the one they were made from (L2, relative) or whose
  frame has turned by more than the tolerance (the larger of the changes of its normal and its tangent, radians), and kept elsewhere;
- patches of the moved object are judged like all others.

The comparison is with the making, as in WL149. The tolerance stays at 0.1. On development edits (seed 9106, twelve a room) the new rule at 0.1 made 5.2, 4.0, 3.3 and 4.3 % of the patches again (median, objects; `near`, `sss`, `area`, `glass`)
where that of WL149 made 7.8, 8.1, 8.0 and 9.3 %, with largest deviations in S E of 0.195, 0.204, 0.152 and 0.001 % against 0.376, 0.595, 0.142 and 0.361 %. A larger tolerance was not taken: at 0.2 `area` would be further off than with the rule of WL149.

The generator, its weights, its output and the composition are unchanged.

## 4. Questions, frozen criteria, runs

Rooms, start poses, readout, states and measures as in WL149 (section 3 there). Arms, always at the same poses, source states and links:

| arm | factors |
| --- | --- |
| *new* | all made again at every pose (control) |
| *bins* | the rule of section 3, tolerance 0.1; 0.02, 0.05, 0.2, 0.4 and "none made again" are reported beside it (Q and P always anew) |
| *whole* | the rule of WL149, tolerance 0.1 (control of the change) |
| *explicit* | none: the orders that the generator stands for, by the same responses and links |

| | question | supported if |
| --- | --- | --- |
| W1 | Exact reuse where the relation has not changed | as V1 of WL149: no patch is made again and E differs from the full regeneration by at most 1e-5 (relative L2), in every room |
| W2 | Less is made again | single edits of objects: the median share of patches whose c and a are made again is at most 0.8 of that of *whole* at the same edits, in every room |
| W3 | What is kept is right | every single edit in every room: *bins* against *new* at most 0.002 in J and 0.015 in S E (flux); and in every room the largest deviation in S E at most 1.25 times that of *whole* |
| W4 | Fidelity is kept | every single edit: the distance to *explicit* at most 0.003 (S E) and 0.001 (J) larger than with *new*; images at the edited poses of WL148: rms error against the path-traced reference at most 0.05 percentage points larger than with *new* |
| W5 | Nothing adds up | sequences of 24 edits, walk and slide: *bins* against *new* at most 0.002 in J at every step and after the return to the start pose |
| W6 | Cost | measured, no criterion: build after an edit and its generator stage for *new*, *whole* and *bins*. WL149 has shown that the factors are 2 to 4 ms of a build |
| W7 | Which factor goes out of date, and on which patches | measured, no criterion: section 2 on new edits |

A room or an edit that misses a bound makes the question *not supported*; no bound is changed afterwards.

| script | what | edits per room | seed |
| --- | --- | --- | --- |
| `experiments/coflo149/exact.py` | W1 | none | - |
| `experiments/coflo149a/reuse.py` | W2, W3, W4 | 16 | 149101 |
| `experiments/coflo149a/sequence.py` | W5 | 24 + 24 | 149102 |
| `experiments/coflo149a/images.py` | W4, images | the edit of WL148 | camera seed 1000 |
| `experiments/coflo149a/validity.py` | W7 | 12 | 149103 |
| `experiments/coflo149a/cost.py` | W6 | 24, two runs per arm in the order bins, whole, new, new, whole, bins | 149104 |

`cost.py` runs with the card for itself. Raw results: `results/coflo149a/final/` (not tracked).
