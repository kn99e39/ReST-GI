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

## 5. Results

Confirmatory runs of 2026-12-26, 08:08 to 08:15, at revision `8571ac80`; all 44 runs ended without an error. Reviewer package: `evaluation/149A/` (`index.html`, `index.pdf`, eight
figures, `numbers.json`, `manifest.json` with the hashes of the raw files). `experiments/coflo149a/report149a.py`, which applies the criteria of section 4, was written after the runs and
is committed with this record. Percentages of E, S E and J are flux distances.

The runs had been started once before, at 08:04, two at a time. Together they needed more than the card's memory and an edit took some 19 s in place of one or two. That start was stopped at 08:08 with
two rooms part-way through `reuse.py`; its files are kept apart (`results/coflo149a/stopped_0804/`) and nothing of them is used. The lines of its first edits had been seen when its progress was checked.
Revision, seeds and arms of the second start are the same; the runs then went one at a time.

### 5.1 The frozen questions

| | `near` | `sss` | `area` | `glass` | outcome |
| --- | --- | --- | --- | --- | --- |
| W1 after a build without an edit: patches made again; E off by | 0; 5.4e-8 | 0; 6.3e-8 | 0; 5.5e-8 | 0; 5.3e-8 | supported |
| W2 c and a made again, median: *bins* / *whole* | 2.5 / 6.8 % | 3.2 / 6.8 % | 5.1 / 9.5 % | 1.0 / 6.2 % | |
| W2 their ratio (bound 0.8) | 0.37 | 0.47 | 0.53 | 0.16 | supported |
| W3 *bins* against *new*, largest: J / S E | 0.007 / 0.101 % | 0.042 / 0.223 % | 0.020 / 0.240 % | 0.000 / 0.001 % | |
| W3 largest S E over that of *whole* (bound 1.25) | 0.67 | 0.34 | 1.04 | 0.00 | supported |
| W4 distance to *explicit*, *bins* minus *new*, largest: S E / J (points) | +0.016 / +0.002 | +0.084 / +0.032 | +0.036 / +0.004 | +0.000 / +0.000 | |
| W4 image rms against path tracing, *new* / *bins* | 2.906 / 2.905 % | 6.368 / 6.362 % | 10.386 / 10.386 % | 13.726 / 13.726 % | supported |
| W5 largest J over 24 edits: walk / slide | 0.024 / 0.020 % | 0.024 / 0.024 % | 0.028 / 0.029 % | 0.000 / 0.000 % | supported |

W6 and W7 were measured without a criterion (5.4, 5.3).

### 5.2 How much is made again

| edits of objects | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| patches with c and a made again, median / largest: *bins* | 2.5 / 8.7 % | 3.2 / 15.8 % | 5.1 / 13.0 % | 1.0 / 11.2 % |
| *whole* | 6.8 / 8.7 % | 6.8 / 15.8 % | 9.5 / 15.8 % | 6.2 / 14.0 % |
| of the moved object's own patches, median: *bins* (*whole*: all) | 12 % | 66 % | 12 % | 0 % |
| S E off by, median / largest: *bins* | 0.043 / 0.101 % | 0.046 / 0.223 % | 0.095 / 0.240 % | 0.000 / 0.001 % |
| *whole* | 0.065 / 0.151 % | 0.123 / 0.659 % | 0.114 / 0.230 % | 0.085 / 0.430 % |
| J off by, largest: *bins* / *whole* | 0.007 / 0.011 % | 0.042 / 0.100 % | 0.020 / 0.024 % | 0.000 / 0.070 % |
| the worst single patch in J: *bins* / *whole* | 2.63 / 3.27 % | 0.45 / 1.58 % | 0.26 / 0.28 % | 0.02 / 0.53 % |

(Deviations over all edits, lamps among them. The generator with all its factors new is 4.1 to 6.0 % off from the explicit composition in S E and 0.6 to 1.7 % in J, medians.)

- *Fewer patches, smaller deviations.* The rule makes c and a again on a sixth to a half of the patches that the rule of WL149 made again, and what is kept is off by less in three rooms. In `area` it is as much.
- *After a turn both rules do the same.* In `near` and `sss` all patches of a turned object lose their factors under both, so the largest shares are equal there.
- *Sequences.* A slide of 24 steps leaves J off by 0.024 % in `sss` and by less than 0.001 % in `glass`, where the rule of WL149 leaves 0.100 and 0.109 %. Most of what built up there came from
  Q and P. In `area` the two rules do the same.
- *Tolerance* (figure 04). At 0.02 the rule makes 6 to 29 % of the patches again (medians) and S E is off by at most 0.062 %; at 0.4 it makes at most 0.5 % again, with 0.21 to 0.40 % in the first three rooms.

### 5.3 Which factor goes out of date (W7)

E with only one kind of factor kept from the start pose on *all* patches, 12 edits of objects a room, median / largest:

| kept | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| c, from the source's light | 0.001 / 0.003 % | 0.001 / 0.006 % | 0.016 / 0.071 % | 0.000 / 0.001 % |
| Q, into the latent | 0.030 / 0.314 % | 0.015 / 0.082 % | 0.050 / 0.193 % | 0.057 / 0.207 % |
| P, out of the latent | 0.231 / 1.058 % | 0.484 / 2.078 % | 0.082 / 0.258 % | 0.304 / 1.108 % |
| a, into E | 0.210 / 0.833 % | 0.196 / 0.908 % | 0.236 / 0.951 % | 0.007 / 0.024 % |
| c and a | 0.210 / 0.834 % | 0.196 / 0.909 % | 0.243 / 0.955 % | 0.007 / 0.024 % |
| all four | 0.380 / 1.690 % | 0.682 / 3.183 % | 0.318 / 1.057 % | 0.297 / 1.040 % |

- The development picture holds on new edits. c, 15,360 of a patch's 66,816 numbers, follows an edit so little that keeping it everywhere costs at most 0.07 %. The two small matrices hold most of what an edit changes in `sss` and `glass`, about half of it in `near`;
  in `area` most of it is in a.
- *Patches of the moved object.* Moves change their tokens by 0.8 to 23 %, and factors carried along give an E there that is 0.4 to 10 % off; the explicit operator's row there, seen from the patch, changes by 0.4 to 11 %. Turns change the tokens by 3 to 132 %
  and the carried E by 1.4 to 50 %, the explicit row by 1.8 to 50 % (figure 03). So the two go together, and a moved patch differs from a standing one in degree only.
- *The choice of patches.* With 10 % of the patches made again, the token's distance gives medians of 0.068, 0.054, 0.099 and 0.002 % (c and a kept elsewhere), the oracle 0.067, 0.053, 0.097 and 0.002 %.

### 5.4 Cost (W6)

| state build after an edit (ms), 24 edits, two runs an arm | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| *new* | 76.1 | 48.1 | 31.7 | 25.3 |
| *whole* | 72.6 | 44.6 | 30.9 | 24.7 |
| *bins* | 71.2 | 46.2 | 31.6 | 25.1 |
| the generator's stage: *new* / *whole* / *bins* | 8.1 / 5.2 / 5.1 | 5.2 / 2.2 / 2.5 | 3.2 / 2.9 / 2.9 | 2.5 / 2.2 / 2.2 |

The new rule costs what the old one does, within the spread of the runs (up to 1.6 ms between two runs of one arm). Fewer patches made again do not show in the time: the kernels that make c and a of 20 patches take as long as for 60. In `near` and `sss` the arms were 2 to 8 ms slower in this session
than in WL149; arms are compared within the session only.

### 5.5 The three kinds of reuse, each for itself

- *Factor reuse:* 95 to 99 % of the patches keep c and a through an edit of an object (median), 64,512 of their 66,816 numbers, within a measured deviation. Q and P are never kept. Nothing is exact after an edit of an object.
- *Relation reuse:* as in WL149; not touched here.
- *State recomposition:* nothing of the state is kept. The tokens, the latent, E and the state are computed anew at every build. This batch does not change that.

### 5.6 Limits

1. The rule bounds the token, not the light, as in WL149. A bound on what a patch's own E is off by would need the generator's derivatives; such a weighted distance orders the patches better (rank agreement 0.64 to 0.98 against 0.24 to 0.90), but
   with it the deviation of E was the same, so it was not built in.
2. The numbers belong to this generator. That c holds and P does not is a finding about how it was trained, not a property of transport: another generator could divide the work between its factors in another way.
3. The four rooms have 600 to 1,300 patches; larger scenes were not measured. Not run: Linux; the cushion room, which has no generator.

### 5.7 Own assessment (not a frozen verdict)

Half to five sixths of the patches that WL149 made again did not need it. That part of the invalidation came from two conventions of the update rule: to treat a patch's factors as one thing, and to treat a moved patch as a new one. Neither the physics nor the
generator asks for them. What is left at the tolerance in use is close to what an oracle would choose, so a further gain in selectivity cannot come from a better choice of patches; it would have to come from factors that depend on less of the scene, which is a matter of the
generator's architecture and not of this record.

### 5.8 Checks

- All 44 test files, 341 tests, and the 8 functions of `test_coflo_readout` (`results/coflo149a/logs/tests_1/`): one failure, `test_an_edit_makes_those_factors_again_that_no_longer_hold` in `tests/test_coflo_kept_factors.py`, which had passed twice
  before the freeze. The fault is the test's: it took the median of the patches' changes as the tolerance, so that one patch lay exactly on it, and the same pose reached a second time gives tokens that differ in the last digits (6e-8 of their length). The patch
  that failed is that one (patch 83). The tolerance of the test now lies between two patches; the file passed three times in a row since. The code under test is the one of the freeze.
- The Playground's self-check ends without an error in `near` and `glass`.
