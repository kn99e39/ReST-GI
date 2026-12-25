# WL149 — After a geometry edit: which learned Global factors stay valid, and making only the others again

Append-only record. Regular number: this batch changes the question of the development, not only its next step.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128`
  (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's direction of 2026-12-26 (morning): the optimisation of run time must not take the place of the central aim, an
  architecture that keeps the learned Global factors that are still valid after a geometry edit and renews only those that the changed
  relations and their consequences concern. It asks to tell apart full regeneration and selective update, physically needed invalidation and
  invalidation that the architecture causes, exact and approximate reuse, and to assess the reuse of factors, the reuse of relations and the
  recomposition of the state each for itself. The question that the work has to be able to answer:
  *after a geometry edit, can the valid factors of the present learned transport representation be kept while only the needed ones are renewed?*
- Code: canonical (`coflo/`, `coflo_playground/`). The measurement scripts are in `experiments/coflo149/`; they call the canonical code and
  keep what a build throws away.
- Sections 1 to 4 were written before the confirmatory runs and are frozen with the commit that adds this file. Results follow after them.

## 0. What this direction does to the work in hand (WL148B)

WL148B was under way: the response of the full patches in the operators' own coordinates, so that the outgoing state of a glossy or mirror
patch is never written out, and the coupling kernels evaluate it where a link asks for it. Development numbers: the coefficients agree with the
present ones to 6.6e-8, the directional tables differ by 3.0e-3 and 2.4e-3 (what the reduced operators leave out), the generator's modes put through the
operator agree to 1.2e-6; estimated from the parts, a build after an edit in `near` would go from 67 to about 41 ms, in `area` from 31 to about 17 ms.

Judged by the direction, it makes every part of the whole recomposition faster and keeps no learned factor: it is runtime optimisation. It is
stopped here, not finished and not discarded. The files are parked outside the package (`results/coflo148b/parked/`, not tracked: `lobes.py`,
`lobes.cu`, `kernel_cuh.diff`). Parts of it come back only where a selective update needs them. No number of WL148B beyond this paragraph is recorded.

## 1. What a patch's factors depend on

The generator (`coflo/transport/generator.py`; three rounds of messages, token width 128, 16 channels, Global rank 24) makes four factors per patch: c and Q take the
light that the patch receives from the sources into the common latent, P and a take the latent to the patch's incident Global state E.

- *A patch's factors are functions of its token and of the world directions of its bins, and of nothing else.* The token holds all that the
  factors of a patch know of the scene. So whether a patch's factors still hold can be decided from its token and its pose, without looking at the
  scene and without a guess at who is concerned by an edit.
- *The token depends on the whole scene.* It starts from the patch's own features (position, normal, tangent, area, response, open share). In each
  of three rounds it takes up a message, the features of all patches weighted with the form factors of the link relation, and a mean over
  all patches. After an edit of an object the form factors change of every patch that sees it, the next round carries that on to the patches these
  see, and the means carry it to all patches at once.
- *The latent joins every receiver with every sender.* E = modes (a P g), g = sum over the patches of Q c m(s). Also with all factors unchanged, a change
  of the light on one patch changes g and with it E everywhere. E is put together anew at every build; that is recomposition of the state, not
  regeneration of factors.

Consequence: after an edit of an object no token is bit for bit what it was, so no learned factor can be reused exactly. The first reason is
physical: the exact Global transport to a patch also changes with every change of the scene, a little. Exact reuse is possible only where the relation has
not changed (an edit of a lamp that hides nothing, a further round of the running mean). Everything beyond that is approximate reuse, and
has to say what it is off by.

## 2. The selective update (`coflo/transport/kept_factors.py`)

After every change of the relation the tokens of all patches are computed anew. They cost little beside the factors, which are made for every direction
bin (0.6 ms against 2 to 6 ms). The factors of a patch are then

- made again where its surface has moved (position, normal or tangent not bit for bit the same), or where its token is further than a
  tolerance, 0.1 relative (L2), from the token that its factors were made from,
- kept elsewhere.

The comparison is with the token of the making, not with that of the build before. What a kept factor may be off by is therefore bounded at every
build and does not add up over a sequence of edits. Where the relation has not changed, the geometry is the same object, and all factors are kept
without a comparison. Tolerance 0 is the full regeneration. `report()` says after every build how many patches were made again and how
far the tokens of the kept factors have moved.

The generator, its weights, its functional output and the composition are unchanged. The Playground's first-hit state build uses it by default
(`--factors kept`); `--factors new` makes all factors at every build, as before.

The tolerance was set on development runs (single edits of 10 and 40 cm and of 15 and 60 degrees in four rooms, seeds and poses other than those of the
confirmatory runs): 0.1 renewed 2 to 27 % of the patches at a deviation of at most 0.001 of the light J that the state is made from.

## 3. Questions and frozen criteria

Rooms: the four Playground rooms with a trained generator (`near`, `sss`, `area`, `glass`), start pose of the room, first-hit readout, draft state. Edits are
drawn at random from the seed: moves over the floor by 2 to 50 cm (log-uniform) in a random direction, turns of 5 to 90 degrees for the
objects that can turn, lamps move too.

Arms, always at the same poses and with the same source states and links:

| arm | factors |
| --- | --- |
| *new* | all made again at every pose: the control of the selective update |
| *kept* | the selective update as shipped (tolerance 0.1); other tolerances are reported beside it |
| *stale* | those of the start pose for all patches, whatever happened |
| *explicit* | none: the orders that the generator stands for, one after the other by the same responses and links; the physics on this discretisation |

Measures: J is the light that all states together send to every address, from which the state of the camera is made. S E is the outgoing learned
Global contribution by itself. "Flux" distances are sums over the patches of the difference of the patch flux, over the sum of the reference.

| | question | supported if |
| --- | --- | --- |
| V1 | Exact reuse where the relation has not changed | after a further build without an edit no patch is made again and E differs from the full regeneration by at most 1e-5 (relative L2), in every room |
| V2 | The update is selective | single edits of objects: median share of patches made again at most 0.20 and never above 0.50, in every room |
| V3 | What is kept is right | every single edit in every room: *kept* against *new* at most 0.002 in J and 0.015 in S E (flux) |
| V4 | Fidelity is kept | every single edit: the distance to *explicit* with kept factors is at most 0.003 (S E) and 0.001 (J) larger than with new ones; images at the edited poses of WL148: rms error against the path-traced reference at most 0.05 percentage points larger than with new factors |
| V5 | Nothing adds up | sequences of 24 edits, a random walk and a slide of one object in one direction: *kept* against *new* at most 0.002 in J at every step and after the return to the start pose |
| V6 | It saves a material part of a build | the state build after an edit takes at least 10 % less time with kept than with new factors, median over the edits, in every room |
| V7 | What makes factors invalid, and does the physics ask for it | measured, no criterion: the change of the tokens by dependency (own features, links of the first round, links of all rounds, means over all patches), and the change of the operator's rows, explicit against learned |

V2 to V5 use the tolerance 0.1. A room or an edit that misses a bound makes the question *not supported*; no bound is changed afterwards.

## 4. Runs

| script | what | edits per room | seed |
| --- | --- | --- | --- |
| `dependency.py` | V7 | 12 | 149001 |
| `reuse.py` | V2, V3, V4 | 16 | 149002 |
| `sequence.py` | V5 | 24 + 24 | 149003 |
| `images.py` | V4, images | the edit of WL148 | camera seed 1000 |
| `cost.py` | V1 (no edit), V6 | 24, two runs per arm in the order kept, new, new, kept | 149004 |
| `exact.py` | V1 | none | - |

`cost.py` runs with the card for itself. Raw results: `results/coflo149/final/` (not tracked).

## 5. Results

Confirmatory runs of 2026-12-26, 07:16 to 07:24, at revision `f1050458`; all 36 runs ended without an error. Reviewer package: `evaluation/149/`
(`index.html`, `index.pdf`, eight figures, `numbers.json`, `manifest.json` with the hashes of the raw files). `experiments/coflo149/report149.py`, which
applies the criteria of section 3, was written while the runs were under way and is committed with this record. Percentages of J and S E are flux distances.

### 5.1 The frozen questions

| | `near` | `sss` | `area` | `glass` | outcome |
| --- | --- | --- | --- | --- | --- |
| V1 after a build without an edit: patches made again; E off by | 0; 5.6e-8 | 0; 6.2e-8 | 0; 5.5e-8 | 0; 6.1e-8 | supported |
| V2 share made again, edits of objects: median / largest | 7.6 / 16.2 % | 7.0 / 14.1 % | 11.8 / 15.6 % | 9.5 / 20.6 % | supported |
| V3 *kept* against *new*, largest: J / S E | 0.035 / 0.38 % | 0.082 / 0.55 % | 0.029 / 0.26 % | 0.057 / 0.50 % | supported |
| V4 distance to *explicit*, *kept* minus *new*, largest: S E / J (points) | +0.05 / +0.009 | +0.20 / +0.051 | +0.06 / +0.014 | +0.07 / +0.037 | supported |
| V4 image rms against path tracing, *new* / *kept* | 2.906 / 2.906 % | 6.368 / 6.355 % | 10.386 / 10.386 % | 13.726 / 13.726 % | supported |
| V5 largest J over 24 edits: walk / slide | 0.046 / 0.030 % | 0.117 / 0.100 % | 0.033 / 0.031 % | 0.055 / 0.109 % | supported |
| V5 J after the return to the start pose, larger of the two | 0.002 % | 0.007 % | 0.005 % | 0.008 % | supported |
| V6 state build after an edit, time saved (median) | 2.2 % | 5.7 % | -0.1 % | 0.3 % | **not supported** (bound: 10 %) |

V7 was measured without a criterion (5.3).

### 5.2 Reuse of factors

- *Exact.* Where the relation has not changed, all factors are kept bit for bit: a further round of the running mean in every room, and the lamps of `near` and `sss`, which
  hide nothing. The lamps of `area` and `glass` are bodies that block; moving them keeps 90 to 94 % of the link entries, and 0 to 6.6 % of the patches are
  made again.
- *Approximate.* After an edit of an object about half of the patches made again belong to the object itself (4 to 5.5 % of all patches in `near`, 5.3 % in `area` and
  `glass`); the others lie around it.
- *What would happen without any update* (*stale*): J off by up to 0.23, 0.49, 0.09 and 0.16 %, S E by up to 1.8, 3.1, 1.0 and 1.6 %, single patches of `near` by
  more than their own light. In the images of the WL148 edits 0.45 % rms and 3.0 % in the worst pixel (`near`), 0.59 and 9.0 % (`sss`); with the selective
  update 0.015 and 0.11 %, 0.031 and 0.15 %. The update is needed, but on few patches.
- *Tolerance.* 0.02 makes 17 to 52 % of the patches again and is off by at most 0.029 % in J; 0.4 makes 4 to 7 % again and is off by at most 0.118 %.
- *Single patches.* The bound of the token is not a bound of the light. The worst patch that has at least a thousandth of the mean flux is off by 6.6 % in J
  (`near`, boxB moved by 3 cm); 99 % of the patches are within 0.7 % in every edit.
- *Sequences.* The rule compares with the token of the making. A rule that compares with the build before drifts in a slide: 0.067, 0.118, 0.161 and 0.208 % after 24 steps
  of 2 cm, against 0.030, 0.100, 0.031 and 0.109 %.

### 5.3 What makes a factor invalid, and whether the physics asks for it (V7)

Medians over the standing patches, then over the edits of objects (`dependency.py`; tokens in % of their length, operator rows in % of the row):

| | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| change of the token, everything new | 0.27 | 0.52 | 1.06 | 1.40 |
| only the links of the first round new | 0.18 | 0.26 | 0.83 | 1.07 |
| only the means over all patches new | 0.20 | 0.48 | 0.73 | 0.69 |
| standing patches made again | 3.0 | 1.5 | 0.0 | 4.3 |
| the same if the means had not changed | 3.0 | 1.5 | 0.0 | 4.4 |
| patches whose row changes by more than 1 %: explicit / learned | 8.4 / 5.8 | 8.0 / 6.2 | 16.2 / 0.0 | 27.1 / 8.4 |
| patches whose row changes by more than 3 %: explicit / learned | 4.1 / 3.6 | 2.1 / 1.5 | 0.0 / 0.0 | 5.6 / 2.3 |
| median change of a row: explicit / learned | 0.07 / 0.04 | 0.17 / 0.13 | 0.55 / 0.20 | 0.58 / 0.30 |
| the generator's rows off from the explicit ones | 15.0 | 15.2 | 17.8 | 18.5 |
| rank agreement of token change and explicit row change | 0.58 | 0.48 | 0.28 | 0.34 |

- *The dependency that decides is the link relation.* The patches made again are those whose form factors have changed, in the first round or one round on. The means over all
  patches move every token a little, and that is why no token stays bit for bit the same; they decide on no patch. One exception, a box of `sss` turned by 23 degrees:
  there own features, links and means each move the tokens more than all together, and without the means three times as many patches would be made again.
- *The physics changes no less.* The explicit transport to a standing patch also changes with every edit, by 0.07 to 0.58 % in the median, and by more than 3 % on about as
  many patches as are made again. At this tolerance the architecture does not cause invalidation on a larger scale than the physics does.
- *But it does not pick the same patches.* The token's change orders the patches only loosely as the explicit change does (0.28 to 0.58). And the generator answers an edit more weakly
  than the physics in `area` and `glass`: a part of the needed change is missing from the new factors too. That is an error of the generator, which the selection neither causes nor
  hides: its rows are off by 15 to 19 %, the kept ones from the new ones by 0.04 to 0.28 %.

### 5.4 Factors, relation, state: each for itself

Medians of `cost.py`, selective arm, after an edit of an object or lamp (24 a room, two runs):

| | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| **relation**: link entries kept, exact (edits of objects) | 82 % | 81 % | 83 % | 84 % |
| its update, with covers and geometry of the patches (ms) | 7.3 | 7.0 | 3.4 | 3.1 |
| **factors** kept, within the tolerance | 93 % | 94 % | 91 % | 92 % |
| tokens and factors (ms): selective / all new | 1.4 / 3.7 | 1.6 / 4.2 | 1.9 / 2.1 | 1.9 / 2.1 |
| **state**: kept | nothing | nothing | nothing | nothing |
| its composition: source, E, responses, couplings, light through glass and mirrors, read state (ms) | 57.0 | 33.6 | 25.7 | 18.9 |
| whole build (ms): selective / all new | 66.7 / 68.2 | 42.5 / 44.9 | 31.5 / 31.6 | 24.6 / 24.8 |
| build without an edit (ms): kept / all new | 45.1 / 48.5 | 34.3 / 41.3 | 20.4 / 22.6 | 7.7 / 10.2 |

(Tokens and factors: the generator's stage less that of a build in which nothing is made again, which is the composition of E alone.)

- *Runtime.* The factors were 2 to 4 ms of a build after an edit before this batch. The selective update takes 2.3 ms off this stage in `near`, 2.6 in `sss` and 0.2 in `area` and
  `glass`, where finding out which of the 608 patches are concerned costs about as much as it saves; of the whole build 1.5, 2.5, 0.0 and 0.1 ms. V6 asked for a tenth of the build; in
  `near`, `area` and `glass` no saving on the factors could have given it. Without an edit the kept factors save 2.2 to 7.0 ms of every further round.
- *Where the time is.* 77 to 86 % of a build after an edit composes the state, from relation, responses and factors that are for the most part the same as before. Nothing of it is kept.

### 5.5 Images

Edits of WL148 (every object and the lamp at once), 256 x 256, 64 samples, draft state, figures 07 and 08. 17 to 47 % of the patches are made again. The images of the selective update
and of the full regeneration differ by 0.003 to 0.031 % rms and by at most 0.15 % in one pixel; against path tracing both have the same error. Without the Global state the images are
2.0 to 8.9 % off (rms), so the learned part does count here. The explicit orders in its place differ by 0.05 to 0.70 %: that is the generator's own error in the image, 15 to 47 times
what the selection adds.

### 5.6 The answer to the question, and its limits

*After a geometry edit, can the valid factors of the present learned transport representation be kept while only the needed ones are renewed?* In the four trained rooms: yes, approximately, with a
measured deviation. Single edits of an object leave 79 to 97 % of the patches with their factors. The light J is then off by at most 0.082 % and the learned contribution by at most
0.55 %, where the generator itself is off by 3 to 7 %. Over 24 edits in a row J stays within 0.12 %.

What limits it:

1. *No factor survives an edit of an object exactly.* The token depends on the whole scene through three rounds of messages and the means. The explicit transport does the same, so a
   generator that is right cannot offer exact reuse either; what can be asked for is a small and known deviation.
2. *The rule bounds the token, not the light.* The deviations are measured in these rooms with these edits, not derived. Single dark patches are off by several per cent.
3. *The factors are a small part of the build.* The rooms have 600 to 1,300 patches. The cost of all factors grows with the number of patches, that of the selective update with the tokens
   (links and patches) and the concerned patches. How the two compare in a scene with many more patches was not measured: there is no trained generator of the present form for one on
   this branch.
4. *The common latent joins all.* E is put together anew everywhere, whatever is kept; that costs 0.4 to 3.5 ms.

### 5.7 Checks

- All 44 test files, 340 tests, and the functions of `test_coflo_readout`: no failure (`results/coflo149/logs/tests_1/`). New: `tests/test_coflo_kept_factors.py` (7) and one test
  on the Playground's rooms. The Playground's self-check ends without an error in all five rooms.
- In `cost.py` the first edit of a run in `near` takes some 260 ms longer (the kernel that follows light through mirrors is compiled); medians over 24 edits are not affected.
- Not run: Linux; edits outside the four trained rooms; the cushion room, which has no generator.
- The runs of `dependency`, `reuse`, `sequence`, `images` and `exact` shared the card two at a time; only `cost.py` had it alone.

### 5.8 Own assessment (not a frozen verdict)

The factor part of the question is answered as far as these rooms can answer it. The selection picks the patches through the links and costs nothing in fidelity. V6 failed because
the bound was put on the whole build while the factors are a small part of it, which the development runs had already shown; the bound stays as it was. What a build
spends after an edit is the composition of a state whose inputs are mostly unchanged. Whether that is needed is the same question one level further on, for intermediate results in place
of factors, and it is open.
