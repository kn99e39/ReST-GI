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
