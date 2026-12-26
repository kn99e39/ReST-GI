# WL149B — What of a state an edit leaves as it is, and what keeping it could save

Append-only record. Suffix of WL149: the same direction, its third kind of reuse. WL149 and WL149A keep learned *factors* through an edit, WL148 the *relation* (links and what belongs to surfaces). The *state* that is composed from both
is still computed anew at every build, all of it. This record measures how much of it an edit changes.

- Date: 2026-12-26. Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Authority: the owner's direction of 2026-12-26 (WL149, head): "Factor Reuse, Relation Reuse, State Recomposition의 효과를 개별적으로 평가한다", and "최종 Radiance State가 변경된다는 사실과 그 구성 요소를 모두 재계산해야 한다는 주장을 구별하라."
- **Measurement only.** No code of `coflo/` is changed for it, no criterion is set, and the outcome is MEASURED. A bound on a saving is not a saving.
- Code: canonical, commit `20523cd6`. The scripts are in `experiments/coflo149b/`; they use `experiments/coflo149/lib149.py`.
- Sections 1 to 3 were written before the runs that section 4 reports and are frozen with the commit that adds this file.

## 1. The parts of a state build

    light at the source points -> s -> q = S s -> E1 = C q
    start points of the chains -> their arrivals -> c                               (light through glass, mirrors and narrow lobes)
    tokens, factors, s -> E                                                          (learned)
    I = E1 + c + E -> G = q + S I -> J = C G -> R                                    (the state the camera reads)

- A step whose inputs are the same to the last bit gives the same result, so an update that is exact could leave it out. That holds for a patch's light at the source points, for a link entry, for a start point of the chains.
- E holds the common latent g, a sum over all patches. After an edit of an object no value of E is exactly what it was, and none of I, G, J and R. What can be kept there is kept within a tolerance.

One trial in `near` (seed 9201, 4 edits, development) gave the form of the measurements: after a move of a box the light at the source points is the same on 92 to 95 % of the patches, 96 to 100 % of the start points arrive as before, 11 to 18 % of the link entries are new; G changes by no
more than 1 % on 84 to 90 % of the patches.

## 2. What is measured

Rooms `near`, `sss`, `area`, `glass` with their trained generators, draft state, factors kept by the rule of WL149A. Random single edits from the start pose as in WL149 (moves of 2 to 50 cm, turns of 5 to 90 degrees, lamps too). The state of the edited pose is computed in full as the control, with the same source points
and the same place for every start point of the chains.

| | question | how |
| --- | --- | --- |
| M1 | For what share of its work does each step have the same inputs as before, bit for bit? | patches whose light at all source points is the same; link entries that are the same in all twelve numbers, and those whose sender's q is the same as well; start points of the chains that arrive at the same place with the same flux |
| M2 | How much does each quantity change, patch by patch? | relative L2 change over the patch of s, q, E1, c, E, I, G, J, R: shares of the patches, and of the light on them, within 1e-5, 0.1, 0.3, 1 and 3 % |
| M3 | What does a tolerance give? | patches whose G has changed by no more than t send what they sent before: J' = C G'. For t = 0.1, 0.3, 1, 3 and 10 %: the share of patches and of link entries that still have to be worked on, and the relative L2 deviation of J' and R'. The change is read off the control, so at the level of patches no rule could choose better |
| M4 | What do the steps cost, and what could an update of the changed part alone save? | every step awaited by itself (`cost.py`). Bound on the saving = cost of the step x the share of its work that M1 (exact) or M3 (t = 1 %) finds unchanged. Two steps record their kernel in Python at every launch, the light at the source points and the paths of the chains; that part is measured with next to no work and stays. Other costs that do not depend on the amount of work, and what it would cost to find out what has changed, are not taken off, so the bound is generous |
| M5 | What does an image show of it? | images after one edit of every movable object, M3's t = 1, 3 and 10 % and with nothing sent anew, against the full recomposition |

## 3. Runs

| script | what | edits per room | seed |
| --- | --- | --- | --- |
| `parts.py` | M1, M2, M3 | 16 | 149201 |
| `cost.py` | M4 | 12, the card for itself | 149202 |
| `images.py` | M5 | one per movable object, moves of 10 to 30 cm, turns of 20 to 60 degrees | 149203 |

Raw results: `results/coflo149b/final/` (not tracked).

## 4. Results

Runs of 2026-12-26, 09:28 to 09:30, at revision `e9973385`; all 12 ended without an error. **Outcome: MEASURED.** Reviewer package: `evaluation/149B/` (`index.html`, `index.pdf`, five figures, `numbers.json`, `manifest.json` with the hashes of the
raw files). The freeze commit also holds a repair that touches nothing measured here: `keeps_factors` refuses a generator whose factors read more than the token and the bin directions. Numbers are medians over the edits of objects (12 a room in `near` and `sss`, 8 in `area` and `glass`) unless said otherwise.

### 4.1 Inputs that are the same, bit for bit (M1)

| edits of objects: median (smallest to largest), % | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| patches whose light at all source points is the same | 92 (89 to 95) | 92 (91 to 96) | 90 (85 to 90) | 91 (90 to 91) |
| start points of the chains that arrive as before | 93 (75 to 100) | no chains | 97 (91 to 98) | 12 (10 to 12) |
| link entries | 77 (76 to 87) | 82 (80 to 89) | 86 (83 to 87) | 87 (85 to 88) |
| link entries whose sender's q is the same as well | 76 (71 to 82) | 81 (77 to 87) | 85 (83 to 87) | 84 (83 to 85) |
| patches for which all of the last row holds | 1 (0 to 2) | 1 (0 to 2) | 0 | 0 |

- *By work* most is the same; *by patch* nothing is. The light at the source points is the same on nine of ten patches. One step later nearly every patch has some link to the moved object, so from E1 on no patch has only old inputs.
- *`glass`.* The moved object is the glass sphere, the one chain surface of the room, so nearly all chains are new. That is the physics, not the update.
- *Lamps.* Moving a lamp changes the light at some source point of every patch and 76 to 88 % of the chains; 82 to 90 % of the entries stay, but their senders' q does not (`area`: 27 % do).

### 4.2 How much each quantity changes (M2)

Share of the patches within 1e-5 / 0.1 / 1 / 3 %, edits of objects (means, %):

| | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| s | 94 / 94 / 95 / 95 | 94 / 94 / 94 / 95 | 93 / 93 / 93 / 94 | 93 / 93 / 93 / 93 |
| E1 | 5 / 48 / 77 / 87 | 5 / 41 / 79 / 89 | 1 / 3 / 32 / 56 | 1 / 40 / 83 / 92 |
| c | 58 / 58 / 61 / 63 | - | 38 / 50 / 71 / 73 | 0 / 0 / 0 / 0 |
| E, learned | 0 / 63 / 92 / 95 | 0 / 49 / 93 / 97 | 0 / 33 / 93 / 96 | 0 / 30 / 94 / 98 |
| G | 2 / 61 / 86 / 91 | 0 / 56 / 88 / 93 | 0 / 21 / 53 / 68 | 0 / 67 / 91 / 92 |
| R, read by the camera | 0 / 57 / 88 / 94 | 0 / 43 / 84 / 94 | 0 / 5 / 62 / 90 | 0 / 44 / 96 / 98 |

The learned state E is the same nowhere and nearly the same almost everywhere: more than nine of ten patches change by less than 1 %. It is steadier than E1.

### 4.3 What a tolerance gives (M3)

| patches whose G changes by no more than t send what they sent before | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| t = 0.1 %: patches / entries to work on; R off by (largest) | 32 / 44 %; 0.019 % | 44 / 50 %; 0.019 % | 85 / 88 %; 0.018 % | 29 / 33 %; 0.028 % |
| t = 1 % | 13 / 27 %; 0.10 % | 10 / 20 %; 0.11 % | 44 / 52 %; 0.15 % | 9 / 16 %; 0.09 % |
| t = 10 % | 5 / 24 %; 0.20 % | 4 / 19 %; 0.32 % | 12 / 24 %; 0.68 % | 8 / 15 %; 0.15 % |

The patches were chosen by their true change, so this is a bound for any rule that chooses patches. Below t = 1 % the entries, not the patches, are what is left: 15 to 24 % of them are new or lead away from a changed sender whatever the tolerance.

### 4.4 Costs and bounds (M4)

Sums of all steps of a build after an edit, each awaited by itself (the build itself, whose steps overlap, takes less):

| ms | `near` | `sss` | `area` | `glass` |
| --- | --- | --- | --- | --- |
| the build | 41.3 | 41.9 | 22.0 | 23.2 |
| sum of its steps | 48.7 | 46.5 | 26.7 | 26.2 |
| **bound: changed inputs alone, exact** | 34.4 | 36.4 | 19.3 | 23.6 |
| saved at most | 14.4 (29 %) | 10.0 (22 %) | 7.4 (28 %) | 2.6 (10 %) |
| **bound: with t = 1 % on G** | 29.4 | 26.3 | 17.0 | 22.8 |
| saved at most | 19.4 (40 %) | 20.1 (43 %) | 9.7 (36 %) | 3.4 (13 %) |
| recording of two kernels in Python, which no selection avoids | 10.4 | 1.6 | 5.4 | 5.7 |

Where the bound comes from: in `near` and `area` two thirds and more of the exact saving are the chains (9.4 of 14.4 and 5.7 of 7.4 ms), whose paths are nearly all the same unless their surface has moved. In `sss` it is the medium: q on its boundary is the same on 92 % of the patches (6.6 of 10.0 ms), and with the tolerance about half of the two later applications (another 5.4).

### 4.5 Images (M5)

One edit of every movable object, eight in all, against the state composed in full (figure 05): with t = 1 % the images are off by 0.004 to 0.034 % rms, 0.28 % in the worst pixel; with t = 10 % by 0.010 to 0.165 % and 0.9 %. With no patch sending anew, only the links new, by 0.02 to 1.35 % and up to 11 %: the state does have to be composed again,
where it has changed.

### 4.6 The three kinds of reuse, side by side

| after an edit of an object | what is kept | exact or not | time it saves a build, `near` / `sss` / `area` / `glass` |
| --- | --- | --- | --- |
| relation (WL148) | 81 to 84 % of the link entries, all pose-free responses | exact | build of WL146H 4.1 / 6.7 / 1.2 / 2.8 s, of WL148 0.13 / 0.07 / 0.06 / 0.06 s (with the other changes of that batch) |
| learned factors (WL149, WL149A) | c and a on 95 to 99 % of the patches | within a measured deviation (S E at most 0.24 %) | 3.0 / 2.7 / 0.3 / 0.3 ms of the generator's stage |
| state (this record) | nothing yet | at most 10 to 29 % exactly, 13 to 43 % within 1 % on G | not built; the bounds above |

### 4.7 What limits the reuse of the state

1. *Links to what has moved.* Physical: nearly every patch sees the moved object. It limits reuse by patch, not by entry.
2. *The common latent of the generator.* It makes every value of E new after every edit, by less than 1 % almost everywhere. This is the architecture; the explicit composition in its place also changes everywhere (WL149, section 5.3).
3. *One state for all light.* J is a sum over all senders. A change can only be added to it if the old sum is kept; adding and taking away in single precision drifts, so such a state would have to be composed in full from time to time.
4. *Kernels that are recorded at every launch.* 1.6 to 10.4 ms of a build do not depend on how much work there is.

### 4.8 Limits of this record

- A bound assumes that a step's cost is proportional to its work, and it leaves out what it costs to find the changed part and to keep the old states. The real saving is smaller by an amount that was not measured.
- Four rooms with 600 to 1,300 patches. In a larger scene an edit touches a smaller share; that was not measured.
- Not measured: several edits in a row; Linux.

### 4.9 Own assessment (not a frozen verdict)

That the state changes everywhere is true at the last digit and says little. What an edit really changes is one tenth of the direct light, a fifth of the link entries and, beyond one per cent, one tenth of what the patches send (in `area` near a half). The full recomposition is therefore a choice, not a necessity. In these small rooms it is a cheap one: the parts
that a selection could leave out exactly cost 3 to 14 ms, most of it in the paths through mirrors and narrow lobes and, in `sss`, in the medium's answer to the direct light.

## Addendum, 2026-12-26: tests

All 45 test files, 350 tests, and the 8 functions of `test_coflo_readout` pass at `e9ccc8ab` (`results/coflo149b/logs/tests_1/`). Two tests were repaired with the freeze commit: one of `test_coflo_delta_chains.py` compared the maps of the chains as a whole
buffer, whose part behind the last grid is never written or read, so that its outcome depended on what had run before (found by the parallel session on this PC); in `test_coflo_kept_factors.py` the allowance for rounding is 3e-5 of the largest value instead of 2e-5.
