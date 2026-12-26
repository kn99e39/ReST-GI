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
