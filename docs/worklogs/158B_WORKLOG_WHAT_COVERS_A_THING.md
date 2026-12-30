# WL158B — What stands in a room is not covered by its walls

Append-only record. A repair of a defect of worklog 154A; the number is provisional, the owner classifies.

- Date: 2026-12-30, 04:35 to 05:07; merged at 13:30. Machine: the local PC only (RTX 5080), environment as in worklog 158A.
- Authority: standing autonomy for defects; the merge by the owner at 13:14: "1, 2 승인".
- **Runtime Optimization:** none. **Global Factor Selective Reuse:** the rule is as before; what a generator reads changes (section 4).
- Code: canonical, branch `wl158b_what_covers_a_thing`, `db8bd77c`; in `Canonical_CoFLO` with `8cd6aad7` (merge) and `f03698fa`.
- Development measurements, no verdict. Evaluation: `evaluation/158B/`.

## 1. The defect

A part of a patch on which something stands takes no light and sends none (`coflo.transport.exposure`). Since worklog 154A a point also counts as covered by a closed mesh that it lies in: where the first thing over it, and what lies around it in sixteen directions, is met from within before the way is twice the patch's size long. The text said that a room is met from within as well but that its walls are further away than that. In LR3 the sofa stands 23 cm before a wall, and its patches there are 22 cm wide. So the room covered the sofa's back: 48 % of the sofa's area counted as covered, and 43 % of the picture on the wall.

The session that trains the generators found it (its message of 2026-12-30, with the distances and with the trial of a shorter length). The rule is mine.

## 2. The rule

A closed mesh covers a point only if the point lies in the box of the mesh, and nothing of a surface whose box lies in the mesh's box altogether: what does stands in a room. The boxes are those of the shapes in their rest frames. The sixteen directions and the length stay for the rest (`exposure.cu`, `enclosed`).

What it does not tell apart: a small thing that stands in the box of a hollow one without a gap (a vase in an open shelf) is no longer covered by it at its base. The shelf under the vase still is.

## 3. LR3 at rest, every order of the light by repeated coupling, no generator

| | before | now |
| --- | --- | --- |
| covered part of the sofa (Sofa_0001) / of the picture, % | 48.0 / 42.7 | 13.9 / below 0.3 |
| picture, blocks of 8 x 8 pixels off path tracing, % | 8.16 | 7.70 |
| light, % | 96.1 | 96.7 |
| wall beside the sofa's arm, light off, % | -14.9 | +0.1 |
| wall over the right back, light off, % | -6.7 | -3.2 |

With two orders of light alone next to nothing changes (blocks 7.75 and 7.80 %): the light behind the sofa has been scattered more often than that. The strip under the seat went from too dark to too bright; not looked into.

With generators, as the other session told (trial weights, one seed, its record): the picture of LR3 4.59 -> 4.19 % off, the wall over the sofa 0.98 to 1.00 of the traced light.

The Dining Room is unchanged (39.46 dB, 18.6 ms at four samples).

## 4. For generators

The bare shares and the form factors are other ones on the patches concerned (as the other session counted: 52 patches in the Dining Room, 797 in BMW27). Weights trained before read other inputs there.

## 5. Beside it

The same session asked why the Spaceship's states, coupled again and again, hold 1.6 times the traced light. They do so on the chain surfaces alone, whose states nobody reads (57 of the 87). Off them the first response is 1.02 of the traced light and all further orders 0.91 (noise 35 % a patch; `experiments/coflo158/ship_total.py`); the other session's own sums, split in the same way, gave 1.02 and 1.01.

## Tests

65 of 65 test files OK on `db8bd77c`; 66 of 66 on the merge `8cd6aad7`. New: a room as one closed mesh covers nothing of a block that stands near its wall, and a block on its floor covers the floor.
