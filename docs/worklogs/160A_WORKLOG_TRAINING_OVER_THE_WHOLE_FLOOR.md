# 160A — Training over the whole floor (BMW27)

Follow-up of [160](160_WORKLOG_A_GLOBAL_GENERATOR_THAT_READS_NO_POSITION.md), whose first section says how it was divided; machines, code and the names of the designs are explained there. Status: development, one training each (seed 1), on the cover test as it was before its repair (160, 5.13). Section numbers are those of the draft.

### 5.9 The whole floor

Owner, 2026-12-30 about 00:55: if the error grows with the distance to the light, the distance should vary in the training. In BMW27 the one lamp is a plate of 11.7 x 7 that hangs 3.5 above the place of the car, and the car never left its middle in the training. New set `wide` (`placements.py`): the car anywhere on the floor, turned by
any angle, not into the other car; 59 % of the 1,500 placements have the car's middle below the lamp. 16 held placements, traced twice. The present generator and the new design are trained on the same records. Before that the tracing hung for 14 minutes beside a training on a nearly full card (Dr.Jit 0.4.6, as in worklog 140, 5.5); it
now runs when nothing else is on the card, with a watch.

### 5.11 The whole floor, first half: the present generator

BMW27, light of all patches in %, seed 1 (`wide_test.py`; the present kind as it runs):

| placements that no training saw | present, former range | present, **whole floor** | `relay`, former range | `bodye`, former range |
| --- | --- | --- | --- | --- |
| at rest | 4.8 | 21.0 | 4.7 | 3.2 |
| former range, 8 | 7.1 | 20.7 | 7.8 | 6.9 |
| whole floor, middle of the car below the lamp, 11 | 72.0 | 24.7 | 22.2 | 22.9 |
| whole floor, beside the lamp, 5 | 61.2 | 18.4 | 22.9 | 21.0 |

With the same number of placements and steps the present generator pays for the wide range with a factor of three to four where it was good. The generators without position, trained on the former range alone, are as good over the whole floor as the present one that was trained on it. The same training for the new design (`bodycw`) runs.

### 5.12 The whole floor, second half: the new design, and three marks

`bodycw` (the design of `bodyc`, trained on the whole floor, seed 1), beside the rows of 5.11:

| placements that no training saw | present, whole floor | `bodye`, former range | `bodyc` design, whole floor |
| --- | --- | --- | --- |
| at rest | 21.0 | 3.2 | 10.6 |
| former range, 8 | 20.7 | 6.9 | 12.2 |
| whole floor, middle of the car below the lamp, 11 | 24.7 | 22.9 | **16.2** |
| whole floor, beside the lamp, 5 | 18.4 | 21.0 | **13.4** |

So training with many distances helps where the distance is new (22.9 -> 16.2, 21.0 -> 13.4) and costs where it was not (6.9 -> 12.2). The error of the held placements stands still from step 4,000 on (15.95, 15.17, 15.3 %): it is no lack of steps. In six of seven placements the largest part of it lies on the chrome of the
headlights (`wide_where.py`); where these get little light the error is 6.8 %. A narrow lobe that sees the lamp under another angle at every place is what remains open there.
