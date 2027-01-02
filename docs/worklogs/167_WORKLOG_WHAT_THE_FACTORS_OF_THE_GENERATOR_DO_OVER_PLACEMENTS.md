# WL167 — What the factors of the generator do over placements

Append-only record. A new number: the diagnosis on existing weights that worklog 164 (sections 4.1 and 5, B8) asked for before any training of a generator with persistent factors. The owner classifies.

- Date: 2027-01-02, 16:47 to 17:10. Machine: the local PC only (RTX 5080 16 GB), environment `external/8dna26/.venv-cu128`; one program at a time through `results/coflo150a/gpu.sh`, each under a bound of 30 GB on its memory.
- Authority: the owner, 2027-01-02 ("이제 실제로 가설을 구현하고 검증할 차례다"); the order of the work as the owner passed it on with the external reviewer's answers: after the chain surfaces (165) and the source cache (166), the cheap diagnoses on existing weights. No training, no new architecture.
- **What kind of progress this is:** a diagnosis about the **selective update of the learned Global factors**. Nothing of `coflo/` changes; no image is made; no default changes.
- Code: `b20a3386`. Weights as they are: LR3 `results/coflo140d/shelf/generator.pt` (worklog 140D), Spaceship `results/coflo140e/trained/{pillars,floor}_many_1.pt` (140E).
- Evaluation: `evaluation/167/`. Script: `experiments/coflo167/subspaces.py`. Raw data: `results/coflo167/` (not tracked).

## 1. The question

Per colour the generator gives a patch the incident Global light

    E_p = B (a_p P_p g),      a_p: 1,024 x 16 (64 direction bins x 16 node modes),   P_p: 16 x 24,   g: the 24 numbers of the scene's latent.

After an edit the renderer makes a (and c) again on a patch whose token or frame has changed by more than 0.1, and P and Q on all patches. The hypothesis of worklog 164 (A1): a could be fixed to the patch for good, with P carrying what an edit changes. Then a patch's light would lie, for every placement, in the 16 directions of one fixed a.

Three things can be asked of the present weights without training:

1. **a of the rest pose kept, P adapted:** how far is the light from the light with a made anew, when the best P' is taken (free least squares: an upper limit of what adapting P can recover; and with P' g' kept non-negative)?
2. **How many directions do a, a P and a P g of one patch fill over many placements?** Within 16, a fixed a of this size could give what the present generator gives; far beyond, it could not; a few more speak for a fixed part with a residual (the external reviewer's addition).
3. **Is a nearer to something fixed to the patch or fixed to the world** when the thing turns?

And for B8: how many of the 24 directions of the latent carry the operator.

**Stated before** (worklog 164, 4.1, commit `235e05ed`): if the light with a held and P adapted is further off than what the present rule leaves at the same placements, holding the present a is a worse approximation than what is there. That cannot refute a generator trained for a fixed a; the spread of the subspaces is the hint for that.

## 2. How it was measured

- **LR3** (7,152 patches): the table at rest and at 48 placements drawn evenly inside its trained range (x +-0.6, z -0.5 to 0, turn +-45 degrees). **Spaceship among pillars** and **on the floor of 0.5** (8,228 patches): the ship at rest and at 48 placements inside its trained range (x, z +-1, rise 0 to 0.6, any turn).
- Geometry and source moments are the renderer's own at each placement (links between clusters; the source state as a build asks it). From them `GlobalGenerator.factor_inputs` and `factors` give a and P of the chosen patches; g = sum of Q u over all patches.
- Patches: 40 of the thing that moves (in the Spaceship: 40 whose state a camera reads, and 40 of its metal and glass), 40 that stand near it, 40 that stand far; drawn with seed 167.
- Only subspaces and the light are compared: c and Q, P and a are each fixed only up to an invertible 16 x 16 matrix, so single factors say nothing.
- Numbers are relative L2 of the **generated** light of a patch (1,024 numbers), mean of the colours; medians over patches and placements unless said. Nothing here is against a traced reference.

## 3. Results

### 3.1 The patches of the thing that moves

| | LR3: the table | pillars: the ship, read | .. its metal and glass | floor of 0.5: the ship, read |
| --- | --- | --- | --- | --- |
| token moved (relative), frame turned (rad), medians | 0.12, 0.30 | 0.19, 1.26 | 0.21, 1.27 | 0.13, 1.26 |
| kept by the present rule, % of patch-placements | 4 | 2 | 2 | 5 |
| what the rule leaves, mean (0 where a is made anew), % | 1.0 | 0.1 | 0.2 | 0.7 |
| a of the rest pose held as it is, % | 13.0 | 21.4 | 20.0 | 27.5 |
| **a held, P adapted**: median (ninth decile; mean), % | **3.3** (10.4; 4.7) | **10.9** (27.1; 13.4) | 8.4 (18.5; 9.8) | **12.1** (25.6; 13.9) |
| .. with P' g' non-negative, a sample, % | 2.3 | 7.7 | 7.2 | 8.6 |
| directions for 99.9 % and 99.99 % of the energy over the placements: a | 17, 30 | 29, 57 | 26, 50 | 13, 24 |
| .. the receiver's operator a P | 8, 16 | 17, 36 | 13, 30 | 16, 31 |
| .. the light a P g | 2, 5 | 5, 10 | 4, 9 | 4, 8 |
| outside the best 16 directions, % (amplitude): a | 3.2 | 7.2 | 6.1 | 2.2 |
| .. a P | **0.9** | **3.2** | 2.4 | **3.1** |

On the patches that stand, near or far, every number is below 2 % and mostly below 0.5 %: the rule keeps 88 to 100 % of them.

For scale, the generators' own error against traced light (other records): LR3 2.1 % over all patches and 4.7 % on moved things (140D, 160); the ship's read patches 13.0 and 23.3 % (140E).

### 3.2 The thing turned, its patches that face up

a of the turned pose against a of the rest pose, relative L2, %:

| | turn | as it is (fixed to the patch) | sectors shifted by the turn (fixed to the world) |
| --- | --- | --- | --- |
| LR3, 15 patches of the table | 22.5 / 45 / -22.5 degrees | 9.0 / 9.3 / 5.8 | 12.6 to 12.8 / 12.2 to 13.6 / 11.1 |
| pillars, 4 patches of the ship | 22.5 / 45 / -22.5 | 3.5 / 10.4 / 7.4 | 6.4 to 8.8 / 12.9 to 17.4 / 9.3 to 10.5 |
| floor of 0.5, 4 patches | 22.5 / 45 / -22.5 | 10.0 / 12.0 / 7.4 | 20 to 25 / 27 to 39 / 15 to 22 |

### 3.3 The 24 directions of the latent (B8)

How many directions hold 99 % and 99.9 % of the energy, mean of the colours, at rest:

| | receivers, all [a_p P_p] | senders, all [Q_p c_p] | the latent g over the 49 placements |
| --- | --- | --- | --- |
| LR3 | 3.7, 10.7 | 4.7, 10.0 | 1, 1 |
| pillars | 10.0, 16.7 | 3.0, 8.0 | 1, 1 |
| floor of 0.5 | 12.3, 18.7 | 3.3, 8.7 | 1, 1 |

## 4. Verdict by the stated rule, and what the spectra say

- **The rule of worklog 164 is met: holding the present a and adapting P is a worse approximation than what is there.** It leaves 4.7 % (LR3) and 13 to 14 % (Spaceship) of the generated light in the mean, where the present rule leaves 1.0 and 0.1 to 0.7 %, because the rule makes a anew on 95 to 98 % of these patch-placements. Keeping P' g' non-negative hardly changes that. As a change of the renderer alone, without training, A1 is closed.
- **What the present weights do not refute** is a generator trained for a fixed a:
  - In LR3, with turns up to 45 degrees, the receiver's operator of a table patch over all 48 placements lies within 16 directions but for 0.9 %, and within 8 but for 3 %. A fixed a of the present size has room there.
  - In the Spaceship, with any turn, it does not: 17 directions are needed for 99.9 % and 36 for 99.99 %, and the best 16 leave 3 %. That is the case the reviewer named third: most of the energy in 16, a tail beyond. A fixed part with a residual, or a wider a, fits it; a fixed a of 16 alone would add some 3 % to a generator that is 13 to 23 % off on these patches as it is.
  - The light itself, under the one lighting of each scene, needs 2 to 5 directions for 99.9 %. That says little for a fixed a: it must serve any later light, which is what a P measures.
- **a is nearer to something fixed to the patch than fixed to the world** in all three scenes (3.2). It is not fixed: 6 to 12 % at turns of 22.5 and 45 degrees.
- **The latent.** The receivers' side uses 11 of 24 directions for 99.9 % in LR3 and 17 to 19 in the Spaceship scenes: not far below 24 there. The senders' side uses 8 to 10. The latent g itself moves along one direction over all placements: with one lighting a scene does not excite more, so these weights cannot say how many directions another light would need.

## 5. Own assessment (not a verdict)

- The diagnosis separates two questions that the review had in one: the present generator's a cannot be held (section 4, first point), and a fixed a is not ruled out (second). What a training would have to show is narrower than before: whether a generator with a fixed to the patch reaches the present error in LR3, where the spectrum has room, and what the tail beyond 16 costs where a thing turns freely.
- Worklog 164 put the gain in time at the making of c and a, 0.66 and 1.48 ms in the scenes measured. Nothing here changes that: the value would lie in factors that never have to be made again, not in the frame.
- The rank of 24 looks ample in LR3 and not in the Spaceship scenes. As the external reviewer said, a spectrum of learned weights does not show that a rank suffices: unused directions can come from the training as well as from the transport. The spectrum of the targets is what is missing, and it needs the stored records (LabServer69).

## 6. Limits

- **BMW27 was not run.** Its inputs alone take more than the 13.5 GB that torch may use on this card (`scene.Lean`, 12.0 GB in use when it stopped); it is the scene where reuse costs most (7.5 against 4.7 %). It needs a card of 24 GB.
- Existing weights, trained with a that follows the world directions of the bins: their spectra describe what this generator puts out, not what the transport needs.
- One lighting a scene; 48 placements of one thing; 40 patches a group; one draw of patches and placements. In the Spaceship only 4 patches of the moving thing face up (3.2).
- The light is the generated light, compared with itself under another a. No error against traced light, and no image.
- Non-negative fits on a sample only (6 placements x 8 patches x 3 colours a group).
- The senders' side (c, Q) was looked at only for the rank of section 3.3. c held by itself was measured in worklog 149A.

## 7. Files

- `experiments/coflo167/`: `subspaces.py`, `report167.py`, `run.sh` (LR3), `run_ship.sh`, `run_bmw.sh` (stops for lack of memory on this card).
- `results/coflo167/` (not tracked): `subspaces_{lr3,pillars,floor}.json` and logs; `probe_bmw.log`.

## Added 2027-01-02, 17:45: BMW27, on LabServer69

The owner, 17:05: "bmw scene 확인이 힘들면 69번이나 70번 3090을 빌려쓰도록 해. 기존 사용 세션에게 메세지로 양해 구하고". The session that trains NeLT on LabServer69's RTX 3090 agreed (both together under 22 GB, done before 20:30 server time); its job went on beside this one. Four runs there, 17:06:35 to 17:33:14 server time, the last one the measurement; code `1c2ce50f` with `subspaces.py` as committed with this addendum (`SUB_LIGHT`: the relation and the source state are brought to the poses and no state is composed; the composition of BMW27 does not fit the 18 GB that torch was given there either). Copy on the server: `~/rest_coflo167`. Weights `results/coflo140d/bmw27/repaired_1.pt` (sha256 da4c70e5..), 17,757 patches, the car at rest and at 48 placements inside its trained range (x +-1.0, z +-0.6, turn +-25 degrees), 40 patches a group.

| | the car | .. its metal and glass | stands, near the car | stands, far |
| --- | --- | --- | --- | --- |
| token moved (relative), frame turned (rad), medians | 0.10, 0.17 | 0.10, 0.17 | 0.18, 0 | 0.01, 0 |
| kept by the present rule, % of patch-placements | 17 | 16 | 30 | 100 |
| what the rule leaves, mean (0 where a is made anew), % | 2.5 | 2.9 | 4.8 | **4.1** |
| a of the rest pose held as it is, median (ninth decile), % | 15.8 (42) | 17.6 (49) | 38.1 (105) | 2.8 (9.2) |
| a held, P adapted: median (ninth decile; mean), % | 5.9 (17.1; 8.2) | 6.8 (15.2; 8.2) | **29.1** (67.6; 34.5) | 1.1 (5.9; 2.3) |
| directions for 99.9 % and 99.99 % of the energy: a | 15, 34 | 13, 30 | 72, 122 | 13, 16 |
| .. the receiver's operator a P | 15, 33 | 15, 33 | **42, 80** | 8, 11 |
| .. the light a P g | 4, 10 | 5, 10 | 8, 13 | 1, 2 |
| outside the best 16 directions, % (amplitude): a P | 2.9 | 2.9 | **11.4** | 0.4 |

- The car's own patches behave as the table of LR3 and the ship do: the best 16 directions leave 3 % of the receiver's operator.
- **The patches that stand near the car are where a fixed a fails.** Their frames do not turn and their tokens move by 0.18, yet their receiver's operator needs 42 directions for 99.9 % over the placements, and the best 16 leave 11 %: what reaches them changes with where the car stands. A fixed a per patch cannot give that, with any P.
- **Where BMW27's cost of reuse lies.** The rule leaves more on the patches that stand (4.8 % near, 4.1 % far, in the mean) than on the car (2.5 %). Far from the car every patch is kept, its token has moved by 0.01, and its generated light is 2.8 % off in the median and 9 % in the ninth decile. That is a held against a made anew at the same poses and light, so no noise of a tracing is in it. c, which the rule holds as well, was made anew here: the rule's true deviation is not smaller.
- The thing turned, 4 patches that face up: a against a of the rest pose 8.8 / 23.9 / 15.8 % at 22.5 / 45 / -22.5 degrees as it is, 11.8 to 13.9 / 27.6 to 34.3 / 18.5 to 22.1 % with the sectors shifted: nearer to the patch than to the world here too.
- The latent: the receivers' side uses 18 directions for 99 % and 23.3 of 24 for 99.9 %; the senders' 6.3 and 15.3. In this scene the 24 are used up.
- The non-negative fit is not valid for this run (the scipy of the server returns zero for unscaled input; the script scales it since this addendum).

What this adds to section 4. The first point stands for BMW27 too (a held and P adapted leaves 8 % on the car and 35 % near it in the mean, the rule 2.5 and 4.8 %). The second needs a limit: a fixed a has no room on standing patches near a thing that moves in BMW27. And for the tolerance of 0.1 (worklog 164, B3), on a large scene: the deviation of reuse sits on patches whose tokens hardly move, which is what a rule by the token's distance cannot see. The section "Limits" no longer holds where it says that BMW27 was not run.
