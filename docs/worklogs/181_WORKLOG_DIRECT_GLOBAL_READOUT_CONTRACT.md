# WL181 — Direct Global Readout contract check

2027-01-03 KST. Independent hypothesis from the owner's request to test direct terminal use of the existing Global Generator output. Code base `5bddf4d465eb88c049484f1f2828beabfe6f9221`. The cited training-target, composition, and WL140E light generation files agree with `bd6c22ae`. The transport contract lives in [Architecture](../Architecture.md).

The [frozen protocol](../../experiments/direct_global_readout/PROTOCOL.md) tests depth and path ownership before any comparison of Single Flight Only, Canonical CoFLO, and Direct Global Readout. The order check is exact. The physical trace uses path-family selection on the existing WL140E Spaceship scenes. The production renderer, learning, and checkpoints are outside the scope of modification.

## Meaning of the stored prediction

[`targets.slots`](../../coflo/training/targets.py) assigns interaction orders 3 through `D-2` to `Yg` and 3 through `D-1` to `Yh`. `Eg` has the same order range as `Yg` on the incident side. [`WL140E light generation`](../../experiments/coflo140e/light.py) stores `Yg` on ordinary surfaces and `Eg` on the canopy boundary. [`WL140E training`](../../experiments/coflo140e/train.py) builds its source moments directly from `r.points.add`. The current `GlobalGenerator` uses `s` and its five bin moments as input. `E1` is also a supported start for other generator configurations, selected by `_start` in [`compose.py`](../../coflo/transport/compose.py).

[`predict_bins` and `bin_loss`](../../coflo/training/global_training.py) supervise direction-bin and spatial-node marginals separately, for `S E` on surfaces and for `E` on the boundary. Two nonnegative joint distributions with the same marginals can couple differently. For example, equal diagonal and equal off-diagonal mass in a 2 by 2 spatial/angular table give the same row and column sums. A receiver reached by one position–direction combination can distinguish the two. This leaves joint accuracy open for the frozen model.

## Depth gate

In the chain-free continuous contract, write `S` for intrinsic response, `S_r` for terminal response and `C` for geometry-dependent coupling. Let `E1 = C S s`. With an exact prediction `E = sum(e_3 ... e_(D-2))`, the two expressions are

```text
Canonical    S_r [ E1 + C S (E1 + E) ]
Direct       S_r [ E1 + E ]
```

The last coupling advances the incident state by one interaction. It contains `C S E1`, the explicitly composed third order, as well as `C S E`, which reaches order `D-1`. With a perfect `E`, the overlapping orders match in the continuous contract and the extra term is exactly `S_r e_(D-1)`. The scalar unit-source control with `C S = 1/2` and unit terminal response at `D=16` returns canonical `16383/16384`, direct `8191/8192`, difference `1/16384`. This proves a loss of support in the candidate independently of learned error. Its numerical fraction is a fixture result.

The actual canonical terminal coupling also uses the current geometry for the last segment and deposits where the read state requires it (`seen=True`, [`coflo_total`](../../coflo/transport/compose.py), and [`Architecture`](../Architecture.md)). A single-coupling implementation would have to retain terminal first-flight deposition in addition to respecting depth and ownership. The effect of last-segment visibility on the checkpoints' error has not been measured here.

## Ownership gate

The canonical first-hit reader holds ray records up to `GLOBAL_CHAIN = 2`. One-event arrivals can enter the intermediate state via `chain.add` and are coupled onward. At an ordinary receiver the composition leaves the chain-only arrivals to the camera. The special boundary response has its own `add_read` case. See [`coflo_total`](../../coflo/transport/compose.py), [`DeltaChains`](../../coflo/transport/delta_chains.py), and [`FirstHitRenderer`](../../coflo/rendering/first_hit.py).

Physical light tracing counts each surface response, or one complete excursion through a declared dielectric object, as an interaction. A two-event chain with its first nonchain receiver at the third interaction is therefore in `Yg` at that receiver and is camera-owned under the canonical chain contract. Two interfaces of one declared dielectric excursion are one interaction here. The first-flight input of the state does not include source scattering at chain surfaces. See [`scatter` and `trace_light`](../../coflo/physical/tracing.py).

The Generator's coefficient addresses are receiver patch, direction bin, color, and node mode. The production decode projects the sum of those modes and has no sequence or order selector. The WL140E supervision sums paths in the same state; a two-event chain may share that state with an ordinary multi-bounce path. The existing camera records estimate the physical chain light separately. Their presence gives no term that can be identified as the checkpoint's own predicted chain contribution, so subtracting them would introduce a different estimator without a certified ownership or nonnegativity contract. On the direct formula, even a perfect aggregate prediction would repeat a positive camera-owned term. See [`GlobalGenerator`](../../coflo/transport/generator.py), [`SplitResponse.global_incident`](../../coflo/transport/split_states.py), and [`KeptFactors.incident`](../../coflo/transport/kept_factors.py).

## Physical scene evidence

The completed run used the local RTX 5080, Torch `2.8.0+cu128`, Mitsuba `3.5.1`, the WL140E carriers, and FRAME0 `(0, 0.15, 0, 30°)`. There were 57 classified chain surfaces in each variant, including the declared `Glass` dielectric domain. Only the physical estimator ran. Existing LR3, Dining Room and Spaceship checkpoints were present. The contract result does not depend on reading their weights. The [evaluation digest](../../evaluation/181/summary.json) records per-replica flux and [the manifest](../../evaluation/181/manifest.json) hashes the raw traces, scripts and carrier inputs.

| Spaceship variant | Shared `b3` patch/direction bins, replicas 1 / 2 | Nonchain `b15` sampled lanes, replicas 1 / 2 |
| --- | ---: | ---: |
| Original | 14,435 / 13,720 | 0 / 0 |
| Pillars | 30,998 / 28,793 | 0 / 0 |
| Bright Floor | 28,655 / 27,782 | 0 / 1 |

Both path families carried positive flux on the shared bins in every replica. This confirms the support overlap in the physical target of all three Spaceship variants, including Bright Floor. It leaves the double-counted image energy of the frozen prediction unmeasured. One Bright Floor lane had positive nonchain `b15` flux, below the frozen two-replica confirmation rule. The tails in all three scenes are inconclusive at this sampling budget. The exact depth-gate result is independent of that sampling budget.

Operational retry. The first three Original attempts aborted at the first export of WL140E's Torch-backed launch flux to Torch through Dr.Jit. The successful run materialized numerically unchanged launch packets in Dr.Jit-owned arrays before tracing, with cyclic collection between launches. It retained the frozen poses, path filters, samples, and seeds. Raw logs are in `results/direct_global_readout/`, including `original.attempt1.log` through `original.attempt3.log`.

## Verdict

Reject Direct Global Readout under the requested contract. The second coupling generates a deeper interaction and changes the endpoint of the learned field before the camera reads it. Direct readout omits the deepest order and brings camera-owned two-event chains back into the terminal state. The joint distribution and visibility errors of this candidate remain unmeasured. The decision gate stopped the five-scene image and frame-time trial, including LR3 and Dining Room, before rendering any candidate frames.
