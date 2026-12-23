# WL143 (provisional number) — Global generator dependencies under rigid edits: audit of invalidation and recomputation

Append-only record. Sections are added in order; earlier sections are not rewritten.

## 0. Start

- Date: 2026-12-24 (work began about 06:00 local time, while the WL142 probe ran).
- Authority: the owner message of 2026-12-24, about 04:15, recorded in section 0 of the WL142 worklog: until 11:00
  decide by my own judgment the next step that the roadmap needs and carry it out, without questions. It covers this
  morning's work only; no push, no adoption into the central documents, no server, no successor.
- Number: 143 is my proposal (a new question, the first item of roadmap gate 3; it uses the fixture and the edits of
  WL142 but none of its results). The owner decides the classification.
- Worktree `C:/Projects/ReST-GI_wt141`, branch `Canonical_CoFLO`, on top of the WL142 freeze commit.
- Machine: the local PC only (RTX 5080 16 GB, Windows 11), the `.venv-cu128` environment of WL141 / WL142. No server.
- This batch adds files only (`experiments/coflo143/`, this worklog). It edits no file of the package, of WL140 or of a
  frozen harness. It imports `experiments/coflo142/lib142.py` (fixture, arms, edits) and the frozen WL141 fixture.

## 1. Why this step, and its scope

`docs/RESEARCH_ROADMAP.md`, gate 3 (Global-factor reuse), asks first for an audit: "Audit the actual canonical Global
generator's geometry and material dependencies. [...] Distinguish frozen learned weights, source-independent computed
factors, source-dependent sender latent and aggregate, and incident/outgoing field values. Characterize exact
invalidation and recomputation first; then evaluate a bounded generator-dependency redesign only under a separately
approved experiment". It also states that an incremental sum of sender contributions is valid only when every changed
term is accounted for, and that approximate reuse needs a separate measured error contract.

This batch is that first part and nothing more: it reads the dependencies from the code and measures, on the fixture
and the rigid edits of WL142, what an edit changes in the generator's inputs, tokens, factors, sender terms and
incident Global state, and how far a partially refreshed generator is from the full recomputation. It does not
redesign the generator, train anything, propose an error contract or adopt anything. No fidelity against a reference
is measured: the fixture's canonical transport of WL141 / WL142 uses explicit orders, and no generator was trained on
this room.

## 2. What the generator depends on (read from the code at the base revision)

`coflo/transport/generator.py` (`PatchGeometry`, `GlobalGenerator`), `coflo/transport/relations.py` (`form_factors`),
`coflo/training/global_training.py` (`patch_response_features`, `global_incident`).

| Quantity | Built from | Pose of a rigidly edited object enters through | Source |
|---|---|---|---|
| position (3) | world position of the patch centre, relative to a fixed frame | the edited object's own patches | no |
| normal, tangent (3 + 3) | world frame at the patch centre | the edited object's patches, if it rotates | no |
| log area (1) | patch area | nothing | no |
| response features (16) | intrinsic operator descriptors and the albedo scale at the patch centre | nothing | no |
| relation F[p, j] | share of the relation rays from patch p that reach patch j on its front side | every ray from an edited patch; rays of stationary patches that hit, or are now blocked by, an edited surface | no |
| open fraction (1) | 1 - sum over j of F[p, j] | the same rays, when they change between reaching and not reaching a carrier surface | no |
| world bin directions | the patch frame applied to the bin centres | the edited object's patches, if it rotates | no |
| token after the input layer | an MLP of the patch's 27 features | the patch's own features only | no |
| token after round l | previous tokens, the messages sum over j of F[p, j] M(h_j), and the mean over all patches of G(h_j) | every patch: through F and through the mean | no |
| factors Q_p, P_p | heads on the token | as the token | no |
| factors c_(p, b), a_(p, b) | heads on the token, the world and local bin directions and a bin embedding | as the token, and the patch's world bin directions | no |
| node modes B, scale gamma | learned parameters | nothing | no |
| bin moments of s | the incident source state | the source state itself changes with the edit (WL142) | yes |
| sender latent u_j, common latent g = sum over j of Q_j u_j | c, Q and the moments | all of the above | yes |
| receiver latent z_p = P_p g, incident state E_p | P, a, B, gamma and g | all of the above | yes |

What follows from the code before any measurement: the relation rays are a seeded stream of object-local sender
endpoints, so with the same seed F changes exactly in the cases A, B and C of WL142 and nowhere else. The round means
couple every token to every other token from round 1 on, and so do the messages wherever F is dense. No token of the
last round, and therefore no factor, is exactly reusable after an edit that changes any input; the common latent g
couples every receiver to every sender. Exact reuse is confined to the learned weights, B, gamma, the log area and the
response features. What the measurement adds is how large the changes are and which pathway carries them.

## 3. Protocol (declared before the primary run)

Harness: `experiments/coflo143/` (`run_audit.py`, `report143.py`, `run_all.sh`).

### 3.1 Fixture, generators and seeds

- Fixture, arms (P analytic, C mesh carrier of the WL141 candidate) and edits (nudge, sphere_far, cube_turn, both):
  those of WL142, section 4.1, through `lib142`. The intrinsic operators are those compiled at rest (WL142 M5).
- Generators: (a) trained: `results/coflo139/phase_c/area_generator_final.pt` of the main tree, the WL139 Phase C
  generator of the diffuse area-light scene (20,000 steps), the checkpoint WL141 used for its interface run; its
  sha256 is recorded in the output. It was trained on another scene. (b) untrained: the same architecture initialised
  with torch seed 143900. The untrained generator shows which findings come from the architecture and not from the
  weights.
- Frame of the position feature: ((0, 0, 1.2), 1.5), the frame of the WL141 interface run.
- Relation: 4,096 rays per patch (the checkpoint's training protocol), seed 143001 at every pose; seed 143002 at rest
  for the estimator's own seed-to-seed difference.
- Source state: `_source` of the canonical build, 8 launches of 2^22 packets, seed 143101 at every pose.

### 3.2 Measurements (reported; no thresholds)

For every arm and edit, against the rest pose; patches of the edited surfaces and stationary patches apart:

- M1 inputs: per feature group, the share of patches with any change; the relation: rows and stationary pairs that
  changed, L1 change of a row; the same for the second relation seed at rest.
- M2 tokens after the input layer and after each of the three rounds: relative L2 change per patch, shares above 1e-6,
  1e-3, 1e-2. Four cases: the full edit; only position, normal, tangent and bin directions edited; only F and the open
  fraction edited; the full edit with the round means held at their rest values.
- M3 factors c, Q, P, a: relative L2 change per patch.
- M4 sender terms Q_j u_j (change relative to the mean term) and the common latent g, with the factors alone edited,
  the source alone edited, and both.
- M5 incident Global state E: per patch L1 change / mean patch L1 (the measure of WL142 M3) and the total, for both,
  factors alone, source alone.
- M6 error of partial refreshes against the full recomputation at the edited state, same measure: nothing refreshed
  (the rest state kept in its addresses); source refreshed with the factors of the rest pose; source and the tokens and
  bin directions of the edited patches refreshed; everything refreshed except the round means.
- M7 seconds of the relation, the features, the source state and the generator application.
- M8 rendered (trained checkpoint only): the outgoing Global contribution S E, with the fixture's physical response S,
  read by the fixture camera at the edited pose (256 x 256, 256 samples per pixel, one pass, camera seed 141100, the
  readout of the arm) for the full recomputation and for each partial refresh of M6, and their absolute differences
  against the full recomputation on one scale. These images show what the checkpoint's output does under the edit;
  they are not the light transport of this room.

### 3.3 Implementation checks (the only pass / fail items)

- I1: two builds of the rest inputs with the same relation seed are identical (otherwise "any change" means nothing).
- I2: the harness's token recursion gives the package's `GlobalGenerator.tokens` bit for bit.
- I3: the harness's application gives `global_incident` within 1e-5 of the state's largest value.

### 3.4 What the outcome is

"MEASURED", with I1 to I3 reported. No statement about transport fidelity, about an acceptable reuse error or about a
redesign follows from this batch. The trained checkpoint is used outside its training scene: the sizes it gives are
the response of that set of weights to these inputs.

### 3.5 Execution

`bash experiments/coflo143/run_all.sh <raw> <package>`: audit of arm P, audit of arm C, report. Raw output in
`results/coflo143/primary`, reviewer package in `evaluation/143`. One GPU process of this batch at a time on the local
RTX 5080, under `guard142.py`.

### 3.6 Development notes (before the protocol was fixed; none of these numbers is evidence)

- A coarse carrier (wall patches 1.5, object patches doubled) was used to write the harness and the report.
- Full-scale probe with shifted seeds (`--seed-shift 5000`: relation 148001 / 148002, source 148101), arm C, in
  `results/coflo143/dev`: about one minute for the four edits without the renders. A first probe with the renders ran
  out of GPU memory while the WL142 chain used the same GPU; the states handed to the camera are since kept on the host
  and rendered one at a time. After the WL142 chain had ended, the shifted-seed probe ran both arms with the renders
  (`results/coflo143/dev/full3`; about one minute per arm, of which about 40 s are the 21 camera reads). The colour
  scales of the report (token maps 0.5, state maps 0.2, relation rows 0.2, rendered error scale 0.001 radiance units,
  display gain 40) were set from the coarse and shifted-seed runs.
- Seen in the shifted-seed probe, to be read again from the primary run: with another relation seed at rest every row
  of F differs (median row L1 about 0.18 at 4,096 rays per patch), which is more than a small edit changes with the
  same seed. The comparison between poses therefore rests on the relation's common seed, as declared in 3.1.

## 4. Execution record

- Freeze commit f47c06ed (on e50bf2c0, the WL142 freeze). Not pushed.
- Chain `run_all.sh` at f47c06ed: start 07:36:45, end 07:39:46; arm P 50 s, arm C 124 s, report 7 s. No step was
  stopped by the guard (largest commit of one process 20.6 GB). `results/coflo143/primary/revision.txt` lists the
  WL142 result files that were not yet committed at that moment (worklog 142, `evaluation/142`); no file of this
  harness differed from the freeze. No amendment.
- Raw output `results/coflo143/primary` (`audit_<arm>.json`, `maps_<arm>.npz`, `renders_<arm>.npz`; not tracked);
  reviewer package `evaluation/143` (8 figures, `index.html`, `index.pdf`, `summary.json`, `manifest.json`).

## 5. Implementation checks

| Check | Arm P | Arm C |
|---|---|---|
| I1 same relation seed gives identical inputs (features and F) | holds | holds |
| I2 harness tokens equal `GlobalGenerator.tokens` bit for bit (trained / untrained) | holds / holds | holds / holds |
| I3 harness state against `global_incident`: largest difference (largest value of the state) | 0 (8.1e-07) trained, 0 (1.2e-02) untrained | 0 (9.0e-07) trained, 0 (1.2e-02) untrained |

## 6. Measurement

Set-up read from the run: arm P 288 patches, arm C 312; F has 50.7 % (P) and 45.6 % (C) nonzero entries at rest; open
fraction mean 1.2 %, largest 0.359; checkpoint sha256 516f73ed2f04111e..., 886,977 parameters, 128-wide tokens, 3
rounds (its metadata: WL139 Phase C, case "area", step 20,000).

### 6.1 M1: inputs

No feature of a stationary patch changes except the open fraction. Edited patches: the position changes on all of
them; normal, tangent and world bin directions on all patches of a rotated sphere and on the four side faces of the
turned cube (the bin directions on all six); log area and response features on none (the analytic sphere's log area
moves by 7.5e-08, round-off of the rotated pose).

| Arm | Edit | Edited patches | Stationary patches whose open fraction changed (largest change) | Stationary patches whose row of F changed | Stationary pairs (p, j) whose F changed | Row L1 change, stationary: median / max | Row L1 change, edited: median | Source state s: total change |
|---|---|---|---|---|---|---|---|---|
| P | nudge | 72 | 6 % (0.004) | 202 of 216 | 7.7 % | 0.025 / 0.29 | 0.17 | 4.82 % |
| P | sphere_far | 72 | 11 % (0.018) | 202 of 216 | 15.3 % | 0.133 / 1.02 | 1.68 | 25.90 % |
| P | cube_turn | 24 | 4 % (0.003) | 226 of 264 | 4.9 % | 0.018 / 0.57 | 0.82 | 7.90 % |
| P | both | 96 | 20 % (0.018) | 192 of 192 | 30.1 % | 0.236 / 1.90 | 1.70 | 41.55 % |
| C | nudge | 96 | 6 % (0.004) | 202 of 216 | 7.7 % | 0.025 / 0.29 | 0.18 | 4.92 % |
| C | sphere_far | 96 | 11 % (0.018) | 202 of 216 | 15.3 % | 0.133 / 1.02 | 1.73 | 25.89 % |
| C | cube_turn | 24 | 3 % (0.003) | 236 of 288 | 4.2 % | 0.018 / 0.57 | 0.82 | 7.90 % |
| C | both | 120 | 20 % (0.018) | 192 of 192 | 30.1 % | 0.237 / 1.90 | 1.73 | 41.55 % |

The relation estimator's own noise, same geometry at rest with the second relation seed: every row differs (39,574 of
82,944 entries in arm P, 41,959 of 97,344 in arm C), row L1 median 0.181 / 0.178, largest 0.25. The trained
generator's incident state differs by 0.90 % (P) and 0.87 % (C) between the two relation seeds; the untrained one by
less than 1e-5.

### 6.2 M2: tokens (trained checkpoint)

Share of stationary patches whose token changed by more than 1e-3 / 1e-2 (relative L2), after the input layer and
after each round; last column: median relative change after round 3 (stationary / edited patches).

| Arm | Edit | Case | input | round 1 | round 2 | round 3 | median, round 3 |
|---|---|---|---|---|---|---|---|
| P | nudge | full edit | 4 % / 0 % | 100 % / 98 % | 100 % / 98 % | 100 % / 97 % | 0.014 / 0.024 |
| P | nudge | only position, frame and bin directions | 0 % / 0 % | 100 % / 98 % | 100 % / 98 % | 100 % / 86 % | 0.011 / 0.015 |
| P | nudge | only F and open fraction | 4 % / 0 % | 89 % / 31 % | 100 % / 38 % | 100 % / 44 % | 0.009 / 0.022 |
| P | nudge | full edit, round means held at rest | 4 % / 0 % | 89 % / 31 % | 92 % / 35 % | 95 % / 41 % | 0.008 / 0.026 |
| P | sphere_far | full edit | 10 % / 3 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 0.086 / 0.60 |
| P | sphere_far | full edit, round means held at rest | 10 % / 3 % | 94 % / 90 % | 100 % / 93 % | 100 % / 93 % | 0.049 / 0.62 |
| P | cube_turn | full edit | 2 % / 0 % | 100 % / 27 % | 100 % / 31 % | 100 % / 38 % | 0.008 / 0.26 |
| P | cube_turn | full edit, round means held at rest | 2 % / 0 % | 81 % / 28 % | 95 % / 34 % | 97 % / 37 % | 0.007 / 0.26 |
| P | both | full edit | 19 % / 5 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 0.104 / 0.59 |
| P | both | full edit, round means held at rest | 19 % / 5 % | 100 % / 98 % | 100 % / 100 % | 100 % / 100 % | 0.072 / 0.61 |
| C | nudge | full edit | 4 % / 0 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 0.016 / 0.022 |
| C | nudge | only position, frame and bin directions | 0 % / 0 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 0.014 / 0.017 |
| C | nudge | only F and open fraction | 4 % / 0 % | 88 % / 26 % | 96 % / 28 % | 100 % / 33 % | 0.006 / 0.017 |
| C | nudge | full edit, round means held at rest | 4 % / 0 % | 88 % / 24 % | 91 % / 29 % | 94 % / 32 % | 0.006 / 0.022 |
| C | sphere_far | full edit | 10 % / 3 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 0.121 / 0.48 |
| C | sphere_far | full edit, round means held at rest | 10 % / 3 % | 94 % / 88 % | 100 % / 94 % | 100 % / 94 % | 0.045 / 0.46 |
| C | cube_turn | full edit | 2 % / 0 % | 99 % / 27 % | 100 % / 34 % | 100 % / 44 % | 0.009 / 0.25 |
| C | cube_turn | full edit, round means held at rest | 2 % / 0 % | 77 % / 30 % | 92 % / 34 % | 97 % / 40 % | 0.008 / 0.25 |
| C | both | full edit | 19 % / 5 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 0.141 / 0.49 |
| C | both | full edit, round means held at rest | 19 % / 5 % | 100 % / 97 % | 100 % / 100 % | 100 % / 100 % | 0.075 / 0.49 |

All four cases of every edit, and the shares above 1e-6, are in `evaluation/143/index.html`. With the untrained
generator every stationary token changes by more than 1e-6 from round 1 on in every edit; 10 % to 100 % change by more
than 1e-3 after round 3 and at most 9 % by more than 1e-2; the median change after round 3 is 0.0004 to 0.006.

### 6.3 M3 and M4: factors, sender terms and the common latent (trained checkpoint)

| Arm | Edit | c: relative change on stationary patches, median / max | Q | P | a | Stationary sender terms changed by more than 1e-3 of the mean term | Common latent g: change with the factors alone | with the source alone | with both |
|---|---|---|---|---|---|---|---|---|---|
| P | nudge | 0.004 / 0.16 | 0.007 / 0.08 | 0.007 / 0.10 | 0.015 / 0.29 | 76 % | 0.42 % | 0.67 % | 0.95 % |
| P | sphere_far | 0.013 / 0.63 | 0.028 / 0.35 | 0.033 / 0.32 | 0.116 / 0.71 | 77 % | 3.07 % | 5.67 % | 2.89 % |
| P | cube_turn | 0.004 / 0.05 | 0.005 / 0.07 | 0.004 / 0.06 | 0.008 / 0.34 | 61 % | 0.14 % | 0.08 % | 0.12 % |
| P | both | 0.017 / 0.65 | 0.032 / 0.35 | 0.043 / 0.32 | 0.131 / 0.74 | 81 % | 3.01 % | 5.40 % | 2.63 % |
| C | nudge | 0.003 / 0.04 | 0.007 / 0.07 | 0.007 / 0.07 | 0.016 / 0.26 | 76 % | 0.47 % | 0.43 % | 0.84 % |
| C | sphere_far | 0.039 / 0.27 | 0.032 / 0.23 | 0.032 / 0.26 | 0.172 / 0.62 | 77 % | 7.42 % | 4.02 % | 1.05 % |
| C | cube_turn | 0.003 / 0.07 | 0.004 / 0.09 | 0.005 / 0.21 | 0.008 / 0.52 | 57 % | 0.13 % | 0.02 % | 0.11 % |
| C | both | 0.038 / 0.28 | 0.039 / 0.23 | 0.042 / 0.32 | 0.195 / 1.57 | 81 % | 7.17 % | 4.00 % | 0.96 % |

Round means of the trained checkpoint, relative change in rounds 1 / 2 / 3: nudge 0.013 / 0.010 / 0.009 (P), 0.021 /
0.014 / 0.016 (C); sphere_far 0.068 / 0.031 / 0.032, 0.147 / 0.081 / 0.105; cube_turn 0.007 / 0.003 / 0.004, 0.008 /
0.004 / 0.005; both 0.066 / 0.036 / 0.050, 0.180 / 0.096 / 0.116. Untrained generator: every factor changes by less
than 2e-4 (median) and 1e-3 (largest) on stationary patches; g changes by 0.02 % to 0.36 %, all of it from the source.

### 6.4 M5 and M6: incident Global state E and partial refreshes (trained checkpoint; relative L1 over all addresses)

| Arm | Edit | Change of E with the edit | with the factors alone | with the source alone | Stationary patches changed by more than 1 % | Error: stale state | Error: only the source refreshed | Error: source and the edited patches' tokens refreshed | Error: everything refreshed except the round means |
|---|---|---|---|---|---|---|---|---|---|
| P | nudge | 1.99 % | 1.72 % | 0.60 % | 92 % | 2.00 % | 1.70 % | 1.43 % | 0.89 % |
| P | sphere_far | 13.27 % | 13.04 % | 4.60 % | 100 % | 13.49 % | 13.40 % | 6.59 % | 4.84 % |
| P | cube_turn | 2.50 % | 2.50 % | 0.06 % | 24 % | 2.50 % | 2.50 % | 0.90 % | 0.78 % |
| P | both | 16.47 % | 16.65 % | 4.39 % | 100 % | 16.70 % | 16.71 % | 7.10 % | 4.64 % |
| C | nudge | 1.98 % | 1.80 % | 0.32 % | 94 % | 1.99 % | 1.80 % | 1.58 % | 1.21 % |
| C | sphere_far | 17.86 % | 20.75 % | 3.60 % | 100 % | 17.35 % | 17.22 % | 10.78 % | 9.54 % |
| C | cube_turn | 2.50 % | 2.51 % | 0.01 % | 25 % | 2.50 % | 2.50 % | 1.13 % | 0.33 % |
| C | both | 21.44 % | 24.02 % | 3.57 % | 100 % | 20.83 % | 20.63 % | 11.11 % | 10.50 % |

Untrained generator: E changes by 0.02 % to 0.36 %, all of it with the source alone; with the source refreshed every
partial refresh is within 0.02 % of the full recomputation.

### 6.5 M7: seconds

| Arm | Relation F (4,096 rays per patch) | Features | Source state (8 launches of 2^22 packets) | Generator application (tokens, factors, state) |
|---|---|---|---|---|
| P | 0.04 to 0.07 | 0.02 to 0.03 | 1.1 to 1.2 | 0.008 |
| C | 1.4 to 1.5 | 0.03 to 0.04 | 4.3 to 5.8 | 0.009 |

### 6.6 M8: rendered

Figures 03 and 04 of the package. Mean of the camera band of S E with the trained checkpoint: 0.0056 (arm P, readout A)
and 0.0078 (arm C, readout R) radiance units at rest. Mean absolute difference against the full recomputation, relative
to the mean of the full image (same camera samples in every image):

| Arm | Edit | Stale state | Only the source refreshed | Source and edited patches' tokens refreshed | Everything but the round means refreshed |
|---|---|---|---|---|---|
| P | nudge | 0.83 % | 0.59 % | 0.63 % | 0.70 % |
| P | sphere_far | 3.11 % | 4.03 % | 2.24 % | 3.30 % |
| P | cube_turn | 1.15 % | 1.20 % | 0.21 % | 0.72 % |
| P | both | 4.60 % | 4.76 % | 2.44 % | 3.21 % |
| C | nudge | 0.74 % | 0.53 % | 0.70 % | 0.99 % |
| C | sphere_far | 7.19 % | 6.83 % | 7.66 % | 5.40 % |
| C | cube_turn | 0.84 % | 0.84 % | 0.48 % | 0.21 % |
| C | both | 8.58 % | 8.58 % | 6.69 % | 5.20 % |

The images of arm C show speckle in the Global contribution of the trained checkpoint (readout R); it is present in
the full recomputation as well as in the partial refreshes.

## 7. Observation

1. Exactly unchanged by a rigid edit: the learned weights, the node modes and scale, the log area and response features
   of every patch, and every feature of a stationary patch except its open fraction. Changed: position, frame and world
   bin directions of the edited patches; the relation F on 82 % to 100 % of the stationary patches' rows (4 % to 30 %
   of the stationary pairs); the open fraction of 3 % to 20 % of the stationary patches.
2. After the input layer, only the stationary patches whose open fraction changed have a different token (2 % to 19 %
   above 1e-3). After round 1, with the trained checkpoint, 99 % to 100 % of the stationary tokens differ by more than
   1e-3, in every edit and both arms; when only the edited patches' position and frame are changed and F is kept it
   is 98 % to 100 %. With only F and the open fraction changed it is 73 % to 100 % after round 1 and 100 % after
   round 3. With the round means held at their rest values, 94 % to 100 % still differ after round 3.
3. With the untrained generator every stationary token changes from round 1 on (above 1e-6), by small amounts; its
   factors change by less than 1e-3.
4. Factors of the trained checkpoint on stationary patches change by 0.3 % to 4 % in the median for c, Q and P and by
   0.8 % to 19 % for a; the largest change of a factor on one stationary patch ranges from 4 % (c, nudge, arm C) to
   157 % (a, both, arm C).
5. The incident Global state of the trained checkpoint changes by 2.0 % to 21.4 % in total. The change with the factors
   alone is of the size of the whole change (1.7 % to 24.0 %); the change with the source alone is 0.01 % to 4.6 %.
6. Partial refreshes, trained checkpoint: refreshing only the source leaves the stale state's error (1.7 % to 20.6 %
   against 2.0 % to 20.8 %). Refreshing also the tokens and bin directions of the edited patches leaves 0.9 % to
   11.1 %. Refreshing everything except the three round means leaves 0.3 % to 10.5 %.
7. The common latent g changes less when factors and source are both edited than with either alone in the two edits
   that move the sphere far (arm C: 7.4 % and 4.0 % alone, 1.05 % together).
8. The relation with another seed at rest differs in every row (row L1 median 0.18), more than the nudge or the cube
   turn change a stationary row with the same seed (median 0.02), and moves the trained state by 0.9 %.
9. Seconds: the generator application takes 8 to 9 ms for 288 / 312 patches; its inputs take 1.2 s (arm P) and 5.7 to
   7.2 s (arm C) in total, most of it the source state.

## 8. Outcome

MEASURED (section 3.4). I1, I2 and I3 hold. Nothing else is judged.

## 9. Interpretation (mine)

- The exact part is small and clear. For this generator no token after the first round and no factor is exactly
  reusable after a rigid edit of any object; what is exactly reusable is what does not depend on the pose at all
  (weights, node modes, area and response features) and the input features of stationary patches. This follows from
  the architecture (messages through F, the mean over all patches, the common latent) and the untrained generator
  confirms it independently of the weights.
- Exact recomputation of the generator itself is cheap at this scale (8 to 9 ms); the cost of an edit is in the
  generator's inputs. Of those, F is a ray quantity with object-local sender endpoints, the same kind of object as the
  records of WL142, and the source state is what WL142's source records keep. A selective update of the generator's
  internals would save milliseconds here. Whether that changes at thousands of patches (F is dense, about half of its
  entries nonzero) was not measured.
- Approximate reuse is a different matter and the numbers show how far it is from exact with this checkpoint: after a
  large edit, keeping stationary tokens stale costs 7 % to 11 % of the state, and the three round means alone carry
  5 % to 10 %. These sizes belong to a checkpoint trained on another scene and applied here outside its training
  distribution; they say that the trained weights can be this sensitive, not that a generator trained with rigid
  edits would be.
- Observation 8 is a property of the relation estimator, not of edits: at 4,096 rays per patch the generator's output
  moves by 0.9 % with the relation seed alone. Comparing two poses needs the common seed; a deployed pipeline that
  redraws F after an edit would add this much change everywhere.
- Observation 7 suggests the trained common latent partly tracks something that stays stable when geometry and source
  move together. I have not tested what.

## 10. Unresolved and limits

- One fixture (closed diffuse room, two objects) and four rigid edits; one trained checkpoint, from another scene and
  with another frame of the position feature in its training; no generator trained on this room, so no fidelity of
  the Global state and no error contract. Material edits were not made (the response features did not change).
- No scene with thousands of patches: the cost of F, of the messages through a dense F and of the application at
  scale are not measured.
- The partial refreshes are counterfactuals computed inside the harness; none is an implemented update path.
- Which token components carry the change, and whether a generator can be trained so that stationary tokens move
  less, are outside this batch (the roadmap places a dependency redesign under a separately approved experiment).

## 11. Architecture verdict and reproducibility

- Architecture: unchanged. This batch adds a harness and a record; the package, the generator and the central documents
  are untouched. The classification and number of this batch are the owner's decisions. No successor is authorised by
  this record.
- Revisions: freeze f47c06ed on branch `Canonical_CoFLO` (worktree `C:/Projects/ReST-GI_wt141`), not pushed.
- Seeds: relation 143001 (143002 at rest for the estimator's noise), source 143101, untrained initialisation 143900,
  response compile 142900 (`lib142`), camera 141100.
- To reproduce: `bash experiments/coflo143/run_all.sh <raw> <package>` with the checkpoint named in section 3.1; the
  tables of section 6 are those of `evaluation/143/summary.json` and `index.html`.
