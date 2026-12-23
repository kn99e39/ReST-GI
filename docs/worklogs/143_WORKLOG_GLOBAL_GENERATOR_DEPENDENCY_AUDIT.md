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
