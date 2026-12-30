# Worklog — WL118L Scene-structure Attribution of the BMW27 ECRO Training Collapse (2026-12-21)

## 2026-12-21 KST · Scope and classification

**Owner request (recorded as given).**
- "lr3에서도 학습이 잘 됐는데 bmw scene에서만 붕괴가 일어나는게 아무래도 이상해서 말이야. 그걸 Scene 구조적인 차이에서
  한번 찾아보고 싶은데 원인 파악 해봐."
- Machine: "69 써봐".

**Classification: suffix of the WL118B / WL118C / WL118D lineage.** The number was chosen by the agent, because the owner
did not name one. The owner may reclassify it. The batch follows the unresolved WL118D question N3: what produces the
concentrated BMW27 transport.

**Known before this batch.**
- WL118B: the unchanged WL114C ECRO training collapses on BMW27 in 10 variants.
- WL118C: the VDEN OWN loss, applied to heavy-tailed targets, moves the loss optimum to a near-zero output. The
  OWN-optimal scale γ* is 0.0007 on BMW27 and 0.95 on LR3.
- WL118D: 1,024-spp targets still collapse. The top 0.1 % of slots carry 28 % of the BMW27 energy (LR3: 0.8 %).
- Ruled out earlier: total area, position scale, zero-emitter patches, gain imbalance and openness.

**Structural comparison before the design (CPU, from the scene files).**

| | ECRO room (scene86) | BMW27 (WL118B export) | LR3 (TransGI) |
|---|---|---|---|
| geometry | 9 analytic primitives, 77 m², N 1,270 | 142 meshes, 682k triangles, 571 m², N 20,911 | 25 meshes, 177 m², N 8,051 |
| median patch area | 0.0625 m² | 0.018 m² | 0.0625 m² |
| sliver patches (< 1 % of cell²) | 0 % | 12.5 % | 8.7 % |
| curved patches (pcos < 0.9) | 0 % | 7.3 % | 3.4 % |
| glossy | — | floor GGX α 0.1 on 50 % of area; car shell α 0.01 on 7.8 % | mostly α 0.25 (34 %), α 0.1 on 9 % |
| albedo | — | dark (floor ≈ 0.08–0.12, interior 0.02, tyres 0.007) | bright (walls 1) |
| emitter | — | one 82.65 m² panel | mesh light (from a sphere light) |

**Setup.**
- Branch `ecro_lr3_adapter`.
- Code: `experiments/ecro_struct118l/`. Code commit `fc817fc5`; freeze commit `9b7396c3`.
- Protocol: `experiments/ecro_struct118l/protocol/protocol118l.json`.
- Raw results: LabServer69 `~/rest_struct118l/results/primary` (dev and probe runs next to it).
- Reviewer package: `evaluation/118L/`.
- Placement: LabServer69 RTX 3090 24 GB.
- Stack: env117 Mitsuba 3.8.0 / Dr.Jit 1.3.1 (generation); torch 2.3.1+cu121 (training).

**Preserved unchanged.** These are imported without modification:
- the ECRO model, the OWN loss, the optimiser and the trainer (`ecro_stab118c/train118c.py`);
- the generator estimator (`gen114a` / `pt114a` through `gen118b`, K* 96);
- the patch rule (`mesh102`);
- the light rule and the light intensity 30.

No candidate fix is tested.

## Design (as frozen)

One factor changes per arm. Meshes, cameras, emitters, generator, seeds and trainer stay fixed.

| arm | scene | change | direction |
|---|---|---|---|
| B0 | BMW27 | none | base |
| B1 | BMW27 | floor → diffuse, same albedo | necessity |
| B2 | BMW27 | every opaque non-emitter BSDF → diffuse (roughplastic diffuse albedo / conductor specular reflectance) | necessity |
| B3 | BMW27 | α ← max(α, 0.25) | necessity |
| B4 | BMW27 | diffuse albedos with max channel < 0.6 scaled to max 0.6 | necessity |
| B5 | BMW27 | B2 + B4 | necessity |
| B6 | BMW27 | the 8 dielectric shapes removed (lights sampled on B0) | necessity |
| B7 | BMW27 | rule lights kept only within 1.5 m of a car vertex | necessity |
| L0 | LR3 | none | base |
| L1 | LR3 | Floor and Walls albedo → BMW27 floor albedo | sufficiency |
| L2 | LR3 | Floor and Walls → roughplastic GGX α 0.1, own albedo | sufficiency |
| L3 | LR3 | Floor and Walls → the BMW27 floor BSDF | sufficiency |

Each arm:
- 12 training items (4 lights × 64 spp) and 16 validation items (4 lights × two halves × 128 spp);
- the WL114A light seeds, so common random numbers apply across the arms of one scene.

**Measurements per arm.**
- Model-free statistics (`stats118l.py`). Primary G = median over validation items of γ* (p = half 0, t = half 1).
  Also: concentration (top-share), bin CV, noise and zero-cell fraction.
- Stratified moments (`strat118l.py`, descriptive). Material, albedo, patch area, planarity, side and object group.
- Training probe. `train118c` base arm, OWN loss, k rule, 12 items, 600 steps of the 24,000-step schedule, seeds 10202 and
  10203.

**Rules (`decide118l.py` docstring, frozen).**
- Run class over steps 401–600:
  - COLLAPSED: max prediction / target < 0.2;
  - NOT_COLLAPSED: median ≥ 0.5;
  - otherwise INTERMEDIATE;
  - MISSING for technical failures.
- Baseline gate: B0 COLLAPSE and G ≤ 0.05; L0 NO_COLLAPSE and G ≥ 0.8.
- BMW27 arms: REMOVES_COLLAPSE / NO_EFFECT / DISSOCIATED / PARTIAL.
- LR3 arms: INDUCES_COLLAPSE / NO_EFFECT / DISSOCIATED / PARTIAL.
- Families:

| family | necessity arms | sufficiency arm |
|---|---|---|
| GLOSS | B1–B3 | L2 |
| ALBEDO | B4 | L1 |
| GLOSS_AND_ALBEDO | B5 | L3 |
| GLASS | B6 | — |
| LIGHT_PLACEMENT | B7 | — |

- Family results: IDENTIFIED / NECESSARY_ONLY / SUFFICIENT_ONLY / NOT_IDENTIFIED / INCOMPLETE.
- Technical failures make an arm INCOMPLETE, never a scientific outcome.

**Focused tests (chain gate).**

| test | checks |
|---|---|
| T1 | arm XML diff and content postconditions |
| T2 | patch layout equals the base; N 20,911 / 8,051 |
| T3 | fast vs original deep loop |
| T4 | statistics on toys |
| T5 | classifier on the WL118C trajectories |
| T6 | B7 lights |
| T7 | every rule branch |

## Pre-freeze development (not evidence)

- **Code review.** A subagent review before the freeze found ten items. All were fixed before `fc817fc5`:
  - technical failures had been classified as verdicts (now INCOMPLETE);
  - chain hangs (now timeouts and claim reset);
  - temp-file globs;
  - the BSDF class regex;
  - B6 light confound (lights now sampled on B0);
  - LR3 rule overlap (now an absolute 0.1);
  - family split;
  - T1 content checks;
  - T3 stale file;
  - non-finite values.
- **Dev v2** (spp / 16, 2 + 2 items, 30 steps, NW 3; code `fc817fc5`):
  - all seven tests pass;
  - T2: N B0 20,911, B6 19,882, L0 8,051; every other arm equals its base;
  - T3: relative L1 0.0 on B0 and L0;
  - chain DONE with 0 generation and 0 training failures in 18 min.
- **Probe** (B0 and L0, 1 + 1 items at full spp, 60 steps, 2 generation workers):

| | B0 | L0 |
|---|---|---|
| validation item | 108 s | 43 s |
| training item | 30 s | 8.5 s |
| trainer peak | 13.6 GB | 4.5 GB |
| G (1 item) | 0.0008 | 0.970 |

  - GPU peak with two generation workers and the BMW27 trainer: 19.2 GB, so NW 3 was used.
- **Deployment.** A plain `git archive` on this PC writes CRLF `.py` files (`* text=auto` with the native eol).
  - The primary deploy uses `git -c core.autocrlf=false -c core.eol=lf archive`.
  - ElementTree on Windows writes CRLF XML, so the protocol's arm XML hashes come from arms made on LabServer69.
  - `check` and `check-arms` passed on LabServer69 before the launch.

## Chronology

| time (LabServer69 clock) | event |
|---|---|
| 13:53–14:11 | dev v2 (code `fc817fc5`) |
| 14:13 | primary launched (freeze `9b7396c3`); protocol and arm checks OK |
| 14:23 | focused tests T1–T7 pass; generation starts (NW 3) |
| 14:44–17:07 | generation of the 12 arms; no failure |
| 17:57 | chain DONE: gen_failed 0, train_failed 0, stats 12; `verdicts.json` written by `decide118l.py` |

Generation finished in 2 h 45 min. Training was serial (one trainer at a time, as frozen): a BMW27 600-step run took 10–17 min
while the generation workers shared the GPU, and 5 min after generation ended. The GPU was near 100 % during generation.

## Results (frozen rules, `verdicts.json`)

**Baseline gate: met.** B0 probe COLLAPSE with G 0.00066 (≤ 0.05); L0 probe NO_COLLAPSE with G 0.947 (≥ 0.8).

**Reproduction record (descriptive).** B0 seed 10202 reproduces WL118C A1_bmw12_s10202 although the data were regenerated
on Mitsuba 3.8.0 (WL118B: 3.9.1):

| | WL118L B0 | WL118C |
|---|---|---|
| k | 122.90559 | 122.90608 (relative difference 4.0e-6) |
| prediction / target, step 1 | 0.66815376 | 0.66815400 |
| prediction / target, step 100 | 0.00542784 | 0.00542789 |

**Per arm.** "window" = prediction / target over steps 401–600 (max, median) per seed.

| arm | G | window s10202 | window s10203 | probe | verdict |
|---|---|---|---|---|---|
| B0 | 0.00066 | 0.040, 0.019 | 0.047, 0.016 | COLLAPSE | base |
| B1 | 0.00038 | 0.025, 0.010 | 0.029, 0.007 | COLLAPSE | NO_EFFECT |
| B2 | 0.720 | 0.032, 0.011 | 0.025, 0.008 | COLLAPSE | DISSOCIATED |
| B3 | 0.452 | 0.039, 0.020 | 0.041, 0.014 | COLLAPSE | PARTIAL |
| B4 | 0.0015 | 0.062, 0.030 | 0.070, 0.027 | COLLAPSE | NO_EFFECT |
| B5 | 0.736 | 0.066, 0.032 | 0.067, 0.030 | COLLAPSE | DISSOCIATED |
| B6 | 0.0013 | 0.037, 0.012 | 0.034, 0.012 | COLLAPSE | NO_EFFECT |
| B7 | 0.00072 | 0.029, 0.010 | 0.033, 0.009 | COLLAPSE | NO_EFFECT |
| L0 | 0.947 | 1.01, 0.818 | 1.15, 0.807 | NO_COLLAPSE | base |
| L1 | 0.797 | 0.269, 0.113 | 0.200, 0.123 | MIXED (both INTERMEDIATE) | PARTIAL |
| L2 | 0.930 | 1.14, 0.805 | 1.07, 0.828 | NO_COLLAPSE | NO_EFFECT |
| L3 | 0.721 | 0.824, 0.483 | 0.692, 0.461 | MIXED (both INTERMEDIATE) | PARTIAL |

**Families.** GLOSS, ALBEDO, GLOSS_AND_ALBEDO, GLASS and LIGHT_PLACEMENT: all **NOT_IDENTIFIED**. No necessity arm removes the
BMW27 collapse; no sufficiency arm induces a collapse on LR3.

**Descriptive statistics** (`stats_by_arm.json`, `strat_by_arm.json`).

| arm | top-0.1 % share of h1 energy | in-patch bin CV of one half (median) | half-vs-half rel L1 | k (target unit) |
|---|---|---|---|---|
| B0 | 0.180 | 3.6 | 0.76 | 122.9 |
| B1 | 0.181 | 2.8 | 0.71 | 181.0 |
| B2 | 0.162 | 2.0 | 0.31 | 245.6 |
| B3 | 0.181 | 3.0 | 0.40 | 189.9 |
| B4 | 0.096 | 2.9 | 0.54 | 44.9 |
| B5 | 0.058 | 1.6 | 0.28 | 37.8 |
| B6 | 0.196 | 3.2 | 0.71 | 102.2 |
| B7 | 0.243 | 3.9 | 0.76 | 87.2 |
| L0 | 0.007 | 0.28 | 0.19 | 0.64 |
| L1 | 0.029 | 0.53 | 0.26 | 14.2 |
| L2 | 0.007 | 0.34 | 0.19 | 0.74 |
| L3 | 0.023 | 1.06 | 0.31 | 10.2 |

Stratified B0: no single patch class, left out, moves the scene's γ* above 0.034. Leaving out planar patches gives 0.034;
leaving out any other class gives 0.0006–0.0016. On B0, glossy patches carry 72 % of the OWN loss of an unbiased predictor,
and dielectric patches carry 27 %.

## Own assessment (agent reading, not part of the frozen verdict)

- **Loss optimum and collapse are dissociated on BMW27.** In B2 and B5 the loss-level optimum moves back near 1: G is
  0.72 / 0.74, and the bin-mean predictor's γ* is 0.97 / 0.98. Yet both seeds collapse like B0. The WL118C explanation
  (the OWN optimum of heavy-tailed targets sits near zero) does not account for the BMW27 collapse on its own. Something
  that removing all gloss does not change still drives the training to a near-zero output.
- **All trajectories look alike in the first 100 steps.** Every arm, LR3 included, drops to 0.01–0.1 near step 70–80. LR3
  (L0, L2) then recovers. No BMW27 arm recovers. L1 stays near 0.12; L3 climbs slowly (window medians 0.46–0.48). The
  scene-dependent part is the recovery, not the initial drop.
- **The target unit k co-varies with the outcome.** The k rule is part of the unchanged trainer. Darkening LR3 raises k from
  0.64 to 14.2 (L1) and 10.2 (L3); exactly these two LR3 arms lose the recovery. Every BMW27 arm has k 38–246.
  - This observation is post hoc. The design has no arm that changes k with the scene held fixed, so k is not separated
    from albedo.
  - B4 and B5 lower k to 45 / 38 and still collapse, so k alone, in the range covered here, does not decide the outcome
    either.
- **Not varied by any arm.** Patch geometry (N 20,911, 12.5 % slivers, median area 0.018 m²), scene scale and the large
  emitter. The stratified tables do not single out a patch class either.
- **Concentration.** Diffuse BMW27 (B2) keeps the top-0.1 % share at 0.16. The concentrated transport noted in WL118D N3 is
  therefore not produced by the glossy materials.

## Limitations

- 600 of the 24,000 steps, two seeds, 12 training items per arm (WL118C scale). Late recovery beyond step 600 is not tested.
- One factor per arm. Interactions are covered only by B5 and L3.
- The patch-structure, scale and emitter differences have no arm.
- B2 / B5 convert conductors with their specular reflectance as the diffuse albedo. This is a rule, not a physical
  equivalence.
- L1 and L3 change k through the k rule (see the assessment above). The frozen design does not isolate it.
- G uses validation halves of 128 spp. Its noise floor is the half-vs-half difference reported above.

## Reproducibility

- Code `fc817fc5`, freeze `9b7396c3` (protocol hashes checked on LabServer69 at chain start).
- Deploy: `git -c core.autocrlf=false -c core.eol=lf archive` of the eight experiment directories listed in
  `make_protocol118l.py`.
- Chain: `NW=3 setsid nohup bash experiments/ecro_struct118l/chain118l.sh primary`.
- Raw data: LabServer69 `~/rest_struct118l/results/primary` (92 GB; item data 91 GB). Dev and probe runs are in the same
  folder.
- Compact local copy: `results/struct118l/primary` (gitignored; no item data or checkpoints).
- Package: `evaluation/118L/` (`package118l.py`, HTML + PDF, manifest with SHA-256).

## Status

Closed with the frozen outcome: every factor family NOT_IDENTIFIED, baseline reproduced. No successor is authorised.

**Owner decision (2026-12-22):** the BMW27 collapse investigation is wrapped up here ("일단 BMW Scene은 이쯤에서 단도리 치자"). The early drop near step 70–80 and the LR3-only recovery stay open, uninvestigated questions.

**Raw data removed on 2026-12-30, by the owner's decision as another session reports it, without a comparison with copies.** LabServer69 `~/rest_struct118l` as a whole (primary, dev and probe runs). Left on the owner's PC: `results/struct118l` (434 MB) and the package `evaluation/118L`. Lists: `results/cleanup_20261230/` on the owner's PC (untracked).
