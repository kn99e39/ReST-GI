# Worklog — WL113 (Denoise_Reconstructor): Upstream ECRO Synchronization and Prior-Relative Reconstruction Witness (2026-11-30 – 2026-12-01)

Branch `Denoise_Reconstructor`. The numbering is branch-local: `ecro_lr3_adapter`'s WL113 is unrelated. This is a regular architecture-hypothesis batch that follows WL112 (Denoise_Reconstructor).
Protocol: `experiments/ecro_rep113/protocol/rep113.json`. Code: `experiments/ecro_rep113/`. Reviewer package: [evaluation/113](../../evaluation/113/README.md).

## Summary

- **Upstream integration: SYNCHRONIZED AND QUALIFIED.**
  - The learned WL115 ECRO-CAR candidate (CAR1, with CAR2 as its training-seed replicate) was imported from `ecro_lr3_adapter` `57251d1a` by a path-level source import. Its checkpoints were authenticated against the Main host's training records.
  - The candidate reproduces under its native contract on LabServer69. The stored WL115 tables agree within 8.9e-7 relative, and the 4096-spp streams within 3e-8 relative RMSE.
  - The candidate remains experimental and not adopted on Main.
- **Prior-relative reconstruction: NOT_SUPPORTED at the mandatory pre-training gate (Stage C, `STOP_NO_ACTIONABLE_HEADROOM`).**
  - On the 11 development views at 4 spp, with a fixed CT-AK-support geometry-aware operator, `P + K(X − P)` is 11 % *worse* than `K(X)`.
  - The GI bias² nearly doubles, although the ECRO GI prior is accurate (relative L1 3–6 %) and its correspondence matters (the corrupted prior is 3.6× worse).
  - No learned arm was trained, so learned-operator behaviour is unmeasured.

## 1. Main representation audit and candidate selection (Stage A)

**Branch state.** `ecro_lr3_adapter` had advanced past the brief's `cc3de1c6` to `57251d1a` (WL114C close-out). Its merge base with this branch is `c0daf390`.

**Learned candidates on Main.** None is adopted, and the Mandatory SSS Gate is NOT_RESOLVED.

| candidate | status | why selected / excluded |
|---|---|---|
| **WL115 learned ECRO-CAR (CAR1 / CAR2)** | experimental; H2 INCONCLUSIVE | **Selected.** It is the latest learned SSS near-contact representation: R1L −64 / −71 % and the innermost ring −45 % against dense 4 × 4, with exact rebuild and revisit. It renders the SSS controlled fixture, and Main WL117 is runtime-optimising it. The owner confirmed on 2026-12-01 that combining with this representation is the key task. |
| WL114 B1 / B2 (dense 4 × 4, full depth) | experimental; H1 INCONCLUSIVE | Imported as matched controls (used for Stage B tables and streams). |
| WL113 (Main) ECRO-L4 CAND | candidate only | Excluded: depth-6 target, and its float16 authentication failed in WL114. |
| WL116 / 116A / 116B joint tables (J16_8, CARA8) | physical oracle only; CAM never trained | Excluded: an oracle is not a learned prior (brief). |
| WL114C LR3 VDEN F | NOT ELIGIBLE; static only; glass removed; no SSS | Imported and authenticated as the secondary practical-scene runtime. Not executed (see §8). |
| XDT | dielectric diagnostic; no learned model | Excluded. |

No implementation exists that combines CAR-16, full depth and angular refinement in a learned model. None was assembled here.

**Synchronization** (`b94c52d3`).
- **What was imported:** `experiments/{ecro_sss112, ecro_sss113, ecro_fd114, ecro_sr115, ecro_lr3_114a, ecro_lr3_114c}` at `57251d1a`, 131 files whose trees equal the upstream trees.
- **How:** a path-level import with no merge, cherry-pick or branch operation; Main was untouched.
- **Shared modules:** `ecro86`, `ecro_material100` and `ecro_lr3_102` were already identical on this branch.
- **Not imported:** Main's living documents and evidence.
- **Manifest:** `experiments/ecro_rep113/upstream/manifest113.json` records the blob hashes, the checkpoints, the exclusions and the rollback commands.

**Authentication.** For every checkpoint, the sha256 recorded on the Main host equals the sha256 of the LabServer69 copy:
- CAR1 `816f5c5d…`, CAR2 `9f5d35da…`, B1 `82d6ea8d…` and B2 `b0c0ca31…`, recorded in Main `results/…/training.json`;
- VDEN F_10202 / 10203 / 10208, recorded in Main `evaluation/114C/manifest.json`.

## 2. Representation contract: historical vs imported

| | historical Denoising Track ECRO (WL101–WL112) | imported WL115 ECRO-CAR |
|---|---|---|
| generator | WL100 model86, table `d7e40954…` | model86 + 4 × 4 head + CAR-16 refinement head (822,928 parameters) |
| HIGH | camera events 3..6 (patch outgoing events 2..5), depth-truncated | camera events 3..24, effectively full depth |
| spatial support | 1,270 patches (sphere 8 × 4) | dense 4 × 4 per patch, plus 16 × 16 children on about 5 % of cells (geometry-only contact proximity) |
| angular | 64 bins (4 cos rings × 16 azimuths) | unchanged, 64 bins |
| semantics, stack | native N; rt101 on Dr.Jit 1.3.1 (LabServer70 container) | contact-valid C; tracer115 on Mitsuba 3.5.1 / Dr.Jit 0.4.6 |
| LOW (e1, e2) | physical, per sample | physical, per sample, unchanged |
| update | regenerate the table per transport state | complete regeneration per geometry / source state (state rays, factors, support, response); no selective update in the contract |

**What the primary vertex exposes** (Stage B semantics, and model86 by construction):
- **GI prior.** The CAR table read at the camera-event-1 query, T(x1, ω_cam), is the outgoing radiance at x1 with at least 2 scattering events. It is therefore a prediction of X_gi = e2 + hl, the same role WL112's R1 had, now at full depth.
- **Direct prior.** Bq = a·(c·s) is model86's learned once-scattered response. It exists only on the coarse 1,270-patch head, and it is trained only through B. Read at x1, it is a coarse prediction of e1, the role WL112's Rq had.
- **Fidelity** (1,024-spp readouts, descriptive):

| prior | corr | rel. L1 | rel. bias | SSS sphere |
|---|---|---|---|---|
| CAR GI prior | 0.98–0.99 | 3.3–5.9 % | ±1 % | rel. L1 4–12 % |
| historical WL100 GI prior (same stack, own D6 target) | — | 7.6–12 % | — | — |
| Bq direct prior | 0.81–0.94 | 29–41 % | up to −31 % | rel. L1 up to 99 % |

## 3. Host and execution

- **Host.** Owner decision 2026-11-30: the LabServer69 RTX 3090, reserved after the TransGI b37 chain.
- **Reservation and chain.**
  - `lab69/reserve113.sh` loads no GPU library and waited for the start condition.
  - `lab69/chain113.sh` runs `lab69/steps113.txt`. It re-reads that file after every step, so appending steps and redeploying continues the chain.
  - b37 ended without its `B37_DONE` marker on 2026-12-01 at about 14:53. The owner confirmed the GPU was idle, so the chain was started by hand. TransGI then restarted b37, and the GPU was shared from then on.
- **Execution fixes before any evidence** (records B-r1):
  - `common113` shadowed `ecro_sss113/common113` on the import path; it was renamed `core113` (`b2665be3`).
  - The authenticated staging directory `~/rest_sa116a` was renamed `~/rest_sa116b` by its owner session (WL116B), which broke the symlinks. The inputs are now same-disk hard-linked copies, and their sha256 values were re-verified (`f05f90e7`).
- **Later execution fix.** `C_witness` crashed with a division by zero on a region with no reference energy for one group, before it wrote anything; fixed in `ec4fcc05`.

## 4. Stage B: qualification (rules frozen in `50419c6a`)

| check | rule | result |
|---|---|---|
| ident | checkpoint and code hashes against the manifest | pass |
| smoke | 64² frame and prior pass | pass (CAR support: 84 patches) |
| tables | 5 stored WL115 Stage D states: max rel ≤ 1e-4, support identical | pass: max rel ≤ 8.9e-7, identical support and w (cross-machine RTX 5080 / torch 2.8 vs RTX 3090 / torch 2.3.1, so not bitwise) |
| streams | 5 stored 4096-spp streams, same seeds: LOW ≤ 1e-5, HIGH ≤ 1e-4 rel. RMSE | pass: ≈ 3e-8 on e1, e2, CAR1 and B1 |
| prefix | frame == native readout, bitwise | **FAIL** (2.4e-6), kept |
| cycle | V0 → H1 → V0 bitwise, in process and across processes | **FAIL** (frame 2.9e-6; prior 4.8e-7), kept |
| edit | geometry revisit 0 → 3 → 0 bitwise; light superposition ≤ 1e-4 | pass. Light superposition is trivially exact because F0 has a single light, so light edits are effectively **untested**. |

**Amendment 1** (post-result, disclosed in `1878e059`).
- *What the bitwise failures were.* The bitwise rules are unattainable for any execution of the native renderer. Its per-pixel accumulation uses float32 atomic adds, whose summation order varies from run to run.
- *Evidence for that.* The native readout repeated in one process is not bitwise equal to itself: max rel 1.3e-7.
- *Correction to my earlier note.* My first stated cause (B-r2: kernel composition of the event-1 capture) was wrong. B-r3 corrects it.
- *Frame rule.* Frames are compared under a tolerance of max rel ≤ 1e-5 and rel. RMSE ≤ 1e-6.
- *Prior.* The prior now reduces on the host in a fixed order, so it keeps the bitwise rule.
- *Results.*
  - `prefix_r3` passes (rel. RMSE 4.5e-8, the same level as the native-vs-native control).
  - `cycle_a1` passes: priors are bitwise equal in process and across processes, frames are within tolerance, and the views differ.
- **Verdict:** STAGE_B_QUALIFIED under Amendment 1.
- **Full vs selective:** not applicable, because complete regeneration per state is the candidate's update contract.

## 5. Stage C: prior and residual diagnostics (rules frozen in `f6fa1ae8` before evidence)

**Design**
- **Views.** 11 development views: F1 W0–W2, F2 W0–W2, F3 W0–W2, and SEQ_C states 1 / 3. Reserved for evaluation and never used here: F0, HELD_SEEN / FRESH, SEQ_A / B / D, and fresh sealed views.
- **References.** T_ECRO of e1, e2 and the CAR1 / HIST readouts at 16,384 spp, split into two halves to estimate the reference variance.
- **Priors.** Deterministic priors and geometry guides on a 4 × 4 sub-pixel lattice.
- **Noisy samples.** 16 replicates at each of 1 / 2 / 4 / 8 spp, from a disjoint splitmix seed family.
- **Operators.** Fixed, normalized, non-negative à-trous operators with the CT-AK 17 × 17 support:
  - K_geo: edge stopping from geometry only (shape id, normal, plane distance);
  - K_iso: no edge stopping.
- **Arms.** DIRECT K(X), ECRO, ECRO_Q (adds the Bq direct prior), CORRUPT (within-shape derangement of the CAR tables, structure-preserving), GENERIC (a 5-level edge-aware filter of the same noisy X as the prior), PERFECT (diagnostic), and the historical bridge H (the WL100 coarse prior on the same stack, against its own D6 target).
- **Metric.** The WL111 / WL112 relative MSE, with an unbiased bias² / variance decomposition per region.

**Results**

At 4 spp, medians over the 11 views:

| | K_geo (CT-AK-like) | K_iso |
|---|---|---|
| ECRO / DIRECT rel. MSE | **1.107** (< 1 in 2 of 11 views) | 0.714 |
| bias² ratio | 1.164 | 0.696 |
| variance ratio (fixed K, deterministic P) | 1.000000 to 1.0000001 | — |
| CORRUPT / ECRO | 3.63 | 3.60 |
| GENERIC / DIRECT | 1.002 | 0.695 |
| ECRO_Q / ECRO (Bq direct prior) | 2.77 | — |
| historical bridge H_ECRO / H_DIRECT | 1.20 | 0.77 |
| patch-seam pixels ECRO / DIRECT | 1.10 | 0.61 |
| contact / SSS interior ECRO / DIRECT | 0.43 / 2.98 | 0.06 / 1.45 |
| negative output | none | none |

- **Across spp**, the K_geo ratio grows with spp: 1.04 / 1.08 / 1.11 / 1.13 at 1 / 2 / 4 / 8 spp.
- **Frozen verdict:**
  - C1 (headroom) fails, with a median of 1.107 against the 0.90 rule.
  - C2 (bias) fails, with a median of 1.164 against the 0.85 rule.
  - C3 (correspondence) passes.
  - C4 (seams) fails, with a median of 1.10 against the 1.0 rule.
  - The outcome is **STOP_NO_ACTIONABLE_HEADROOM**: Stage D is not run.

**Attribution** (K_geo, 4 spp; values are relative to the total reference energy, medians):
- **Where the DIRECT error sits.**
  - The DIRECT error splits into direct-group (e1) bias² 5.8e-4, GI bias² 1.7e-4 and GI variance 3.3e-4.
  - The largest bias is in e1, at albedo edges such as the checker walls and floor, which no geometry guide carries. The coarse Bq prior makes this 2.8× worse.
- **Headroom in the GI group.**
  - Removing the GI bias completely could lower the total by roughly 20 %, so there is some headroom.
  - The ECRO prior instead raises the GI bias² to 3.2e-4.
- **Why the prior adds bias.**
  - The residual L − P carries the prior's piecewise patch / cell structure, visible as sphere facets and patch steps in `maps_F3_W1.png`, plus its SSS-interior error.
  - Its high-frequency fraction is 0.048, against 0.001 for L itself.
  - A geometry-aware operator that leaves smooth L nearly unbiased therefore smooths a less smooth residual and returns those steps into the output.
- **Isotropic operator.** With K_iso, any prior helps, because direct filtering then blurs across edges. A generic base-layer prior helps as much as ECRO (0.70 against 0.71), so that gain is not representation-specific.
- **The PERFECT arm** (the reference itself as the prior) is **not interpretable** as a headroom bound. Its output contains the reference's own Monte Carlo noise, which breaks the independence assumed by the reference-variance correction. This was found after the result and is reported, not used.
- **Reference precision.**
  - Reference SE / RMSE of DIRECT at 4 spp is 0.05–0.14, with a median of 0.11, against the 0.10 target.
  - The reference variance is about 1.2 % of the MSE and is subtracted.
  - The decision ratios are far from their thresholds, so the verdict is insensitive to it.

## 6. Answers to the brief's questions

1. **Was the upstream synchronization successful?** Yes. The source import, authentication and native reproduction are qualified (Stage B under Amendment 1). The limitations are that light edits are untested and LR3 was not executed.
2. **Did the new representation preserve or improve useful prior information?** It improved it.
   - The GI prior is about 2× more accurate than the historical one, each against its own target.
   - The once-scattered Bq remains coarse and is a weak direct prior.
3. **Did the residual domain improve on feature conditioning?** This was not tested, because the batch stopped before Stage D.
   - With a CT-AK-compatible fixed operator, the residual domain is worse than direct filtering.
4. **Is any improvement ECRO-specific?**
   - With the isotropic operator, no: generic priors help equally.
   - The correspondence does matter, since the corrupted prior is 3.6× worse.
5. **Did it reduce systematic reconstruction bias?** No. It increased bias² with the geometry-aware operator.
6. **Did it survive the online costs?** Cost was not measured, because the batch stopped before timing.
   - The prior pass is one deterministic primary-ray pass per camera and transport revision.
7. **Integration into Main?** No evidence supports it. The mechanism is immature.

## 7. Interpretation and limits

- **Scope of the negative result.** It concerns the fixed-operator witness: filtering around ECRO's table prediction on the radiance domain, with a geometry-aware CT-AK-support operator, on 11 development views of one SSS fixture family.
  - It does not show that a learned, noise-adaptive operator cannot use the prior.
  - It does not show that ECRO information is useless. The correspondence matters strongly, and contact neighbourhoods improve.
- **What limits the prior.** It is limited by its own spatial resolution relative to the image: piecewise-constant patches and cells, with the sphere at 8 × 4 patches outside the CAR support. Within-bin angular steps and SSS-interior errors add to this.
  - This is the WL115 representation's own known limitation, and the reason Main's WL116 line studies angular refinement. It is not a reconstructor issue.
- **What was not run.**
  - Stage D: arms A / B / C / D / G, training seeds, cost, frontier and edited states.
  - The LR3 practical-scene validation.
  - The historical WL112 rt101 renderer reproduction on LabServer70. The owner withdrew LabServer70 use for this batch; the historical bridge was measured instead with the WL100 model on the same stack.
- **Confounds of the historical bridge:**
  - C vs N semantics;
  - D6 vs full depth;
  - the coarse table being read through the same tracer.
- **Main's WL116B** (a joint spatio-angular oracle) and **WL117** (runtime optimisation of ECRO-CAR) were in progress and are not reflected here.

## 8. Unresolved

- **Untested change of input.** Whether a learned reconstructor gains from the prior as an input feature together with prior-aware smoothing. WL112 measured feature conditioning on the historical representation only.
- **Prior that ECRO cannot yet provide.** A prior with sub-patch smoothness, such as a continuous interpolation of the CAR table. The WL115 study found bilinear table reconstruction worse than piecewise constant for HIGH, so any such interpolation would be a new representation decision on Main.
- **Edits and practical scenes.** Light-edit behaviour, edited states, and LR3 practical-scene behaviour are unmeasured.
- **Evaluation requirement.** Training-seed-level inference for learned-reconstructor claims (WL112 recommendation) still awaits owner confirmation.

## 9. Reproducibility

- **Commits:**
  - `b94c52d3` sync;
  - `50419c6a` Stage B code and protocol;
  - `a758f2be`, `b2665be3`, `f05f90e7`, `a89549bb`, `1878e059` (Amendment 1) Stage B execution;
  - `f6fa1ae8` Stage C;
  - `ec4fcc05` Stage C fix;
  - `972d4614` figures.
- **Upstream:** `ecro_lr3_adapter` `57251d1a`.
- **Environment:** LabServer69 RTX 3090; Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.3.1+cu121 (`~/NeuralShaderDemo/external/8dna26/.venv`); code at `~/rest_rep113/repo`, evidence at `~/rest_rep113/repo/results/ecro_rep113/{stageB, stageC}`.
- **Hashes:** `evaluation/113/evidence_sha256.json` (95 files) and `manifest113.json`.
- **Seeds:**
  - families 1131xxxxx (semantics), 1132xxxxx (references), 1133xxxxx (samples) and 113990001 (corruption);
  - splitmix64 launch rule;
  - disjoint from WL114 / WL115.
- **Commands:**
  - deploy with `lab69/deploy113.sh`, run with `lab69/chain113.sh`;
  - steps are in `lab69/steps113.txt`;
  - figures with `figs113.py OUTDIR` on LabServer69.

No adoption and no successor is authorised. The negative result is preserved.
