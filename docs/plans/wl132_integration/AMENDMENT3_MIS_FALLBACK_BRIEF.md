# WL132 Amendment 3: owner brief, verbatim record (pasted 2026-12-15)

This is the owner's brief, recorded as received. The frozen implementation of it is
`experiments/ecro_int132/protocol/amendment3_132.json`.

---

# WL132 — Conditional Amendment: Balance MIS Learnability Fallback

DIRECTION

Extend the ongoing WL132 Unified ECRO Framework Integration
with a conditional Balance MIS training fallback.

This is an append-only amendment to WL132, not a new numbered
batch, a replacement architecture, or a new learning-objective
research campaign.

Continue the existing WL132 execution normally unless the
fallback activation conditions defined below are satisfied.


PURPOSE

Prevent a failure of the inherited NEE-based learning recipe
from prematurely terminating the evaluation of the integrated
H2 architecture.

Historical evidence establishes that:

- WL118J demonstrated substantial estimator variance reduction
  through Balance MIS on qualified opaque area-light workloads.
- WL127A reproduced learning collapse in Scalar ECRO even after
  introducing Balance MIS.
- The integrated H2 architecture in WL132 retains the historical
  OWN objective while introducing functional source, coupling,
  readout and pointwise deviation supervision.

The combination of integrated H2 and qualified Balance MIS has
not yet been established as learnable.

This amendment provides one bounded fallback opportunity before
returning the unresolved learning-stability problem to the main
development research track.


CENTRAL INTENT

Determine whether the integrated H2 architecture can achieve
meaningful learning under a qualified Balance MIS target
estimator, without changing the existing OWN learning objective.

The hypothesis is not that MIS universally solves learning
collapse. Historical Scalar ECRO evidence contradicts that claim.

The question is whether the interaction between the current H2
representation and a lower-variance physical target estimator
changes the learnability outcome.


1. CURRENT STATE & SOURCES

Read and authenticate:

- Current WL132 design, protocol, amendments and execution state.
- docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md
- experiments/ecro_int132/IFACE132.md
- experiments/ecro_int132/core132.py
- experiments/ecro_int132/train132.py
- experiments/ecro_int132/protocol/protocol132.json
- experiments/ecro_lr3_114c/loss114c.py
- WL118J/K estimator qualification evidence.
- WL127 and WL127A Worklogs, protocols and estimator code.
- Current scene, emitter, target-generation and sidecar contracts.

Historical starting points:

- experiments/ecro_mis118j/
- experiments/ecro_mis127/
- experiments/ecro_mis127a/

Authenticate current paths and revisions instead of assuming
that historical implementations are directly compatible.

Important distinctions:

- WL127 was TRAINING_INELIGIBLE, not a failed training run.
- WL127A demonstrated actual collapse under both NEE and MIS.
- Independent-denominator weighting remains an untrained
  hypothesis, not an established solution.
- WL132 H2 uses both scalar OWN terms and pointwise deviation
  supervision with the inherited target-dependent denominator.

Do not interrupt or modify an active WL132 run merely because
this amendment has been issued.


2. SCOPE & INVARIANTS

Preserve:

- All existing WL132 primary results, checkpoints, protocols,
  gates, architecture decisions and regression evidence.
- The integrated H2 architecture and functional basis.
- The scalar-matched control.
- The existing scene-level generator and factor heads.
- All existing OWN loss terms and denominator definitions.
- The existing pointwise deviation objective and its weight.
- The optical LearnK checkpoints and optical event ownership.
- Geometry carrier, relation records and relation sampling.
- Source representation and source encoding.
- Training schedules, initialisation, item order and relevant
  sample budgets within matched comparisons.
- The existing reconstruction and denoising contracts.

Change ONLY:

- The physical estimator used to generate eligible learning
  targets, from NEE-only to qualified Balance MIS.
- Target-generation adapters required to preserve the current
  scalar and pointwise H2 supervision contracts under MIS.
- Conditional execution and reporting logic.
- Independent evaluation target precision where required by
  the existing qualification contract.

Do NOT tune:

- OWN denominator or global floor.
- Pointwise deviation loss weight.
- Generator capacity, rank, learning rate or optimiser.
- Functional basis resolution.
- Relation resolution or sampling allocation.
- Collapse thresholds, acceptance criteria or output clamps.

Do not introduce PRD, independent-denominator weighting,
gradient clipping, target clipping, robust loss substitutions,
or other learning-stability mechanisms in this amendment.


3. TASK & AGENT DISCRETION

3.1 Conditional activation

Prepare and freeze the fallback protocol before observing
fallback outcomes.

Do not start MIS training if the original NEE learning
qualification succeeds.

Activate the fallback only when an eligible original training
arm exhibits learning collapse under the existing WL132
dead-output criterion or an equivalent already-frozen
collapse classification.

Ordinary quality deficits, representation limitations,
failed optical witnesses, OOM, invalid data, implementation
errors and unrelated nonfinite failures are not sufficient
evidence of statistical learning collapse.

Diagnose such failures under their existing contracts.

The primary NEE stop rule remains unchanged. Stop the collapsed
NEE arm, preserve its evidence, and conditionally continue
WL132 through a separate MIS fallback arm.

Do not continue training a dead model indefinitely.


3.2 Estimator eligibility gate

Before generating MIS targets, determine whether the relevant
emitter and path domain support complementary NEE and BSDF-hit
sampling techniques.

In particular:

- The current LR3 learning dataset uses point lights.
- Delta-only emitters do not acquire the historical WL118J
  area-light variance benefit simply by enabling MIS.
- General dielectric adjoint sampling and dielectric MIS
  have not been established by WL118J or WL127A.

For a delta-only workload:

- Do not silently replace point lights with area lights.
- Do not claim that an equivalent MIS implementation is a
  meaningful estimator intervention.
- Report MIS_FALLBACK_INELIGIBLE for that workload.

For BMW27, if the original Stage F workload is delta-only,
the historical WL127 area-light panel fixture may be used as
a separate conditional fallback diagnostic, provided it is
authenticated and consistent with the existing WL132 Stage F
candidate inventory.

In that case, run a matched integrated NEE/MIS comparison
on the SAME area-light fixture.

Explicitly distinguish this diagnostic from the original
point-light workload. Do not attribute a difference between
different emitter distributions solely to MIS.

For D01:

- Limit any MIS fallback to the opaque-only training estimand.
- Preserve optical-domain termination, shadow and event
  ownership rules.
- Do not modify or introduce MIS into the optical subsystem.
- If the opaque-only estimator is not qualified for the
  actual emitters, report the fallback as ineligible.

This amendment does not authorise general dielectric MIS
development.


3.3 MIS target-generation adapter

Reuse the qualified historical Balance MIS mechanism where
compatible with the actual WL132 estimator contract.

Generate a separate, provenance-tracked MIS target dataset.

Ensure consistent estimator semantics for:

- Scalar single-flight target f2.
- Scalar global/tail targets fh or fhF.
- Whole HIGH target.
- Pointwise single-flight sidecar samples.
- Pointwise coordinates and valid-sample masks.
- Event ownership and terminal-event accounting.

The pointwise sidecar must contain the complete MIS-weighted
sample value of the intended f2 estimand, not merely the
historical NEE component.

Do not combine an MIS scalar target with an incompatible
NEE-only pointwise sidecar.

Preserve the source state, geometry and relation configuration
within the matched estimator comparison.

The Agent may choose implementation details, batching,
memory management and qualified target-generation reuse.
Any semantic adaptation must be documented.


3.4 Fresh matched training

Train the eligible MIS fallback arms from fresh initialisation.

Do not resume from a collapsed NEE checkpoint.

Use the corresponding original initialisation seeds and
matched training configuration.

For an eligible scene, retain or generate the following
comparison arms as necessary:

A. Integrated Scalar + NEE.
B. Integrated H2 + NEE.
C. Integrated Scalar + Balance MIS.
D. Integrated H2 + Balance MIS.

Reuse authenticated primary NEE results when they satisfy
the exact comparison contract.

Do not repeat already-qualified runs without a specific
evidence requirement.

If both C and D are required, run the matched controls under
the same estimator, target, geometry, source and schedule.

Use the existing qualified probe horizon where applicable.
Preserve the original full learning-rate schedule rather
than compressing it to the probe horizon.


4. EXPERIMENT & CONTROLS

Primary hypothesis:

Integrated H2 may remain learnable under qualified Balance
MIS even when the inherited NEE training recipe collapses.

Distinguish:

- Estimator effect within Scalar ECRO.
- Estimator effect within H2.
- Representation effect under the same estimator.
- Interaction between representation and estimator.

Do not assume that improving estimator variance necessarily
improves the statistical optimum of the OWN objective.

Before training, qualify the MIS physical estimand using
appropriate independent reference samples.

Account for:

- NEE and BSDF-hit weights.
- Identical physical path support.
- Sampling PDFs and their measures.
- Event ownership.
- Accepted sample counts.
- Terminal event handling.
- Scalar-table and pointwise-sidecar consistency.

Where independent reference precision is inadequate,
report the relevant comparison as unqualified rather than
relaxing acceptance criteria.

If different sample budgets or execution environments are
unavoidable, document the resulting attribution limits.


5. EVIDENCE & EVALUATION

Report the physical-estimator effect separately from the
learning effect.

Estimator evidence:

- Agreement with the qualified physical reference.
- Sample variance and independent-replica disagreement.
- Tail concentration and extreme-sample contribution.
- Single-flight versus global-target precision.
- Scalar and pointwise estimand consistency.
- Target-generation cost.

Training evidence:

- Whole, single-flight and global validation error.
- Prediction/target scale over training.
- Individual OWN loss terms and deviation loss.
- Head and trunk gradient statistics.
- Angular shape head gradient and distribution statistics.
- Collapse/dead-output status.
- Performance relative to zero-output and existing controls.
- Independent held-out pointwise performance and variance
  explained, where applicable.

Where the independent predictor is sufficiently qualified,
repeat the WL127A-family output-scale diagnostic on the actual
integrated H2 objective.

Account for the functional deviation term separately.

Independent-denominator diagnostics may be reported as
offline analysis only. They are not authorised training arms.

Do not treat training loss reduction, finite gradients or
avoidance of zero collapse as sufficient learnability evidence.

If the fallback qualifies, retain the original component-wise
and rendered-evidence requirements of the affected WL132 stage.

Distinguish HIGH quality from TOTAL image quality and report
structural fidelity where rendered evidence is available.


6. STOP CONDITIONS & DO NOT

Stop the fallback if:

- The MIS estimator cannot be qualified for the relevant
  physical estimand.
- Scalar and pointwise supervision contracts are incompatible.
- The existing nonfinite or dead-output stop is reached.
- Independent evaluation is insufficient to distinguish
  genuine learning from target noise.
- Further progress requires a learning-objective change,
  a new representation or an optical-architecture change.

Do not repeatedly launch new seeds, increase target SPP,
change loss weights or modify the architecture merely to
rescue a failed fallback.

The MIS fallback does not erase a failed original NEE verdict.

Keep the original primary-chain verdict and amendment verdict
separate.

Continuation policy:

- If the fallback passes the unchanged qualification criteria
  of the affected stage, continuation using the explicitly
  labelled MIS-qualified candidate is permitted within the
  original WL132 scope.
- An amended result must not be presented as an original
  primary NEE success.
- Do not bypass unrelated integration, physical, optical,
  reconstruction or downstream qualification gates.
- Do not bypass the existing Stage C prerequisite for
  Stage F.
- Stage F remains a bounded BMW27 NoGlass learnability probe.
  This amendment does not authorise new full-scale BMW27
  training or BMW27 Glass integration.

If the fallback fails, preserve the evidence and close the
affected learning path.

Do not automatically introduce another learning mechanism.


7. TESTING & REPRODUCIBILITY

Run focused tests for:

- MIS weight and estimator semantics.
- Physical event ownership.
- Scalar-target and pointwise-sidecar consistency.
- Dataset provenance and estimator identity.
- Fresh initialisation and matched training configuration.
- Conditional activation and stop behaviour.
- Preservation of the original NEE execution path.

Use existing qualified tests where appropriate.

Do not rerun the entire historical regression suite unless
a shared implementation or production contract is modified.

Freeze and commit the fallback implementation and protocol
before primary fallback evidence collection.

Record:

- Original and amended commit hashes.
- Scene and emitter manifests.
- Dataset and relation digests.
- Estimator configuration and sample budgets.
- Initialisation and sampling seeds.
- Execution environment.
- Training and evaluation output provenance.

Use separate fallback output directories.

Never overwrite existing WL132 primary artifacts.


8. WORKLOG & LIVING DOCUMENTS

Record this instruction as an append-only WL132 amendment.

The amendment may be prepared while the original WL132
execution is ongoing, but must not interfere with active jobs.

Explicitly record:

- Whether the fallback was activated.
- Which original arm triggered it.
- The trigger evidence.
- Emitter and estimator eligibility.
- Frozen fallback protocol and implementation revision.
- All completed, stopped, ineligible and NOT_RUN arms.
- Original primary verdicts.
- Separate amendment verdicts.

If the fallback is never activated, report it as NOT_TRIGGERED.

Update the WL132 integration design only to describe the
conditional execution contract and its eventual evidence.

Do not declare Balance MIS a universally adopted production
learning estimator based solely on this amendment.

Preserve all historical WL118, WL127 and WL132 evidence.


9. FINAL REPORT

Separate:

Implementation Fact
Measurement
Observation
Interpretation
Unresolved Question
Architecture Verdict
Reproducibility

At minimum, distinguish the following outcomes:

- NOT_TRIGGERED
- MIS_FALLBACK_INELIGIBLE
- MIS_ESTIMATOR_UNQUALIFIED
- MIS_LEARNING_COLLAPSED
- MIS_NONCOLLAPSE_BUT_NOT_LEARNABLE
- MIS_LEARNABILITY_QUALIFIED
- MIS_RESULT_INCONCLUSIVE

Report whether the original integration findings remain valid,
whether continuation was permitted, and which stages were
affected.

If H2 and Scalar exhibit different outcomes under MIS,
report the observed interaction without overclaiming its cause.

If the fallback fails, return the unresolved learning problem
and supporting evidence to the main development research track.

Do not design or execute the next learning-objective batch.


COMPLETION CONDITION

This amendment is complete when we can answer:

"Under the actual integrated H2 training contract, does a
qualified Balance MIS target estimator provide meaningful
learnability without modifying the inherited OWN objective?"

A valid negative result, ineligible workload, or untriggered
fallback is an acceptable completion outcome.

Avoiding collapse alone is not sufficient for a positive
verdict.

If learning remains unsuccessful under MIS, preserve WL132
and its qualified integration evidence, and return the
learning-objective problem to the owner and main development
Assistant.

No additional research hypothesis is authorised by this
amendment.
