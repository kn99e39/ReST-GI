# WL132 Amendment 4: owner brief, verbatim record (pasted 2026-12-15)

This is the owner's brief, recorded as received. The frozen implementation of it is
`experiments/ecro_int132/protocol/amendment4_132.json`.

---

# WL132 — Amendment 4
# Qualification Validity Correction
# Numerical Reproducibility and Statistical Contract

DIRECTION

Investigate and, where justified, correct the qualification
methodology underlying the reported B6 and V2 failures.

This amendment is strictly limited to qualification validity.

Continue the existing WL132 integration, training and
evaluation activities without interruption.

Amendment 3 remains fully in force.

Do not restart completed or ongoing training solely because
of this amendment.


PURPOSE

The intermediate WL132 report identified two problems:

1. B6 fails the frozen numerical regression rule despite
   differences of approximately 1e-7 relative to historical
   WL126D outputs.

   Same-process reruns are exact, while independent-process
   reruns exhibit small numerical differences.

2. V2 references a measurement named "sidecar_ztest" that
   does not exist in the frozen implementation.

   The nearest available group-level z standard deviation
   is 2.13, against the frozen interval [0.9, 1.1].

   The corresponding native-estimator control is also
   outside that interval at 1.88.

Under the original frozen rules, V1 and V2 fail, and the
central WL132 verdict is NOT_SUPPORTED.

However, the currently reported evidence does not establish
whether these failures reflect actual integration defects
or invalid qualification methodology.

Resolve this distinction without retroactively changing
the original evidence.


CENTRAL INTENT

Do B6 and V2 provide valid evidence of an implementation
or physical-contract regression introduced by WL132?

A qualification correction is justified only when the
original rule is demonstrated to be inappropriate for its
intended measurement or execution contract.

The purpose is not to obtain a passing central verdict.


# 1. CURRENT STATE & SOURCES

Read the actual frozen WL132 protocol, implementation,
verdict logic, Worklog and all existing amendments.

Recover:

- Original B6 regression contract.
- Historical WL126D reference artifacts.
- B6's 152 individual checks and failure records.
- Actual same-process and cross-process execution conditions.
- Original V1 and V2 decision rules.
- The intended meaning of "sidecar_ztest".
- Actual sidecar target-generation implementation.
- Existing group-level z statistics.
- Native-estimator control implementation.
- Known B8 / Ref65 DI comparison failure.
- Amendment 3 and its activation conditions.

Established intermediate observations:

B6:
    Passed checks: 129 / 152.
    Failed checks: 23 / 152.
    Historical comparison difference: approximately 1e-7.
    Same-process rerun difference: zero.
    Two post-hoc independent-process reruns exhibit
    differing numerical values.

V2:
    Named measurement "sidecar_ztest" is absent.
    Integrated group z SD: 2.13.
    Native-control group z SD: 1.88.
    Original required interval: [0.9, 1.1].

These observations are not sufficient to establish either
a real regression or a harmless qualification defect.

Verify the precise implementation before interpreting them.


# 2. SCOPE & INVARIANTS

Preserve:

- Original WL132 frozen protocol and verdict.
- All completed and ongoing training.
- Existing Stage B evidence and failed checks.
- Historical WL126D artifacts.
- Existing B8 failure record.
- All previously issued amendments.
- Amendment 3 activation conditions.
- Current generator, representation and optical response.
- Current training objectives and estimators.
- Existing checkpoints and scene configurations.

Change ONLY:

- Qualification instrumentation.
- Numerical reproducibility controls.
- Statistical diagnostic implementation.
- Experiment-local qualification methodology, when
  justified by independent evidence.
- Append-only reporting and verdict attribution.

Do NOT tune:

- Numerical tolerances to encompass observed failures.
- Statistical thresholds to include observed values.
- Sampling budgets merely to force a qualification pass.
- Training hyperparameters.
- Functional representation capacity.
- Native or learned transport mechanisms.

A change to the actual transport estimator or functional
target semantics is outside this amendment.

If such a change is required, identify the defect and
report its implications without silently repairing it.


# 3. TASK & AGENT DISCRETION

## A. B6 numerical reproducibility audit

Recover the exact historical WL126D implementation and
the corresponding integrated WL132 execution path.

Identify all differences relevant to numerical evaluation:

- Code revision.
- Hardware and software environment.
- Floating-point precision.
- Reduction and accumulation operations.
- Random seeds and RNG state.
- Process initialization.
- Execution order.
- Cached versus regenerated state.
- Historical artifact serialization.

Determine whether the frozen rerun rule estimates the
numerical variability of the comparison it is intended
to qualify.

In particular, investigate the mismatch between:

    Historical artifact versus current output

and:

    Same-process current output versus current rerun

Do not assume cross-process floating-point nondeterminism
is the cause merely because differences are small.


## B. B6 matched independent-process controls

Construct three matched comparison groups:

    H-H:
        Original WL126D implementation versus itself,
        across independent processes.

    I-I:
        Integrated WL132 implementation versus itself,
        across independent processes.

    H-I:
        Original WL126D implementation versus the
        integrated WL132 implementation.

Use identical physical inputs, seeds, precision and
environment wherever possible.

Use a compact, prospectively declared number of
independent process launches sufficient to characterize
the numerical variability.

Include the previously failing checks and a representative
set of previously passing checks.

Prefer evaluating all 152 checks if inexpensive.

Measure:

- Bitwise equality.
- Maximum absolute difference.
- Relevant relative differences.
- Numerical error distribution.
- ULP differences where meaningful.
- Systematic signed deviations.
- Functional action differences.
- Any downstream significance of the observed deviation.

Use an absolute scale alongside relative metrics for
zero-valued or near-zero entries.

If practical, isolate the suspected nondeterministic
operation through focused instrumentation.

A deterministic or higher-precision evaluation may be
used as an additional diagnostic control.

Do not modify the primary historical or integrated
execution mechanism merely to obtain bitwise equality.


## C. B6 qualification decision

Determine whether H-I discrepancies are consistent with
the native implementation's independently measured
cross-process reproducibility envelope.

A comparable magnitude alone is not sufficient.

Check for systematic differences, altered physical
invariants and meaningful downstream effects.

If the original rule is demonstrated to be inappropriate,
define a corrected qualification method.

The corrected method must:

- Follow from the actual execution contract.
- Apply symmetrically to historical and integrated arms.
- Be calibrated from control evidence, not from failed
  H-I comparisons.
- Include a justified numerical significance criterion.
- Be frozen before independent confirmatory evaluation.

Use fresh process launches for the confirmatory evaluation.

If the available controls cannot establish a meaningful
reproducibility envelope, report INCONCLUSIVE.

Do not replace the original rule with an arbitrary
relative tolerance such as 1e-6.


## D. V2 measurement-contract recovery

Determine what the original "sidecar_ztest" rule was
intended to establish.

Trace:

    Protocol specification
        -> Physical/statistical estimand
        -> Target-generation implementation
        -> Measurement implementation
        -> Verdict logic

Establish whether the missing name represents:

- A naming or wiring defect.
- A missing required measurement.
- A mathematically incorrect qualification rule.
- A valid statistic applied to inappropriate data.
- A genuine physical target-generation defect.

Do not automatically substitute the group-level z SD
for the missing "sidecar_ztest".

Recover the original intended contract first.

If the intended statistic cannot be established from
the frozen sources, report that ambiguity explicitly.


## E. V2 statistical diagnosis

Investigate the reported group-level z SD values:

    Native control: 1.88
    Integrated:     2.13

Determine, where applicable:

- The exact residual used to construct z.
- The variance estimate in its denominator.
- Whether reference and candidate estimates are
  independent.
- Whether shared samples introduce covariance.
- Whether group aggregation preserves the correct variance.
- Whether patch-local samples are correlated.
- Whether the statistic assumes an inappropriate
  distribution or effective sample count.
- Whether heavy-tailed transport invalidates a nominal
  normal approximation at the current sample budget.
- Whether estimator bias or implementation error is present.

Compare the native and integrated controls under the
same physically meaningful estimand.

Where possible, use independent repeated estimates or
an independently qualified higher-precision reference.

Distinguish:

    Actual estimator bias
    Underestimated uncertainty
    Statistical dependence
    Measurement implementation defect
    Qualification-rule defect

Do not assume the original [0.9, 1.1] interval is invalid
merely because both arms fail it.

Do not assume the integrated result is acceptable merely
because the native control also fails.

The difference between 1.88 and 2.13 must remain visible
and must be interpreted within the available uncertainty.


## F. V2 qualification correction, if justified

If the intended measurement exists and only its naming
or verdict wiring is incorrect, repair the instrumentation
and evaluate the actual intended statistic.

If the intended statistical rule is demonstrably invalid,
construct the minimum corrected qualification method.

The corrected method must:

- Preserve the original scientific purpose.
- Have an explicit physical/statistical interpretation.
- Apply to both native and integrated controls.
- Account for relevant uncertainty and dependencies.
- Be capable of detecting meaningful implementation bias.
- Be specified before fresh confirmatory evidence.
- Avoid calibration against the integrated result.

If the original scientific purpose cannot be recovered,
or its correction requires a materially different
qualification objective, stop and report the issue.

Do not invent a replacement gate merely to complete V2.

If a real estimator or target-generation defect is found,
identify affected datasets, training runs, checkpoints
and downstream conclusions.

Do not automatically restart training or repair the
transport estimator under this amendment.


# 4. EXPERIMENT & CONTROLS

Separate the investigation into two evidence phases.

Phase A — Diagnostic and qualification design:

- Inspect existing primary failures.
- Recover intended contracts.
- Characterize native numerical reproducibility.
- Investigate the statistical validity of V2.
- Determine whether corrected rules are justified.

Phase B — Independent confirmation:

- Freeze justified corrected rules.
- Use fresh independent process launches for B6.
- Use fresh statistical evidence for V2.
- Evaluate native and integrated arms symmetrically.
- Produce separate amendment verdicts.

Do not reuse the same evidence both to choose a
qualification threshold and to confirm that the integrated
candidate satisfies it.

Preserve the original primary results throughout.

Run this amendment alongside the ongoing integration
activities where resource scheduling permits.

Do not displace or unnecessarily interrupt ongoing
LR3, D01 or Amendment 3 training.


# 5. EVIDENCE & EVALUATION

For B6, report:

- Original 129/152 result.
- Exact failed-check inventory.
- H-H, I-I and H-I comparison distributions.
- Numerical variability attribution.
- Systematic differences, if any.
- Relevant downstream physical-action significance.
- Original and corrected rule, if justified.
- Independent confirmatory result.

Classify the B6 finding as one of:

    REAL_IMPLEMENTATION_REGRESSION

    NUMERICAL_REPRODUCIBILITY_LIMITATION

    INVALID_QUALIFICATION_METHOD

    INCONCLUSIVE

Multiple contributing classifications may be reported
when supported.


For V2, report:

- Original missing-measurement finding.
- Intended physical/statistical contract.
- Actual implemented measurements.
- Native and integrated control statistics.
- Variance and uncertainty qualification.
- Any estimator or measurement defects.
- Justification for any corrected rule.
- Independent confirmatory result.

Classify the V2 finding as one of:

    MEASUREMENT_WIRING_DEFECT

    INVALID_STATISTICAL_QUALIFICATION

    ESTIMATOR_OR_TARGET_DEFECT

    REAL_INTEGRATION_REGRESSION

    INCONCLUSIVE

Do not report a positive corrected verdict unless the
actual underlying contract is qualified.

If V2 reveals invalid training targets, separately
classify affected downstream evidence as:

    QUALIFIED
    CONDITIONALLY_INTERPRETABLE
    INVALID
    UNRESOLVED

Explain the basis for each classification.


# 6. STOP CONDITIONS & DO NOT

Stop the affected qualification correction when:

- Required historical artifacts cannot be authenticated.
- Historical and integrated executions cannot be matched.
- The intended V2 scientific contract cannot be recovered.
- Independent controls cannot establish meaningful
  numerical or statistical uncertainty.
- A real implementation defect requires changes outside
  this amendment's scope.
- Correction would require choosing thresholds from
  observed candidate failures.

Do NOT:

- Rewrite the original frozen protocol.
- Remove original failed checks.
- Retroactively change the original central verdict.
- Declare B6 harmless solely because differences are small.
- Declare V2 valid solely because the native control fails.
- Relax thresholds until the candidate passes.
- Change Generator, OWN, NEE or MIS behavior.
- Modify Amendment 3.
- Interrupt or restart existing training.
- Begin additional scene-level training.
- Reopen B8 without new evidence of an integration defect.
- Launch a separate architecture investigation.

A negative or unresolved qualification result is valid.


# 7. TESTING & REPRODUCIBILITY

Run focused qualification and instrumentation tests.

A full framework regression is not required because this
amendment does not authorize transport implementation
changes.

If shared runtime changes become necessary, stop and
report the required scope expansion.

Record:

- Original implementation and protocol revisions.
- Exact historical reference provenance.
- Native and integrated execution configurations.
- Independent process identifiers.
- Hardware/software environment.
- Seeds and precision.
- Diagnostic evidence.
- Corrected-rule specification, if any.
- Freeze commit and protocol hash.
- Independent confirmation commands and artifacts.

Clearly distinguish:

    Original frozen evidence
    Post-hoc diagnostic evidence
    Prospective amendment evidence


# 8. WORKLOG & LIVING DOCUMENTS

Append Amendment 4 to the existing WL132 Worklog.

Do not replace the original Stage B report or verdict.

Record:

- Original B6 and V2 failures.
- Reason for investigating qualification validity.
- Diagnostic evidence.
- Any demonstrated qualification defect.
- Justification for any corrected methodology.
- Freeze and confirmation provenance.
- Corrected qualification outcome.
- Implications for ongoing WL132 evidence.

Maintain two explicitly labelled decision records:

    ORIGINAL_FROZEN_VERDICT

    AMENDMENT_4_QUALIFICATION_VERDICT

The original frozen verdict remains NOT_SUPPORTED
under its original rules.

A corrected central verdict may be evaluated separately
after all required WL132 evidence is available.

Do not automatically declare central integration success
from successful B6/V2 qualification correction.

No canonical architecture change is authorized.


# 9. FINAL REPORT

Implementation Fact:

- Actual cause of B6 and V2 qualification failures,
  where established.
- Instrumentation or qualification changes.

Measurement:

- Original results.
- Matched numerical controls.
- Statistical controls.
- Fresh confirmatory evidence.

Observation:

- Reproducibility behavior.
- Systematic differences or physical inaccuracies.
- Actual native versus integrated discrepancies.

Interpretation:

- Genuine regression versus qualification defect.
- Validity of the original decision rules.
- Implications for training and rendering evidence.

Unresolved Question:

- Any remaining numerical or statistical uncertainty.
- Any implementation or target-generation defect
  requiring a separate owner decision.

Architecture Verdict:

Report separately:

    A4-B6:
        Numerical regression qualification.

    A4-V2:
        Statistical/physical qualification.

    A4-DOWNSTREAM:
        Validity of affected downstream evidence.

Use scoped verdicts:

    SUPPORTED
    CONDITIONALLY_SUPPORTED
    NOT_SUPPORTED
    INCONCLUSIVE
    NOT_TESTED

Reproducibility:

- Exact revisions, protocols, commands, controls
  and evidence provenance.


COMPLETION CONDITION

This amendment is complete when we can answer:

"Do the reported B6 and V2 failures establish genuine
regressions introduced by WL132, or do they arise from
invalid or incomplete qualification methodology?"

A positive corrected qualification requires independent
evidence under justified and prospectively frozen rules.

If a genuine defect is found, preserve the negative result
and identify its exact implications.

If the available evidence is insufficient, report
INCONCLUSIVE rather than inventing a passing rule.

Preserve the original WL132 verdict.

Continue the authorized WL132 integration and Amendment 3
activities under their existing contracts.

No additional architecture, training or successor batch
is authorized.
