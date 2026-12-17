# WL137 — Amendment 1
# Functional Capacity Prequalification and Memory Feasibility

This amendment supplements the existing WL137 brief.
It does not replace the original batch.

DIRECTION

Continue WL137 as the integration of the existing CoFLO architecture,
as developed through WL126D, WL128, WL130, WL130A and WL130B,
into a scene-level framework.

WL130B is the current development baseline of CoFLO itself.
It is not a separate architecture or an external reference architecture
to be integrated into another framework.

Preserve the architecture hierarchy, central research intent,
integration scope and evaluation objectives of the original WL137 brief.

PURPOSE

WL136 established that the caustic distortion observed in WL132
cannot be attributed solely to imperfect learned receiver action.

Both incident representation and outgoing spatial capacity contribute
to the observed failure. Substantial spatial error remains even when
optimal outgoing coefficients are supplied directly.

Restoring the richer WL126D functional representation is therefore
necessary to recover information discarded by WL132, but is not
sufficient evidence that all observed spatial fidelity problems
will be resolved.

This amendment prevents substantial training expenditure on a
representation that may already have a demonstrable capacity limit.

It also addresses memory feasibility without sacrificing functional
information or reopening the execution optimization track.

CENTRAL INTENT

Can the existing CoFLO architecture preserve concentrated spatial
and directional transport information throughout its compositional
dataflow, with sufficient representation capacity and feasible
memory requirements for scene-level integration?

Distinguish representation limitations from learned approximation
errors, coupling limitations, and execution/storage limitations.


1. CURRENT STATE & SOURCES

Read the original WL137 brief and its referenced architecture documents.

Additionally, use:

- WL126C/D functional encoding and learned operator results.
- WL130, WL130A and WL130B development contracts and evidence.
- WL132 historical integration results and architecture.
- WL136 Functional Receiver Fidelity & Information Loss Attribution,
  including its post hoc ROI-only capacity stress test.

Relevant WL136 findings include:

- Native incident encoding loses spatial and within-bin directional
  information.
- Optimal coefficients in the existing WL132 outgoing spatial basis
  retain substantial error.
- Authentic learned receiver error cannot be attributed exclusively
  to learning or supervision.
- The final evaluator itself was not established as defective.
- Spatial error exists both inside patches and near patch boundaries.

In particular, do not overlook that WL126D retains a 3x3 outgoing
spatial basis despite its richer incident representation and
outgoing angular representation.

Whether the WL126D representation exhibits the same limitation
under WL137 conditions remains an experimental question.


2. SCOPE & INVARIANTS

Preserve:

- CoFLO as developed through WL130B as the central architecture.
- Previously demonstrated functional transport fidelity.
- Spatial and directional endpoint semantics.
- Medium-aware optical state and internal transport composition.
- Learned intrinsic response ownership.
- Separation of learned parameters from scene-dependent transport state.
- Existing LOW/HIGH and path ownership contracts, subject to
  the explicit integration requirements of the original brief.
- Historical implementations, checkpoints, protocols and evaluation results.
- The independent ownership of Patch Partitioning and Geometric
  Relation Construction by their respective research track.

Change ONLY:

- Add a focused representation-capacity qualification before
  substantial learned integration training.
- Permit evidence-driven, bounded refinement of the functional
  representation within the existing CoFLO architecture.
- Add memory-feasibility measurement before expensive scene-scale
  execution and training.

Do NOT tune:

- Reference definitions or path-family coverage to make the
  candidate appear more accurate.
- Historical evaluation criteria after observing results.
- Representation dimensions solely to reduce memory or runtime cost.
- Patch sizes or geometry-specific settings to hide limitations
  of the functional representation.


3. TASK & AGENT DISCRETION

A. Pre-training Functional Capacity Qualification

Before commencing substantial WL137 training, qualify the actual
functional representation selected for the integrated candidate.

Use the relevant same-hit dataflow and oracle methodology established
in WL136, adapted to the actual CoFLO candidate rather than assuming
that WL132's measured limits transfer unchanged.

Distinguish:

1. Incident field encoding and reconstruction.
2. Physical response applied to the encoded incident field.
3. Best achievable output within the candidate function space.
4. Output transferred to the next receiver through qualified coupling.
5. Final camera evaluation.

Include concentrated spatial transport from the existing
sphere/lens or equivalent established CoFLO workloads.

Where directional information is being evaluated, include an
appropriate direction-sensitive response witness.

A Lambertian receiver alone cannot establish the utility of
within-bin angular information.

Use an oracle or independently fitted coefficients to establish
the practical representation capacity before learned approximation
is introduced.

The oracle is a diagnostic control, not an alternative production
transport mechanism.

B. Evidence-driven Representation Refinement

The objective is to preserve and develop CoFLO, not to freeze every
historical tensor dimension indefinitely.

Distinguish between:

Architecture invariants:
- Functional incident and outgoing field semantics.
- Composable learned response.
- Spatial and directional information preservation.
- Medium-aware optical transport.
- Geometry-dependent coupling.
- Reusable learned intrinsic response parameters.

Implementation choices:
- Basis parameterization.
- Spatial and angular basis capacity.
- Internal storage layout.
- Exact evaluation and materialization strategy.

If the existing representation exhibits a significant capacity limit,
a bounded refinement within the same representation class may be
investigated as part of WL137.

Any refinement must:

- Address an experimentally identified limitation.
- Preserve the existing functional information.
- Remain composable at intermediate transport stages.
- Be applicable without geometry-specific assumptions.
- Have its rationale and comparison protocol recorded before
  primary evaluation.
- Include its memory implications.

Do not initiate open-ended basis or resolution sweeps.

If resolving the limitation requires a fundamentally different
representation class, new architectural decomposition, or a
substantial expansion of the original WL137 scope, report the
evidence and obtain an owner decision before proceeding.

C. Memory Feasibility

Before substantial training or large-scene execution, establish
the actual memory requirements of the candidate dataflow.

Account separately for:

- Incident functional state.
- Outgoing functional state.
- Previous/current composition states.
- Learned operator parameters.
- Operator intermediate tensors.
- Relation and coupling data.
- Optical atom and internal transport buffers.
- Training activations, gradients and optimizer state.
- Temporary allocations and allocator overhead.

Distinguish theoretical logical state size from actual measured
peak allocated, reserved and process-level memory.

Measure representative evaluation and training operations
where feasible, rather than relying exclusively on extrapolation
from synthetic tensor dimensions.

The Agent may implement semantically equivalent storage and
execution strategies, including:

- Avoiding unnecessary dense materialization.
- Chunked evaluation.
- Streaming accumulation.
- Exact sparse storage where applicable.
- Releasing intermediate states after their final use.
- Other mathematically equivalent execution organization.

Such changes must preserve the computational semantics of the
candidate.

In particular, do not assume that independently applying an
operator to partial incident fields and summing their responses
is equivalent to applying it to the complete incident field.

Establish the relevant linearity or accumulation semantics first.

This task concerns integration feasibility, not a new runtime
optimization campaign.


4. EXPERIMENT & CONTROLS

Use matched transport support and controlled interventions.

Where applicable, compare:

A. Fine physical reference.

B. Existing CoFLO representation with oracle/physical response.

C. Best achievable outgoing representation under the candidate basis.

D. The integrated learned CoFLO response.

E. A bounded capacity refinement, only if justified by observed
   representation limitations.

Use the same relevant patch correspondence, geometric endpoints,
incident transport samples, path-family support and radiometric
conventions.

Qualify geometric coupling independently where necessary.

Do not attribute missing relation support to representation
capacity or learned response error.

Evaluate concentrated transport both as a terminal observation
and as an intermediate field that must be transported to another
response operator.

A fine terminal camera readout is not evidence that the intermediate
functional representation preserves the same information.

Freeze comparison definitions and interpretation criteria before
primary evidence collection.

Retain historical WL130B metrics under their original estimands.
Do not directly compare incompatible metrics or path support
without qualification.


5. EVIDENCE & EVALUATION

Produce evidence sufficient to separate:

- Incident representation error.
- Outgoing representation capacity error.
- Learned operator approximation error.
- Coupling-induced error.
- Repeated composition error.
- Terminal evaluation error.

For concentrated transport, include relevant linear HDR
measurements and visualizations of:

- Spatial field shape.
- Regional energy.
- Peak intensity.
- Centroid and footprint extent.
- Patch boundaries and cross-boundary artifacts.
- Directional response where applicable.

Compare representation errors against independently measured
reference uncertainty.

Provide memory measurements for the actual candidate,
including any bounded refinement.

Do not declare sufficient capacity merely because the candidate
outperforms WL132 or historical scalar ECRO.

The relevant reference is the fidelity already demonstrated by
CoFLO and the physical transport reference under matched support.

Preserve the original WL137 final quantitative and qualitative
review requirements.


6. STOP CONDITIONS & DO NOT

The original WL137 scope and stop conditions remain in effect.

Additional conditions:

- If oracle-level capacity is demonstrably insufficient, do not
  commence substantial training of that affected representation
  solely in the hope that learning will remove its structural limit.

- If exact memory organization is insufficient for a proposed scene
  scale, report the limitation rather than silently reducing
  representation capacity.

- If a proposed correction requires a new architecture or violates
  established ownership boundaries, obtain an owner decision.

These conditions apply to the affected experimental arm.

They do not require stopping independent, meaningful integration
work, historical regression checks, interface qualification or
other unaffected experiments.

Do not:

- Revert to model86 or WL132 as the governing architecture.
- Introduce an unapproved scalar, low-rank or lossy bottleneck.
- Substitute explicit physical transport for the required learned
  CoFLO response in the integrated production candidate.
- Hide intermediate information loss through terminal readout,
  reconstruction or denoising.
- Introduce sphere-, lens-, planar- or other shape-specific
  workarounds as general CoFLO mechanisms.
- Redesign Patch Partitioning or Geometric Relation Construction.
- Resume the WL133–135B execution optimization track.
- Expand to BMW27 Glass or another downstream architecture batch
  without the original scope authorization.


7. TESTING & REPRODUCIBILITY

Use focused tests for:

- Functional state semantics.
- Encoding and decoding consistency.
- Response and coupling composition.
- Radiometric and energy accounting.
- Equivalence of any memory-oriented execution changes.
- Frozen learned parameter identity during supported scene edits.

Preserve and reproduce the relevant historical fidelity witnesses.

Commit and record the candidate implementation and prospective
evaluation protocol before primary evidence collection.

Record exact revisions, environment, hardware, seeds, scene
identities and output provenance.

Keep diagnostic oracle results separate from authentic learned
candidate results.

Do not push.


8. WORKLOG & LIVING DOCUMENTS

Append this amendment to the WL137 record.

Preserve the original brief and all historical records.

Document:

- Candidate representation and its actual function space.
- Oracle capacity findings.
- Any bounded representation refinement and its justification.
- Measured memory requirements by component.
- Any affected training arm that was deferred and the reason.
- Unresolved limitations at the completion of WL137.

If this amendment arrives after work has begun, preserve all
already-observed evidence and record the amendment timing.

Do not retroactively redefine previously frozen experiments.

Update relevant living documents only to reflect established
architecture decisions and verified findings, not speculative
successor designs.


9. FINAL REPORT

Retain the original WL137 reporting requirements.

Additionally, report these findings separately:

IMPLEMENTATION FACT
- What representation and operator structure the integrated
  candidate actually uses.

REPRESENTATION CAPACITY
- What transport information can be expressed before learning.
- Where measurable spatial or directional information is lost.

LEARNED RESPONSE
- What discrepancy remains between representable and learned behavior.

COMPOSITIONAL FIDELITY
- Whether intermediate transport retains the required information
  across subsequent response operators.

MEMORY FEASIBILITY
- Measured evaluation and training memory.
- Costs attributable to logical state versus execution materialization.
- Whether feasible execution preserves the functional contract.

ARCHITECTURE VERDICT
- Whether the evidence supports the integrated CoFLO candidate
  under the tested conditions.
- Which limitations remain unresolved.

Clearly distinguish actual measurements, observations,
interpretations and extrapolations.


COMPLETION CONDITION

The original WL137 completion condition remains in effect.

This amendment additionally requires sufficient evidence to answer:

"Does the integrated CoFLO candidate possess the representation
capacity and compositional information preservation needed to
retain the fidelity established during its development through
WL130B, and can that candidate be executed and trained within
feasible memory requirements without weakening its architecture?"

An identified capacity limitation or unresolved memory constraint
is a valid negative result when supported by controlled evidence.

Do not treat successful completion of training, successful rendering,
or historical scalar improvement alone as successful integration.