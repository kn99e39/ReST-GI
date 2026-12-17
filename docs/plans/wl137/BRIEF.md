# WL137 — WL130B-Centered CoFLO Framework Integration

DIRECTION

Perform framework integration around the CoFLO transport
architecture established through WL130, WL130A, and WL130B.

The architectural starting point is WL130B-era CoFLO.

WL132 is a historical integration candidate, NOT the architectural
starting point of this batch.

The task is to integrate additional capabilities into CoFLO,
rather than reshape CoFLO around historical implementation assets.

In particular, do not interpret this task as:

- Extending model86 with another functional head.
- Reconstructing WL132 with larger spatial or angular grids.
- Replacing the existing CoFLO architecture with WL126D.
- Designing a new scene-wide generator before establishing
  whether the existing response operators can be composed.

Reuse previous research assets according to their compatibility
with the WL130B-centered architecture.


PURPOSE

WL125–126D investigated functional transport representations
to overcome the information loss of scalar ECRO.

WL130 extended this research into medium-aware composable
transport and established response-specific representations
for optical transport.

WL130A extended the framework to camera-visible optical
appearance and RGB transport.

WL130B demonstrated substantial recovery of transport
information that historical representations had lost.

WL132 subsequently constructed an integration candidate
around the historical native ECRO generator, model86.

Although WL132 established useful scene-level infrastructure,
training results, and integration evidence, its reduced functional
representation did not preserve the complete transport
capabilities established by the preceding research.

WL136 identified substantial incident-encoding and outgoing
representation limitations in that integration candidate.

The latest implementation assessment suggests that the existing
functional sender operators and WL130A/B optical mechanisms
may already provide compatible interfaces for a WL130B-centered
integration without requiring model86.

This remains an implementation-based hypothesis, not an
executed or validated result.

WL137 must establish whether this integration is viable while
preserving the previously achieved fidelity and avoiding another
architecture regression.

The purpose is not to improve the WL132 candidate incrementally.
The purpose is to perform the originally intended integration
with the correct architectural foundation.


CENTRAL INTENT

Can WL130B-centered CoFLO support scene-level learned
light transport by composing existing and appropriately
generalized local response operators, while preserving its
established information-preservation capabilities?

The high-level abstraction is:

    b_i = S_i[e_i]

    e_i = e_src_i + sum_j C_G_ij[b_j]

where:

- e_i is the incident transport state of a response domain.
- b_i is its outgoing transport state.
- S_i is its local response operator.
- C_G_ij is geometry-dependent transport coupling.
- e_src_i is externally supplied source transport.

This notation describes the intended architectural relationship.
It does not prescribe a particular iteration scheme, tensor
layout, neural network, or numerical implementation.

Different response domains may use different representations.

The requirement is compatible transport semantics and
information-preserving composition, not a uniform representation
or a single generator architecture.

The resulting framework must distinguish:

- Local learned response.
- Geometry-dependent transport.
- Medium-internal transport.
- Source injection.
- Subsequent transport composition.
- Terminal camera evaluation.
- Optional higher-order approximation.

The implementation must demonstrate that these mechanisms
work together without sacrificing the previously established
transport capabilities.


1. CURRENT STATE & SOURCES

Review the relevant canonical architecture documents, plans,
worklogs, and implementation assets.

Primary architectural sources:

- WL130: medium-aware composable H2 transport.
- WL130A: camera-visible optical appearance and RGB transport.
- WL130B: historical transport information-loss regression.

Supporting research sources:

- WL125–126D: functional source encoding, outgoing
  representation, and learned response operators.
- WL131: representation-independent geometry coupling
  contracts and relation lifecycle findings.
- WL132: scene-level infrastructure, training, optical
  integration, and the author's assessment.
- WL136: causal attribution of incident-encoding and
  representation-capacity limitations.

Relevant implementation assets:

- Existing functional sender operators.
- Existing functional encoding and evaluation mechanisms.
- WL130 optical response and internal transport.
- WL130A camera transport and RGB evaluation.
- WL132 scene loading, lifecycle, training infrastructure,
  coordinate handling, and path accounting where reusable.
- Applicable exact execution and memory-management mechanisms
  from WL133–135B.

The owner has explicitly selected WL130B-centered CoFLO
as the architectural backbone.

Do not reinterpret this decision as a request to preserve
model86 or the WL132 representation.

The latest implementation assessment reported:

- Existing functional senders may consume re-encoded transport
  and produce outgoing transport for subsequent composition.
- The historical terminal receiver may remain a regression
  witness rather than a mandatory composable operator.
- Optical entry may consume functional outgoing queries.
- Optical exit transport provides position, direction, and
  energy information suitable for functional encoding.
- Existing geometry coupling provides endpoint information
  needed for opaque-to-opaque transport.
- WL132 scene infrastructure may be reused independently
  of its reduced H2 representation.
- Scene-level material conditioning and memory requirements
  remain unresolved.
- Existing optical-domain support remains limited.

Treat these as hypotheses to verify.

Do not assume that matching input/output fields establishes
equivalent transport semantics, sufficient representation
capacity, or valid repeated operator composition.

Preserve the distinction between:

- Canonical architecture.
- Experimental architecture candidates.
- Historical evidence.
- Reusable implementation assets.

The WL132 central NOT_SUPPORTED label must not be treated as
proof that every component of WL132 failed.

Read its author's assessment and preserve its positive and
negative findings independently of that aggregate verdict.


2. SCOPE & INVARIANTS

Preserve:

A. Research invariants

- Previously demonstrated transport information preservation.
- Existing qualified optical fidelity.
- Composable local response and geometry-dependent coupling.
- Frozen learned response parameters under supported scene edits.
- Learned transport as a central component of the framework.
- Physically meaningful path ownership and transport accounting.

B. Architectural foundation

- WL130B-centered CoFLO transport semantics.
- WL130 medium-aware boundary response and internal transport.
- WL130A camera-visible optical transport and RGB capabilities.
- Existing information-rich optical transport states.
- Existing qualified opaque functional representation contracts
  wherever those operators are reused.

C. Historical evidence

- Historical implementations, checkpoints, and worklogs.
- WL130A/B fidelity witnesses.
- WL126D functional response witnesses.
- WL132 and WL136 negative representation findings.
- Existing limitations and unqualified cases.

The following priority hierarchy is mandatory:

    1. Research invariants and achieved transport capabilities.
    2. WL130B-centered CoFLO architecture.
    3. Compatible response and coupling contracts.
    4. Scene infrastructure and training implementation.
    5. Memory and execution organization.
    6. Optional downstream consumers.

Lower-priority implementation assets must adapt to higher-
priority architectural contracts.

Do not reduce a higher-priority contract merely to retain
compatibility with a lower-priority implementation asset.

Change ONLY:

- Interfaces and adapters needed for composable transport.
- Scene-level invocation and lifecycle of existing operators.
- Source encoding required for the selected light types.
- Necessary material conditioning and response generalization.
- Training integration needed to establish actual learned
  response behavior.
- Scene infrastructure required for the integration.
- Representation-preserving memory organization.
- Path accounting and evaluation integration.

The agent may select the implementation details necessary
to satisfy these requirements.

Existing functional sender implementations are reusable
candidates, not immutable architectural foundations.

Their extension is permitted when it preserves the intended
transport semantics and previously demonstrated capabilities.

Do NOT tune:

- Spatial or angular resolution merely to compensate for
  observed integration failures.
- Representation capacity to accommodate model86.
- New rank restrictions or lossy factorizations to fit memory.
- Existing optical response parameters to conceal interface
  or representation errors.
- Evaluation thresholds after observing candidate results.
- Exposure, tone mapping, or reconstruction to conceal
  transport errors.
- Geometry relation budgets to hide representation failures.

A representation-class change, new lossy compression scheme,
substantial reduction of an existing response contract, or
replacement of learned HIGH transport with explicit physical
transport requires a separate owner decision.

Do not silently perform such changes during integration.


3. TASK & AGENT DISCRETION

A. Establish the integration architecture

Before implementation, document the intended transport
architecture at the mathematical and semantic level.

Describe:

- Incident transport representation.
- Outgoing transport representation.
- Local opaque response.
- Medium-aware optical response.
- Internal optical transport.
- Geometry-dependent coupling.
- Source injection.
- Camera evaluation.
- Higher-order transport treatment.

For each relevant interface establish:

- Domain and codomain.
- Physical quantity and integration measure.
- Position and direction conventions.
- Coordinate-frame and medium/side identity.
- Normalization and energy conventions.
- Information required by subsequent consumers.
- Whether the output supports subsequent composition or only
  terminal evaluation.

Explicitly identify:

- Which mechanisms are inherited from WL130–130B.
- Which mechanisms are reused from earlier functional research.
- Which WL132 assets are reusable infrastructure.
- Which historical implementation dependencies are unnecessary.
- Which changes are required and why they do not violate
  the architectural foundation.

This is a required design artifact, not a request for an
exhaustive code-level report to the owner.

The agent is responsible for implementation inspection and
verification.


B. Establish the WL130B-centered framework

Use the existing mixed opaque/dielectric room as the primary
integration environment.

Preserve the established optical response, internal transport,
and camera evaluation mechanisms.

Reuse compatible WL132 infrastructure where useful.

Adapt source encoding to the required light types, including
the area-light configuration of the mixed scene.

Retain the qualified physical controls.

Do not use the reduced WL132 H2 state as the central
transport representation.

Do not require model86.

Q/P may remain a historical or optional higher-order
approximation asset, but it is not required for WL137.

Establish the explicit composition of the local response
operators before considering a learned global-tail approximation.

Declare the transport depth and path ownership used by the
integration experiments.

Preserve the established LOW/HIGH semantics where applicable.

If a finite-order composition experiment does not cover the
complete historical HIGH target, label its scope accurately.

Do not claim complete higher-order GI support from a
finite-order composition witness.


C. Integrate the opaque functional response

Evaluate the existing functional sender as a candidate local
response operator that receives incident transport and produces
an outgoing transport state.

Determine whether it can be reused directly or requires
scene-level generalization.

The agent may select a suitable operator organization,
including shared material-conditioned responses or separate
material response operators.

Do not require one independent neural network per patch
unless its necessity is established.

Do not require a new scene-wide generator merely to reproduce
the historical native ECRO organization.

Verify that the response can consume incident transport
originating from:

- External light sources.
- Another opaque response.
- Optical exit transport.

Verify that its outgoing state is usable by:

- Another opaque response.
- Optical entry transport.
- Camera evaluation.

The historical terminal receiver may remain a regression
witness.

Do not require its terminal output to become the composable
outgoing state.

Establish the relevant response properties, including:

- Superposition behavior.
- Energy behavior.
- Dependence on incident spatial and angular distribution.
- Material dependence.
- Behavior under repeated application.

If the operator is linear by construction, verify the relevant
linearity contract through encoding, response, and evaluation.

If it is not linear, characterize the consequences for
transport composition, accumulation, and memory streaming.

Perform the actual training required for the integrated
learned opaque response.

Do not stop after demonstrating that tensor dimensions or
function signatures are compatible.


D. Establish actual transport composition

Integrate and verify the following interfaces:

- Opaque -> opaque.
- Opaque -> dielectric.
- Dielectric -> opaque.
- Opaque transport -> camera.
- Dielectric transport -> camera.

Demonstrate repeated transport composition, including:

- Opaque -> opaque -> opaque.
- Opaque -> dielectric -> opaque.
- Dielectric -> opaque -> opaque.

Use physically meaningful scenes and path families.

Additional mixed sequences may be included when supported
by the existing optical domain and useful for attribution.

Do not introduce unsupported general optical geometry solely
to create additional path sequences.

At least one experiment must demonstrate that an outgoing
state produced by a learned response is consumed by a
subsequent learned response.

At least one experiment must demonstrate that concentrated
optical transport remains useful after an additional opaque
transport composition.

A successful terminal camera readout is not sufficient
evidence of composable outgoing transport.

Use the established geometry coupling interface and available
qualified backends.

The Geometry Relation and Patch Partition tracks remain under
their existing ownership.

Do not redesign their mechanisms within this batch.

If native coupling is insufficient for an otherwise valid
functional response, use an appropriate dense or qualified
reference coupling as a diagnostic control.

Do not conflate dense-control viability with production
relation-backend viability.


E. Preserve optical fidelity through integration

Reproduce the relevant WL130A/B fidelity witnesses before
evaluating the integrated candidate.

The historical fidelity anchor must remain available without
candidate-specific modifications.

Use the established optical transport states and camera
evaluation mechanisms where applicable.

In particular, distinguish:

    Optical transport
        -> Opaque response
        -> Terminal camera evaluation

from:

    Optical transport
        -> Opaque response
        -> Outgoing transport state
        -> Subsequent response
        -> Camera evaluation

The first sequence measures direct appearance preservation.

The second sequence measures composable transport fidelity.

Do not treat these as equivalent.

A finer camera evaluation grid does not recover information
already removed from an intermediate representation.

If the historical fine-grid readout directly consumes a
higher-information optical state, preserve that capability.

However:

- Explicitly identify which state the readout consumes.
- Identify whether the same information is available to
  subsequent transport.
- Do not use a terminal-only high-fidelity path to conceal
  degradation in the composable learned state.
- Do not count physical terminal readout as evidence of
  learned opaque response accuracy.

Investigate the optical-to-opaque interface using the actual
position, direction, and energy information of optical exit
transport.

The existing functional encoder is a candidate adapter,
not an automatically qualified information-preserving mapping.

If it introduces substantial information loss, establish
where the loss occurs and whether it is attributable to:

- Encoding.
- Response capacity.
- Training support.
- Outgoing representation.
- Geometry coupling.
- Readout.

Use WL136 findings as prior evidence.

Do not repeat WL136's entire diagnostic campaign unnecessarily.

Do not respond to a representation failure by automatically
increasing the grid resolution.


F. Establish memory-aware integration

Memory feasibility is part of the integration design.

Representation capacity and physical memory allocation must
be treated as separate concerns.

Before selecting the execution organization, estimate the
logical and physical memory requirements of:

- Incident transport states.
- Outgoing transport states.
- Learned response parameters.
- Material and local descriptors.
- Geometry coupling records.
- Optical transport states.
- Temporary composition buffers.
- Persistent reusable states.
- Training activations, gradients, and optimizer states.

Distinguish:

- Logical representation size.
- Actually materialized storage.
- Persistent resident memory.
- Transient peak memory.
- Training-only memory.
- Host and device memory.

Identify the scaling behavior with respect to:

- Number of patches.
- Number of materials.
- Representation dimensions.
- Number of coupling records.
- Optical transport workload.
- Composition depth.
- Training batch size.

Do not assume that every logical coefficient must be
materialized simultaneously.

The following representation-preserving approaches are
permitted where applicable:

- Shared response operators.
- Exact factorized evaluation.
- On-demand functional evaluation.
- Selective materialization.
- Chunked or streamed transport processing.
- Reuse of invariant intermediate computations.
- Explicit state lifetime management.
- Bounded temporary buffers.
- Training microbatching or equivalent execution organization.

These are permitted implementation choices, not a mandatory
list of optimization tasks.

The agent may choose a suitable combination based on actual
memory accounting.

Exact factorization means an equivalent evaluation of the
existing function.

It does not mean imposing a new low-rank approximation.

Streaming and chunking must respect the mathematical
properties of the affected operator.

In particular, do not assume that independently evaluating
chunks and summing their outputs is equivalent for a
nonlinear response.

Preserve transport accumulation semantics and required
numerical precision.

Any representation-preserving reorganization must be checked
against an appropriate unoptimized reference on a manageable
workload.

Where floating-point accumulation order changes, distinguish
numerical differences from semantic or representational changes.

Distinguish reusable state from transient state.

Do not discard information required for frozen-weight
dynamic reuse merely to reduce resident memory.

Measure actual peak memory during both training and
transport evaluation.

No arbitrary memory budget is imposed by this brief.

Use the available hardware responsibly.

If the intended workload cannot fit after reasonable
representation-preserving organization:

1. Identify the actual dominant memory allocation.
2. Establish its scaling behavior.
3. Determine whether the limitation is inherent to the
   representation or caused by implementation materialization.
4. Complete feasible independent integration evidence.
5. Report the unresolved limitation for an owner decision.

Do not silently reduce representation capacity.

This is a memory-aware integration task, not a general
runtime optimization campaign.


G. Establish scene-level generalization

The primary integration target is the existing mixed
opaque/dielectric room.

The batch must also establish that the architecture is not
specific to one optical fixture or one opaque material.

Use the historical sphere and lens witnesses where applicable.

Include an opaque interreflection witness suitable for
isolating repeated learned response behavior.

Use existing scenes wherever they provide the required
evidence.

Do not introduce geometry-specific shortcuts.

After establishing the core integration, extend the candidate
to LR3 if the existing response contract can support its
material diversity and scene scale.

Necessary material conditioning and scene-level training
integration are within scope.

Perform actual LR3 training and rendering if feasible
without violating the established representation contracts.

If LR3 requires a substantially different representation
class, a new response architecture, or an unresolved
incompatible material contract, do not invent a new
architecture merely to finish the scene.

Report the precise limitation.

BMW27 Glass is not a mandatory target of WL137.

General mesh optical-domain support is outside this batch.

Do not initiate BMW27 training as an unapproved successor
to the integration experiments.


H. Verify frozen-weight dynamic reuse

Evaluate representative supported edits using the integrated
framework.

Include:

- A light-source edit.
- A supported rigid geometry edit affecting optical transport.
- A supported rigid geometry edit affecting opaque coupling,
  where the selected scene permits it.

Verify that learned response parameters remain frozen.

Distinguish:

- Recomputed source state.
- Updated geometry coupling.
- Recomputed transport state.
- Reused learned response.
- Reused invariant state.

Use an updated-versus-stale comparison and a suitable
reference for the edited scene.

A full rebuild with frozen learned parameters is acceptable
as an initial architecture-level reuse witness.

Do not claim selective recomputation unless it is actually
implemented and measured.

Do not take ownership of the independent selective relation
or local-space patch partition research.


4. EXPERIMENT & CONTROLS

The primary hypothesis is:

A WL130B-centered CoFLO framework can compose learned opaque
responses and medium-aware optical responses at scene level
without sacrificing previously demonstrated transport fidelity.

The primary comparison hierarchy is:

A. WL130A/B historical fidelity anchors.

B. Qualified physical controls with corresponding path
   support and evaluation semantics.

C. Existing functional response regression witnesses.

D. WL137 integrated candidate.

E. WL132 and WL136 historical negative baselines where the
   comparison is meaningful.

Do not use scalar ECRO improvement as the primary success
criterion.

Separate the following questions:

- Does the transport interface preserve its intended quantity?
- Does the learned response produce an accurate outgoing state?
- Does repeated composition preserve useful transport?
- Does camera evaluation preserve historical appearance?
- Does geometry coupling adequately sample the representation?
- Is the integrated framework practical at the tested scale?

Use physical substitution controls where useful to isolate:

- Source encoding.
- Opaque response.
- Optical response.
- Coupling.
- Outgoing-state representation.
- Terminal evaluation.

Keep path support, geometry, light configuration, coordinate
conventions, exposure, and evaluation definitions consistent
within each controlled comparison.

Where historical and integrated arms have different path
coverage, explicitly account for the difference.

Do not interpret unmatched whole-frame errors as isolated
causal attribution.

Use independent evaluation samples where needed to distinguish
Monte Carlo noise from systematic error.

Declare evaluation metrics, tolerances, training protocol,
and confirmatory comparisons before the final evidence run.

Use existing qualified historical contracts where applicable.

Do not introduce arbitrary acceptance thresholds merely
because a historical metric is inconvenient.

If a historical witness cannot be reproduced under the
available environment, report its qualification status
separately from candidate performance.

Fidelity must be evaluated throughout the integration.

However, do not impose intermediate fidelity thresholds
as automatic global progression gates.

A valid negative result should not prevent independent
experiments that remain interpretable.

Stop or isolate an affected mechanism when its implementation,
reference, or evaluation contract is invalid.


5. EVIDENCE & EVALUATION

Provide evidence at the following levels.

A. Semantic correctness

Focused tests for:

- Coordinate and direction conventions.
- Source and incident encoding.
- Transport quantity and normalization.
- Energy accounting.
- Medium and side identity.
- Response input/output contracts.
- Repeated composition.
- Path ownership.
- Frozen-parameter behavior.
- Representation-preserving memory reorganization.

Synthetic correctness is necessary but is not sufficient
evidence of architecture viability.


B. Actual learned response behavior

Report:

- Training configuration and target semantics.
- Training convergence and stability.
- Independent validation.
- Response to externally supplied incident transport.
- Response to transport generated by another learned operator.
- Error behavior under repeated composition.
- Material coverage and generalization limits.

Do not infer response quality from successful training
completion alone.


C. Historical fidelity preservation

For relevant WL130A/B witnesses, report:

- Linear HDR transport error.
- Spatial distribution and shape fidelity.
- Energy and peak behavior.
- Relevant chromatic behavior.
- Structured artifacts.
- Camera-visible optical appearance.
- Reference sampling uncertainty.
- Path coverage and unmatched contributions.

Use historical metrics where their semantics remain valid.

Include qualitative figures at consistent exposure and
tone mapping.

Do not rely on full-frame average error alone.

In particular, inspect concentrated transport regions and
the caustic shape that exposed the WL132 limitation.


D. Composable transport fidelity

Report separate results for:

- Terminal appearance.
- Outgoing transport state.
- Subsequent opaque response.
- Mixed opaque/optical composition.
- Additional transport after an initial learned response.

Use matched physical references or qualified controls.

Identify whether any preserved terminal appearance depends
on a separate high-information state unavailable to the
composable outgoing representation.

If so, report the distinction explicitly.

A visually correct terminal image does not establish
information-preserving intermediate transport.


E. Scene-level evidence

Provide actual rendered results for:

- The primary mixed opaque/dielectric room.
- Relevant historical optical fidelity witnesses.
- An opaque repeated-composition witness.
- LR3, if the scene-level material and memory contracts
  permit valid execution.

Include both quantitative and qualitative evidence.

If LR3 is not completed, distinguish:

- Missing implementation.
- Unsupported material response.
- Training failure.
- Memory limitation.
- Representation limitation.
- Insufficient geometry coupling.
- Invalid evaluation.

Do not use a single simple scene to claim unrestricted
scene-level generalization.


F. Dynamic reuse

Report:

- Updated versus stale results.
- Comparison against the edited-scene reference.
- Parameter identity before and after edits.
- State invalidation and recomputation.
- Actual reuse scope.

Do not equate frozen parameters with complete selective
state reuse.


G. Memory and economics

Report:

- Logical representation size.
- Actual resident memory.
- Peak training memory.
- Peak transport-evaluation memory.
- Major allocation categories.
- Temporary and persistent storage.
- Material and patch scaling.
- Optical transport workload scaling.
- Effects of representation-preserving memory organization.

Measure relevant execution costs to establish the integrated
baseline.

Include major stage timings where available.

Do not make real-time performance an acceptance requirement
for this integration batch.

Do not initiate a separate optimization campaign.

A slow but valid integration and a fast but information-
losing integration must not receive equivalent conclusions.


6. STOP CONDITIONS & DO NOT

Stop the affected integration path and report an architectural
blocker if proceeding would require:

- Replacing the WL130B-centered architecture with model86
  or another historical generator-centered design.
- Removing previously required incident information.
- Reducing spatial or angular representation capacity.
- Introducing a new restrictive rank or lossy compression.
- Replacing the learned transport mechanism with explicit
  physical transport as the primary solution.
- A substantially different representation class.
- Unsupported general optical geometry.
- Redesign of the Geometry Relation or Patch Partition tracks.
- Modification of the completed reconstruction track.

A blocker affecting one mechanism does not automatically
invalidate independent experiments.

Continue feasible independent work where the evidence
remains interpretable.

Do not:

- Modify historical checkpoints or worklogs.
- Conceal information loss through terminal readout.
- Conceal learned response error through physical substitution.
- Use scene-specific or geometry-specific shortcuts.
- Tune thresholds after observing results.
- Claim composability from interface compatibility.
- Claim generalization from a single fixture.
- Claim selective reuse from full rebuilds.
- Claim architecture viability from synthetic tests alone.
- Adopt Q/P automatically.
- Reopen Reconstruction or Denoising development.
- Start general runtime optimization.
- Begin an unapproved successor architecture.

If a substantially different architecture appears necessary,
describe the reason and supporting evidence.

Do not implement that architecture without an owner decision.


7. TESTING & REPRODUCIBILITY

Preserve the historical baselines.

Use a separate experimental implementation path where needed
to avoid modifying historical mechanisms.

Before confirmatory evidence runs, freeze:

- The integration contract.
- Candidate implementation.
- Training protocol.
- Evaluation protocol.
- Relevant controls.
- Acceptance and interpretation criteria.

Commit the relevant implementation and protocol.

Record:

- Exact commit hashes.
- Environment and hardware.
- Seeds.
- Scene configurations.
- Training configurations.
- Checkpoint provenance.
- Representation configuration.
- Transport depth and path support.
- Coupling backend and sampling configuration.
- Evaluation sample counts.
- Memory measurement methodology.
- Output provenance.

Run focused tests after meaningful implementation units.

Run the regression tests necessary to establish preservation
of the affected historical transport contracts.

A broad regression is required where shared production
contracts are modified or major integration closure warrants it.

Do not run unrelated exhaustive regression suites merely
to increase the reported test count.

If an implementation defect invalidates evidence, correct it
within the approved architecture, document the defect, and
repeat the affected evaluation.

Do not retrospectively modify the frozen criteria.

Preserve negative and superseded experimental results.


8. WORKLOG & LIVING DOCUMENTS

Create an append-only WL137 worklog.

Document:

- The WL130B-centered architectural decision.
- The integration hierarchy and preservation contracts.
- The actual mathematical response and transport interfaces.
- Historical mechanisms reused.
- Historical mechanisms not reused and why.
- Changes required for scene-level composition.
- Material conditioning and training decisions.
- Memory accounting and execution organization.
- Fidelity preservation results.
- Repeated-composition results.
- Dynamic reuse results.
- Limitations and negative evidence.

Maintain a concise integration architecture document
appropriate to the repository's existing documentation
organization.

This document must explain the architecture at a level
above individual implementation functions and classes.

It must be possible to understand:

- What the transport states represent.
- What the response operators compute.
- How transport states are composed.
- What information must be preserved.
- Which components are architectural contracts.
- Which components are replaceable implementation assets.

Update the canonical architecture documentation to reflect
the owner's explicit selection of WL130B-centered CoFLO
as the integration direction.

Distinguish that approved direction from the implementation
status and experimental qualification of WL137.

Do not mark an unqualified candidate as an adopted
production implementation.

Preserve the historical WL132 and WL136 records.

Do not retroactively rewrite their results.

Where appropriate, clarify their relationship to the current
integration direction in new append-only documentation.

Prepare a reviewer package containing the relevant figures,
comparison images, quantitative results, and memory evidence.

The reviewer package must make terminal appearance and
composable transport fidelity distinguishable.


9. FINAL REPORT

Report using the following categories:

IMPLEMENTATION FACT

What was integrated, trained, reused, generalized, or changed.

Describe the resulting architecture above the code level.

Include the actual mathematical representation and operator
contracts.

MEASUREMENT

Quantitative results, including:

- Historical fidelity preservation.
- Learned response accuracy.
- Repeated-composition accuracy.
- Mixed transport accuracy.
- Scene-level results.
- Dynamic reuse.
- Memory and execution costs.

OBSERVATION

Qualitative findings and structured artifacts.

Distinguish terminal appearance from intermediate transport.

INTERPRETATION

Explain what the evidence supports about:

- WL130B-centered integration.
- Existing functional sender reuse.
- Operator composability.
- Information preservation.
- Scene-level generalization.
- Memory feasibility.

Separate demonstrated facts from inference.

UNRESOLVED QUESTION

Identify remaining limitations and the evidence required
to resolve them.

Distinguish implementation gaps from architectural limitations.

ARCHITECTURE VERDICT

Provide separate evidence-based verdicts for:

1. Preservation of historical CoFLO fidelity.
2. Opaque functional response integration.
3. Opaque/optical interoperability.
4. Repeated learned transport composition.
5. Scene-level material and workload generalization.
6. Frozen-weight dynamic reuse.
7. Memory feasibility.

Use supported, partially supported, not supported,
inconclusive, or not tested as appropriate.

Do not collapse all findings into a single aggregate verdict
that obscures successful or failed architectural mechanisms.

Explain the overall architectural meaning separately.

REPRODUCIBILITY

Provide the relevant commits, checkpoints, protocols,
commands, environment, and output locations.

Do not automatically adopt the candidate.

Do not propose or execute an unapproved successor batch.


COMPLETION CONDITION

This batch is complete when we can answer:

"Can WL130B-centered CoFLO be integrated into a scene-level
learned transport framework while preserving its previously
demonstrated fidelity, supporting meaningful repeated
transport composition, and maintaining a feasible
representation-preserving memory organization?"

Completion requires actual executed evidence.

A successful adapter implementation, successful training run,
or visually plausible terminal image alone is insufficient.

The final evidence must distinguish:

- Preserved historical capability.
- Newly demonstrated composable capability.
- Scene-level applicability.
- Memory feasibility.
- Remaining architectural limitations.

A valid negative result is an acceptable completion.

If integration cannot proceed without violating the
established architecture, identify the precise limiting
contract and provide evidence for that conclusion.

Do not redefine the architecture to manufacture a successful
integration result.

The next architecture decision belongs to the owner.