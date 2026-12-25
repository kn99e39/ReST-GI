# Research topic — Dynamic learned global illumination with CoFLO

The objective is physically credible, high-fidelity learned global illumination after geometry edits, reusing valid learned response and transport state while updating invalid dependencies at favorable quality-matched lifecycle cost. Stationary receivers can change even when their own geometry does not. The central question at present: after a geometry edit, can the valid factors of the learned transport representation be kept while only the needed ones are renewed? Recomputing the whole state faster does not answer it.

CoFLO separates reusable intrinsic response from editable free-space coupling. The intended contribution requires joint evidence of complex transport fidelity (including sharp interreflection), correct dynamic response and practical economics. Neither a local scattering surrogate, frozen weights, nor a cache alone establishes this contribution.

The current development baseline and physical/representation contracts are defined solely in [Architecture](Architecture.md). The current bounded research direction is in [Roadmap](RESEARCH_ROADMAP.md). Develop CoFLO directly; historical mechanisms are not mandatory integration components.

Physical references and matched external learned-GI comparisons follow the [evidence strategy](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md). Distinguish native reuse, neural rebuild, same-checkpoint state rebuild and path-traced rerender. Preserve negative findings and distinguish scoped evidence from general claims. Long-term coverage includes rigid edits, contact, deformation and complex optical transport; untested cases remain unqualified.

This document grants no implementation authorisation.
