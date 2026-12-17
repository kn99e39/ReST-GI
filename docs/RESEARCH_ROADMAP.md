# Current research roadmap

Current owner decision: 2026-12-18. The [architecture](Architecture.md) is authoritative. No historical plan or completed worklog grants implementation permission.

## Current frontier

Direct development of WL130B-era CoFLO (WL138): qualify and develop basic opaque materials, rough and sharp specular response, textured material transport, diffuse/glossy/sharp interreflection, point and area lights, and frozen-weight dynamic reuse. Implement missing capabilities within the current architecture. Dielectric redevelopment is excluded; preserve existing capability. Use actual learned execution and rendered physical-reference comparisons. Diagnose capacity before expensive affected training; continue independent valid experiments. No separate integration batch.

## Pose-invariant carrier and relation track

The main geometry track continues independently under the [transform-invariant carrier contract](Architecture.md#transform-invariant-patch-parameterization-owner-contract). Qualify correspondence, joint endpoints, measures, coupling coverage and conservative invalidation. No particular historical carrier or relation algorithm is mandated. Coordinate shared interfaces without replacing the current transport backbone.

## Subsequent research objectives (not batch authorisation)

- Establish general scene/material coverage, sharp interreflection and quality-preserving dynamic reuse, including stationary receivers.
- Establish practical scene-scale memory and training feasibility; later qualify quality-matched runtime and edit latency (10 ms optimal, 15 ms preferred, 20 ms acceptable target).
- Evaluate applicable external learned and physical comparators on aligned workloads.
- Extend supported optical domains, non-rigid edits and participating media only under separately approved scope.
- Dataset acquisition and provenance may continue under existing bounded authorisation; expensive reference generation, training and custom datasets require their own scope.

Runtime optimization is paused. Reconstruction research is closed; no mandatory integration. Historical experimental candidates are not active development dependencies. Consult worklogs only when relevant to an actual current problem.
