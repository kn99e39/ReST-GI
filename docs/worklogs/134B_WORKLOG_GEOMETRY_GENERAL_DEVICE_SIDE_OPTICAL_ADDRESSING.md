# Worklog 134B — Geometry-general device-side optical addressing (2026-12-17 KST)

## Scope and prospective freeze

The owner authorized an experiment-local execution follow-up to the WL134A causal diagnosis. The checkout was `ecro_lr3_adapter` at `2986e172`. Its remote records the historical `kn99e39/NeuralShaderDemo` name. The retained source, response hash and history identify the intended ReST-GI checkout. Existing WL132 files belong to separate work.

The [protocol](../../experiments/ecro_exec134b/protocol.json) fixes the same general 64-order exact-atom composition, original retained smooth-camera path, and unchanged FIX, BOUNCE, TIR and grouped-order ownership. The discrete-address acceptance criterion precedes candidate output. WL134A's locked BOUNCE input makes controlled comparisons exact despite roundoff in seeded room-state accumulation. Final fidelity and economics are judged together after the independent mechanisms are measured.

## Original execution and Stage A

Original FIX and BOUNCE acquisition feeds local boundary position, primitive, incoming direction and RGB into `compose130.compose_atoms`. Entry reflection and every admitted transmission call `Sink.put`. The sink computes boundary patch/bin and deposits the boundary histogram, transforms the exits into the current world frame, queries the exterior path and visibility, and deposits the receiver family, separate TIR tag and grouped-order maps. The receiver family and grouped-order maps used identical masked receiver addresses and flux. Stage A builds those exact tensors once per original sink call and retains the distinct TIR mask and original ordered `index_add_` sequence. Nothing is retained across branches, orders or calls.

The fresh complete B_SPH O0 run took 54.202 s. Archive FIX and BOUNCE arrays reproduced bitwise. The Stage A development comparison at 16,384 rows measured O0/A wall-time medians of 528.47/517.50 ms on sphere BOUNCE, 527.90/513.89 on sphere FIX, 1,039.97/1,023.65 on prism and 1,002.91/1,000.60 on lens. Independent repeats vary, particularly for the smaller lens differences. Typed arm records preserve matched numerical comparison and allocation counters.

## Stage B seam correction

The first dense descriptor candidate preserved discrete addresses for 1,064,960 observed exit rows in each of B_SPH, A_PRISM and L132. The synthetic prism seams exposed 480 patch changes in 8,000 states, including face 0 at the midpoint of an edge. The original Torch CUDA scalar division uses reciprocal multiplication. The dense code used tensor division and crossed an exact grid boundary by one rounding step. The corrected candidate stores the original scalar reciprocals in the descriptor and applies the original operation order. All first-version seam evidence is preserved in `results/exec134b/primary/stage_b_audit.json`.

The corrected direct comparison matched every evaluated patch and angular bin in all three captured exit streams and in 20,800 constructed seam states across both sides. Boundary evaluation uses one row-wise method with descriptors for planar grids, one-cell faces, spherical bands and caps. The descriptor precomputes the original patch reference tangents and carries the original normal parameters, addresses and angular resolution. The query evaluates the current position and direction. The fractional coordinates of single-cell faces do not enter the sink and are outside the candidate output. The interior response, exact 64-order loop and exterior primitive geometry remain the original implementations.

## Stages C and D development

Stage C binds each emitter position once for the existing exterior backend. It consumes that backend's current world-ray hit, visibility, face and coordinates, then quantizes a coordinate pair once and looks up receiver dimensions and offsets by current face. No exterior hit is cached. The direct C audit preserved all first-hit identity, coordinates and selected receiver indices/weights across 3,194,880 exit rows. It includes duplicate destinations, the zero-RGB check, receiver seams, missed rows, an actual rotated/translated current query, stale-placement rejection and a changed emitter. Descriptor storage is 144 bytes per one-emitter scene for C and 944 / 1,216 / 78,688 bytes for B on sphere / prism / lens.

Stage C's annotated ABC traces located the original `dom.normal` path in `compose_atoms` at about 33 ms sphere, 104 ms prism and 273 ms lens, plus larger geometry-specific flight work. The local D candidate was frozen separately at `76de632a`. Its NVRTC kernel assembles only existing unnormalized normal inputs from the same per-face data. Torch performs the original normalization. This replaces repeated interior face tests and temporary indexed input construction without new flight geometry. The original source and camera do not use the interposition. The first process compilation and module load took 294.4 ms.

| 16,384-row development workload | ABC median ms | ABCD median ms | Direct normal differences | Ordered exit stream |
|---|---:|---:|---:|---|
| B_SPH BOUNCE | 381.60 | 365.60 | 0 | Exact |
| B_SPH FIX | 375.14 | 357.67 | 0 | Exact |
| A_PRISM FIX | 510.67 | 441.39 | 0 | Exact |
| L132 FIX | 655.55 | 535.85 | 0 | Exact |

All four D development regimes keep original RNG and ordered energy ledgers. The rough branch uses the original stochastic response and consumes an identical RNG stream. ABCD proceeds to the full held comparison. This is an evidence selection for the experiment. CUDA Graph expertise does not resolve the remaining data-dependent receiver selections and per-order host predicates, so no graph is captured as part of the candidate.
