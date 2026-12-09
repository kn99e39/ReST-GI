# WL118G Amendment 1

The initial A0 launch failed before producing transport evidence. Mitsuba's CUDA virtual call rejected the default preliminary intersection structure because unset fields had zero lanes. Allocate a zero-initialized structure at the authored primitive lane count before assigning shape, barycentric coordinates and depth. No query, geometry, source, sample, physical estimand or gate changes.

The next A0 invocation reached barycentric export and stopped when a scalar padding coordinate was stacked with vector coordinates. Export the two actual barycentric coordinates directly. This execution fix also precedes all transport evidence.
