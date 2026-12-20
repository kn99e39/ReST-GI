"""Physical light transport used by the framework where the architecture calls for physical computation.

Responsibilities, and only these:
  * source projection: direct emission traced to its first surface incidence (the source state s_t);
  * camera-side direct scattering (LOW) and visibility;
  * training targets and oracle diagnostics: physical responses applied to packets, light-side probes.

The physical material responses here are the scenes' own reference operators. Production learned transport
never calls ``tracing.scatter``; it is reference-side computation and is reported as such.
"""
