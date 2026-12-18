# WL139 Canonical CoFLO framework

## Stage 1 protocol freeze

The source is the amended WL130B execution at 05e59d720750dabac365d19f79c96d484d5a36da, with the frozen implementation dependencies declared in the original protocol. The entry root package commit is 7f7217ba6f6ad65686e71bdf2091d20b1c4a86bd. The Stage 1 completion gate requires original-versus-canonical behavior on both production-budget workloads in [stage1.json](../../experiments/coflo139/stage1.json). The frozen comparison is an extraction check.

| Target | Original source path | Canonical destination |
| --- | --- | --- |
| Local convex bounds and rigid frames | WL128 optics, WL121 geometry | geometry/convex.py |
| Boundary patch addresses, local frames and quadrature | WL128 ports | geometry/ports.py |
| Lens derivative fixture constraints and sampling | WL130B geom130b | experiments/coflo139/lens_fixture.py |
| Room planes, receiver UV, exterior flight and camera intersection | WL121 geom121, WL130A scene130a | geometry/optical_room.py |
| Emitter cone, BOUNCE gather and Lambert room radiance | WL121 geom121, WL130A scene130a, WL130 couple130 | lighting/optical.py |
| Intrinsic response, weights and interface-only training | WL130 response130, stage130 and learn130 | materials/dielectric.py and materials/boundary_training.py |
| Internal propagation and per-order flux ledger | WL130 compose130 | transport/dielectric.py and transport/ledger.py |
| Exterior deposition, irradiance handoff and solve | WL128 scene128, WL130 compose130 and eval130, WL130B stack130b | transport/receivers.py and transport/optical_room.py |
| Pinhole rays, OPT1/OPT2 and through-dielectric readout | WL128 render128, WL130A camopt130a, WL130B stack130b | rendering/optical_room.py and rendering/dielectric.py |

The canonical runtime graph is fixture configuration → optical room → source atoms and optional room radiance → learned boundary response and internal optical coupling → exit atoms and exterior coupling → receiver maps → separate camera readout. R0 alone uses the historical B0 oracle and evaluation dependencies. R1 runs B4 and both C2 arms in the canonical package. No oracle code, native historical renderer or workflow wrapper is a canonical runtime dependency. Lens-specific dimensions and original scene configuration stay with the fixture adapter.

Selected S128 and L132 are the first final-evidence workloads listed for their respective shapes in the WL130B worklog. Each run uses the frozen original seed formula and recorded camera, two 4,194,304-sample map halves, 262,144-sample map batches, 64 room samples per cell where applicable, 256 by 256 output and 64 camera samples per half. Lens camera continuation uses the amended four-sample chunks. The full run compares all saved receiver maps, ledgers and rendered arrays. The primary intermediate audit checks every incident record in the first 262,144-sample batch and up to 1,024 evenly spaced records per response or exit event. Parameters, indices and deterministic ray and response values must match exactly. BOUNCE flux can inherit the room reduction tolerance. The predeclared floating-point bounds cover the documented accumulation-order effects and the final float32 rounding of maps and camera output. Large differences, nonfinite final arrays or missing evidence fail the gate.

The canonical low-budget runs on both fixtures were development execution checks. They are excluded from the Stage 1 verdict.
