# WL146C — Path orders against the references; the readout at the surface normal and at sphere poles

Append-only record. Follow-up of WL146B: the differences from the references that are left there, and the rays and the
star of the readout.

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 19 of the former WL145 record. Its
evaluation folder is `evaluation/146C/` (before the split `evaluation/145/readout_joins_and_path_orders/`); that path
is updated in the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11
and 12 in WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in
WL146E, 22 in WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old
name: [WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 19. Path orders against the references; the readout at the surface normal and at sphere poles (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/`, Playground backend), first-hit readout, link coupling
where the scene has it. Development measurements, no frozen protocol; draft budget (2^20 packets, one launch),
256 x 256, 64 camera samples, seeds 100 / 200 / 300. Figures and `numbers.json`:
`evaluation/146C/`; every number below is read from that file.

**1. What the path-traced reference of the WL101 rooms contains.** The fixture's path tracer
(`experiments/ecro86/pt86.py`, used through `pt100`) stops at D = 6 interactions: its `h` band is n = 3 .. 6. The
generator checkpoint of WL139 Phase C covers the state orders b_4 and b_5 (WL139 worklog, design item 1), which at
a first-hit read is n <= 5. A second reference with `kmax = 16` (2,048 spp; 520 s, against 60 s for 4,096 spp at
D = 6) gives, relative to the D = 6 reference:

| region | h (n <= 16) / h (n <= 6) | total image |
|---|---|---|
| frame | 1.0948 | 1.0179 |
| back wall | 1.0863 | 1.0096 |
| floor | 1.1111 | 1.0575 |
| sphere | 1.1119 | 1.0594 |

**2. The `sss` state by path order** (seed 100; state part above n = 2 divided by the reference's h; total image
against each reference as rms / mean difference of the frame):

| state | / h (n <= 6) frame, wall, floor, sphere | / h (n <= 16) | total vs n <= 6 | total vs n <= 16 | build |
|---|---|---|---|---|---|
| learned Global part (default) | 0.893, 0.894, 0.924, 0.914 | 0.815, 0.823, 0.831, 0.822 | 2.69 % / -2.03 % | 4.38 % / -3.75 % | 6.2 s |
| physical orders 2..3 | 0.514, 0.541, 0.486, 0.479 | | 9.95 % / -9.15 % | | |
| physical orders 2..5, no generator (separate run) | 0.916, 0.923, 0.929, 0.913 | | 2.12 % / -1.59 % | | 7.6 s |
| physical orders 2..6, no generator | 0.993, 0.993, 1.019, 1.004 | 0.907, 0.914, 0.917, 0.903 | 1.28 % / -0.14 % | 2.48 % / -1.89 % | 10.7 s |
| physical orders 2..12, no generator | 1.084, 1.077, 1.128, 1.108 | 0.990, 0.991, 1.016, 0.997 | 2.06 % / +1.58 % | 1.43 % / -0.20 % | 17.3 s |
| physical orders 2..12, traced coupling | 1.083, 1.076, 1.110, 1.122 | 0.989, 0.990, 0.999, 1.009 | 2.27 % / +1.58 % | 1.70 % / -0.20 % | 12.3 s |

  n = 2 alone: single / e2 = 0.988 (frame), 0.986 (wall), 1.013 (floor), 1.015 (sphere).
  Reading: the operators (responses, medium, link or traced coupling) reproduce the reference at the matching
  depth, frame mean within 0.2 %. The differences reported in section 18, item 5 (frame -2.0 %, sphere -4 %) are
  the depth of the learned Global part: it covers one order fewer than the D = 6 reference by construction. At its
  own depth it is close to the physical orders: learned / physical orders 2..5, above n = 2, is 0.975 (frame),
  0.970 (wall), 0.994 (floor), 1.001 (sphere). Against full transport the default image is 3.75 % dark (sphere
  9.3 %). Sphere rms against either reference stays 4 to 5 %
  for every state: the 4,096-spp and 2,048-spp references are themselves noisy on the sphere.
  The build of "orders 2..12" with the link coupling (17.3 s) was slower than with the traced one (12.3 s) in
  these runs. A build with no generator and no further orders ("single"), made after a learned build in the same
  process, took 34.8 and 34.9 s with the link coupling (response 33.4 s) and 3.7 s with the traced one. Not
  looked into (no timing protocol; the Playground does not build that state in a scene with a generator).
  The images of figure 01 were built before the readout change of item 3.

**3. Cause of the rays on walls and of the star on the `sss` sphere.** A per-pixel record of the read addresses
shows two places where the assembled readout left nodes apart, and the first-hit camera looks straight at both:
- the surface normal: the 16 sectors of the last ring meet there, and each kept its own one-sided value. On the
  back wall the rays start at the pixel the camera sees along the normal (x 127, y 48); on the sphere at (128, 151);
- the pole of the analytic sphere chart, which faces the camera in the WL101 rooms (pixel (129, 166)): the nodes of
  the collapsed grid edge are one surface point, with a local frame that turns with the azimuth. Their one-sided
  values show as wedges (along u) and as arcs (the local azimuth of the view direction turns quickly there).

**4. Changes** (`coflo/transport/readout.py`, `assemble_values`):
- the surface normal is joined, always: the nodes of every sector at zz = 1 of the last ring are pooled by node
  measure. Linear, idempotent, flux conserving; applies to every carrier, meshes included;
- `poles=True` joins the pole edges of sphere faces as one function of the world direction (the node at u sees it
  shifted in phi by -/+ u at the south / north pole; least squares over the edge's nodes, solved per frequency in
  phi, so it is a projection also where the turn between nodes is not a whole number of lattice nodes). Not the
  default: see item 5. `MaterialField.assemble(poles=)` passes it on; the Playground scene attribute `pole_join`
  asks for it, set for `sss` only.

**5. Measured.**

| `sss`, draft | sphere seed difference | within 14 px of the pole | wall: image / reference per 3 degree step, std (rings 6..30, 30..60 px) |
|---|---|---|---|
| nodes left apart (2511e5ab) | 1.18 % | 1.84 % | 0.31 %, 0.47 % |
| surface normal joined | 1.13 % | 1.73 % | 0.19 %, 0.37 % |
| normal and poles joined | 0.91 % | 0.51 % | 0.19 %, 0.37 % |

  In the contrast-stretched images the rays on the back wall are gone with the normal join, and the star and arcs
  on the sphere with the pole join (figure 02). Means do not move (frame -2.03 %; sphere -3.93 % to -4.11 %).
- `area` (Mitsuba path integrator, 65,536 spp, as reference): the normal join removes the rays on the back wall
  (joined - apart: 0.11 % rms of the image mean) and changes nothing else. The pole join is wrong there: the lower
  pole of the diffuse sphere is lit from one side by the floor's reflection of the light, the state changes by
  more than a factor of two across the polar patch (4 patch rows: the first node spacing spans 29 degrees), and
  the value read near the pole, seen in the floor's reflection, goes from +6.2 % (apart) to +12.7 % (joined) in
  mean over that spot (rms 15.7 % to 22.8 %; figure 04). An extrapolation of each meridian's edge value to the
  pole (the mesh edge reconstruction applied to the pole edge) leaves `area` unchanged and raises the noise near
  the `sss` pole to 2.44 %; it was not kept.
  The frame rms of `area` against that reference is 16.7 % for every variant (mean +0.18 %): it holds the 64
  camera samples' noise on the glossy floor and the checker texture, and was not separated here.
- `near`: joined - apart 0.001 % rms (no sphere; no surface is seen along its normal). `cushion` and `glass`
  (traced coupling): 0.50 % and 0.38 % rms, and two runs of the same `cushion` code with the same seeds differ by
  0.55 % rms: traced builds are not reproducible at equal seeds, so these two differences are not attributed.

**6. Tests.** `tests/test_coflo_readout.py`: the normal is one value for every sector; a state that depends on the
world direction alone stays as it is under the pole join (to 1e-5 where the turn is 4 lattice nodes, 5e-4 where it
is 3 1/3; a reversed turn changes it by 0.33), the join conserves flux, is idempotent, touches the pole edges
only, and is not applied by default. The four earlier tests pass unchanged. Related modules run before the commit
that carries this section (list and result in the commit message).

**Revisions.** On top of 2511e5ab; the commit that carries this section. Environment and checkpoints as in
section 18.

**Limits and open items.**
- The pole join is chosen per scene in the Playground. No criterion decides it from the state; a polar patch of
  the analytic sphere chart spans 24 to 29 degrees, and either reading is a first-order one there.
- The learned Global part of the WL139 checkpoints is short of the physical higher orders (item 2). Nothing was
  retrained.
- The references of the WL101 rooms used so far stop at 6 interactions. A reference with 16 takes 0.25 s per
  sample at 256 x 256; 2,048 spp were rendered for `sss` only.
- No HTML / PDF package for this section yet; figures, `numbers.json` and manifest only.

