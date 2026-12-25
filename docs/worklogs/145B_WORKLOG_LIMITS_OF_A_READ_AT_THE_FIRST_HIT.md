# WL145B — The link relation in `coflo/`; limits of a read at the first hit

Append-only record. Follow-up of WL145A: which materials a read at the first hit can show, by the angular resolution
of the state.

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 13 of the former WL145 record. Its
evaluation folder is `evaluation/145B/` (before the split `evaluation/145/first_hit_limits/`); that path is updated in
the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in
WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in
WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 13. Owner decision on where code goes; the relation moved into `coflo/`; limits of a read at the first hit (development)

**Owner decision (2026-12-24, night).** The path of section 12 is a side implementation under `experiments/coflo145/`
and does not run through the canonical path (`coflo.transport.compose`, learned operators and generator, camera read
at the second hit); its numbers are not Canonical CoFLO results. From now on every new development is applied to
Canonical CoFLO directly, so that no integration batch is needed later.

**Relation moved (commit `f1f722e3`).** `coflo/transport/links.py` (`LinkRelation`, tensor reference) and
`coflo/transport/links_kernels.py` (`KernelLinkRelation`); the fixture's light is no longer built in (blockers outside
the carrier are passed as `fixed`); `experiments/coflo145/links_blocks.py` and `links_fused.py` keep the checks and
the names of the WL145 scripts. Fixture check after the move: same 1,694,008 entries, worst relative coefficient
difference to the tensor version 2.4e-5, update equal to a build from nothing
(`results/coflo145/links_dev/fused_canonical1.json`); `tests/test_coflo_links.py` (3 tests) passes. The relation is not
yet used by `coflo.transport.compose`: the coupling C of the canonical composition on functional states, the source
state and the camera read on it are not written.

**Question from the design session, passed on by the owner:** can a read at the first hit represent sharp
interreflection, glossy and mirror reflection, dielectric transmission, and direction-dependent transport inside an
object?

*By construction of the section 12 path:* none of them is in it. Its state is one direction-free outgoing value per
patch corner, the pixel uses the diffuse albedo only, the table holds irradiance, and every blocker is opaque.

*Bound for any read at the first hit, by angular resolution* (`experiments/coflo145/first_hit_limits.py`, a path
tracer measurement, not a CoFLO run; own 2.4 m room, 320 x 320, 2,048 samples a pixel per arm, reference 4,096). At
the first hit a direction is drawn from the BSDF and the radiance is taken along a direction drawn uniformly in
projected solid angle from the angular cell holding it, so the image is the BSDF integrated against cell-averaged
radiance with exact positions. Difference to the reference on the tested surface, root mean square relative to the
mean luminance there, estimated from two independent halves (noise excluded); the exact-direction arm is the floor
of the measurement (it follows one bounce more than the reference).

Direct light along the sampled direction exact, the rest at the cell resolution (`run2_exact_light`):

| case | exact directions | one value per bin (22.5 deg) | incident-state nodes (3.75 deg) | outgoing-state nodes (2.25 deg) |
|---|---|---|---|---|
| glossy floor, roughness 0.40 | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| glossy floor, roughness 0.20 | 0.0 % | 3.9 % | 0.0 % | 0.0 % |
| glossy floor, roughness 0.10 | 3.4 % | 16.3 % | 3.5 % | 3.3 % |
| glossy floor, roughness 0.05 | 1.5 % | 28.4 % | 3.9 % | 2.8 % |
| mirror floor | 1.7 % | 47.8 % | 20.7 % | 14.0 % |
| glass sphere (IOR 1.5) | 3.4 % | 47.1 % | 17.0 % | 14.8 % |

All arriving light, the light included, at the cell resolution (`run1`): one value per bin 30.2 / 52.1 / 36.8 /
28.3 / 47.8 / 54.8 %; incident-state nodes 0.0 / 0.0 / 2.4 / 3.9 / 20.7 / 17.7 %; outgoing-state nodes 0.0 / 0.0 /
2.6 / 2.6 / 14.0 / 15.3 % (same order of cases).

Reading: with the direction known at the node spacing of the canonical states, a read at the first hit stays at the
measurement floor for GGX roughness 0.10 and above and is slightly above it at 0.05; a mirror and a glass sphere are
blurred at every tested resolution (14 to 21 %). With one value per bin (the resolution of the relation's rows) the
difference is above the floor from roughness 0.20 down. The bound does not include the state's spatial resolution,
the relation's own error or learned factors.

*Sharp interreflection, from the section 12 run* (cube_turn, 1920 x 1080; the room is diffuse and has no fine indirect
detail): relative RMSE of the whole image 1.57 % (medium) and 1.24 % (fine); on the lower side of the sphere 6.70 %
and 3.86 %; around the sphere's contact with the floor 2.15 % and 1.64 %. The error follows the spacing of the
table's nodes (half and a quarter of a patch edge); detail finer than that spacing is not in a table read at the
first hit.

*Not measured:* direction-dependent transport inside an object (it needs a state with directions on the object's
boundary, which the section 12 state does not have); glossy, mirror or glass surfaces as senders in the relation
(caustics, light reflected by a mirror onto other surfaces); a camera read that follows mirror and glass events to
the first non-specular surface.

Package: `evaluation/145B/` (two figures, `index.html`, `index.pdf`, `summary.json`, `manifest.json`).

## Addendum (2026-12-25, after the split): absolute brightness of the images

`image()` in `experiments/coflo145/first_hit_limits.py` adds up single-precision values that were not evaluated before.
On this PC's RTX 5080 its images come out twice as bright as they should, in both arms that the peer session ran
(first-hit read off and on; `results/coflo144/dev_scatter/p5_5080.txt`, not tracked; cause:
[WL147](147_WORKLOG_FRAME_TIME_OF_THE_FIRST_HIT_READOUT.md), addendum, item 1). After division by the mean the pixels agree within 3.3e-6. The reference and every
arm of section 13 come from this one function, and the numbers are differences relative to their mean, so they stand.
The script is not changed.
