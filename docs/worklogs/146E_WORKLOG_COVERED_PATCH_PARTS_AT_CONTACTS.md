# WL146E — Covered parts of a patch at contacts; the dark floor beside resting objects

Append-only record. Follow-up of WL146D: the dark floor at the cube's base that was left open there.

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 21 of the former WL145 record. Its
evaluation folder is `evaluation/146E/` (before the split `evaluation/145/contact_exposure/`); that path is updated in
the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in
WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in
WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 21. Covered parts of a patch at contacts; the dark floor beside resting objects (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/`, Playground backend), first-hit readout, link coupling.
Development measurements, no frozen protocol; draft budget, 256 x 256, 64 camera samples. References as in
sections 18 and 20. Figures and `numbers.json`: `evaluation/146E/`; sources (not tracked):
`results/coflo145/first_hit_dev/contact_exposure/`. Every number below is read from `numbers.json` or from the
log that the item names.

**1. The open item of section 20 (item 6), and a correction.** The cube of the cushion room floats 1 cm above the
floor (`scene141.POSES`: height `CUBE + 0.01`), not 1 mm as section 20 says. Two things made the floor beside the
cube and the lower edge of the cube's side too dark:

- *Read.* The value of an incident node is the flux over the node's whole hat function. A node whose hat lies
  partly under the cube receives light on the exposed part only, so its value is low by the covered share, and a
  read beside the cube interpolates towards it.
- *Link coupling.* The same lowered value was the radiance that the elements on the cube's outline sent, and
  the visibility of their links lowered it a second time. The deposit spread what a cell received over the whole
  cell, the part under the cube included.

Dividing only the read state by the exposed share does not repair it (`read_normalised_only.log`, state part on
the floor within 8 pixels of the cube, rms / mean in % of the frame mean): link coupling 9.84 / +3.63, traced
coupling at 128 x draft 10.69 / +5.29, against 3.47 / -1.90 for the same traced state read as it is. The states
hold flux under the cube: the link deposit put it there, and the traced coupling carries the light that enters
the 1 cm gap. So the cover has to be known to the relation, to the sender radiance and to the deposit as well.

**2. What changed.**

- New `coflo/transport/exposure.py`, class `Exposure`: a cover mask per patch on a 48 x 48 grid of the chart. A
  point is covered where the ray along the surface normal meets a surface within 0.03 x sqrt(patch area), or where
  the point just above it lies inside an analytic sphere or box of another surface (contact without a gap). A
  12 x 12 pass finds the patches with any covered point; only those are sampled at 48 x 48. The mask is redone
  when the carrier's pose revision changes. From the mask the class gives the exposed share of every incident
  node, the shares carried to the read state's nodes, the mean of every node function over the exposed part of
  every chart cell, and the normalisation of a read state as one matrix per partly covered patch (nodes with an
  exposed share under 0.15 take the value of their exposed neighbours).
- `coflo/physical/tracing.py`, `surface_cover(adapter)`: the cover test, the renderer's ray test (`ray_test`)
  with a maximum distance. It is the second place, after the mesh blockers of section 20, where the link relation
  asks the renderer's scene, at build and after an edit.
- `coflo/transport/links.py`, `links_kernels.py`: a segment of a link that starts or ends on a covered point counts
  as blocked. The receiver of a partially blocked link on a patch with a covered part may split one level further
  (`cover_level` = 1).
- `coflo/transport/link_coupling.py`: the radiance that an element on a partly covered patch sends is that of its
  exposed part; the deposit puts what a cell receives on its exposed part. The cell means of the chart are kept on
  the carrier (they were recomputed at every application), and the deposit visits only the patches that have cells
  at a level.
- `coflo/transport/material_readout.py`, `MaterialField.expose`: the read state of a partly covered patch is
  divided by the exposed shares before it is assembled.
- Wiring: `scene_coupling(..., exposure=)`, `FirstHitRenderer(..., exposure=True)`, Playground
  `backend_coflo.EXPOSURE = True`. The traced coupling does not use it.

**3. Covered patches per scene** (`covered_patches.log`; partly covered / fully covered patches).

| scene | patches | partly | fully | where | mask after a pose change |
|---|---|---|---|---|---|
| `cushion` | 285 | 7 | 4 | floor under the cube (exposed share of the floor 0.9456); the cube's base (4 patches) | 58 ms |
| `near` | 1,306 | 13 | 1 | floor under the box that stands on it (9 + 1); the sphere's cap at its resting point (4) | 17 ms |
| `sss` | 1,274 | 10 | 0 | floor under the box (6); the sphere's cap (4) | 17 ms |
| `area` | 608 | 0 | 0 | none | 6 ms |

**4. Cushion room** (figures 01, 02). State part (two and more interactions) against the reference's, rms / mean
in % of the frame mean of the reference, seed 100. The unit differs from section 20, item 6, which divided by the
mean of the region.

| build | floor within 25 px of the cube (2,813 px) | floor within 8 px (786 px) | cube | cushion | floor | frame |
|---|---|---|---|---|---|---|
| link coupling, section 20 | 4.23 / -2.76 | 5.24 / -3.61 | 1.31 / -0.86 | 2.20 / -1.27 | 1.81 / -0.78 | 1.39 / -0.69 |
| link coupling, covered parts left out | 2.07 / -1.22 | 2.43 / -1.34 | 0.84 / -0.49 | 1.97 / -0.88 | 1.06 / -0.39 | 0.99 / -0.38 |
| traced coupling, 128 x draft | 2.34 / -1.12 | 3.44 / -1.93 | 1.07 / -0.36 | 1.66 / -0.25 | 1.10 / -0.10 | 0.98 / -0.14 |
| traced coupling, draft | 2.18 / -0.81 | 3.23 / -1.64 | 1.25 / -0.30 | 5.02 / -1.38 | 1.14 / -0.05 | 1.63 / -0.24 |

Seeds 200 and 300 of the new build: 2.04 / -1.24 and 2.11 / -1.31 on the floor within 25 px, 0.98 / -0.37 and
1.01 / -0.41 on the frame. With the relation's visibility elements one level finer (an earlier state of the code,
`cushion_exposure_vis_level2.npz`): 1.97 / -1.06 and 0.93 / -0.23; the default stays at level 1.
The relation has 769,562 entries (757,748 in section 20).

**5. After an edit** (figure 04; `edit_check.log`). Cushion moved, cube turned by 0.4 rad; relation and mask
updated, not rebuilt. The state equals that of a backend made at the edited pose (rms 0.0000 % of the mean, same
769,562 entries). Build after the edit 1.12 s, of which the relation update 235 ms. Against the reference of the
edited scene (8,192 spp): 2.25 % rms, -0.86 % in the mean before; 2.07 %, -0.59 % now.

**6. Other scenes** (figure 03). Total image against the path-traced reference, settled pixels, rms in % of the
region mean / mean in %.

| scene, region | before | covered parts left out | change between the two |
|---|---|---|---|
| `sss`, floor and box at the box's base (1,117 settled pixels) | 12.57 / -8.61 | 6.92 / -4.14 | 7.33 |
| `sss`, frame | 2.67 / -2.03 | 2.56 / -1.96 | 0.46 |
| `sss`, sphere | 5.83 / -4.11 | 5.94 / -4.14 | 0.91 |
| `sss`, floor under the sphere | 8.07 / -0.29 | 8.07 / +0.03 | 2.04 |
| `near`, frame | 7.46 / +0.81 | 7.46 / +0.81 | 0.00 |

In `sss` the two bright spots of the error map at the foot of the box are gone. The sphere of `sss` changes by
0.9 % between two builds without any code change (the medium application is not reproducible), so the rows of the
sphere and of the floor under it do not show an effect of this change. In `near` the box that stands on the
floor is outside the view. The error map of `sss` keeps a thin line along the edge of the sphere's shadow on
the floor, before and after; not examined.

**7. Cost** (logs `before_draft_*.log`, `exposure_draft_*.log`, `*_first_build_alternating.log`; one process per
scene, first build / second build).

| scene | build before | build now | coupling stage before | coupling stage now | mask, first build |
|---|---|---|---|---|---|
| `cushion` | 4.50 / 1.25 s | 4.31 / 0.89 s | 632 / 539 ms | 371 / 187 ms | 108 ms |
| `area` | 1.48 / 0.84 s | 1.50 / 0.84 s | 193 / 179 ms | 182 / 181 ms | 84 ms |
| `sss` | 7.82 / 6.33 s | 8.31 / 6.08 s | 935 / 847 ms | 633 / 572 ms | 90 ms |
| `near` | 4.96 / 3.92 s | 5.64 / 4.12 s | 822 / 1,197 ms | 687 / 1,542 ms | 106 ms |

The first builds of `near` and `sss` in that run show 2.6 s and 2.5 s for the link relation (1.65 s and 1.60 s
before). Run again in turn with the mask off, on, on, off, the relation takes 1,617 / 1,689 / 1,707 / 1,618 ms on
`near` and 1,622 / 1,688 / 1,652 / 1,584 ms on `sss`, and the first build 4.57 / 4.68 / 4.72 / 4.60 s and
7.38 / 7.50 / 7.45 / 7.48 s. The 2.5 s were not seen again; their cause is not known. The second build of `near`
runs with 10.6 GB reserved and 3.1 GB free on the device; its coupling stage varies between runs (1.2 s and
1.5 s here) and is slower than on the first build. Not changed.

**8. Tried and not kept.** A cover test with four more rays at 60 degrees from the normal: the rim under the
cube's edge then counts as exposed although it is dark, and the floor beside the cube got worse; the test is the
normal ray alone. Sender radiance as value / max(share, floor) without the fill from neighbours: reads fine
elements beside the outline too low (a unit test failed). The extra receiver level on both ends of a link: no
better than on the receiver alone. Numbers of these three were not kept in files.

**9. Tests.** New `tests/test_coflo_exposure.py`, five tests: a cube covers its base on the floor with and
without a gap (covered share equals the base within 0.002); the shares are those of the exposed node volumes and
a uniform light reads as itself; the coupling sends the radiance of the exposed part and nothing lands under the
cube (the plain coupling reads below 0.7 there, the new one within 2 %; flux per address kept); a covered part
neither sends nor receives; the mask follows a rigid edit. They pass, and so do the modules `links` (14),
`first_hit` (7), `first_hit_renderer` (3), `compose_total` (2), `material_readout` (7), `scene_state` (6),
`mesh_carrier` (10), `mesh_domain` (12), `playground` (17) and the six functions of `test_coflo_readout.py`.

**Revisions.** On top of 12c5c371; the commit that carries this section. Environment as in section 18. No
checkpoint is used by the cushion room.

**Limits and open items.**
- The cover is binary and local: the normal ray within 0.03 x sqrt(patch area). A point under an overhang
  further away counts as exposed, and a point under a small or tilted cover counts as covered although it sees
  part of the hemisphere.
- A mesh that stands on a surface without a gap is not seen as a solid; only analytic spheres and boxes are asked
  in closed form. With a gap the ray test sees it.
- The mask uses the renderer's ray test at build and after an edit, like the mesh blockers of section 20.
- The traced coupling (`glass`, `--coupling traced`) does not use the mask; a read of a traced state is not
  normalised.
- On the floor within 8 pixels of the cube the state is still 1.3 % of the frame mean low, and the error map
  keeps a thin line at the cube's lower edge in every build (figure 01).
- The cap of a sphere around its resting point counts as covered; its effect on the image was not looked at
  separately.
- Items 7 (first-build time seen once, second build of `near`) and 6 (line at the shadow edge of `sss`).
- No HTML / PDF package for sections 17 to 21 yet; figures, `numbers.json` and manifests only.

## Addendum (2026-12-25, after the split)

The reference of the cushion room used here is about 0.6 % too bright as a whole; estimate and effect on the numbers:
[WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md), addendum.

## Addendum 2 (2026-12-25): the table of item 4 against the references rendered again

The addendum above is withdrawn: of the two references of this room only the `max_depth` 2 one was too bright
([WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md), addendum 2). It enters the state part, so item 4 becomes, in the same unit:

| build | floor within 25 px of the cube (2,813 px) | floor within 8 px (786 px) | cube | cushion | floor | frame |
|---|---|---|---|---|---|---|
| link coupling, section 20 | 4.44 / -3.13 | 5.48 / -3.95 | 1.27 / -1.01 | 2.15 / -1.48 | 1.90 / -1.17 | 1.43 / -0.98 |
| link coupling, covered parts left out | 2.19 / -1.59 | 2.53 / -1.68 | 0.72 / -0.64 | 1.90 / -1.09 | 1.05 / -0.78 | 0.97 / -0.67 |
| traced coupling, 128 x draft | 2.45 / -1.49 | 3.62 / -2.27 | 0.95 / -0.50 | 1.42 / -0.46 | 0.99 / -0.49 | 0.87 / -0.42 |
| traced coupling, draft | 2.27 / -1.18 | 3.39 / -1.98 | 1.12 / -0.45 | 4.91 / -1.59 | 1.02 / -0.44 | 1.56 / -0.52 |

Seeds 200 and 300 of the new build: 2.16 / -1.61 and 2.24 / -1.68 on the floor within 25 px, 0.95 / -0.65 and
0.99 / -0.70 on the frame. The gain over section 20 stays. Compared with the traced coupling at 128 x draft, the state of
the link coupling at draft has the smaller rms error beside the cube and on the cube, and the larger one on the cushion
and over the frame (0.97 against 0.87 %; as reported 0.99 against 0.98 %). On the floor within 8 pixels of the cube the
state is 1.7 % of the frame mean low, not 1.3 %.
