# WL146D — Link coupling on mesh surfaces; path orders of the cushion room

Append-only record. Follow-up of WL146B: the link coupling for carriers with mesh surfaces (`cushion`).

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 20 of the former WL145 record. Its
evaluation folder is `evaluation/146D/` (before the split `evaluation/145/mesh_link_coupling/`); that path is updated
in the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in
WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in
WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 20. Link coupling on mesh surfaces; path orders of the cushion room (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/`, Playground backend), first-hit readout. Development
measurements, no frozen protocol; `cushion` scene (WL141A room, atlas partition, 285 patches), 256 x 256, 64
camera samples, seeds 100 / 200 / 300, draft budget unless a row says otherwise. Reference: Mitsuba path integrator
on the fixture's scene and sensor, `max_depth` 9 (8 interactions, the scene's stated depth; 32,768 spp) and
`max_depth` 2 (the camera's part; 16,384 spp). Figures and `numbers.json`: `evaluation/146D/`;
every number below is read from that file or from the logs it names.

**1. What a draft image of the cushion room showed.** With the traced coupling (the only coupling a carrier with
mesh surfaces had) the shaded side of the cushion carries slow blotches. Against the reference, on the cushion's
pixels (3,773), the error of the state part is 4.1 to 4.8 % of the image mean per seed and the seeds differ by
4.2 %; at 128 x draft it is 1.5 % (figure 01). It is sampling noise of the coupling: a small patch in the shade
receives few of the packets that are drawn in proportion to flux. The traced state build takes 2.2 s at draft and
166.6 s at 128 x draft.

**2. Path orders of the explicit build.** The scene states n <= 8. The first-hit camera reads b_k as path order
n = k, the second-hit camera as n = k + 1, and the backend passed the second-hit count to both, so first-hit
images of this scene held n <= 7. `CofloBackend._compose` now passes one order more to the first-hit build.
Frame mean of the state part against the reference, traced coupling at the `low` budget: -1.77 % before, -0.32 %
after.

**3. Link relation on a carrier with mesh surfaces** (`coflo/transport/links.py`, `links_kernels.py`,
`link_coupling.py`; `coflo/physical/tracing.py: segment_occluder`).
- Element areas. An element's area was the patch's area over 4^level, which holds on a chart that is uniform in
  area. The atlas charts of a mesh have an area density along u, so `Elements.share` now holds each element's
  share of its patch from the integral of `carrier.chart_density` (4^-level exactly on uniform charts; the levels
  of a weighted chart are sums of the finest one). On the cushion the flat quadrilateral of a level-4 cell has
  0.997 of the area the share gives (level 0: 0.845), and the existing rule for curved senders scales each cell
  to its true area.
- Mesh blockers. A mesh surface is a blocker with the bound of the box around its finest element corners. The
  segments of a link whose bundle can meet that bound are tested against the scene with the renderer's ray test
  (`adapter.scene.ray_test`), also when the link starts or ends on that mesh, since a mesh is not convex. The
  part of a segment within the reach of a curved end element is left out, because the flat cell that stands for
  the element is not on the surface. This test is ray casting against triangles; it runs when the relation is
  built or updated, not while a state is built. Analytic blockers keep their closed-form tests.
- Coupling of states on a weighted chart (`LinkCoupling`): a node's radiance is its value over its own mass
  (`carrier.node_mass`), and the mean of the state over a sender cell and the spread of a receiver cell's flux
  over the nodes are taken under the chart's density (`chart_cell_means`). This case raised
  `NotImplementedError` before.
- Element tables. Points, normals and tangents of all levels are read from one evaluation of the finest corner
  grid plus the finest centres, and a mesh point's frame comes with the point instead of a second lookup: 6.4 s
  to 2.7 s for this carrier (`sss`: 0.48 to 0.29 s). The tables of analytic surfaces are bit for bit as before.
- A relation without any blocker now builds (it failed on an empty list).
- `scene_coupling` gives the relation the scene's test when the carrier has a mesh; `CofloBackend._linked` admits
  mesh surfaces, so `cushion` takes the link coupling by default (`--coupling traced` gives the earlier build).

**4. Checks of the relation.**
- Unit radiance on every surface, one coupling step, against the traced coupling with 6.7e7 packets: total
  link / traced 0.9992; per surface 0.9966 (floor) to 1.0004; per cushion patch 0.963 to 1.035.
- The scene's own first response q, one coupling step: link / traced 0.9971 in total (0.9875 on the cube, 0.9920
  on the cushion). With receiver elements to level 2: 0.9977 (966 k entries against 758 k). With visibility
  elements to level 2: 0.9986 (1,667 k entries). The default settings were kept.
- A cube as a mesh with the scene's test against the same cube as an analytic box (closed form): what the floor
  takes from the ceiling agrees within 2e-3 per patch at a pose that is not in line with the segments' grid. At
  an axis-aligned pose with commensurate sizes, 211 of 1,952 segments graze an edge of the cube exactly; the
  closed form counts them as free and the ray test as hits.
- Rigid edits (cushion moved, cube turned, cushion moved and turned): `update()` takes 0.51 to 0.54 s against 7 s
  for a build from nothing at that time (tables 6.4 s), re-evaluates 46 k to 85 k leaves and rebuilds 147 k to
  266 k of 580 k. The entries have the same keys as a fresh build; 209 to 241 of 756 k coefficients differ, by
  at most 9.1e-13: a mesh's rest-frame tables are computed through the pose at which they are built, so they
  are equal to rounding, not bit for bit as for analytic surfaces.

**5. Images** (figure 01; state part = light of two and more interactions).

| build | state build | frame: image rms / mean vs reference | cushion: state error rms | seed difference, frame / cushion |
|---|---|---|---|---|
| traced coupling, draft | 2.2 s | 2.27 to 2.34 % / -0.39 to -0.55 % | 4.11 to 4.79 % | 1.31 % / 4.19 % |
| traced coupling, 128 x draft | 166.6 s | 1.89 % / -0.45 % | 1.51 % | one seed |
| link coupling, draft | 1.26 s (first build 4.5 s with the relation) | 2.20 to 2.23 % / -0.98 to -1.03 % | 1.95 to 2.01 % | 0.05 % / 0.06 % |

The frame rms holds the noise of the 64 camera samples in the camera's own part (1.3 to 2.0 % of the mean per
surface, measured against the `max_depth` 2 reference).
The link-coupled state is 1.5 to 1.6 % below the reference in the frame mean of the state part (traced 128 x:
0.3 %), which is the 0.997 per coupling step of item 4 over the orders.
After an edit through the backend (cushion moved to (-0.15, 0.15, 0.6), cube turned by 0.4 rad; figure 02) the
state build takes 1.82 s including 0.57 s for the relation's update, and the image differs from the reference of
the edited scene (8,192 spp) by 2.38 % rms, -0.86 % in the mean.
The grid partition (322 patches, also a weighted chart) builds with the link coupling as well; image mean 0.2109
to 0.2113 against 0.2093 for the atlas partition and 0.2114 for the reference. Not looked at further.

**6. The floor at the cube's base** (figure 03). Every build, the traced one at 128 x draft included, is too dark
on the floor next to the cube and on the lower edge of the cube's side face, where the reference shows no such
darkening in the light of two and more interactions. State error on the floor within 25 pixels of the cube
(2,813 pixels), rms / mean in % of the image mean there: traced 128 x 1.80 / -0.86, link coupling 3.25 / -2.12,
link coupling with visibility elements to level 2: 2.01 / -1.20. My reading, not verified: the floor's lattice
nodes under the cube receive no light, and a read next to the cube interpolates towards them; the traced
coupling also emits from those covered places into the 1 mm gap under the cube. The coarser visibility elements
of the link relation add to it. Not changed in this section.

**7. Tests.** `tests/test_coflo_links.py`, three new: an element's share follows the chart's area density (sums
to one, a level is the sum of the next one, 4^-level exactly on rectangles, share x patch area is the area of the
cell's quadrilateral); a mesh blocks as the box of its shape; the coupling on a weighted chart reads a uniform
radiance as itself and keeps the flux of every address. All 14 tests of the module pass, and the modules
`compose_total`, `first_hit`, `first_hit_renderer`, `material_readout`, `scene_state`, `mesh_carrier`,
`mesh_domain` and the functions of `test_coflo_readout.py`. Draft images of `sss` and `area` are as before the
change (largest pixel difference 4.8e-4 and 7.7e-7 of the mean; `sss` is not reproducible below that).

**Revisions.** On top of 9c17a436; the commit that carries this section. Environment as in section 18. No
checkpoint is used by this scene (compiled Lambert response, no generator).

**Limits and open items.**
- The mesh blockers use the renderer's ray test at relation build and update. Self-occlusion of a mesh closer
  than the reach of an element is not seen.
- The element tables hold every level for every patch: 1.56 M elements for 285 patches. A carrier with thousands
  of mesh patches needs a depth per patch; not done.
- One coupling step of the link relation passes on 0.997 of the traced one in this room at the default settings
  (item 4); the settings were not changed.
- The source state of the Playground builds is still traced (`source=False`), also here.
- The darkening at contact (item 6) is in every build of this room and was not examined in the other scenes.
- `glass` keeps the traced coupling (ray-interface domain).
- No HTML / PDF package for sections 17 to 20 yet; figures, `numbers.json` and manifests only.

## Addendum (2026-12-25, after the split): the reference of the cushion room is about 0.6 % too bright

The Mitsuba references of `area` (WL146C), `cushion` (this record) and `glass` (WL146F) were rendered in calls of 256
samples a pixel. WL145A (section 12) had found that calls of 64 and more are not reliable here and had set 16; I did
not keep to that. The peer session has now found the cause ([WL147](147_WORKLOG_FRAME_TIME_OF_THE_FIRST_HIT_READOUT.md), addendum, item 1): with recorded loops,
single-precision sums inside Mitsuba's film are wrong on this card, and the image shows it from 64 samples a call on.

- `cushion`: loop recording is not switched off in this room. The camera's own part of the CoFLO image (emitters and
  n = 1) is 0.9944 of the `max_depth` 2 reference over the image, and 0.9938 to 0.9949 in every tenth of the pixels by
  brightness: one factor, not a pattern. My reading: both references of this room are about 0.56 % too bright as a
  whole. With the factor taken out, which is an estimate because the factor comes from CoFLO's own camera part, the
  numbers of section 22 and section 21 for the draft image become:

  | `cushion`, rms / mean in % of the frame mean | as reported | reference times 0.9944 |
  |---|---|---|
  | total image, draft (section 22) | 1.23 / -0.70 | 1.01 / -0.14 |
  | state part, draft | 0.99 / -0.38 | 0.92 / -0.14 |
  | state part, traced coupling at 128 x draft | 0.98 / -0.14 | 0.98 / +0.11 |

- `area` and `glass`: their fixtures switch loop recording off (WL147, addendum, item 2). Without it the peer's check
  gives the right image mean for a call of 1,024 samples (0.9998; `results/coflo144/dev_scatter/p6_5080.txt`), and the
  note of 2026-12-04 in `experiments/ecro_d01/tracer_d01.py` calls the film exact at every sample count. I take these
  two references as right.
- `near` and `sss`: the fixture's own path tracer evaluates its values before it adds them up
  (`experiments/ecro86/pt86.py:291`); not affected.
- WL146: references and path-tracer rows use calls of 16 samples with a box filter; not affected.

No reference was rendered again, so the factor of `cushion` and the soundness of `area` and `glass` are not confirmed by
a new render. The estimate was made on the CPU from images saved earlier
(`results/coflo145/first_hit_dev/reference_check/estimate_from_saved_images.py` and `.log`, not tracked). The tables of this
record, WL146E, WL146F and WL146G keep the stored reference.

## Addendum 2 (2026-12-25): the references rendered again; the estimate of the addendum above is withdrawn

The owner approved new renders of the four references on 2026-12-25. Local RTX 5080, Mitsuba 3.5.1, Dr.Jit 0.4.6;
`results/coflo145/first_hit_dev/reference_check/render_again.py` (not tracked). Scene, sensor, integrator, seeds, sample
count and calls of 256 samples are those of the stored images; only `dr.JitFlag.AtomicReduceLocal` is off. The branch
moved from 36d7040d to 6ea257aa during the runs; those commits touch neither the scenes nor Mitsuba. Tables:
`compare_again.py`, `.log` and `.json` in the same folder; with the stored references the script gives the numbers of
`evaluation/146D/numbers.json` and `evaluation/146E/numbers.json` again.

| reference | samples | new / stored, image mean | by tenths of the pixels by brightness | rms difference, % of the mean |
|---|---|---|---|---|
| `cushion`, `max_depth` 2 | 16,384 | 0.99438 | 0.99373 to 0.99482 | 1.112 |
| `cushion`, `max_depth` 9 | 32,768 | 0.99974 | 0.99901 to 1.00070 | 0.331 |
| `area` | 65,536 | 1.00000 | 1.00000 to 1.00000 | 0.001 |
| `glass` | 16,384 | 1.00000 | 1.00000 to 1.00000 | 0.000 |

- `cushion`, `max_depth` 2: 0.56 % too bright, as estimated. The camera's own part of the CoFLO image is 1.00003 of
  the new image (0.99441 of the stored one; 4,096 samples).
- `cushion`, `max_depth` 9: right within 0.03 %. My reading that one factor holds for both references of this room was
  wrong, and with it the right-hand column of the table in the addendum above. Why the fault shows in the one image and
  not in the other was not examined.
- `area` and `glass`: the stored images are right; their numbers stand.

The total image is compared with the `max_depth` 9 reference alone, so its numbers hold nearly as reported. The state
part is compared with the difference of the two references, which was 0.64 % too small. So every build of this room is
further below the reference in the state part than reported, by about 0.3 points of the frame mean:

| `cushion`, frame, rms / mean in % of the frame mean, seed 100 | as reported | against the new references |
|---|---|---|
| total image, draft, camera of section 22 | 1.23 / -0.70 | 1.16 / -0.67 |
| total image, draft, camera of section 21 | 1.95 / -0.70 | 1.90 / -0.67 |
| total image, traced coupling at 128 x draft, same camera | 1.89 / -0.45 | 1.86 / -0.42 |
| state part, link coupling of section 20 | 1.39 / -0.69 | 1.43 / -0.98 |
| state part, link coupling, covered parts left out (section 21, the default) | 0.99 / -0.38 | 0.97 / -0.67 |
| state part, traced coupling, 128 x draft | 0.98 / -0.14 | 0.87 / -0.42 |
| state part, traced coupling, draft | 1.63 / -0.24 | 1.56 / -0.52 |

Statements of section 20 that change with it (the unit there is the mean of the region):
- Item 2, frame mean of the state part at the `low` budget: -2.40 % before (from the ratio of the two state references),
  -0.95 % after; reported were -1.77 % and -0.32 %.
- Item 5, state error on the cushion, rms: traced draft 4.12 to 4.72 %, traced 128 x 1.29 %, link coupling 1.90 to
  1.97 %. In the frame mean of the state part the link-coupled state is 2.1 to 2.2 % below the reference, the traced one
  at 128 x draft 0.9 % (reported: 1.5 to 1.6 % and 0.3 %). The traced build holds the same eight path orders as the
  reference; where its 0.9 % come from was not examined.
- Item 6, floor within 25 pixels of the cube: traced 128 x 1.89 / -1.15, link coupling 3.42 / -2.41, with visibility
  elements to level 2 2.13 / -1.49.

Not rendered again: the two references of the edited room (`edit_links.npz`, 8,192 samples in calls of 256; item 5 here and
item 5 of section 21). Their numbers compare total images with a `max_depth` 9 reference. Figures, `numbers.json` and the
tables of this record, WL146E, WL146F and WL146G keep the stored references; WL146E carries its table against the new ones.
