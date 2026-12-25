# WL147 — Frame time of the first-hit readout in the Playground

Append-only record. New number: the aim changes from the image to the time of a frame (camera pass and state read);
the images stay as they are. There is no reviewer package (no evaluation folder) for this record yet.

**Split from WL145 (owner decision, 2026-12-25).** This file holds sections 23 to 30 of the former WL145 record. The
text is unchanged. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in WL145A, 13 in WL145B, 14
to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in WL146F, the addendum to 22
in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 23. Chart lookups on mesh surfaces by strips of the sweep parameter (development)

2026-12-25. Local RTX 5080, canonical code (`coflo/geometry/mesh.py`, `coflo/geometry/atlas.py`), Playground scene
`cushion` at the draft budget. Owner order of the morning (verbatim in the memory note of this batch): keep going, no
visible artifact against the reference, raise the performance by every feasible item. This is the first item: the
state read of `cushion` took 335 ms for 16 samples a pixel against 38 to 62 ms in the other scenes (section 22).

**1. Where the time went.** `results/coflo145/first_hit_dev/mesh_address_strips/` (`prof.py`, `stages.py`; the
numbers of this item are the terminal output of the runs before the change, not kept as files): of the 330 ms of one
read of 1,048,569 records, `carrier.address` took 314 ms and the state evaluation 16 ms. Inside the
address, `AtlasChart._coords` took 294 ms. It gives the chart coordinate v of a point as the share of the patch's
section at the point's sweep parameter a that lies before the point, and it summed that section over every piece of
the patch for every point. The cushion's chart has 69 patches and 77,085 pieces, 1,117 pieces a patch on average and
2,444 at most; a line of constant a meets a few dozen of them.

**2. Change.** `MeshChart._strips()` (called when a chart is made; `AtlasChart` inherits it) cuts the a-range of
every patch into equal strips and lists, in piece order, the pieces whose a-range touches each strip (margin 1e-9 of
the patch's range). The number of strips of a patch is two over the mean share of the patch's a-range that one piece
covers, at most the number of pieces, so the lists hold about three entries a piece. `_batches(g, a)` hands out the
list of the strip of a in place of all pieces of the patch. Used where a is known and only the pieces that the line
meets count:
- `AtlasChart._coords` (points to chart coordinates: the camera's read, every `address`). The pieces that the line
  does not meet add zero to the section, so the sums are the same. The piece of the point is taken among the listed
  ones; a point that lies on none of them (distance above zero: rounding, or a patch taken from another part of its
  triangle) is taken again over all pieces of its patch, as before.
- `AtlasChart._place` (chart coordinates to points: `rays`, `points`, `parent`). A line that meets no listed piece is
  taken again over all pieces.
- `MeshChart._slope`, new, for `density` (`carrier.chart_density`: element shares of the link relation and the link
  coupling, the cover mask).
Not changed: the area below a (`_below`, `_sweep`, `_table`, node masses), which needs every piece below a, and the
grid partition's `MeshChart._evaluate` / `points`.

**3. Same results** (`check2.log`, `images.log`). The same 400,000 points per chart through both paths (strips, and
all pieces with `b_piece = None`): same patch for every point, u equal, v within 5.6e-16, frames equal; the inverse
map within 8.3e-17. Read of the camera records: same patch and bin for all 1,048,569, coordinates within 4.4e-16;
one record of the cushion's 68,194 goes to the sweep over all pieces (`stages.log`). Images of three builds at equal
seeds: state part within 4.5e-08, camera part identical. After an edit (cushion moved, cube turned 0.4 rad), the
updated state equals that of a fresh backend as before (0.0000 %, 769,562 entries; `edit_check.log`).

**4. Times** (`cushion_alternating.log`: old and new in turn, twice, three seeds each; `check.log`, `per_chart.log`).

| `cushion`, draft | all pieces | strips |
|---|---|---|
| state read, 16 samples a pixel | 336 to 337 ms | 65 to 66 ms |
| `carrier.address`, 1,048,569 records | 312.9 ms | 43.9 ms |
| `chart.points`, 400,000 points on the cushion | 1,624.7 ms | 110.6 ms |
| first build | 4.30 to 4.32 s | 1.78 to 1.79 s |
| of it `link_relation` | 3,099 to 3,110 ms | 619 to 621 ms |
| of it `exposure` | 99 to 100 ms | 51 to 52 ms |
| later builds | 0.90 s | 0.83 s |
| of them `state_source` | 147 to 148 ms | 76 to 79 ms |
| build after the edit (section 21: 1.12 s, `link_update` 235 ms) | | 1.03 s, `link_update` 197 ms |

The lists: 4,408 strips, 229,339 entries (3.0 a piece), 52 pieces a strip on average and 172 at most. Of the 43.9 ms
of an address, the cushion's 68,194 records still take 28 ms (22 ms in `_coords`), the cube's 195,347 records 6 ms and
the three analytic surfaces 10 ms for 785,028 records. Finer strips (four and eight over the mean share: 43.6 and 39.4
pieces a strip, 383,413 and 691,813 entries) gave 42.9 and 43.8 ms; the rate stays at two.
`state_assemble` of the first build went from 128 to 130 ms to 178 to 183 ms; not examined (later builds show no such
stage above 50 ms in either arm).

**5. Tests.** `tests/test_coflo_atlas.py`, one new (`test_strips_of_the_sweep_parameter_give_the_sweep_over_all_pieces`):
on the five test meshes, rays, rays on the rim of the patches, chart densities, triangle indices and addresses (with
and without the triangle hint) are the same with the strips and with all pieces (1e-12; indices equal), and the lists
hold at most four entries a piece. The module's 29 tests pass, and `mesh_carrier` (10), `mesh_domain` (12),
`exposure` (5), `links` (14), `first_hit` (9), `first_hit_renderer` (3), `playground` (17), `scene_state` (6),
`material_readout` (7).

**Revisions.** On top of 8ae41a69; the commit that carries this section. Environment as in section 18.

**Limits and open items.**
- A patch whose pieces all span its a-range gets two strips and no gain; the memory of the lists is bounded (about
  three entries a piece) in every case.
- The cushion's records cost 0.33 µs each in `_coords` against 0.01 µs for a record on an analytic surface: the
  section is still summed piece by piece inside the strip.
- `_below` and `_sweep` (area below a; `uniform_u`, node masses, the area chart of the grid partition) still visit
  every piece of a patch.

## 24. A column index that already existed; frame times of the five scenes; the material of the camera's hits (development)

2026-12-25. Local RTX 5080, canonical code, Playground scenes at the draft budget, 256 x 256. Same owner order as
section 23.

**1. Correction to section 23: the canonical code already had an index of the same kind.** After the notice of
05e237f3 the peer session (WL140 / WL144) pointed out `coflo/geometry/mesh_columns.py` (`accelerate(carrier)`, from
WL144, in this branch since the merge 802d4f38): it cuts the sweep range of every patch into 256 columns and
replaces `_coords` and `_place` of an atlas chart (`ColumnAtlas`) and `_evaluate` and `points` of the grid
partition's area chart (`ColumnChart`). It is opt-in: only `experiments/coflo144/lego_run.py` and
`tests/test_coflo_mesh_domain.py` call it; `SurfaceCarrier` and the Playground did not. I had not looked for it
before writing the strips, so section 23 repeats its idea for the atlas chart. Measured side by side on the cushion
room in one process (`mesh_address_strips/columns_vs_strips.log`):

| cushion room | all pieces | strips (section 23) | columns (`accelerate`) |
|---|---|---|---|
| `carrier.address`, 1,048,569 records | 312.9 ms | 43.8 ms | 45.2 ms |
| `chart.points`, 400,000 points on the cushion | 1,624.7 ms | 106.0 ms | 91.0 ms |
| entries of the lists, both charts | | 229,435 over 4,456 strips | 710,655 over 23,808 columns |
| pieces a list on the cushion, mean / most | 1,117 / 2,444 | 52.0 / 172 | 39.5 / 170 |

Same patch and bin for every record, coordinates within 4.4e-16, points within 8.3e-17. The two do the same thing at
the same speed. What 05e237f3 changed in effect is that the default path has such an index without a call, with a
table a third the size, and that `density` uses it. The sentence of section 23 that the grid partition's
`_evaluate` / `points` visit every piece holds for the default path only; with `accelerate()` they use columns.
With `accelerate()` the column classes replace `_coords` / `_place`, and the strips serve their fallback rows and
`density`. Open: one index in place of two. Not done here: `mesh_columns.py` and its test belong to the peer's
uncommitted work (`tests/test_coflo_mesh_domain.py`).

**2. Frame times and build stages before this section** (`frame_and_build_times/frames.py`, `base_*.log`; a frame
is one camera pass of 16 samples a pixel and its state read, median of six frames after the kernels are compiled;
builds: the second and third of three).

| scene | camera pass | state read | frame | later builds | largest build stages |
|---|---|---|---|---|---|
| `area` | 9 ms | 34 ms | 43 ms | 0.82 s | response 0.38 s, coupling 0.18 s |
| `cushion` | 5 ms | 59 ms | 64 ms | 0.82 s | response 0.50 s, coupling 0.19 s |
| `near` | 31 ms | 50 ms | 81 ms | 3.27 / 3.95 s | response 0.93 s, coupling 0.60 / 0.86 s, state to host 0.39 / 0.55 s, assemble 0.28 s |
| `sss` | 20 ms | 59 ms | 79 ms | 5.86 / 6.23 s | response 3.81 / 3.95 s, coupling 0.55 / 0.58 s, state to host 0.35 s, assemble 0.26 / 0.33 s |
| `glass` | 51 ms | 35 ms | 85 ms | 2.06 s | (traced coupling; response and coupling steps 0.12 to 0.42 s each) |

The state read is the larger part of a frame in four of the five scenes.

**3. The material of the read points from the camera's hits.** A read state (`MaterialField`, section 17) applies
the material at the read point: its group picks the row, its scale (albedo texture) multiplies the read. It asked
the `group_scale` function for both at the address of every record, and the functions of the fixture scenes
(`experiments/coflo139/scenes_b.group_scale_fn`) and of mesh scenes (`MaterialGroups.group_scale`, textured groups)
answer by mapping the address back to a point (`carrier.rays`) and casting a ray at it from 1 mm above the surface:
one inverse chart map and one more ray for a point the camera has just hit (`read_material_at_hit/parts_before.log`:
10 to 13 ms of the 35 to 58 ms of a read in `area`, `near`, `sss`, `glass`).
- `TransportCamera(material=)` (also an attribute): a function (si, surface index, active) -> (group, scale) at a
  surface interaction. The first-hit pass evaluates it at the read points inside its kernel and keeps the result
  in the records (`samples["material"]`); `read()` hands it to a state that takes it (`reads_material`), and
  `MaterialField.radiance(..., material=)` then skips the lookup. A camera without the function, and a state that
  does not take the material, work as before. `_batch`, `_excursion_light` and `glass_camera.py` are untouched.
- Functions: `MaterialGroups.at_hit` (mesh scenes; `FirstHitRenderer.image` uses it when its spatial weights were
  built with a `MaterialGroups`), `coflo_playground.scenes.Scene.hit_material` (the fixture's `group_scale_fn` at an
  interaction). The cushion room's `group_scale` is a table lookup by surface, so it keeps that
  (`hit_material` returns None). Switch of the Playground: `backend_coflo.HIT_MATERIAL`.

**4. Results** (`read_material_at_hit/check.log`, `sss_records.log`; `frame_and_build_times/hit_material_*.log`).
- `area`, `near`, `glass`: the same group for every record, scales within 2.0e-08; state image within 4.8e-07.
- `sss`: 319 of 1,247,163 records differ, all on the floor within 2.83 cm of the point where the sphere rests, in 34
  pixels. That is where the sphere is less than 1 mm above the floor: the lookup's ray started inside the sphere and
  returned the sphere's group for a floor point. The camera's hit gives the floor's group. State image: rms
  difference 0.013 % of the mean, largest difference 0.017 at those pixels.
- Frames, old and new in turn in one process (`check.log`), and as a run of its own (`hit_material_*.log`):

| scene | camera pass | state read | frame, before -> after |
|---|---|---|---|
| `area` | 9 -> 10 ms | 34 -> 24 ms | 43 -> 34 ms |
| `near` | 31 -> 34 ms | 50 -> 36 ms | 81 -> 70 ms |
| `sss` | 20 -> 23 ms (26 in the separate run) | 59 -> 42 ms (44) | 79 -> 64 ms (70) |
| `glass` | 51 -> 52 ms | 35 -> 25 ms | 85 -> 77 ms |
| `cushion` | 5 ms | 59 -> 61 ms | 64 -> 66 ms (no change of path; run-to-run) |

**5. Tests.** `tests/test_coflo_first_hit.py`, one new (`test_the_camera_keeps_the_material_of_its_read_points`): on
a room with a textured floor the camera's records hold the group and the texture value of every read point, equal to
`MaterialGroups.group_scale` at the records' addresses (groups equal; scales within 1e-4 except at texel borders,
under 0.2 % of the records); `read()` hands them to a state that takes them and to no other; a camera without the
function keeps no material. The module's 10 tests pass, and `playground` (17), `first_hit_renderer` (3),
`material_readout` (7), `scene_state` (6), `medium_through` (3), `compose_total` (2).

**Revisions.** On top of 05e237f3; the commit that carries this section. Environment as in section 18.

**Limits and open items.**
- What is left of a read of about 1 M records: the address (14 to 22 ms; 44 ms in `cushion`) and the evaluation of
  the state (10 to 15 ms: 16 nodes of three channels a record in float64).
- `trace_first(reads=)` would read the state at fewer samples a pixel than the camera's own part takes (the read is
  then cheaper in proportion, the edges of the state part in a frame noisier); not used, it changes what a frame
  shows at equal samples.
- `Scene.hit_material` repeats the fixture's rule (`scenes_b.group_scale_fn`, not edited); the check of item 4 is
  what ties the two.
- `sss` build: three medium applications of about 1.2 s, two of them with 16 exits an atom (section 18); no cheaper
  form found by reading the operator.

## 25. The address of the camera's read points inside the first-hit kernel (development)

2026-12-25. Local RTX 5080, canonical code, Playground scenes at the draft budget, 256 x 256. Same owner order as
section 23.

**1. What it is.** After section 24 the largest part of a state read on analytic surfaces was `carrier.address`
(`read_material_at_hit/parts_before.log`: 13.7 to 22.1 ms of a read in `area`, `near`, `sss`, `glass`): the hit
points leave the camera's kernel as tensors and go through the carrier's per-surface and per-face loops in float64.
The map itself is closed form on a rectangle, a box and a sphere.
- New `coflo/physical/carrier_address.py`: `CarrierAddress(carrier, double=False)`, the map of
  `SurfaceCarrier.address` (`locate` + `direction_coords`) for rectangles, two-sided rectangles, boxes and spheres as
  Dr.Jit operations over tables of the carrier's faces and poses (made again when a pose has changed);
  `carrier_address(carrier, double)` keeps one per carrier and precision. Points on mesh surfaces come back as not
  addressed (`known` False).
- `TransportCamera`: the first-hit pass calls it at its read points inside the kernel that holds the hits and keeps
  (known, patch, bin, q) in the records (`samples["address"]`); `read()` fills the records the kernel left open
  (mesh surfaces) from `carrier.address` once per record set (`_addresses`) and `_query(address=)` skips the
  carrier. Class attribute `kernel_address`: True (single precision), "double", False (the path before).
  `_batch`, `_excursion_light`, the second-hit `trace()` and `glass_camera.py` are untouched.
- Precision, my choice: single by default. The hit points are single precision; double arithmetic in the ray
  kernel costs 1.5 to 3.9 ms a frame more than single on this GPU (table below) and the images differ by 2.4e-06
  at most. With "double" the addresses equal the carrier's to rounding.

**2. Agreement with `carrier.address`** on the records of one camera pass (16 samples a pixel;
`read_kernel_address/check_single_*.log`, `check_double_*.log`; the state image is the read of the same records
through both addresses).

| scene | records | addressed in the kernel | single: other cell | single: q, max difference | single: state image, max difference | double: other cell | double: q, max difference |
|---|---|---|---|---|---|---|---|
| `area` | 977,192 | 100 % | 0 | 1.2e-04 | 7.7e-07 | 0 | 1.6e-14 |
| `cushion` | 1,048,569 | 74.9 % (the rest is the mesh) | 1 (bin) | 3.0e-06 | 1.5e-08 | 0 | 3.6e-15 |
| `near` | 1,048,509 | 100 % | 2 (bin) | 2.5e-06 | 2.4e-06 | 0 | 3.6e-15 |
| `sss` | 1,247,163 | 100 % | 0 | 7.0e-04 | 1.9e-06 | 0 | 5.7e-14 |
| `glass` | 994,873 | 100 % | 1 (bin) | 2.9e-06 | 1.2e-06 | 0 | 3.6e-15 |

The records with another cell in single precision lie within 1.7e-06 of a cell edge (in units of the cell), all on
surface 0; no record has another patch. The state images of "double" equal the carrier's exactly (difference 0).
Not looked at: which coordinate carries the 1.2e-04 and 7.0e-04 of `area` and `sss`.

**3. Frames**, old and new in turn in one process, two rounds each (same logs; camera pass + state read = frame, ms).

| scene | no kernel address | single | double |
|---|---|---|---|
| `area` | 10.3-10.5 + 23.6 = 33.9-34.2 | 14.3 + 10.3-10.4 = 24.6-24.7 | 16.7-16.8 + 10.4 = 27.1 |
| `cushion` | 4.7-4.9 + 60.1-61.1 = 64.9-65.9 | 6.9 + 50.3-50.4 = 57.3 | 8.4 + 50.4-50.5 = 58.8 |
| `near` | 34.0-34.8 + 35.9-36.6 = 70.3-70.6 | 38.8-39.3 + 14.1-14.2 = 52.9-53.5 | 41.7-42.7 + 14.0-14.1 = 55.7-56.7 |
| `sss` | 22.8-23.4 + 41.9-42.3 = 64.8-65.7 | 26.8-26.9 + 17.2-17.4 = 44.1-44.2 | 28.5-28.8 + 17.4 = 45.9-46.1 |
| `glass` | 51.5-52.3 + 24.2-24.4 = 75.8-76.7 | 55.5-55.6 + 10.6 = 66.1 | 58.3-59.2 + 10.8 = 69.0-70.0 |

The camera pass grows by about 2 to 5 ms with the single-precision address. Of that, handing the seven more arrays to
tensors is 0.5 to 0.8 ms (`trace_parts_single_area.log`, `trace_parts_single_near.log`: pass without the address
10.2-10.5 / 33.9-34.0 ms, with constant addresses 10.8-11.0 / 34.4-34.8 ms, with the address 14.2-14.3 /
38.9-39.4 ms); the rest is the arithmetic and table reads in the kernel, which run for every lane of the pass.
Not reduced here.

**4. Tests.** New `tests/test_coflo_carrier_address.py` (4): on a carrier with a rectangle, a two-sided rectangle, a
box, a sphere and a mesh sheet, at 40,000 points away from cell edges, the single-precision kernel gives the
carrier's patch and bin and q within 5e-05, the double one q within 1e-10, the mesh points come back open, and a
new pose of the box and the sphere is followed. Passed after the change: carrier_address 4, first_hit 10,
first_hit_renderer 3, playground 17, scene_state 6, medium_through 3, material_readout 7, compose_total 2,
mesh_carrier 10, exposure 5, links 14, layout_domains 6, mesh_domain 12, transport_b1 4.

**5. Limits.** The cushion room's read is still 50 ms: its mesh records (25.1 %) go through the chart lookup of
section 23. The kernel address is not used by the second-hit `trace()` nor by `glass_camera.py`. Timings are of
this GPU only.

## 26. What bounds the camera pass; tables of the sections between the vertices of a mesh patch (development)

2026-12-25. Local RTX 5080, canonical code, Playground scenes at the draft budget, 256 x 256. Same owner order as
section 23.

**1. The first-hit camera pass does not depend on its lanes up to a million of them** (`camera_pass_depths/`).
- One pass at 1, 4, 16, 64 samples a pixel in one batch (`lanes_area.log`, `lanes_near.log`): `area` 13.1 / 13.3 /
  14.4 / 22.9 ms, `near` 40.1 / 39.3 / 40.4 / 60.1 ms (65,536 to 4,194,304 lanes).
- `near` by depth of the pass's loop (`depths_near.log`): three depths with 100 %, 38.91 % and 0.00 % (30 lanes) of
  the 1,048,576 lanes still on their way take 13.7, 13.7 and 10.2 ms.
- Python profile of ten passes of `near` (`prof_near.log`; 0.708 s under the profiler): 1.36 million Python calls;
  cumulative time in the fixture's response code `eval_pdf` 0.223 s, `eval` 0.130 s, `sample` 0.124 s, `bind`
  0.111 s; `CarrierAddress.__call__` 0.083 s; `drjit.detail.eval` (the kernels) 0.069 s.
- Reading: Dr.Jit 0.4.6 records every operation of a kernel in Python on every call, and that
  recording is the larger part of a pass; the GPU work of a million lanes is the smaller part. The response code
  that dominates `near` is the fixture's (`experiments/ecro86`, `experiments/coflo139/fixtures.py`: the Playground's
  test scenes bind it), not canonical code; the cushion room, which binds the canonical `BsdfResponse`, has a pass
  of 7 ms. Not changed.
- **Correction to section 25, item 3:** the 2 to 5 ms that the kernel address adds to a pass are mostly the
  recording of its operations (the same at 65,536 lanes), not "arithmetic and table reads ... for every lane" as
  written there. What the double variant adds on top was not separated.
- Tried and not kept: going on with the lanes still on their way alone after each depth (compaction of rays,
  weights, pixels and generator states). Same sums and records (`compact_cmp_near.log`, `compact_cmp_sss.log`:
  EMIT and L1 differences 0, equal record counts and weight sums), no gain: `near` 38.8-40.4 ms without, 39.9-40.6
  with (16 samples a pixel), 58.3-60.1 against 60.0-62.6 (64); `sss` 12.1-12.3 against 12.1-12.2 and 18.2-18.3
  against 18.2-18.3. A depth with 30 lanes costs the 10 ms of its recording either way
  (`depths_compact_near.log`: 14.4 / 14.0 / 10.0 ms at 1,048,576 / 407,971 / 30 lanes).
- A fact that follows, no default changed: more samples a pass are nearly free in the pass up to about a million
  lanes, and 64 samples a pixel in one batch cost 22.9 ms (`area`) and 60.1 ms (`near`) where four passes of 16
  cost 58 and 162 ms. The Playground traces in batches of at most 16 samples a pixel; the state read grows with
  the records, and reading fewer records than samples (`trace_first(reads=)`) is an open decision.

**2. Tables of the sections between the vertices of a patch** (`coflo/geometry/atlas.py`, `AtlasChart._sections`).
The chart coordinate v of a point on a mesh patch is the weighted length of its line of constant a before the
point over the whole weighted length of that line; `_coords` and `_place` found both by a sweep over the pieces of
the strip of a (section 23; 52 pieces a strip on the cushion, lists padded to 64 and 121).
- Between two neighbouring values of a at which a patch has a vertex, a line of constant a meets the same pieces in
  the same order, and every section length is linear in a. The tables keep, for every such interval and every
  piece that crosses it, the weighted length before the piece at the two ends of the interval (entries of an
  interval in their order along b), and the whole length at the two ends.
- `_coords`: the piece of a point among the pieces of its split triangle in the patch (a second small table), the
  interval of a by bisection in the patch's vertex values, one entry by a search of (interval, piece), linear in
  a. `_place`: the interval, then a bisection in its entries.
- Left to the sweeps of section 23, which stay as they were (`_coords_sweep`, `_place_sweep`): intervals in which
  the order along b is not the same at both ends (pieces overlapping in the chart), pieces without area, points
  off the pieces they may take, lines that meet no piece, and charts above `SECTION_ENTRIES` (8,388,608) entries.
  Switch: `AtlasChart.sections`.
- `coflo/geometry/mesh_columns.py` (the peer's column index) overrides `_coords` / `_place` and calls these only
  for the rows it leaves; it is untouched, and so is the grid partition's `MeshChart`.

**3. Results on the cushion room** (`mesh_section_tables/`).

| | sweeps (section 23) | tables |
|---|---|---|
| tables of the cushion (69 patches, 77,085 pieces) | | 40,835 intervals (40,766 usable), 1,628,442 entries (21.1 a piece, at most 108 in an interval) |
| `carrier.address`, the 263,541 mesh records of a pass | 34.0 ms | 20.5 ms |
| of it `_coords` (`mesh_address_strips/stages.log`, `stages_cushion.log`) | 24.7 ms | 11.4 ms |
| `chart.points`, 400,000 (patch, u, v) on the cushion | 143.7 ms | 32.0 ms |
| the same on the cube (48 pieces) | 12.9 ms | 3.4 ms |
| state read of a frame (16 samples a pixel) | 50.2 / 50.7 ms | 37.2 / 37.2 ms |
| frame | 57.1 / 57.8 ms | 44.1 / 44.2 ms |
| first build | 1.77 / 1.78 s | 1.56 / 1.57 s |
| of it the link relation | 617 / 621 ms | 457 / 462 ms |
| later builds | 0.81-0.82 s | 0.81 s |

(`check_cushion.log`; frames and builds: `frames_cushion_tables{0,1}_run{1,2}.log`, each arm a process of its own,
two rounds in turn.) Same patch and bin for all 263,541 records, q within 4.2e-13; points within 3.3e-14, normals
within 2.2e-13; equal image mean of the last frame to the 8 digits printed. Rows left to the sweep: 1 of the
68,194 cushion records (a point off the pieces of its triangle in the patch; that one row costs 1.9 ms), 5,104 of
the 400,000 (patch, u, v), which include 100,000 on the rims u or v = 0 or 1.
What the table lookup costs now (`parts_cushion.log`): 3.4 ms for the cube's 195,347 rows and 5.5 ms for the
cushion's 68,194, 0.45 and 1.16 ms of it the bisection (3 and 12 steps); the rest is, by my count of the code and
not measured one by one, some 200 tensor operations of about 20 microseconds each, whatever the row count.

**4. Tests.** `tests/test_coflo_atlas.py`: new `test_tables_of_the_sections_between_vertices_give_the_sweeps` (five
meshes: same triangles, patches and bins, points, normals and q within 1e-10 of the sweeps; the sweeps take fewer
than 400 of 40,000 lookups and fewer than 3,000 of 60,000 inverse lookups); the strips test now switches the
tables off so that it still compares the sweeps. Passed: atlas 30, mesh_carrier 10, mesh_domain 12 (with the
peer's columns), exposure 5, links 14, playground 17, first_hit 10, first_hit_renderer 3, scene_state 6,
carrier_address 4.

**5. Limits.** The tables hold 40 bytes an entry and about 21 entries a piece on the cushion (65 MB); the count
grows with the pieces a patch has along a, and a chart above the limit gets none. The read of the cushion room is
still 37 ms: about 20 ms of it the address of the mesh records (a quarter of the records), which is tensor
operations at a fixed cost each. Timings are of this GPU only.

## 27. The state evaluation of the read; the kernel address cut to the surface kinds a carrier has (development)

2026-12-25. Local RTX 5080, canonical code, Playground scenes at the draft budget, 256 x 256. Same owner order as
section 23.

**1. The state evaluation of a read** (`read_state_evaluation/parts_area.log`: 9.3 of the 9.9 ms of a read of
977,180 records in `area`): the stencil of the hat lattice 4.79 ms, the sum over the 16 nodes 2.63 ms, the gather
of the node values 0.75 ms, their conversion to double precision 0.74 ms.
- `HatLattice.stencil` (`coflo/transport/lattice.py`) built the 16 weights as a product over an [n, 16, 4] array and
  the 16 indices as a sum over one; it now builds the weights axis by axis as outer products and the indices as
  one base index plus 16 constant offsets. Same indices; the weights differ in the last bit on the GPU (1.1e-16 in
  double precision; equal on the CPU): 4.81 -> 1.55 ms for 977,180 points. The stencil is shared by every part of
  the code that writes or reads a hat lattice, so the states of a build change in their last bits too
  (`compare.log`: state values within 5.5e-12, 4.5e-08 of their rms, in `area`, `cushion`, `near`).
- `FunctionalField.radiance` and `MaterialField._lumped` took the node values to double precision, divided by the
  node volumes, multiplied by the weights, summed, divided by the measure of the cell and went back to the
  precision of the values. Now: one weight a node in double precision (hat weight over node volume over measure),
  then one product sum over the 16 nodes in the precision of the values (single; a half-precision state is summed
  in single). The result was single precision before as well; the sum itself is now rounded in single.
- On the same state and the same records in one process, old and new code in turn, three rounds
  (`same_state_*.log`):

| scene | state read before | now | state image, max difference | largest relative difference |
|---|---|---|---|---|
| `area` | 10.3-10.5 ms | 6.4 ms | 3.0e-08 | 1.8e-07 |
| `cushion` (addresses of the mesh records already filled) | 16.4 ms | 10.8 ms | 1.5e-08 | 1.2e-07 |
| `near` | 14.0-14.1 ms | 8.4 ms | 2.4e-07 | 1.2e-07 |
| `sss` | 17.2-17.4 ms | 11.3-11.5 ms | 2.4e-07 | 1.2e-07 |
| `glass` | 10.5 ms | 6.5-6.6 ms | 2.4e-07 | 2.4e-07 |

  (relative difference: over pixels above 1 % of the image mean.)
- Seen on the way, not from this change: two builds of `sss` and of `glass` at the same seed differ
  (`compare.log`, one build with the code before and one after: state image rms 0.004 % and 1.05 % of the mean,
  where `area`, `cushion`, `near` agree to 2.4e-07). For `glass` that is the traced coupling (section 19); for
  `sss` it was not looked into.

**2. The kernel address by the kinds of the carrier** (`coflo/physical/carrier_address.py`). Section 26 found that
what the address costs in a pass is the recording of its operations. It now records only the cases its carrier
has: no face search without a box, no side test without a two-sided rectangle, no sphere part without a sphere;
the frame of a flat face comes orthonormal from the table (tangent, bitangent, normal); the nearest face of a box
is found from the axis along which the object-space point lies nearest to +-1 and the sign there, in place of a
search over the six faces (the table checks that the faces are those of the unit cube, else the search stays).
- Agreement with `carrier.address` as in section 25 (`kernel_address_kinds/check_*.log`): `area` and `sss` every
  record, `cushion` 1, `near` 2, `glass` 1 record with the neighbouring bin, no other patch; state images within
  2.4e-06.
- What the address adds to the camera pass (the same logs; without / with, two rounds): `area` 10.2-10.3 ->
  13.4 ms (3.8-4.0 ms more before, 3.1-3.2 now), `cushion` 4.5-4.7 -> 6.0 ms (2.1 before, 1.3-1.5 now), `near`
  33.4-33.7 -> 38.2-38.3 ms (5.2-5.5 before, 4.5-4.9 now), `sss` 22.9-23.7 -> 26.3-26.4 ms (3.4-4.1 before,
  2.6-3.5 now), `glass` 52.1-52.5 -> 55.4-55.7 ms (3.2-4.1 before, 2.9-3.6 now).

**3. Frames after sections 25 to 27** (the `True` rows of `kernel_address_kinds/check_*.log`: camera pass + state
read of one pass of 16 samples a pixel; the column of section 24 is the table of its item 4).

| scene | after section 24 | now | camera pass + state read now |
|---|---|---|---|
| `area` | 34 ms | 19.8 ms | 13.4 + 6.4 |
| `cushion` | 66 ms | 37.6-37.7 ms | 6.0 + 31.6-31.7 |
| `near` | 70 ms | 46.8 ms | 38.2-38.3 + 8.5 |
| `sss` | 64 ms | 37.7-38.0 ms | 26.3-26.4 + 11.4-11.5 |
| `glass` | 77 ms | 61.9-62.3 ms | 55.4-55.7 + 6.6 |

**4. Tests.** All 33 `tests/test_coflo_*` modules passed with the changes of item 1 (247 tests ran; one module holds
none). After item 2: carrier_address 4, first_hit 10, first_hit_renderer 3, playground 17, scene_state 6,
medium_through 3, material_readout 7, layout 19.

**5. Limits.** The general face search of a box is no longer exercised by a test (every box of the carrier is the
unit cube). What is left of a frame is the camera pass in four of the five scenes, most of it the recording of
the fixture response code (section 26), and in the cushion room the address of the mesh records.

## 28. The excursion through a dielectric object: fewer rounds, fewer lanes (development)

2026-12-25. Local RTX 5080, canonical code, Playground `glass` at the draft budget, 256 x 256. Same owner order as
section 23.

**1. What it was.** After section 27 the camera pass of `glass` was 55 ms of a frame of 62 ms. The profile of ten
passes (`camera_pass_depths/prof_glass.log`): 0.552 of 0.720 s under the profiler inside
`coflo.physical.tracing.dielectric_walk`, with 34 ray queries and 78 kernel evaluations a pass. The walk ran its 32
rounds (`max_internal`) as 32 kernels over every lane of the pass, while 3.48 % of the lanes are on their way after
the first depth (`depths_glass.log`) and a walk has nothing left inside after 11 rounds.

**2. What changed** (`coflo/physical/tracing.py`).
- The walk stops at the round after which no lane is inside (`EARLY_EXIT`). The random stream is advanced by what
  the rounds left out would have drawn (3 numbers a round, 5 with the light connections of a rough object), so the
  caller draws the same numbers after the walk as before.
- When fewer than half of the lanes given are active (`COMPACT_BELOW = .5`), the walk takes the active lanes alone,
  each with its own random stream (gathered state and increment, so the same numbers), and puts the exits back; a
  call without an active lane returns at once.
- The state of the random stream is evaluated with each round, so the kernels after the walk do not depend on the
  number of rounds (without this every round count compiled kernels of its own: 103 to 122 ms a pass until all
  counts had been met).
- The function keeps its signature and what it returns; its body is now `_dielectric_rounds`. Callers: the
  first-hit pass and `_excursion_light` of `TransportCamera`, `scatter` of the light tracer, and the Playground's
  `glass_camera.py` (the peer's; untouched).

**3. Results** (`dielectric_walk_rounds/`).

| `glass` | all rounds, all lanes | early exit | early exit, active lanes |
|---|---|---|---|
| first-hit camera pass (`check_glass_first.log`, two rounds in turn) | 55.1 / 55.3 ms | 37.5 / 37.5 ms | 31.9 / 31.9 ms |
| second-hit camera pass, `GlassCamera` (`check_glass_second.log`) | 158.4 / 156.4 ms | 127.4 / 128.8 ms | 118.0 / 115.7 ms |
| frame, first hit (`builds_glass_first_{0,1}.log`, a process each) | 60.8 ms (54.3 + 6.5) | | 37.6 ms (31.1 + 6.5) |
| frame, second hit (`builds_glass_second_{0,1}.log`) | 178.4 ms (158.3 + 20.1) | | 137.2 ms (116.9 + 20.4) |
| later builds, first hit | 2.03 s | | 2.02-2.03 s |

- Same pass at the same seed, all rounds over all lanes against the new walk. First hit: sums of EMIT, the medium
  count and the open count equal, L1 within 1.9e-09, the same 994,839 records and pixels, weights equal, points
  within 1.2e-07 (the kernels over the gathered lanes round differently in the last bit). Second hit: all sums,
  the 860,147 records, points and weights equal.
- The builds do not change: the Playground's dielectric is a domain operator, which does not use this walk.
- A walk now costs 11 rounds of about 2 ms; what a round costs is its recording.

**4. Tests.** New `tests/test_coflo_dielectric_walk.py` (3): a smooth sphere and a rough cube among 60,000 rays;
early exit, active lanes, and both, against all rounds over all lanes: same exits (points, directions, weights
within 1e-05; flags and triangles equal), the same next number of the caller's stream; the same with the light
connections; a call without a lane on glass. The first version of the change failed it: a direction given once
for all lanes was gathered by lane; the walk now broadcasts such inputs. Passed with the final code:
dielectric_walk 3, dielectric_roulette 5, optical_room 2, first_hit 10, playground 17, transport_b2 5,
mesh_domain 12, scene_state 6. Passed before the broadcast fix and not run again after it: transport_b2c 2,
b2c_atoms 12, b2e 7, materials_b2d 3, layout 19, layout_domains 6, package 6, records 8.

**5. Frames of the five scenes now** (16 samples a pixel, camera pass + state read): `area` 13.4 + 6.4 = 19.8 ms,
`cushion` 6.0 + 31.6 = 37.6 ms, `near` 38.2 + 8.5 = 46.8 ms, `sss` 26.3 + 11.4 = 37.8 ms (all four from section
27), `glass` 31.1 + 6.5 = 37.6 ms.

## 29. The response of the tour rooms: what a pass records of the closure (development)

2026-12-25. Local RTX 5080, canonical code, Playground `sss` and `near` at the draft budget, 256 x 256, 16 samples a
pixel. Owner order of 2026-12-25 about 08:50 (keep going; no visible artifact against the reference, the image of a
state at 128 x draft as the pass line; every feasible performance item).

**1. What it was.** After section 28 the camera pass of `sss` was 26 ms of a frame of 38 ms, that of `near` 38 ms of
47 ms. The profile of ten `sss` passes on a draft state (`camera_pass_depths/prof_sss.log`, 0.402 s under the
profiler): 0.115 s in the closure's `eval_pdf` (three calls a pass), 0.064 s in the fixture's `bind` (two), 0.051 s
in `sample` (one), 0.032 s in the Playground's material function (two); all of it fixture code under `experiments/`
(`coflo139/fixtures.py`, `fnto_compiled83/closure83_dr.py`, `ecro86/pt86.py`). Three things were recorded that the
scene has no use for:
- every material of `sss` is the diffuse base alone (weights and probabilities of all seven GGX lobes are zero in
  all rows, the entry factor is one, eta is one); each evaluation still recorded the seven lobes, the refraction
  and the entry factor, and each bind 104 lookups by lane;
- the pass recorded the response sample (with one more evaluation) at every depth, although no surface of `sss`
  continues by its response (no delta response, no narrow lobe; the pass goes on only through the medium);
- the patch of a hit, from which the material follows, was looked up twice a depth: by the response and by the
  material function of the read records.

**2. What changed.**
- New `coflo/physical/lobe_closure.py`: the closure of the tour rooms as a physical response in canonical code
  (`LobeMaterials(states, used)`, `.bind(material)` gives `sample` / `eval`), the values of the ER arm of the WL83
  runtime closure term by term. It looks once at the materials a scene uses: a lobe whose weight and probability
  are zero in all of them is not recorded, the refraction not without an inner lobe, the entry factor not where it
  is one everywhere; a number that is the same in every used material is a constant of the kernel; the rest is
  looked up when a term first needs it.
- `coflo_playground/scenes.py`: `TourScene` binds this response to its fixture (`_lobe_response`, switch
  `lobe_closure`; the fixture file is untouched, its `bind` is replaced on the instance). The patch found for the
  response is kept for the material function of the same hit.
- `coflo/rendering/transport_camera.py`, first-hit pass: the response sample is recorded only when a path can
  continue by a response (a delta response or a narrow lobe). The random numbers are drawn as before.

**3. Results** (`lobe_closure_response/`). A process each, in turn (old, new, old, new), three rounds of nine passes
on a draft state; "old" is the fixture's response with the sample recorded at every depth.

| camera pass | old | new |
|---|---|---|
| `sss` (`pass_sss.log`) | 26.1 / 26.1 / 25.9 and 26.6 / 26.0 / 26.4 ms | 15.0 / 14.9 / 14.9 and 14.8 / 15.1 / 14.8 ms |
| `near` (`pass_near.log`) | 39.3 / 38.4 / 39.3 and 38.6 / 39.1 / 39.2 ms | 35.8 / 35.2 / 36.5 and 35.6 / 36.4 / 36.4 ms |

- Same pass at the same seed, old against new (`compare_sss.log`, `compare_near.log`): the sums EMIT, L1, medium
  and open, and the 1,247,138 (`sss`) and 1,048,499 (`near`) read records (surface, point, direction, weight,
  pixel, medium flag, material group and scale) are equal bit for bit.
- `near` gains little: two of its materials use all seven lobes, so nothing of the closure is left out there;
  what it saves is the second patch lookup. Its profile with the new response
  (`camera_pass_depths/prof_near_lobe_closure.log`): the pass runs 3.4 depths on average, each recorded in full,
  and the depths after the second are reached by about 30 lanes of a million (section 26).
- Frames (`frames_sss.log`, `frames_near.log`): `sss` 15 + 12 = 27 ms (37.8 ms after section 28), `near`
  36 + 8 = 44 ms (46.8 ms).
- Profile of ten `sss` passes with the new response (`camera_pass_depths/prof_sss_lobe_closure.log`): 0.211 s
  under the profiler; the largest parts are now the kernel address (0.037 s) and the fixture's patch lookup
  (0.030 s).
- A material with lobes is equal to the same rows with nothing left out only to the last bit (the test below):
  the compiler fuses a product and a sum into one rounding where they meet, and leaving a term out changes where
  they meet. In the two scenes the result is bit for bit that of the fixture's response.

**4. Tests.** New `tests/test_coflo_lobe_closure.py` (3): the values against the formula in double precision for
four materials (diffuse, an outer lobe, outer and inner lobes under a layer with an entry factor); what is left out
against the same rows with nothing left out (bit for bit without lobes, 2e-6 with); the sample's weight times
density against the value, and the mean weight against the integral of the value over the hemisphere (within 2 %).
All 35 `tests/test_coflo_*` modules passed with the final code (253 tests).

## 30. The depths of the first-hit pass as one recorded loop (development)

2026-12-25. Local RTX 5080, canonical code, Playground scenes at the draft budget, 256 x 256, 16 samples a pixel.
Same owner order as section 29.

**1. What it was.** Section 26 found that the camera pass costs by what Dr.Jit records in Python on each call, not
by its lanes. The pass ran depth by depth, and every depth was recorded in full again: the `near` pass runs 3.4
depths on average and up to 5 (`depth_loop/recordings.log`), the depths after the second for about 30 lanes of a
million, each at the price of the first.

**2. Probe** (not kept as a file; run from the shell on the Cornell box of Mitsuba, 2^20 lanes, four depths, a
thousand idle operations a depth). Dr.Jit 0.4.6 records the body of a recorded loop (`mi.Loop`) once, whatever the
number of iterations, when every state variable changes in the body; with a state the body leaves alone (the
increment of a `PCG32` given whole) it records the body twice. Scatters and scatter-adds inside the loop give the
sums of the Python loop (double accumulators; a single-precision scatter-add of many lanes into few cells loses
updates in this version, inside or outside a loop, which is why `_sum` accumulates in double). 9.4 ms against
32.8 ms for the Python loop.

**3. What changed** (`coflo/rendering/transport_camera.py`).
- `_batch_loop` / `_loop_pass`: `_batch_first` with all its depths in one recorded loop. State: ray origin and
  direction, weight, the active and "camera's emitter" flags, depth, the generator's state (not its increment), the
  number of read records of the lane, and the three values of the shared emitter estimate where the responses
  have a density.
- The read records are written into slots of each lane inside the loop and taken out once after it: one slot a
  lane, two with the crossing of the medium. A lane that needs more: the batch is run again with one slot more,
  and the carrier keeps the number.
- The counts of medium and open lanes are sums of the kernel, like EMIT and L1.
- The stratified numbers of the first depth are selected by the depth; the random stream is left where the pass
  depth by depth leaves it, so every lane draws the numbers it drew before.
- When it is used (`_loops`): once a batch depth by depth has gone past its first depth on this carrier (kept with
  the carrier: `_first_hit_responses`), where Dr.Jit's loop recording is on, and without a dielectric object (its
  walk runs rounds of its own; open). A pass that ends at its first depth is one recording either way. Switch:
  `TransportCamera.depth_loop`.
- Order of the records: lane by lane within a slot, where the depths list them depth by depth. The sums of a read
  do not depend on it (checked below on the frame image).

**4. Results** (`depth_loop/check_<scene>.log`: one draft state, the two ways in turn, three rounds of ten frames,
then the same frame both ways).

| | depth by depth | one recorded loop |
|---|---|---|
| `near` camera pass | 36.4 / 35.5 / 36.2 ms | 15.7 / 14.8 / 14.7 ms |
| `near` frame | 45.7 / 43.9 / 44.6 ms | 25.0 / 23.2 / 23.1 ms |
| `sss` camera pass | 14.9 / 15.2 / 15.0 ms | 10.3 / 10.4 / 10.4 ms |
| `sss` frame | 27.6 / 26.7 / 26.4 ms | 23.3 / 21.7 / 22.1 ms |

- `near` and `sss`: the sums EMIT, L1, medium and open, the read records brought into one order (1,048,499 and
  1,247,138: surface, point, direction, weight, pixel, medium flag, triangle, material, address) and the image of
  the frame are equal bit for bit.
- Body recordings a pass (`recordings.log`): `near` 5 depth by depth, 1 as a loop.
- `cushion`: its paths end at the first depth; the loop is not used (`check_cushion.log`: 6.0 ms both ways).
- `area`: its fixture switches Dr.Jit's loop recording off (its material is a network evaluated in torch, which
  cannot sit inside a recorded kernel loop), so the loop is not used there (`check_area.log`: 13.3 to 14.0 ms both
  ways, everything equal). Before that rule the loop ran there unrecorded, as a kernel a depth: same time as
  depth by depth, the image within 5.1e-05 (rms 3.4e-07), 11,823 of 61,082 records with a point in another last
  bit (`check_area_loop_unrecorded.log`, `differences_area.log`).
- `glass`: unchanged (31 ms a pass); the walk through the object is the open part.

**5. Tests.** `tests/test_coflo_first_hit.py`: new class `DepthsAsOneLoop` (2): a mirror floor and a narrow-lobe
floor (whose emitter estimate is shared with the continuation) depth by depth and as a loop: one body recording a
batch against more, the sums, the records and the read of a uniform state within 1e-4; fewer reads than samples;
a diffuse room keeps the depths. `tests/test_coflo_medium_through.py`: `test_the_crossing_in_one_recorded_loop`:
two read points a lane, the same pass both ways, and a pass that starts with one slot is run again with two.
All 35 `tests/test_coflo_*` modules passed with the final code (256 tests).

**6. Frames of the five scenes now** (camera pass + state read): `area` 13.4 + 6.3 = 19.7 ms, `cushion`
6.0 + 31.6 = 37.6 ms, `near` 14.7 + 8.4 = 23.1 ms, `sss` 10.4 + 11.7 = 22.1 ms, `glass` 31.1 + 6.5 = 37.6 ms
(section 28).

## Addendum (2026-12-25, after the split): two corrections to section 30

Nothing was run for this addendum. It rests on the peer session's files, on the code and on earlier output.

**1. Why a single-precision scatter-add lost updates (item 2).** The peer session (WL140 / WL144) reproduced the loss and
found its cause: `dr.JitFlag.AtomicReduceLocal`, on by default, first adds up the lanes of a warp, for float32 adds only.
Its measurement on this PC's RTX 5080 (`results/coflo144/dev_scatter/p5_5080.txt`, not tracked; 2^20 lanes, a kernel that
traces rays, three runs each): the sum is 2.00 times the exact one with 4 and with 16 lanes a cell, 1.50 times with 256
and 0.08 times with 65,536. It is exact with the switch off, in double precision, with integers, and for values that were
evaluated before the scatter. On an RTX 3090 it is exact in every case (`p5_3090.txt`; card, driver and system differ
between the two). Section 30 called it a loss "in this version"; it is seen on this card only.
- Camera pass: `TransportCamera` adds up in double precision. Its images and the times of this record are not affected.
- `coflo/rendering/film.py`: `render_frame` evaluates before it scatters; exact in the peer's check.
- References: the fault also reaches Mitsuba's own film. [WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md), addendum, goes through the references; one is
  affected (`cushion`, about 0.6 % too bright).

**2. Why the loop is not used for `area` (item 4).** Item 4 says that the fixture switches loop recording off because its
material is a network evaluated in torch. That reason was a guess of mine and is wrong. The fixture imports the D01
tracer: `experiments/ecro_opt128/render128.py` sets `D01_LOOP_RECORD=0`, and `experiments/ecro_d01/tracer_d01.py` then
switches `LoopRecord` off, because with recorded loops the film of `mi.render` came out wrong on this card (its note of
2026-12-04; by its description the fault of item 1, which I have not shown). The measurements of item 4 stand. Whether
the loop works for `area` with loop recording on was not tried.

## Addendum 2 (2026-12-25): which reference the fault touches

Item 1 above says that the reference of `cushion` is about 0.6 % too bright. The references were rendered again with the
switch off: only the `max_depth` 2 reference of that room is ([WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md),
addendum 2). The `max_depth` 9 one, `area` and `glass` are right within 0.03 %.
