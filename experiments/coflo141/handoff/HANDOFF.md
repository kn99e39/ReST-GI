# WL140 mesh carrier: state at hand-over to WL141 (2026-12-23, WL140 session)

Nothing of WL140 is committed. The files are the main-tree working files over HEAD 7b46deef; `sha256.txt` beside this
note lists them. The main tree is consistent, not mid-edit. All group A and group M files are byte-identical to the
frozen snapshots on which WL140's requalification, retention and scene chains run (`snap_spaceship` on LabServer69);
the server chains never read the main tree.

## 1. Files

Group A, carrier and scene interface (Stage A). Usable without Stage B:
- `coflo/geometry/mesh.py` (new): `MeshData`, `partition`, `closed`, `MeshChart`.
- `coflo/geometry/surfaces.py`: kind `mesh`, `two_sided` (mesh or rect), `locate/address` arguments `w`, `prim`, `patch`,
  `patch_side`, `mesh_chart`, rest-frame transform of meshes.
- `coflo/physical/mesh_scene.py` (new): `surface_specs`, `budget_sizes`, `ShapeRecord`, `BsdfResponse`, `MeshSceneAdapter`.
- `coflo/physical/tracing.py`: `Incidence.prim`, `Departure.prim`, `sided`, `facing`, `intersect` calls `facing`.
- `coflo/physical/response_sampling.py`: `locate(..., patch=)` and `facing` in `point_response`.
- `coflo/rendering/transport_camera.py`: non-square film, environment emitter on escape, `facing` at x1 / x2, triangle
  index in the x2 records and in `_query`.
- `coflo/rendering/film.py`, `coflo/scene.py`: `(width, height)` resolution; contract text.
- `coflo/transport/relations.py`: one line, `form_factors` passes `w` and `prim` to `locate`.
- `tests/test_coflo_mesh_carrier.py` (10 tests).

Group M, mixed files (carrier lines and Stage B additions together):
- `coflo/transport/coupling.py`: `encode(..., prim=None)`, `encode_incidence` passes `inc.prim` (carrier);
  `divide_field`, `couple_stream` (Stage B; `divide_field` falls back to `field.values`, `couple_stream` is only
  called for host-resident states).
- `coflo/training/targets.py`: `prim` passed to `encode` (carrier); `divide_field` (Stage B).
- `coflo/transport/generator.py`: `PatchGeometry` uses `locate(..., patch=patch)` (carrier: without it the frames of
  back-side mesh patches are those of the front); the rest is Stage B and imports `coflo/transport/layout.py`.

Group B, scalable state: `coflo/transport/layout.py` (new), `field.py`, `compose.py`, `operator.py`,
`scene_state.py`, `coflo/training/global_training.py`, `tests/test_coflo_layout.py`. `coflo/transport/readout.py`
carries one WL140 guard (the spatial pass of `assemble_values` skips faces of kind `mesh`).

Group A alone, on the committed versions of the M and B files, gives a working carrier, tracer and camera for
states on the dense lattice, except that `encode` then lacks the `prim` argument (point-only addressing, slower and
ambiguous at coincident triangles) and `PatchGeometry` lacks the patch hint. Taking A + M needs `layout.py`
(import in `generator.py`). A + M + B is the tested set.

Tests: `tests.test_coflo_mesh_carrier` 10 OK (CPU local and LabServer69; GPU on LabServer69 with the package suite,
41 OK) on these bytes. After the WL139D adoption merge only `tests.test_coflo_readout` and `tests.test_coflo_layout`
were rerun locally (CPU, 18 OK).

## 2. Interface

- `SurfaceSpec(shape_id, kind, to_world, patch_size, mesh=None, two_sided=False)`; kind `mesh` takes
  `MeshData(vertices [V,3], faces [F,3], normals [V,3] or None)` in the object frame; `to_world` is the reference
  pose (4x4 tuple). From raw arrays: `SurfaceCarrier([SurfaceSpec("id", "mesh", IDENTITY, 0.25, MeshData(V, F, N))],
  device=...)`. From a Mitsuba scene: `specs, records = surface_specs(scene, mi, patch_size, back="open" |
  "two_sided", sizes={shape_id: patch_size})`, or `MeshSceneAdapter(scene, patch_size, back=, sizes=, budget=)`
  (`adapter.specs`, `adapter.records`, `adapter.shape_index(si)`, `adapter.rays(seed, spp)`, `adapter.resolution`).
  The adapter builds a table on `"cuda"`; `surface_specs` and the carrier itself run on the CPU.
- Registration: a mesh surface is ONE entry of `carrier._faces`: `(surface index, "mesh", None, None, None, chart.NP,
  1)`, so its patches are the contiguous range `face_base[f] .. face_base[f] + chart.NP`. `carrier._charts[i] =
  (MeshChart, inverse reference transform)`. Inside the range: `chart.G` front patches, then (two-sided) `chart.G`
  back patches over the same regions; `carrier.patch_side` is True on back-side patches. The `nu x nv = NP x 1` of
  the face entry is not a grid: consecutive patches are not neighbours.
- `carrier.locate(surface, p, w=None, prim=None, patch=None) -> (patch, u_p, v_p, t, b, n)`. `w`: direction away from
  the surface on the addressed side, selects the back-side patches of a two-sided surface by its sign against the
  local shading normal (front when absent). `prim`: triangle index of a ray hit, gives the normal class directly.
  `patch`: known patch of the point (points made by `rays`), fixes side and patch. Primitives ignore `prim`; a
  two-sided rectangle uses `w` / `patch`.
- `carrier.address(surface, p, w, prim=None) -> (patch, bin, q[n,4] = (u_p, v_p, zz, pp), cos)`.
- `carrier.rays(patch, bins, q) -> (world point, world normal, direction away from the surface)`.
- `MeshChart.locate(x, w, prim, patch, tolerance=1e-3)`, `.points(patch, u, v)`, `.parent(patch, u, v)`,
  `.summary()` (areas, dropped area), `.fallbacks` (count of nearest-patch look-ups).
- `Incidence(surface, point, toward, flux, front, prim)`, `Departure(packets, surface, point, prim)`;
  `tracing.facing(adapter, si, index, direction)` flips the shading frame of back-side hits on two-sided specs and
  turns the geometric normal to the arrival side.
- Frames on a mesh are per point: normal = interpolated vertex normal (face normal without vertex normals), tangent
  = chart axis a projected off the normal. Direction bins and in-bin coordinates are relative to that local frame.

## 3. Known properties, defects and open items

Measured (worklog 140, sections 2.2, 2.3, 5.4 to 5.8):
- Patch area sum = mesh area on LR3 / BMW27 / Spaceship (dropped area <= 6e-12); address round trip within 1e-5 of
  position; no nearest-patch fallback on the three scenes; rigid edits keep addresses (unit test).
- Patch counts are not bounded by `patch_size` on curved or detailed meshes: a patch is (grid cell, one of six
  dominant-normal classes). Patches below 1 % of the cell area: LR3 2.5 %, BMW27 10.2 %, Spaceship 0.14 %. On the
  Spaceship hull the mean patch area is 0.01 at patch size 0.25 (cell face 0.0625).
- Overlapping layers: patches are not split by connectivity; the section segments of the sweep chart are ordered by
  midpoint, so the chart is one-to-one and area-preserving but not continuous across layers. Exposed and buried
  layers of one cell and class share one patch and its spatial lattice.
- `back="open"`: closed meshes have no back-side patches. Flux that a two-sided material scatters there: BMW27 0.2
  to 0.3 % of the arriving flux at orders 2 to 4 (interpenetrating parts), LR3 and Spaceship below 1e-4. The tracer
  absorbs hits on the shading back of specs that are not two-sided: at most 0.3 % of carrier hits on Spaceship.
- Round-trip direction outliers above the 99.9th percentile (LR3 5.9 deg, Spaceship 24 deg): a point mapped back
  within 1e-5 of a crease lands on the neighbouring triangle, whose shading normal differs.
- Point-only addressing (no `prim`) costs 4 to 11 s per million points on the 3090; with `prim` 0.2 to 0.7 s.

By construction, not measured:
- Neighbouring patches do not share nodes in general. u = 0 / 1 lie on the cell planes of the chart axis a only where
  the patch spans the cell; v = 0 / 1 are the ends of each section along b, which on a partly covered cell or at a
  class boundary are not cell planes. Across a class boundary the chart axes (c, a, b) permute.
- The tangent (chart axis a projected off the normal) is discontinuous across dominant-normal classes, so the
  azimuth of the direction bins jumps there. The lumped per-patch readout does not depend on it; a conforming
  (assembled) readout would. No assembled readout exists for mesh patches or for states on a `StateLayout`
  (`SceneState.read` raises for them; they are read with `readout="lumped"`).
- Non-rigid edits and re-tessellation are outside the carrier.

Spaceship control deficit, what I attribute to the carrier partition (development evidence, CPU emulation, 5.8):
- The hull has near-range occlusion far below the patch scale: 22 to 31 % of cosine rays from hull points are
  stopped within 0.02 scene units (patch 0.25, node spacing 0.0625). A state averaged over a patch reads low where
  the camera path reads it. Spatial projection alone (exact state, exact angles, the carrier's own `address` and
  `rays`, lumped hat lattice): n2 0.962 (pipeline 0.955), n3 0.895 (pipeline 0.777); finer carrier (0.125) n3 0.928;
  LR3 0.996.
- Not attributed: a remaining factor of about 0.87 at the second and later events. Ruled out by measurement:
  lattice resolution, patch-less back sides, shading-back absorption, emitter scattering, shading-normal asymmetry,
  the tracer's total hull flux at the second event (1.02 to 1.05 of path traced).

## 4. Scenes

Loader: `experiments/coflo140/scenes.py`, `load(name, mi)` with names `lr3`, `bmw27`, `spaceship`, `devroom`.
- `spaceship`: `datasets/Spaceship/scene.xml` (in the repository, owner data, read only), 1280 x 720.
- `lr3`: `~/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml` (present on this PC and on LabServer69;
  environment variable `COFLO140_LR3`), 640 x 360.
- `bmw27`: `~/bmw27_scenes/scene_v2_noglass/scene_bmw27_noglass.xml`: on LabServer69 only, not on this PC
  (`COFLO140_BMW27`).
- `devroom`: built in code (rectangles, four cubes, area light, constant environment), seconds.
Probes: `experiments/coflo140/carrier_probe.py` (CPU partition statistics), `carrier_check.py` (GPU round trip,
patch map and chart images). Mitsuba 3.5.1 keeps one shape per XML shape; other versions were not checked.
