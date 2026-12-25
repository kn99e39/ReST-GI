# WL146A — First hit as the default execution order; read states; the sss diagnosis

Append-only record. Follow-up of WL146: the first hit becomes the default path, and the artifacts seen on the `sss`
scene are traced to their source.

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 17 of the former WL145 record. Its
evaluation folder is `evaluation/146A/` (before the split `evaluation/145/sss_state_diagnosis/`); that path is updated
in the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in
WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in
WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 17. First hit as the default execution order; read states; the sss diagnosis (development)

**Owner decisions of 2026-12-25 (verbatim).**
- About 07:35, after I had listed three groups of remaining work (group 3: default path to the first hit, ray-level
  records for the glass caustic, the defaults, continuation of narrow lobes, classification of WL141 to 145 and the
  closing point): "3번에 대해, 모두 진행해. WL145는 first hit을 Canonical CoFLO에 적용한 뒤 우리 Synthetoc Data에서
  Artifact가 관측되지 않는 시점에 닫는다고 생각하면 돼."
- While that ran: "그와 동시에 아키텍처 검토자 Agent를 하나 띄워 성능 향상에 대한 남은 후보군을 추리도록 해줘."
- About 08:50: "난 좀 잘테니 계속 진행하고 있어. 목표는 최대한 Reference에 비해 시각적으로 눈에 띄는 Artifact가
  없으면서(지금 128배 draft정도만 되어도 합격선) 성능을 진짜 할 수 있는 것들 다 해서 끌어올리는 것이야. 피어랑 소통도
  잘 하고."

My reading, not the owner's words: every item of group 3 is authorised and the design choices inside them are mine;
the first-hit readout becomes the default execution order of Canonical CoFLO; "Synthetic Data" means this project's
own scenes; the quality target is an image without a visible artifact against the reference, with the image of a
state built at 128 times the draft budget (preset `phase_d`) as the pass line; no error gate is frozen, the owner
judges from images.

**Stage A: defaults (commit 6236ee64).**
- `SpatialWeights(stratified=None)` stratifies whenever `per_node` is a square number (the stratified draw has the
  same expectation and the lower error measured in section 15); an explicit `False` keeps the plain draw. WL140's
  scripts use 64 per node, so a rerun of them on this branch draws stratified weights (told to the peer session).
- `coflo.physical.response_sampling.scene_lobes(adapter, carrier)`: the lobe half-angles of a scene's surfaces in
  one call; `FirstHitRenderer(lobes="measured")` uses it by default.
- `trace_first(min_lobe="bin")`: a lobe narrower than one direction bin (2 pi / nphi) is continued like a delta
  event by default; `None` continues delta events only. The owner's directive names delta scattering; the narrow
  lobe is continued for the same reason (the state cannot hold its angular detail), by measurement of the lobe and
  not by material type.
- `min_level` stays 0 and `lobe_floor` stays 1 / 4 (section 15 found no gain from other values on the fixture).
- All 29 `tests/test_coflo_*.py` files passed before the commit.

**Stage B: the first hit as the default path.**
- `TransportCamera.render(readout="first")` is the default: EMIT, L1 (with the medium's `q` on medium reads) and
  `H_<name>` read at the first hit; `readout="second"` keeps the earlier order unchanged. `_first_pass` holds the
  per-batch loop that `trace_first` and `render` share.
- `SceneState.image(camera, names, readout=None, ...)`: the image of a kept configuration by the first-hit order;
  `SceneState(read=...)` / `build(read=...)` keep read states.
- Playground: `Scene.readout = "first"`, `GlassScene.readout = "second"` (its camera pass `glass_camera.py`
  implements the second-hit order; `--readout first` runs it with the plain pass), option `--readout`, the state
  built by `coflo_total` (`explicit_total` without a generator) as one read state.
- `compose.explicit_total`: R = S (E1 + C b_2 + ... + C b_(orders - 1)) as one state with one final response.
- `compose._trim`: `coflo_total` lacked the release of Dr.Jit / torch cache that `coflo_response` has; after the
  generator step torch held 16.2 GB and the next responses ran in shared memory (27.9 s and 36 s instead of about
  1 s). With the release the near scene's build is back at 2.2 s.

**Read states (`coflo/transport/material_readout.py`, new).** At the first hit the camera reads the outgoing state at
the surface point itself. That state holds the material pattern (texture scale, boundaries between material groups)
only at the resolution of the spatial lattice, and the assembled readout joins nodes of neighbouring patches of
different materials, so textures and material edges were blurred (near: 61 of 1,306 patches hold two groups; area:
96 of 608 patches with a scale spread above 0.01). The read state removes both: the last response of a composition
is U_g = K_g W0 x for each material group g over whole faces, with W0 the closed-form projection between the two
hat lattices (no sampling), and the reader forms L(y, w) = scale(y) U_g(y)(y, w) with the group and scale of its
read point. Rows: one per patch for the face's most frequent group, one extra whole-face block per further group
on a face (near: 1,698 rows for 1,306 patches; sss: 1,582 for 1,274); domain rows hold the domain operator's
outgoing state with scale 1. A state layout keeps its own rows; a face with several groups is refused there.
`assembled(field)` dispatches to the field's own assembly.

**Checks.** All 30 `tests/test_coflo_*.py` files pass (2026-12-25 08:42 to 08:53; `test_coflo_readout.py` holds
plain functions, run directly: 4 pass); new: `tests/test_coflo_material_readout.py` (7 tests: W0 against a sampled
mean, row layout, the read equals the material of the read point times a smooth response, a material boundary
inside a patch stays sharp where the assembled outgoing state blurs it, layout rows equal dense rows), a first-hit
image test in `test_coflo_scene_state.py`, `explicit_total` against the sum of the explicit orders in
`test_coflo_compose_total.py` (1e-5), the renderer test with the read state.

**Playground, both readouts** (backend only, local RTX 5080, 256 x 256, 64 camera samples, preset draft, one state
build per readout, start pose). Image mean first against second / state build first against second:
near -0.39 %, 2.2 s / 3.7 s; area +0.09 %, 1.2 / 1.7 s; sss -1.44 %, 3.5 / 6.2 s; cushion -0.94 %, 2.2 / 1.9 s;
glass (`--readout first` by hand) -0.24 %, 2.4 / 2.2 s. Near, four builds in a row and frames of 2 samples: first
hit 2.1 to 3.6 s, trace 30 ms, read 25 ms; second hit 3.7 to 9.5 s, trace 30 ms, read 20 ms (the build time grew
from build to build in both; not looked into). Textures and checker edges are sharp at the first hit; the image has
none of the bright isolated pixels of the second bounce estimate. Not compared with a path-traced reference yet.

**The sss room at the first hit** (owner, on seeing the draft image: is this the state, or the defect of the 139
series again, pointing at `evaluation/139A/dev_stage2/sss0_medium_first_bounce_n1_every_dev_kernel_vs_reference_with_error_maps.png`).
Figures and manifest: `evaluation/146A/` (sources `results/coflo145/first_hit_dev/sss_state_diagnosis/`).
State part of the image, seed 100, relative RMS against the mean of two medium-budget builds, on the sphere / on
the back wall:

| state build | sphere | wall | build |
|---|---|---|---|
| draft (1 x 2^20) | 8.5 % | 3.7 % | 3.4 s |
| draft, medium application alone with 32 x atoms | 2.9 % | 3.7 % | 43.9 s |
| draft, traced coupling and source alone with 32 x launches | 6.7 % | 0.8 % | 11.5 s |
| medium (8 x 2^22) | 1.2 % | 0.4 % | 49.0 s |

- The petal pattern on the sphere is sampling noise of the medium application (2^20 atoms at draft), shaped by the
  sphere's patch grid; the blotches on walls are sampling noise of the traced coupling. Two seeds differ by 9.8 %
  on the sphere at draft and 2.4 % at medium. Both patterns are the same with the second-hit readout and at commit
  476a8206 (second hit, sphere: 6.2 % against the working tree at draft, 1.0 % at medium, which is the seed-to-seed
  level), so neither the first-hit change nor a return of the WL139 kernel defect: the canonical medium is still
  the v2 atom kernel with per-address product and the assembled readout. At phase_d (188 s) the sphere keeps the
  faint point at the pole of its grid that WL139D left by the owner's decision.
- Independent of the budget (profile correlation 0.97 between seeds, 0.99 between medium and phase_d): rays on the
  back wall. Read without a camera, the wall's state is smooth as a mean over the 64 bin-centre directions; read
  toward the camera it shows rays that meet at the camera's foot point on the wall (ratio of the two: standard
  deviation 0.88 %; mean by bin 0.951 to 1.050). The state on this diffuse wall is not constant over the outgoing
  direction. The rays are plain in `single`, weaker in `explicit`, not visible in `learned`. That the dense
  compiled operator K (`sss_operators.pt` of WL139 Phase C) is the origin is my inference, not shown.
- `evaluation/146` looked cleaner for three reasons that hold for its figures 02 to 08: its
  `traced` and `links` columns use the explicit orders b_2 to b_12 (no learned generator), its coupling is the link
  relation (no sampling) or 32 launches, and its room has no medium and a light panel far from the walls.

**Architecture reviewer agent** (one read-only agent, nothing run; estimates from stored numbers). Thirteen
candidates, by estimated gain: the camera read without the host-side address path (53 ms to 12-18 ms in torch,
5-10 ms inside the kernel); state layouts on the link-coupling / `coflo_total` path (edit 278 to 120-140 ms, state
10-30 x smaller where coarse classes apply); mesh carriers (chart index, stored records, link relation on meshes;
LR3 build 74 s to 40-50 s); host-side share of the relation update (80 to 35-45 ms); response application (pruned
rotation form, W first, no read-modify-write; 110 to 30-40 ms per edit); link coupling apply with cached footprint
weights (48 to about 20 ms); state traffic and one summed read state; frozen kernels by a Dr.Jit upgrade (a
dependency change); incremental first stage; reuse of pose-free generator factors; closed-form spatial weights on
constant-scale patches; relation scale above about 1,000 patches; stratified emitter sampling. Its optimistic sum
for an edit is 60 to 130 ms against 278 ms. It corrected my brief: the fixture room has 288 patches, not 128.

**Revisions.** Stage A: 6236ee64. Stage B: the commit that carries this section, on top of 6236ee64. Local RTX 5080,
Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6. Development runs, nothing frozen.

**Limits and open items.**
- No path-traced reference of the Playground scenes at the first hit yet; the browser, edits and refine rounds were
  not run with the first-hit readout.
- The read state does not resolve a variation of the response shape inside one material group; the material lookup
  of a mesh read traces one probe ray per record (cushion: state read 336 ms against 120 ms on the last 16-sample
  frame).
- Layouts with several material groups on a face are refused by `MaterialReadout`.
- The glass caustic at the first hit has the resolution of the state's lattice (ray-level records not built yet).
- Draft-budget noise of the state (medium application, traced coupling) and the rays on walls, as above.
- `docs/Architecture.md` still says "Runtime optimization is paused."; left as it is (the owner's sentence to change).

