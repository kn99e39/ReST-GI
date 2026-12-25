# CoFLO playground

An interactive viewport on top of the canonical `coflo` package. You move the
objects or the lights of a scene by hand, and the panel shows how long
each part of the answer took: the preview frame, the state build and the two
edit latencies.

The playground is a consumer of `coflo`. It adds no transport code and changes
nothing in `coflo/` or `experiments/`. It is a tool, not an experiment: its
numbers are for looking at behaviour, not for a worklog.

## Status

| Part | Checked |
|---|---|
| Engine loop, HTTP server, browser client | Yes, on the CPU stand-in scene (`tests/test_coflo_playground.py`; pointer and key input through headless Chrome) |
| Pose rule for the WL101 rooms (`rules.py`) | Yes, against every WL100 configuration and light row |
| In-place editing against a full rebuild (`--selfcheck`) | Yes for `near`, `sss` and `area`: same object ids, same direct image (relative L2 below 2e-7), same patch centres and normals |
| State build after a sphere move, in place against rebuild | `near` and `sss`: the differences shrink with the budget as sampling noise does, and the image means agree within 0.1 %. Not run for `area` |
| Browser on a CoFLO scene | `near`: sphere drag, state rebuild, the three channels (with the second-hit readout, before the first-hit readout became the default) |
| First-hit readout (the default; `--readout`) | Backend only, outside the browser: `near`, `sss`, `area`, `cushion` and, with `--readout first`, `glass`; one draft state build each at the start pose, 256², 64 samples per pixel. The image mean differs from the second-hit readout by −1.4 % (`sss`) to +0.1 % (`area`). `sss` also with the `medium` and `phase_d` budgets. Not checked: the browser, edits, refine rounds, and accuracy against a path-traced reference |
| Link coupling and the camera-side medium crossing (defaults of the first-hit readout; `--coupling`) | Backend only, outside the browser: draft state builds of all five scenes at the start pose, three seeds each. `sss` and `near` against path-traced references (4,096 samples per pixel): image mean −2.0 % and −1.6 %. `cushion` (mesh surfaces in the relation) against a path-traced reference with the same path length (8 interactions, 32,768 samples per pixel): image mean −0.7 %; the same after one edit through the backend (cushion moved, cube turned; the relation and the cover mask are updated, not rebuilt): −0.6 %, and the state equals that of a backend made at the edited pose. Not checked: edits of the other scenes through the backend, the browser, refine rounds |
| `glass` with the `train_glass.py` components (generator selected at step 18,000 of 20,000) | Backend only, outside the browser: one draft state build at the A_SPH configuration and one after a rebuild with the sphere and light moved inside the trained range (about 2.5 s per build, 7 to 9 GB peak); the direct, state and total images are finite. Server start and one fetch of the viewport page, without a state build. Not checked: the browser, a state build from the server, budgets above `draft`, and accuracy against a path-traced reference |

| `cushion`, both partitions | In-place editing against rebuild for a move and a turn: same object ids and patch indices, direct image within 2e-8 relative L2. State built at the start pose (`draft`, `medium`) and at one moved pose (`draft`): the mean of the n ≥ 3 part is 0.989 to 0.995 of a path-traced reference with the same path length. Browser with the grid partition: drag, turn, state rebuild |
| Patch view | Patch lookup on every CoFLO scene: the pixels of each movable object show only patches of that object. Browser on `cushion`: borders, colours, index under the pointer, colours after a drag |

One draft state build of `area` ran and gave finite images; it was not compared
with a reference. Not checked: the `host` memory mode, and refine rounds on a
CoFLO scene.

The camera pass of `glass` is `glass_camera.py`, not the plain
`TransportCamera`. Light that reaches the floor through the glass is followed
from the lamp and splatted into the image, and reflection and transmission at
the glass are both followed. The plain pass finds that light only by chance, so
white pixels kept appearing around the caustic while the image accumulated.
Both passes have the same mean within the sampling error (n <= 2 image, the
default and one moved configuration); a 4 spp frame at 256² took 148 ms instead
of 106 ms on the RTX 5080. It assumes one glass sphere, one sphere light and
otherwise diffuse surfaces.

`glass` keeps the second-hit readout as its default, because that is the
readout `glass_camera.py` implements. `--readout first` runs it with the plain
first-hit pass: the light through the glass is then read from the state on the
floor, and the caustic has only the resolution of the state's lattice.

A state build is not bit-repeatable: two builds of one scene with one seed
differ by about the sampling noise of the budget. The cause was not looked
for.

## Start

From the repository root, with the environment that runs WL139:

```powershell
$env:PYTHONUTF8 = 1
external/8dna26/.venv-cu128/Scripts/python.exe -u -m coflo_playground --scene near
```

Then open `http://127.0.0.1:8139/`. `--open` opens it for you.

### Short command

`bin/CoFLO` does the same from any directory, with `--tailnet` switched on (see
below) and every option passed on:

```powershell
CoFLO --scene near                  # http://127.0.0.1:8139/ and the tailnet address
CoFLO --scene near --no-tailnet     # this machine only
CoFLO -h                            # all options
```

New VS Code terminals in this workspace find `CoFLO` by its name
(`.vscode/settings.json` puts `bin` on their PATH). In any other shell type
`bin\CoFLO` from the repository root, or put `bin` on your own PATH.
`CoFLO.ps1` serves PowerShell and `CoFLO.cmd` serves cmd.exe. Paths in options
are relative to the repository root.

### From another machine

The server listens on `127.0.0.1` only. There are two ways to it from outside:

- **Tailscale.** Start with `--tailnet`. The playground prints a second address,
  `http://<machine>.<tailnet>.ts.net:8139/`, which your other machines in the
  tailnet can open. It calls `tailscale serve` at the start and takes the entry
  back at the end (Ctrl+C). A process that is killed leaves the entry behind;
  `tailscale serve --http=8139 off` removes it, and the next start takes it over.
- **SSH.** `ssh -L 8139:127.0.0.1:8139 <user>@<machine>` on the other machine, then
  open `http://127.0.0.1:8139/` there. VS Code Remote-SSH does the same in its
  Ports panel.

There is no login: whoever reaches the address can move the scene. Frames are
sent as gzipped float16, roughly 0.3 MB each at 256²; a slow link lowers the
frame rate and does not build up a backlog. `?raw` at the end of the address
asks for the uncompressed float32 values.

Try the viewport without a GPU:

```powershell
external/8dna26/.venv-cu128/Scripts/python.exe -u -m coflo_playground --scene mock
```

### First run on the GPU

Run the self-check before trusting the viewport. It moves the scene once, in
place and through a full rebuild, and compares the object ids, the direct image
and the patch centres and normals. It prints a JSON report and exits with 0
only when they agree.

```powershell
external/8dna26/.venv-cu128/Scripts/python.exe -u -m coflo_playground --selfcheck --scene near
external/8dna26/.venv-cu128/Scripts/python.exe -u -m coflo_playground --selfcheck --scene area
```

If the in-place path fails or disagrees, start with `--edit-mode rebuild`. The
viewport also falls back to rebuild on its own when an in-place edit raises.
The Memory table then shows edit mode `rebuild` and the reason.

## Scenes and checkpoints

| `--scene` | Scene | Editable | Components loaded |
|---|---|---|---|
| `near` | WL101 Mirror Like room | two boxes (position, yaw), sphere, light | operators, Global generator |
| `sss` | WL101 room with the subsurface sphere | two boxes, sphere, light | operators, generator, scatter kernel |
| `area` | WL138 area-light room | sphere, rectangular light | operators, generator |
| `glass` | WL130A room with a clear glass sphere | glass sphere, sphere light (position) | operators, generator, boundary net |
| `cushion` | WL141A room with the LR3 cushion mesh and a cube | cushion, cube (position, yaw) | none: the diffuse response is compiled at the start |
| `mock` | CPU stand-in | two boxes, sphere, light | none |

Checkpoints are read from `results/coflo139/phase_c` (`<scene>_operators.pt`,
`<scene>_generator.pt`); the scatter kernel of `sss` is the atom kernel
`results/coflo139a/atom_v2/atom_kernel.pt`, the canonical medium since WL139D.
`--checkpoints DIR` points somewhere else; `glass` reads
`results/coflo_playground/glass`. A further trained scene
needs its own components and a scene class in `scenes.py`.

### The cushion room

```powershell
external/8dna26/.venv-cu128/Scripts/python.exe -u -m coflo_playground --scene cushion --partition grid
external/8dna26/.venv-cu128/Scripts/python.exe -u -m coflo_playground --scene cushion --partition atlas
```

- The scene needs the WL141 / WL141A mesh carrier and harnesses, which are on the
  branch `Canonical_CoFLO`. A checkout without them says so and stops; the patch
  view and the other scenes do not depend on them.
- `--partition` selects how the two meshes are cut into patches: `atlas` is the
  WL141A UV atlas (285 patches in the room) and the default mesh partition
  (owner decision of 2026-12-24); `grid` is the WL141 candidate (322).
- No Global generator was trained for this room. The state is built from
  physical operators only, each path order from the one before it, up to n = 8.
  Later bounces are missing. The learned part of CoFLO is therefore not visible
  in this scene.
- The coupling between the orders comes from the link relation, as in the rooms
  of analytic shapes. The two meshes hide what is behind them through a segment
  test against the scene (`coflo.physical.tracing.segment_occluder`), run when
  the relation is built or updated; no ray is traced while a state is built.
  The first build takes about 3 s longer for the relation; after an edit the
  relation is updated in 0.2 to 0.7 s.
- The part of a patch that another surface covers at close range (the floor
  under the cube, the cube's base) is left out of the link coupling and of the
  read: `coflo.transport.exposure`. The cube floats 1 cm above the floor.
- The state is read with the edge reconstruction that WL141 and WL141A report
  for these partitions. The other scenes use the canonical assembled readout.
- The overlap rule uses the bounding boxes of the cushion and the cube, so it
  rejects some poses in which the two do not touch. The light is fixed.
- The meshes come from `results/coflo141a/cache/lr3.npz`, which is not in the
  repository (`experiments/coflo141a/mesh_cache.py` writes it).

The object panel marks a pose that lies outside the range the generator was
trained on. The pose is still accepted; the learned part of the state is then
an extrapolation. The sphere of `near` and `sss` stood at one position in every
training scene, so any other sphere position is outside the range.

## What a frame is

The image is the sum of two parts.

- **Direct part**: what `TransportCamera` traces for the current geometry at
  every frame: the emitters the camera sees and the first bounce (n = 1), a
  next-event estimate at the first hit. A mirror, a glass boundary or a lobe
  narrower than one direction bin is followed to the next surface first.
- **State part**: the resident CoFLO state read at that hit, one read a
  sample: every order from n = 2 on. The state is `coflo_total`,
  R = S (E1 + C G), built as a read state (`MaterialReadout`): the lattice
  holds the light without the material pattern, and the read applies the
  material and the texture of the read point, so textures stay sharp. With
  `sss` the medium boundary adds its n = 1 term from the state, and the
  camera itself follows the light that crosses the sphere without scattering
  (the state read on the sphere holds the scattered light only). In `cushion`
  the state is the sum of the explicit path orders (`explicit_total`).
  In `near`, `sss`, `area` and `cushion` the coupling C of the build comes
  from the link relation of the carrier, which has no sampling noise and is
  kept between builds; `--coupling traced` traces it instead, as `glass`
  always does.

`--readout second` gives the earlier order instead: the camera also traces the
second bounce (n = 2) and reads the state at the second hit, where it is
gathered over a hemisphere. That hides the state's own noise and lattice, and
costs a second ray and a noisy estimate per sample.

After a geometry edit the order is:

1. A preview frame at a few samples per pixel. The direct part is current. The
   state part still belongs to the previous geometry and is tagged **stale**.
2. After the debounce time, a state build for the new geometry. A newer edit
   aborts a running build between stages.
3. Accumulation up to the target sample count, then optional refine rounds
   that average further state builds with new seeds.

A camera move needs no state build. It only restarts accumulation.

## Reading the panel

| Field | Meaning |
|---|---|
| Frame time | trace and shade time of the last frame, with its sample count |
| Geometry edit: apply | time to push the edit into the scene and the carrier |
| edit → preview | from the edit command to the first frame that shows it |
| edit → state | from the edit command to the first frame with a current state |
| State build | per-stage times of the last build, in the stage names of the composition |
| State budget | launches × packets of the build |
| Memory | device memory in use, and where the state was summed (device or host) |

Timings are wall-clock times in the server process. They include Dr.Jit kernel
compilation whenever a kernel is new. The first two frames after start, and the
first one or two edits of each kind, each compile for about two seconds on an
RTX 5080; later frames and edits reuse the kernels.

One run on an RTX 5080 (`near`, 256², in-place editing, draft budget), for
orientation only:

| Step | Time |
|---|---|
| scene update of a box or sphere move | about 15 ms |
| camera trace, 2 samples per pixel | about 30 ms |
| state read | about 25 ms |
| state build | 3.9 to 4.1 s; the first one about 4.7 s, with 1.7 s for the link relation |

Other scenes, same budget: `sss` 6.1 to 6.3 s (the medium takes most of it),
`area` 0.8 s, `cushion` 0.8 s (the first one 1.8 s, with 0.6 s for the link
relation), `glass --readout first` 2.1 s.

## Controls

| Input | Action |
|---|---|
| drag on an object or light handle | move in the horizontal plane |
| Shift + drag | move along the up axis |
| Q / E | rotate the selected box by 5° (with Shift, 1°) |
| arrow keys, PageUp / PageDown | nudge the selection |
| drag on empty space, or right button | orbit |
| Ctrl + drag, or middle button | pan |
| wheel | dolly |
| Esc | deselect |
| R | rebuild the state now |
| P | next patch view: off, borders, colours |

Positions and yaw can also be typed in the object panel. A pose that would
intersect a wall, another object or the sphere is rejected, and the viewport
says why.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--preset` | `draft` | state budget: `draft` 1 × 2^20, `low` 2 × 2^21, `medium` 8 × 2^22, `phase_d` 32 × 2^22 |
| `--partition` | `atlas` | `cushion` only: `atlas` or `grid` |
| `--readout` | `first`; `second` for `glass` | where the camera reads the state: at the first hit, or at the second hit after its own second bounce |
| `--coupling` | `links` where the build can use them | how a state build applies the coupling C: `links` takes it from the link relation of the carrier (first-hit readout without a ray-interface domain: `near`, `sss`, `area`, `cushion`), `traced` traces packets off the outgoing state |
| `--patch-view` | `off` | patch view at the start: `off`, `edges` or `colors` |
| `--resolution` | 256 | viewport side in pixels (32 to 1024) |
| `--edit-mode` | `inplace` | `inplace` edits the Mitsuba scene and moves the carrier; `rebuild` makes a new adapter per edit, as Phase D does |
| `--state-memory` | `auto` | where the emitted states are summed during a build: `device`, `host`, or chosen from free memory |
| `--no-generator` | off | state without the Global generator |
| `--no-auto-update` | off | build the state only on request |
| `--host`, `--port` | 127.0.0.1, 8139 | the server refuses requests whose Host or Origin is not loopback, the bound address or, with `--tailnet`, this machine's tailnet name |
| `--tailnet`, `--no-tailnet` | off; on with `CoFLO` | also reachable from your other Tailscale machines |

The budget, sample counts, debounce time, refine rounds and the shown channel
can be changed in the panel while it runs.

### Channels

| Channel | Content |
|---|---|
| total | everything |
| LOW only | the camera's part: emitters seen directly and path order n = 1 (with `--readout second` also n = 2) |
| HIGH only | the state's part: path orders n ≥ 2 (with `--readout second` n ≥ 3) |

In `near`, `area` and `cushion` LOW is the direct part and HIGH is the state
part. In `sss` the medium boundary is read from the state for every order, so
LOW also takes the state's `q` reading there (n = 1 at a first hit). With
`--readout second` the split is the one of Phase D `camera_bands`, and LOW
takes the `q` reading at the second hit (n = 2) and the `single` reading at a
first hit (n = 2) as well.

### Patch view

The View section of the panel, or the P key, switches it. It works in every
scene, on top of the selected channel, and does not restart the image.

| View | Content |
|---|---|
| borders over the image | the rendered image with the patch borders drawn on it |
| one colour per patch | a flat colour per patch; exposure and tone curve do not apply |

The patch of a pixel is the one the state would be read from at the pixel
centre. While a view is on, the box at the top left names the patch under the
pointer: surface, number within the surface, and index in the carrier. Colours
only separate neighbours and carry no value; two patches can share a similar
one. Grey pixels have no patch: a light, or no surface at all. A border is one
image pixel wide, so a higher resolution gives finer lines.

## Known limits

- **The state build has a fixed cost.** The dense response and the generator
  are applied over all patches whatever the packet count, so a small budget
  does not make the build proportionally short. A geometry edit therefore shows
  a stale-state preview first.
- **Light moves compile new kernels.** `coflo.physical.emission` passes light
  positions to Dr.Jit as Python numbers, which become literals in the kernel.
  Each new light position costs a compilation. The camera does not have this
  cost, because the playground passes it as opaque variables.
- **Rebuild mode has a scene-build budget.** OptiX compilation fails after
  about 300 scene builds in one process (WL139 worklog). The panel counts the
  builds. Whether in-place editing stays clear of the limit is not yet known.
- **Memory.** The resident state is one functional field on the device, about
  2.3 MB per row. The read state of the first-hit readout has one row per
  patch and one more for every further material on a face: 1,698 rows for the
  1,306 patches of `near`, about 3.9 GB. A build needs more than that for a
  short time. The link relation stays on the device as well, about 2.5 GB at
  1,300 patches; from the second build on the resident state then waits on
  the host while a build runs. Another job on the same GPU may leave too
  little; `--state-memory host` lowers the peak at the cost of copies.
- **Grain of the camera's own part.** Emitters and direct light (n = 1) are
  the camera's estimate and carry its sampling noise: at 64 samples about
  10 % of that part's mean in `area` (the light's reflection on the glossy
  floor), 1.3 % in `cushion`, 2.4 % in `near`, 0.5 % in `sss`. The frames that
  are added to one image share stratified sample sequences for the point on
  an area light and for the direction of a narrow reflection lobe, and on the
  glossy floor of `area` the light's reflection is shared between the
  next-event estimate and the lobe's own sample. The state's part has no such
  grain with the link coupling.
- **The first-hit readout shows the state as it is.** With the traced coupling
  (`glass`, `--coupling traced`) the state's sampling noise is visible at the
  `draft` budget as slow blotches on walls and on small patches (the shaded
  side of the cushion); they change with the seed and fade with the budget
  and with refine rounds. With the link coupling a draft image of `near`,
  `sss` or `area` differs between seeds by 0.1 to 0.3 % of its mean, one of
  `cushion` by 0.05 %. Two builds of a traced scene with the same seed are
  not identical either (`cushion --coupling traced`: 0.5 % of the mean).
- **Parts of a patch under a resting object.** With the link coupling a
  build leaves out the part of a patch that another surface covers at close
  range (the floor under a box, the base of the cube): that part neither
  sends nor receives, and the read beside it is not pulled down by it. The
  test is one ray along the surface normal over a short distance, or the
  closed form of an analytic sphere or box that touches the surface; it runs
  when the relation is built or updated. A mesh that stands on a surface
  without a gap is not recognised, and the traced coupling (`glass`,
  `--coupling traced`) does not use the mask.
- **The link coupling is a little dark.** In `cushion` the draft image is
  0.7 % below the path-traced reference in the mean (the traced coupling at
  128 times the draft budget: 0.5 %), and the floor within 8 pixels of the
  cube about 1.3 % of the image mean. Finer visibility elements
  (`LINKS["vis_level"] = 2`) lower both a little at more entries; the default
  keeps the coarser setting.
- **Poles of an analytic sphere.** The nodes on the edge of the patch grid
  that collapses to a pole are read apart, one value per meridian, except in
  `sss`, where they are joined (`pole_join`): that sphere's pole faces the
  camera and showed a star there. Joined nodes are wrong where the light
  changes much over the polar patches, as on the lower pole of the sphere in
  `area` (seen in the floor's reflection), so the join is not the default.
- **Differences from a path-traced image that no budget removes.** In `sss`
  the sphere is about 4 % darker and the walls about 1.3 % darker than the
  reference of the fixture's path tracer. That reference stops at 6
  interactions; the learned Global part of this checkpoint covers up to 5 at
  the first hit, and a reference with 16 interactions is another 1.8 %
  brighter (sphere 5.9 %). The state built from physical orders in place of
  the learned part agrees with either reference at the matching depth (frame
  mean within 0.2 %). In `near` the bright region beside the front box
  differs most.
- **Isolated bright pixels in `near` with `--readout second`.** They belong to
  the direct part, not to the state: the second-bounce term L2, where the
  second hit lies on the
  mirror-like panel (GGX roughness 0.01; the brightest ones) or on the wall
  close to the light. A next-event estimate there is rarely large, and then
  very large. The estimator is the one of `TransportCamera`, unbiased, and the
  viewport shows it without a clamp. HIGH only shows the scene without them.
- **A failed build is not repeated on its own.** The error stays in the panel
  and frames keep coming. Press R, or change the scene or the budget, to try
  again.

## Layout

| File | Role |
|---|---|
| `engine.py` | the loop: commands, preview, state build, accumulation, frame packing; the backend interface is in its docstring |
| `server.py` | loopback HTTP server: static files, `/info`, `/status`, `/frame` (long poll), `/cmd` |
| `backend_coflo.py` | the CoFLO backend: camera trace, resident state, state build, `selfcheck` |
| `scenes.py` | scene classes over the WL139 fixtures, in-place and rebuild edit paths, checkpoint loading |
| `rules.py` | pose rule for the WL101 rooms (numpy) |
| `camera.py` | pinhole math (numpy) and the Dr.Jit ray generator |
| `backend_mock.py` | CPU stand-in for tests and for trying the viewport |
| `web/` | the browser client |

Tests: `python -m unittest tests.test_coflo_playground` (CPU only).
