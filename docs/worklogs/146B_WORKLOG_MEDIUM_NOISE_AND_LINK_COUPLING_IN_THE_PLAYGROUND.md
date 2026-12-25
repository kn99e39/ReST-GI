# WL146B — Noise of the medium application, the unscattered crossing on the camera side, link coupling in the Playground

Append-only record. Follow-up of WL146A: the sampling noise found there on the `sss` sphere and on the walls.

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 18 of the former WL145 record. Its
evaluation folder is `evaluation/146B/` (before the split `evaluation/145/medium_noise_and_link_coupling/`); that path
is updated in the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11
and 12 in WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in
WL146E, 22 in WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old
name: [WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 18. Noise of the medium application, the unscattered crossing on the camera side, link coupling in the Playground (development)

Work under the owner's order of about 08:50 on 2026-12-25 (section 17, verbatim there). Everything here is the
canonical code in `coflo/` and `coflo_playground/`, run on the local RTX 5080 through the Playground backend
(no browser), 256 x 256, 64 camera samples, default cameras, start poses. Development runs, nothing frozen.
Figures and numbers: `evaluation/146B/` (manifest with hashes); sources in the
gitignored `results/coflo145/first_hit_dev/medium_noise_and_link_coupling/`.

**Reference.** The fixtures' own path tracer (`fx.ctx.render(fx.lights, "ER", fx.camera, ...)`, packed by
`fx.pt.pack`; total = e1 + e2 + h) at the Playground's default camera, 4,096 samples a pixel: 60 s for `sss`, 31 s
for `near`. The `near` reference still has isolated bright samples of caustic paths; "settled pixels" below are
the 98.2 % of its pixels within 10 % of the median of their 3 x 3 neighbourhood.

**1. Where the petals on the sss sphere came from, by term** (one medium application on a well-sampled source
state, 2^20 atoms, noise between two seeds):

| form | address total | spatial node of an address | angular node | node | time |
|---|---|---|---|---|---|
| WL139D form (one exit address per atom, totals from the atoms that reach an address) | 7.22 % | 12.36 % | 7.66 % | 13.02 % | 0.52 s |
| expected exit, 1 exit per atom | 0.57 % | 9.30 % | 1.32 % | 9.83 % | 0.53 s |
| expected exit, 4 exits per atom | 0.29 % | 4.71 % | 0.66 % | 4.98 % | 0.72 s |
| expected exit, 16 exits per atom | 0.17 % | 2.36 % | 0.35 % | 2.49 % | 1.86 s |

The ballistic term (4.6 % of the flux) had a node noise of about 500 % in either form: one point deposit per atom
on a lattice of 13.9 M outgoing nodes.

**2. Changes to `AtomMediumOperator`** (`coflo/transport/medium.py`; defaults of `medium_operator` for the atom
kernel).
- `expected_exit`: every atom adds its whole exit-patch distribution to the patch totals (the kernel's patch head
  gives it for all patches anyway) and its whole bin distribution to the bin shares of its sampled patch; an
  address deposits patch total x bin share x spatial marginal x angular marginal. The patch expectation is exact;
  the bin share is a ratio of two sums over the same atoms (consistent, not unbiased at small counts).
- `exit_samples` (16 where the result is read at a point, 1 where it is only coupled on): several exit patches per
  atom; the bin and node heads run per exit, the patch head once per atom. Noise falls as 1 / sqrt(exits).
- The atoms of a launch are drawn stratified over the incident state (`FunctionalField.draw(stratified=True)`).
- Accumulators are float64, fed from float32 buffers per call. Found on the way: a float32 slot that has taken
  millions of `index_add_` terms drops the small ones; the bin shares were off by 0.95 % at 2^27 exits and by
  7.88 % at 2^29. After the change the same comparison gives 0.21 % (its sampling noise).
- `half`: the exit heads run in float16 (logits; the distributions are normalised in float32, so every atom still
  deposits its whole scattered albedo). Patch totals differ by 0.10 % from float32; one application with 1 / 4 / 16
  exits takes 0.43 / 0.56 / 1.18 s in place of 0.50 / 0.76 / 1.88 s. In the image the noise is the same (sphere,
  4 exits: 2.72 % float32, 2.71 % float16).
- `AtomScatterKernel.patch_logp` forms its first layer straight from the atom features (every pair feature but
  the distance is linear in them): the same numbers (largest difference of a log probability 3.1e-5) without the
  n x m x 16 feature tensor. It did not change the time by itself; the patch head is bound by its second layer.

**3. The unscattered crossing of the medium moved to the camera.** A ray that crosses the medium without
scattering keeps its direction: it is the delta term of the medium's response, and the first-hit rule already
says that delta events are the camera's. `TransportCamera(medium_through=True)` continues it with the
transmittance exp(-sigma_t x length) as weight and reads what lies behind at the next hit (an emitter met there is
EMIT). So that the crossing is counted once, the states read on the boundary hold the scattered term alone:
`AtomMediumOperator.continued = ("ballistic",)`, `response_options(seen, part)`, and
`coflo_total / explicit_total(continued=True)` build q (for the reader) and R without it, while the states that
are coupled keep both terms (`compose._respond(part=)`, `_continued`: the two parts of one seed come from the same
atoms and add up to the whole application, tested). The default of the camera stays `medium_through=False`
(`SceneState.image` and the second-hit readout read states that hold both terms); the Playground's first-hit path
on a scene with a medium kernel uses it. The noisy rim of the sphere is gone with it (figure 04).

**4. Link coupling in the Playground** (`CofloBackend(coupling="links" | "traced")`, `--coupling`). With the
first-hit readout on a carrier of rectangles, boxes and spheres without a ray-interface domain, the state build
takes C from the link relation (`scene_coupling`, level 1 settings of section 12, measured lobes), keeps the
relation between builds and updates it after edits. Mesh carriers (`cushion`) and the glass scene keep the traced
coupling.
- `LinkCoupling.radiance` no longer makes a normalised copy of the outgoing state (about 3 GB at 1,274 patches);
  the two factors are applied to what is read. With the copy, a draft build of `sss` with links took 9.1 s on the
  16 GB card (no free device memory, one exit per atom); without it 5.3 s (four exits per atom).
- **Defect found and fixed.** The relation counted only the carrier's boxes and spheres (and fixed emitters) as
  blockers; rectangles block only when named in `free`. The WL101 rooms have a standing panel (`r5`). Without it
  as a blocker the `near` image was 15.5 % too bright (18.4 % on settled pixels); `sss` did not show it because
  nothing bright stands behind its panel. `scene_coupling` now names every rectangle of the carrier as a blocker
  unless the caller does: a rectangle that closes the scene hides nothing, and the relation took 2.05 s against
  2.50 s with the panel alone (one run each). `near` is then at -1.61 % (traced: -1.42 %), figure 02.
- Level 2 settings do not fit this scale on 16 GB: the relation of `near` (1,306 patches) left no free device
  memory and the build took 75 s.

**5. Image-level results on `sss`.**
- Sphere, state part, noise of one draft build, traced coupling, ballistic still in the state: WL139D form 9.01 %,
  expected exit 6.00 %, 4 exits 3.93 %, 16 exits 3.03 %, 16 exits without the ballistic term 2.41 % (figure 03).
- With link coupling and the camera-side crossing (three seeds, noise of one build relative to the region's mean of
  the total image): sphere 5.27 % (1 exit), 2.72 % (4), 1.50 % (16); wall 0.03 %.
- Against the path-traced reference (figure 01, seed 100):

| image | state build | frame rms | frame mean | sphere rms | sphere mean | wall rms | wall mean |
|---|---|---|---|---|---|---|---|
| draft, commit 41740cdb | 3.4 s | 5.13 % | -1.84 % | 8.12 % | -2.14 % | 1.50 % | -1.22 % |
| phase_d (128 x draft), commit 41740cdb | 188 s | 2.57 % | -1.97 % | 5.63 % | -4.58 % | 1.32 % | -1.19 % |
| draft, this section | 6.2 s | 2.69 % | -2.03 % | 5.79 % | -4.10 % | 1.47 % | -1.34 % |

  The draft image is now at the level the owner named as the pass line (the image of a state built at 128 x
  draft), at 6.2 s in place of 188 s. What is left against the reference is not sampling noise: the sphere is
  about 4 % darker than the reference in all three, the walls about 1.2 to 1.3 % darker, and the error maps show
  the rays on the back wall of section 17, shadow edges and the sphere's rim.

**6. Draft builds of every Playground scene with the new defaults** (three seeds; the first build of a scene
includes the relation; noise of one build = standard deviation between seeds, whole image, relative to its mean):

| scene | coupling | patches | build | first build | relation | noise of one build |
|---|---|---|---|---|---|---|
| near | links | 1,306 | 3.5 to 3.6 s | 5.2 s | 1.8 s | 0.27 % |
| sss | links | 1,274 | 6.1 to 6.2 s | 8.8 s | 2.6 s | 0.23 % |
| area | links | 608 | 0.83 s | 1.8 s | 0.84 s | 0.10 % |
| cushion | traced (mesh carrier) | 285 | 1.9 s | 2.1 s | | 1.43 % |
| glass, `--readout first` | traced (ray-interface domain) | 608 | 2.1 s | 2.4 s | | 0.74 % |

  `near` with the traced coupling, for comparison (two seeds): 2.1 and 2.7 s, noise 2.62 %. In `sss` the
  responses (the three medium applications among them) are 3.9 s of the 6.2 s; in `near` the two applications of
  the link coupling take 0.9 s.
  `near` against its reference on settled pixels: rms 7.46 % (links), 8.14 % (traced); the largest error is the
  bright region on the wall to the right of the front box, where the reference has its caustic samples.

**Tests.** New `tests/test_coflo_medium_through.py` (the two parts of an application add up to the whole; the
camera carries exp(-sigma chord) to an emitter and to a read state behind a ball of medium, against the sphere's
closed-form chords; without `medium_through` nothing is seen through it). All `tests/test_coflo_*.py` files were
run before the commit that carries this section (result in the commit message).

**Revisions.** On top of 41740cdb; the commit that carries this section. Python 3.11.9, torch 2.8.0+cu128,
Mitsuba 3.5.1, Dr.Jit 0.4.6, checkpoints `results/coflo139/phase_c/{sss,near,area}_*.pt` and
`results/coflo139a/atom_v2/atom_kernel.pt`.

**Limits and open items.**
- Systematic differences from the reference remain (item 5); their origin by path order has not been separated.
- The read of the scattered term at the sphere's poles still shows a faint star (the unassembled pole edges of
  the sphere carrier, left by decision in WL139D).
- `SceneState.image` and `FirstHitRenderer` do not use the camera-side crossing (the renderer refuses media).
- The link coupling in the Playground was run at the start poses only; edits with `LinkCoupling.update()` through
  the backend, the browser and refine rounds were not run. The relation holds about 2.5 GB at 1,300 patches, and a
  second build moves the resident state to the host for the build (0.35 to 0.38 s).
- The source state is still traced in the Playground (`source=False`): the WL101 rooms have point and spot lights.
- No HTML / PDF package for this section yet; figures and manifest only.

