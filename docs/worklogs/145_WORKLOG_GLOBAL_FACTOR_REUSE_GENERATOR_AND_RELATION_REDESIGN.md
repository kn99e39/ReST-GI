# WL145 — Global-factor reuse: redesign of the Global generator and of the geometry relation

Append-only record. Sections are added in order; earlier sections are not rewritten.

## 0. Start

- Date: 2026-12-24, about 17:00 local time.
- Authority: owner messages of 2026-12-24. "새로운 번호로 진행해. 브리프는 따로 만들지 않을거야" (a new number,
  no brief: design, freeze and run are mine). Priority stated by the owner: securing the reusability of the Global
  factors matters more than generator quality; a gain of 1 to 2.5 ms is acceptable; once reuse is secured, optimise the
  Global factors and the generator.
- Worktree `C:/Projects/ReST-GI_wt141`, branch `Canonical_CoFLO`, base revision `3dcdd7bc`. Nothing of this batch is
  committed at the time of writing.
- Machine: the local PC only (RTX 5080 16 GB, Windows 11), environment `external/8dna26/.venv-cu128` (torch 2.8 cu128,
  Mitsuba 3.5.1, Dr.Jit 0.4.6). No server.
- Files of this batch: `coflo/transport/persistent_generator.py`, `tests/test_coflo_persistent_generator.py`,
  `experiments/coflo145/`, this worklog. Raw output: `results/coflo145/` (not tracked).
- Fixture: the closed diffuse room of WL141 / WL142 with an analytic sphere and box, 288 patches (arm P), and its mesh
  carrier (arm C). Everything below is a development measurement on this fixture unless a section says otherwise. No
  protocol is frozen and no confirmatory run exists yet.

## 1. First candidate (L): pose-free learned factors with a traced relation — ruled unfit

`PersistentGenerator`: learned factors c, d, r, a per (patch, bin) from pose-free inputs (log rest area, 16 response
features, the bin's local direction, a bin embedding); transfer by four rounds over traced joint endpoint records
(`coflo/transport/records.py`); decode to the incident Global state on 2^4 hat nodes. `rest_areas` measures patch areas
in the rest frames, since `carrier.patch_area` of an analytic primitive carries the round-off of the pose.

Development results (3,000 training steps, held placements, patch-flux error against the light-traced target):
fixed Lambert factors in the same equations 2.8 to 7.7 %, L 8.3 to 11.0 %, canonical generator 10.8 to 16.9 %.
Rendered multi-bounce band, relative RMSE at the rest pose / with the sphere moved: without a generator 32.1 / 32.5 %,
fixed factors 3.4 / 3.3 %, L 4.3 / 4.1 %, canonical 6.2 / 5.0 %; noise of the reference 1.65 to 1.9 %.
After a rigid edit all factors of L are kept bit-equal with the production path (one carrier, `set_pose`); the
canonical generator keeps none (WL143). Records traced again per edit: 15 to 55 %.

Review by a workflow of six agents (run `wf_e48d63bc-d46`): fit with fixes, no blocking defect, 14 fixes before a
freeze; the verdict becomes unfit if traced coupling plus a learned local response is not accepted as the learned
Global term.

Owner ruling, 2026-12-24 about 18:10: unfit. What matters is the gain over path tracing; a transfer carried by rays
traced per edit gains nothing. Conditions for the replacement: the transfer is predicted without tracing rays per
edit; it can become faster than path tracing; the construction of the geometry relation is part of the redesign. The
reuse goal is to avoid recomputing unchanged parts beyond need, not bit-exact reuse of every factor.

Cost context measured the same day (one pose, 256 x 256, multi-bounce band): the Mitsuba path integrator reaches the
candidate's 4.0 % error with about 344 samples per pixel in 0.063 s; the CoFLO state build takes 1.0 s at the smallest
budget and the camera read 1.27 s at 256 samples per pixel.

## 2. Redesign by two independent designs and one synthesis

Workflow run `wf_6e133289-51c` (three agents, design only; kept under `results/coflo145/redesign/`). Both designs
arrive at the same structure:

- learned factors bound to the patch (the factors of section 1, unchanged): kept after every rigid edit;
- a relation without traced rays: links between surface elements with a closed-form geometry term, and a visibility
  that is the product, over the other objects, of a test each object answers in its own frame;
- pair blocks keyed by the relative pose of the two bodies; after an edit only blocks whose relative pose changed are
  rebuilt, and other links have the moved body's term evaluated again only where their bundle meets its bound.

A learned operator per object pair was rejected by both: the Global term has two or more flights, and a third object
changes the transfer of pairs that did not move.

Judgement of the synthesis against the conditions: factor reuse met by construction; no tracing per edit met for the
geometry term, for visibility only through a per-object test; faster than path tracing not met by any design, because
the stages that make the pipeline slow (sampled couplings of the composition, response applications, camera read) lie
outside the generator. Its probes also showed that a fixed point-pair table fails at (patch, bin) resolution
(44 to 50 % against 4.7 to 5.7 % for the traced records), and that the selective update had no wall-time gain in the
probe code (24 to 25 ms against 21 to 24 ms for a full build).

## 3. Owner decisions of 2026-12-24, about 19:30

1. A closed-form test of one segment against one object is not ray tracing under the ruling of section 1.
2. For performance every part may be redesigned and refactored, provided the CoFLO structure remains.
3. Remark of the owner: the occlusion can be found while the relation is established. Reading used here: visibility is
   computed and stored per link when the relation is built or updated; no separately trained occlusion function is
   required. For a mesh object the test is the segment against that object's own triangles (my reading; reported to
   the owner).

Still open: whether closed-form geometry with learned response factors satisfies "learned response central"; the error
level, scene and resolution of the comparison with path tracing; rigid-body granularity; thresholds of the relation's
approximations; the 16-channel patch latent for glossy transport; adoption.

## 4. LR3-scale profile of the current production path (development measurement)

Approved by the owner on 2026-12-24 ("그래 진행해"). WL140's code of the main tree (`C:/Projects/ReST-GI`, branch
`ecro_lr3_adapter`) run unchanged from a script outside that tree; host-resident states, 2 launches of 4,194,304
packets (the development setting; the WL140 protocol used 32), an untrained Global generator with its output scale set
to half the source flux. Scene: LR3 (TransGI conversion) with the emitter sphere re-tessellated from 16,128 to 3,968
triangles of the same total area, because Mitsuba 3.5.1 / Dr.Jit 0.4.6 hangs on this card when it loads that emitter
mesh (each of the other 24 shapes loads alone). 6,734 patches on 24 surfaces, 640 x 360. Data and scripts:
`results/coflo145/prof_lr3/`.

| Item | Seconds | Share |
|---|---|---|
| State sample to a point on a mesh patch (`SurfaceCarrier.rays`, iterative solve of `MeshChart.points`) | 30.9 | 38 % |
| Hit to patch address (`SurfaceCarrier.address`) | 11.5 | 14 % |
| Five response applications (8.9 s of it allocating host states) | 20.8 | 25 % |
| Draws from and writes to host-resident states | 11.6 | 14 % |
| Generator (network itself 0.08 s) | 2.0 to 2.5 | 3 % |
| Ray tracing itself (33.5 M rays) | 0.28 | 0.3 % |

Instrumented build 82 s, uninstrumented 74 s; one launch 61 s (about 48 s fixed, 13 s per launch); driver utilisation
55 %; device memory peak 9 to 13 GB; states 18.14 GB on the host. `rays`: 5.5 s per 1 M samples spread over all patches
(199,550 kernel launches) but 0.09 s per 1 M on the wall patches. Frame at 4 samples per pixel: camera trace 60 ms,
read of three states 2.08 s, of which 1.93 s address the same 849 k records three times.
Limits: one build setting, an untrained generator (the coupling of the learned part may differ with a trained one),
the WL140 mesh carrier (not the UV-atlas carrier of WL141A).

## 5. Link relation at the generator's resolution (development)

`experiments/coflo145/links_dev.py` (`HLinks`), against a traced reference relation of 256 records per address, with
fixed Lambert factors (no training). A candidate link (receiver element, sender element; cells of the patches' charts)
is split while an element subtends more than a set share of a direction bin's solid angle as seen from the other one,
and while its segments are partly blocked. A leaf carries:

- the exact projected solid angle of the sender element at the receiver point (Lambert's contour formula for the
  element's quadrilateral, clipped to the receiver's hemisphere), shared among the receiver's direction bins by the
  element's footprint;
- the visible share of 16 stratified segments between the two elements, tested in closed form against the sphere,
  the box and the light, only where the link's bundle can meet a blocker's bounding sphere.

Steps and what each changed (rest pose, error of the incident radiance per patch against the reference; the traced
records at 64 per address are at 0.81 %):

| Variant | Per patch | Note |
|---|---|---|
| Centre-point kernel with a disc term, 5 segments | 6.2 % | cube 18.3 % (its bottom face is 1 cm above the floor), the four ceiling patches above the light +13 % |
| The same with two more refinement levels | — | cube 3.0 % at 26.9 M leaves |
| Exact polygon kernel | — | cube 0.33 %, ceiling still 3.5 % |
| Exact kernel and 16 stratified segments near blockers | 0.55 % | every surface 0.34 to 0.71 % |

The ceiling error was a quantisation of the visibility samples: five points in the inner half of a receiver cell never
see a light edge that crosses the cell's outer strip.

Five poses (rest and the four edits of WL142), setting "sender split above 1 bin up to level 6, receiver split above
4 bins up to level 2, partial visibility refined to level 2":

| Pose | Per (patch, bin) | Per patch | Flux | Entries | Records: per (patch, bin) / per patch |
|---|---|---|---|---|---|
| rest | 6.61 % | 0.74 % | 0.9946 | 1.68 M | 4.74 / 0.81 % |
| nudge | 6.48 % | 0.76 % | 0.9941 | 1.68 M | 4.84 / 0.77 % |
| sphere_far | 6.61 % | 1.00 % | 0.9913 | 1.67 M | 5.47 / 1.02 % |
| cube_turn | 6.78 % | 0.69 % | 0.9948 | 1.68 M | 4.69 / 0.80 % |
| both | 6.34 % | 0.92 % | 0.9908 | 1.63 M | 5.71 / 0.99 % |

No receiver cell is empty in any pose. A finer setting (0.5 bin on both sides, levels 6 / 4, visibility level 3) gives
4.7 to 5.2 % per (patch, bin) and 0.55 to 0.88 % per patch with 12.3 to 13.9 M entries. Build time of the probe code:
2.0 to 2.3 s (coarse), 8.2 to 9.2 s (fine); a traced update of the records takes about 0.1 s on this fixture, so the
probe code is slower than tracing. The reference itself is a traced estimate: the per-(patch, bin) numbers include its
noise.

## 6. Owner decisions of 2026-12-24, late evening

- A closed-form test of one segment against one object is not counted as ray tracing ("공식 통과 검사는 광선 추적으로
  보지 않을게. 계속 진행해").
- For performance every part may be redesigned and refactored, as long as the CoFLO structure remains ("성능을 위해선
  모든 부분을 재설계 및 리팩토링 대상으로 삼아도 돼. 다만 CoFLO의 구조만 남아있다면."). My reading: the sampled
  couplings, the source state, the responses, the state format, the camera read and the carrier are in scope inside
  this worktree.
- Visibility is found when the relation is built ("Occlusion Function은 Relation 수립할 때 찾을 수 있는거 아니야?").
  My reading: the visible share is computed and stored per link at build and update time; no separately trained
  occlusion function is needed. This removes the tabulated-or-learned question of section 3.

## 7. Link relation: held placements, the curved-sender defect, the reference's own noise (development)

**Held placements, first run (before the fix below).** Eight placements of `build_records.py` (prefix `test`, seed
145300), cheap setting of section 5, one traced reference of 256 records per address: six within the numbers of
section 5, two not (test002: 12.41 % per (patch, bin), 2.34 % per patch, flux 0.9835; test005: 10.67 %, 2.71 %,
0.9814). A finer setting did not remove the flux deficit (test002: 9.08 %, 1.82 %, flux 0.9840), so the cause was
not resolution.

**Cause: curved sender elements as flat quadrilaterals.** Transfer split by sender surface (unit radiance on one
surface, received flux per surface, links over reference) is 1.000 to 1.006 for every planar sender and 0.943
(test002) / 0.948 (rest) for the sphere, toward every receiver. The flat quadrilateral through the four corners of a
sphere patch has 0.937 of the patch's area at level 0 (0.983, 0.9955, 0.9988, 0.9997 at levels 1 to 4), and far
receivers keep the sender at level 0. The defect was present in every pose; it exceeded the numbers only where the
sphere is bright (close to the light).

**Fix.** A curved sender element is integrated over its chart cells two levels down (16 flat quadrilaterals), each
counted where it faces the receiver point and scaled to the area of the surface it stands for; a curved element is no
longer dropped when only its centre faces away. Sphere as sender after the fix: 1.002 (test002). The rule uses the
chart only (no shape-specific term).

**The traced reference is noisy at these placements.** Two references of 256 records per address with different
seeds differ by 1.02 % per patch and 5.44 % per (patch, bin) on test002; for one receiver patch the sphere's
contribution is 0.0311 in one and 0.0231 in the other (links: 0.0250). The check was therefore changed to the mean of
eight independent references (`--reference-seeds 8`); its remaining noise per (patch, bin) is 0.7 to 1.4 %.

**All 13 poses against the mean of eight references** (`results/coflo145/links_dev/all13_ref8.json`; error of the
incident radiance, fixed Lambert factors; "records" is the stored traced relation of 64 records per address):

| Pose | Links, cheap: per (patch, bin) / per patch / flux | Links, fine | Records 64 | Entries cheap / fine |
|---|---|---|---|---|
| rest | 6.24 % / 0.67 % / 1.0062 | 4.49 / 0.43 / 1.0038 | 4.29 / 0.71 / 0.9998 | 1.70 M / 13.9 M |
| nudge | 6.08 / 0.69 / 1.0061 | 4.48 / 0.44 / 1.0037 | 4.37 / 0.71 / 0.9997 | 1.69 / 13.9 |
| sphere_far | 6.11 / 0.64 / 1.0065 | 4.51 / 0.38 / 1.0040 | 4.86 / 0.83 / 0.9988 | 1.68 / 13.7 |
| cube_turn | 6.39 / 0.64 / 1.0065 | 4.17 / 0.42 / 1.0037 | 4.24 / 0.69 / 0.9998 | 1.69 / 13.9 |
| both | 5.81 / 0.52 / 1.0062 | 4.10 / 0.38 / 1.0038 | 5.04 / 0.84 / 0.9995 | 1.64 / 12.3 |
| test000 | 6.14 / 0.72 / 1.0066 | 4.57 / 0.55 / 1.0040 | 4.63 / 0.73 / 1.0000 | 1.68 / 13.8 |
| test001 | 6.12 / 0.68 / 1.0068 | 4.24 / 0.42 / 1.0038 | 4.07 / 0.59 / 0.9997 | 1.70 / 14.0 |
| test002 | 10.77 / 0.65 / 1.0066 | 7.23 / 0.46 / 1.0032 | 7.86 / 1.26 / 0.9998 | 1.60 / 11.9 |
| test003 | 6.41 / 0.73 / 1.0061 | 4.19 / 0.42 / 1.0033 | 6.37 / 0.99 / 0.9991 | 1.70 / 14.1 |
| test004 | 6.79 / 0.57 / 1.0063 | 4.69 / 0.50 / 1.0033 | 6.67 / 1.08 / 1.0007 | 1.64 / 12.2 |
| test005 | 9.84 / 0.69 / 1.0059 | 7.77 / 0.53 / 1.0035 | 8.89 / 1.66 / 0.9997 | 1.66 / 13.6 |
| test006 | 8.45 / 0.67 / 1.0058 | 6.03 / 0.51 / 1.0030 | 5.70 / 0.90 / 0.9995 | 1.65 / 12.6 |
| test007 | 7.96 / 0.89 / 1.0040 | 3.86 / 0.51 / 1.0025 | 9.78 / 1.75 / 1.0020 | 1.64 / 12.7 |

Against the synthesis' numbers of section 2 (per patch at most 2 %, flux within 1 %, empty cells at most 0.2 %, at
most 2 M entries, per (patch, bin) at most 7 %): the cheap setting meets the first four on all 13 poses (per patch
0.52 to 0.89 %, flux +0.4 to +0.7 %, no empty cell, 1.60 to 1.70 M entries) and the fifth on 9 of 13 (test002,
test005, test006, test007 are at 8.0 to 10.8 %). At those four placements the stored traced relation is at 5.7 to
9.8 % itself; the fine setting is at 3.9 to 7.8 % with about eight times the entries.

Observations, not explained: the links carry 0.6 % (cheap) / 0.35 % (fine) more flux than the traced reference in
every pose, and their patch flux is closer to the light-traced target than the reference relation's in every pose
(for example rest 6.77 % against 7.14 %). Which of the two is nearer the truth has not been measured.

## 8. Rendered check of the link relation (development)

`experiments/coflo145/images_links.py`, multi-bounce band of the camera image, relative RMSE / bias against the
references of `results/coflo145/dev3/images` (their noise: 1.65 % / 1.92 %); run before the fix of section 7:

| Arm | rest | sphere_far |
|---|---|---|
| Fixed Lambert factors on traced records | 3.37 % / -1.72 % | 3.29 % / -1.84 % |
| Fixed Lambert factors on links, cheap | 3.44 % / -1.90 % | 3.41 % / -2.05 % |
| Fixed Lambert factors on links, fine | 3.46 % / -1.91 % | 3.44 % / -2.09 % |
| Trained factors (L_1 of dev3) on traced records | 4.33 % / -2.97 % | 4.14 % / -3.00 % |
| The same factors on links, not retrained | 4.53 % / -3.30 % | 4.39 % / -3.33 % |
| Without the generator | 32.1 % | 32.5 % |

The fixed-factor arm on links is within the synthesis' number (at most 3.9 %) at both poses. The trained factors are
behind the fixed control on this diffuse fixture, on records and on links alike.

## 9. Link relation in a form that is updated in part (development)

`experiments/coflo145/links_blocks.py` (`BlockLinks`). Differences from `HLinks`:

- Every chart cell of every patch (levels 0 to 6) is tabulated once in the rest frame of its surface: centre, normal,
  tangent, cell corners. A pose is one rigid map per surface; the build does not call the carrier's chart functions.
- Two stages. *Geometry leaves*: candidate links split until both elements are small as seen from the other one; this
  depends on the two surfaces and their relative pose only. *Entries*: each leaf gets the closed-form term and the
  visible share of its 16 segments, tested against the blockers whose bounding sphere the leaf's bundle can meet
  (closed-form conservative test with one radius per end), splitting further while partly blocked. The entries of a
  leaf depend on the leaf and on those blockers only.
- `update()` after a rigid edit: geometry leaves with the moved surface at one end are rebuilt from their root links;
  the other leaves whose bundle meets the moved surface's bound before or after the edit are evaluated again; every
  other entry is kept as stored.
- Curved sender cells are taken at chart level 2 (16 cells for a level-0 element, 4 for level 1, the element itself
  with its area scale beyond).

Accuracy on the 13 poses against the mean of eight references (`all13_blocks_ref8.json`, run with the first version
of the file, curved cells two levels below the element): the same as `HLinks` to 0.01 to 0.04 points in every column.

Fixture room (288 patches), rest pose, then the cube turned (`cube_turn`), RTX 5080, float64 geometry:

| | Seconds | Note |
|---|---|---|
| `HLinks` full build | 2.8 | section 7 |
| `BlockLinks` full build, first version | 0.71 | 735,287 geometry leaves, 1.70 M entries; segment tests 0.46 s |
| `BlockLinks` full build, blockers tested per link subset | 0.32 | geometry stage 0.018 s, entries stage 0.30 s |
| `BlockLinks` update after the cube edit | 0.19 to 0.21 | 90,033 leaves rebuilt, 54,921 evaluated again, 589,239 kept; 1,040,857 of 1,685,808 entries kept (62 %) |

The updated relation equals a relation built from nothing at the new pose, entry by entry and bit for bit (0
differing entries among 1.69 M, matched by link and bin). The update costs 60 % of a full build on this fixture: the
cube and the links that pass its bounding sphere are a large part of a 3 m room with two objects. Table construction
(once per carrier): 0.22 s.

## 10. Fused kernels, scene size, rendered check at hard placements, reviewer package (development)

**Rendered check with the fixed relation code** (`images_links.py`, cheap arm built by `BlockLinks`, references of 2 x
4,096 spp made in the run for the held placements; multi-bounce band, relative RMSE / bias):

| Arm | rest | test002 | test005 | test006 |
|---|---|---|---|---|
| Fixed Lambert factors on traced records | 3.37 % / -1.72 % | 3.58 % / -1.38 % | 3.74 % / -2.10 % | 2.15 % / -0.88 % |
| Fixed Lambert factors on links, cheap | 3.27 % / -1.55 % | 3.52 % / -1.19 % | 3.64 % / -1.92 % | 2.14 % / -0.86 % |
| Fixed Lambert factors on links, fine | 3.31 % / -1.62 % | 3.55 % / -1.28 % | 3.68 % / -1.98 % | 2.16 % / -0.92 % |
| Trained factors (L_1 of dev3) on traced records | 4.33 % / -2.97 % | 3.35 % / +0.09 % | 3.16 % / -0.00 % | 2.70 % / -1.78 % |
| The same factors on links, not retrained | 4.27 % / -2.93 % | 3.36 % / +0.18 % | 3.16 % / +0.04 % | 2.81 % / -1.91 % |
| Noise of the reference | 1.65 % | 1.60 % | 1.66 % | 1.00 % |

The per-(patch, bin) excess of the cheap setting at test002, test005 and test006 (section 7) does not appear in the
rendered band: the RMSE with links is within 0.10 points of the RMSE with traced records at all four poses.

**Entries stage as Dr.Jit kernels** (`experiments/coflo145/links_fused.py`, `FusedLinks`): three kinds of kernel
(bundle test against the blockers' bounds; segment tests with one lane per link, blocker and segment; closed-form
term with footprint), the rounds classify only and the terms of all final leaves run once. Same links as the tensor
version (1,694,008 entries on the fixture, coefficients equal to 5e-6 relative), same selective update, equal to a
build from nothing bit for bit, also after six more edits there and back.

Fixture room, RTX 5080 (`fused_final.json`, `fused_kernel_time.json`): build 0.140 to 0.145 s, update after the cube
edit 0.108 s. Time inside the kernels' GPU execution: 36 ms per build, 19 ms per update (25 / 15 ms in an earlier
run); kernel tracing in Python 34 ms in both; the rest is tensor bookkeeping and the geometry stage (18 ms, tensor
code). Dr.Jit 0.4.6 of this machine has no frozen kernels, so the tracing cost is paid at every launch.
Accuracy of this code path on the 13 poses (`all13_final_ref8.json`): as section 7 (per patch 0.52 to 0.89 %, per
(patch, bin) 5.8 to 10.8 %, flux +0.4 to +0.7 %, 1.60 to 1.70 M entries, no empty cell).

**Scene size** (`experiments/coflo145/links_scale.py`: closed room of 6 x 6 x 2.4 m, wall patches 0.5 m, boxes of
0.7 m and spheres of radius 0.4 m on a grid; one object moved inside its slot; `scale_fused_{2,4,8,16}.json`, one
process per scene):

| Objects | Patches | Entries | Build from nothing | Update, box moved | Update, sphere moved | Entries kept |
|---|---|---|---|---|---|---|
| 2 | 602 | 4.50 M | 0.237 s | 0.161 s (68 %) | 0.153 s (65 %) | 66 % / 71 % |
| 4 | 676 | 6.32 M | 0.350 s | 0.189 s (54 %) | 0.190 s (54 %) | 72 % / 75 % |
| 8 | 824 | 9.92 M | 0.658 s | 0.276 s (42 %) | 0.278 s (42 %) | 76 % / 80 % |
| 16 | 1,120 | 16.67 M | 1.472 s | 0.481 s (33 %) | 0.509 s (35 %) | 80 % / 82 % |

Every update equals a build from nothing at the new pose, entry by entry. About 10 % of all links pass the moved
object's bounding sphere at every object count (the room does not grow). Build times are those with one relation in
memory; with the updated relation and a fresh one together the 16-object scene exceeds 16 GB and a build takes 4.7 to
10 s. Tensor version of the same test (`scale_tensor.json`): build 0.69 / 1.19 / 2.47 / 6.1 s, update 0.36 to 1.72 s.
The link count grows about with the square of the patch count (1.67 M to 6.02 M geometry leaves from 602 to 1,120
patches); no tier for far patches exists.

**Reviewer package.** `evaluation/145/` (built by `experiments/coflo145/report145_links.py`; `index.html`,
`index.pdf` of 8 pages, four figures, `summary.json`, `manifest.json` with sha256 of the files and sources). Its
status line says development: no protocol was frozen for these runs.

**Not done at this point.** A frozen protocol and a confirmatory run on placements unseen in development (test000 to
test007 were used to find the curved-sender defect); mesh objects (per-object test on the object's triangles); a far
tier; the source state, the single-bounce couplings and the camera read on the same relation; edit-to-image time
against a path tracer; training the factors on links; a glossy fixture.

**Propagation time on the relation (development, fixture room, rest pose, fixed Lambert factors, session scratch
script `prop_time.py`).** The generator's propagation to the outgoing Global state of all 288 patches (`lib145.outgoing`,
4 rounds) takes 0.186 s on the link relation (1.69 M entries) and 0.172 s on the stored traced records. After an edit
the Global state therefore costs about 0.11 s (relation update) + 0.19 s (propagation) in the probe code, without
the source state, the single-bounce couplings and the camera read. The development cost look of section 1 put a path
tracer at 0.063 s for the same band at 4.0 % error on this room (256 x 256).

## 11. Owner decisions of 2026-12-24, night

- The batch number stays 145 (144 is a provisional number held by another worktree).
- Work on performance first: the time from an edit to an image against a path tracer. Error numbers are not a gate
  for this work and no error threshold is set; the owner judges quality from the rendered images and error figures,
  which are therefore handed over with every step.
- Commit `b0a1aeed` (sections 0 to 10 and the `evaluation/145` package) was pushed to `origin/Canonical_CoFLO` on the
  owner's order. That order covered that commit only.

## 12. Time from a rigid edit to an image on the link relation (development)

Purpose: the owner's order of section 11. One path from "an object has moved" to "an image", with no ray traced
between surfaces, timed against a path tracer on the same GPU. Nothing in it is trained: the factors are the fixed
Lambert control, so this section measures the cost and the error of the relation, the state on it and the read, not
a learned result. No protocol was frozen; error numbers are reported, not gated.

**Code.** `experiments/coflo145/fast_edit.py` (the path and the measurement), `experiments/coflo145/report145_fast.py`
(package). Changes to committed files: `links_blocks.py`, `links_fused.py`, `links_fused_profile.py` (below).

**The path.**

1. *Relation.* The light is one more rectangle of the carrier (one patch, albedo 0, emission 15) and one more
   blocker ("free-standing rectangle", `free=("light",)`), so direct light, its shadows and the indirect light use the
   same links. After `car.set_pose` the relation is updated in part (`FusedLinks.update`, section 9).
2. *State.* Patch radiosity with four corner values per patch: the hat-weighted mean irradiance of a patch's four
   corners is turned into corner values by the inverse of the hat mass matrix (`kron([[2,-1],[-1,2]])`, limited to
   stay non-negative); a 4P x 4P matrix built from the entries by `index_add` carries it over the links; the outgoing
   light after 1 to 7 reflections is summed, so that with the read at the pixel the longest path has 8 surface points
   as in the reference (`BOUNCES = 8`).
3. *Read.* Every receiver element of the relation deposits its irradiance into the cell of its level; a static sparse
   matrix maps cells to the nodes of one table per face (mean of the adjacent cells, the sphere's seam and poles
   joined; coarser cells are first copied to the finest cells, `push=True`). Without that copy each level has its own
   lattice and the sum shows ripples of about 25 % where levels meet; the presets therefore use one receiver level
   (`r0 = max_r = vis_level`).
4. *Pixels* (`KernelPixels`, two Dr.Jit float32 kernels). The visible surface of a pixel sample is found in closed
   form per surface (rectangle, box, sphere). Direct light = albedo / pi x radiance x exact projected solid angle of
   the light's rectangle x the share of 64 segments to points on the light (rank-1 lattice) that pass the objects.
   Indirect light = albedo / pi x bilinear read of the face table. The state is read at the first hit; the canonical
   read at the second hit (final gather) is not part of this path.

Presets (eps, max_level, vis_level, r0, eps_r, max_r): fine (1, 6, 2, 2, 4, 2), medium (1, 6, 1, 1, 4, 1), coarse
(2, 5, 1, 1, 4, 1); in the raw files they are named level2, level1, coarse.

**Changes to the relation code for speed.** Each step was checked with `links_fused.py` (same links as the tensor
version, worst relative coefficient difference 2.4e-5; update equal to a build from nothing; equal after six more
updates): `results/coflo145/links_dev/fused_wide{1,2,3,4}.json`.

- `links_blocks.py`: option `free` (carrier rectangles that block), entry array `cell` (level and cell of the
  receiver element), option `ordered=False` (no sort of the entries when no consumer needs the order), `update()`
  with keys off, `_pose` with cached inverse stretch and batched bounds, `_children` without per-child loops.
- `links_fused.py`: the term kernel split into one polygon kernel over (leaf, cell) lanes in a single launch and one
  footprint kernel; hat weights from tables; the leaf table handed to Dr.Jit once per round as one array.
- Fixture room, former "cheap" setting, cube turned: update 108 ms -> 72 ms, build 142 ms -> 105 ms.
- `links_fused_profile.py` follows the new kernel calls.

**Mitsuba 3.5.1 finding.** One `mi.render` call with 64 or more samples a pixel does not lower the noise in
proportion (relative RMSE 0.076 at 16 samples, 0.053 at 64, 0.048 at 256, 0.045 at 1,024 in one call; scratch script
`pt_noise.py`), and the same seed does not give the same image. Calls of at most 16 samples with independent seeds
behave as expected. The path tracer arm and the references are therefore rendered in calls of 16 (`PASS = 16`).
Earlier sections that compare against a single large call are not corrected here.

**Protocol of the measurement** (`fast_edit.py`, RTX 5080 alone, Windows, Dr.Jit 0.4.6, torch 2.8.0+cu128). Start at
the rest pose, move to the edit, time the stages with GPU synchronisation, 8 repeats of the update (moving back and
forth) and 6 of the pixel pass, median. Edits: cube_turn (cube turned in place), sphere_far (sphere moved across the
room), both (both moved), test002 (both lifted towards the light). Sizes 256 x 256, 1280 x 720, 1920 x 1080; one
sample a pixel and 2 x 2. Reference: Mitsuba path integrator, 4,096 samples a pixel at 256 x 256 and 1920 x 1080.
Path tracer arm: the same integrator and path length at 1 to 256 samples, time of the render calls only (kernels
compiled before; the scene update after the edit is not counted). No denoiser on either side. Error: relative RMSE
and mean of the luminance error over all pixels, divided by the reference's mean luminance.

**Error attribution (development checks, cube_turn, 256 x 256, session scratch scripts).**

- Direct light at the pixels against the reference's direct band: RMSE 1.1 %, mean +0.01 % of the image mean.
- Indirect light: mean -0.9 % (fine) and -1.1 % (medium) of the image mean, about 2 % of the indirect light. A
  brute-force integral of the first indirect bounce at 64 x 64 pixels gives 0.9999 of the reference with the
  continuous outgoing light, 0.978 with one value per patch and 0.981 with the relation's own patch values: the
  deficit comes from the patch-wise outgoing light, not from the links. Four corner values per patch moved the image
  mean from -1.37 % to -1.07 % (medium).
- Flux balance of the relation: every surface receives 0.999 to 1.003 of the analytic value except the ceiling
  (0.963), which the light's black back side blocks as in the reference scene.
- The tensor and the kernel pixel pass agree to 1.3e-5 at one sample a pixel; at 2 x 2 single edge sub-samples flip
  the visible surface (largest difference 0.0137).

**Results** (run `results/coflo145/fast/run4`, times in ms; relation update and state do not depend on the image
size; total = update + state + refresh of the camera's tables (0.7 ms) + pixel pass at 1920 x 1080, 2 x 2 samples).
Build times are single runs and include kernel compilation where a kernel shape appears for the first time.

| edit | relation | entries | build | update | entries kept | state | pixels 256 / 720p / 1080p (2 x 2) | total 1080p | RMSE / mean 256 (2 x 2) | RMSE / mean 1080p (2 x 2) |
|---|---|---|---|---|---|---|---|---|---|---|
| cube_turn | fine | 3.50 M | 190.6 | 73.2 | 71 % | 8.3 | 5.1 / 6.3 / 9.1 | 91.2 | 1.61 % / -0.92 % | 1.24 % / -0.96 % |
| cube_turn | medium | 0.74 M | 52.7 | 34.0 | 74 % | 2.5 | 5.1 / 6.3 / 10.6 | 47.7 | 2.01 % / -1.07 % | 1.57 % / -1.05 % |
| cube_turn | coarse | 0.59 M | 63.8 | 32.3 | 72 % | 2.3 | 5.2 / 6.3 / 12.2 | 47.5 | 2.08 % / -1.16 % | 1.65 % / -1.15 % |
| sphere_far | fine | 3.46 M | 179.4 | 114.6 | 59 % | 8.2 | 5.1 / 6.6 / 9.9 | 133.4 | 1.95 % / -1.14 % | 1.44 % / -1.17 % |
| sphere_far | medium | 0.73 M | 50.5 | 40.4 | 60 % | 2.5 | 5.1 / 6.7 / 13.2 | 56.8 | 2.05 % / -1.26 % | 1.69 % / -1.39 % |
| sphere_far | coarse | 0.58 M | 46.7 | 36.8 | 57 % | 2.3 | 5.2 / 6.7 / 13.1 | 52.9 | 2.16 % / -1.38 % | 1.86 % / -1.55 % |
| both | fine | 3.42 M | 166.7 | 133.7 | 39 % | 8.2 | 5.2 / 6.7 / 10.0 | 152.5 | 1.78 % / -0.83 % | 1.46 % / -0.98 % |
| both | medium | 0.72 M | 52.7 | 43.6 | 41 % | 2.5 | 5.2 / 6.7 / 10.0 | 56.8 | 1.98 % / -0.93 % | 1.76 % / -1.19 % |
| both | coarse | 0.57 M | 46.2 | 40.7 | 37 % | 2.4 | 5.2 / 6.7 / 10.0 | 53.8 | 2.07 % / -1.06 % | 1.92 % / -1.36 % |
| test002 | fine | 3.38 M | 166.0 | 144.0 | 32 % | 8.1 | 5.3 / 8.5 / 14.3 | 167.0 | 1.62 % / -0.71 % | 1.80 % / -0.59 % |
| test002 | medium | 0.72 M | 50.4 | 45.2 | 34 % | 2.5 | 5.2 / 8.4 / 14.0 | 62.4 | 1.81 % / -0.64 % | 2.21 % / -0.42 % |
| test002 | coarse | 0.57 M | 45.7 | 41.6 | 29 % | 2.3 | 5.4 / 8.5 / 14.1 | 58.7 | 1.86 % / -0.68 % | 2.25 % / -0.42 % |

| edit | size | 1 spp | 2 spp | 4 spp | 8 spp | 16 spp | 32 spp | 64 spp | 128 spp | 256 spp | reference noise |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cube_turn | 256 x 256 | 2.2 (30.9 %) | 2.4 (21.7 %) | 2.8 (15.4 %) | 3.5 (10.8 %) | 4.9 (7.7 %) | 9.8 (5.5 %) | 19.6 (3.8 %) | 39.1 (2.7 %) | 78.8 (2.0 %) | 0.48 % |
| cube_turn | 1920 x 1080 | 7.9 (27.8 %) | 13.3 (19.6 %) | 24.3 (13.9 %) | 46.7 (9.8 %) | 92.1 (7.0 %) | 184.1 (4.9 %) | 368.1 (3.5 %) | 739.5 (2.5 %) | 1479.6 (1.8 %) | 0.43 % |
| sphere_far | 256 x 256 | 3.3 (42.2 %) | 3.5 (30.1 %) | 3.8 (21.1 %) | 4.6 (15.0 %) | 6.0 (10.6 %) | 12.1 (7.5 %) | 24.2 (5.3 %) | 48.3 (3.8 %) | 96.5 (2.7 %) | 0.66 % |
| sphere_far | 1920 x 1080 | 9.0 (40.1 %) | 14.5 (28.4 %) | 26.1 (20.0 %) | 48.7 (14.2 %) | 95.1 (10.0 %) | 190.5 (7.1 %) | 380.1 (5.0 %) | 762.9 (3.6 %) | 1526.7 (2.6 %) | 0.63 % |
| both | 256 x 256 | 3.4 (42.4 %) | 3.6 (30.3 %) | 3.9 (21.2 %) | 4.5 (15.1 %) | 6.1 (10.7 %) | 12.0 (7.6 %) | 24.5 (5.3 %) | 48.4 (3.8 %) | 97.1 (2.7 %) | 0.67 % |
| both | 1920 x 1080 | 8.8 (41.3 %) | 14.4 (29.2 %) | 25.6 (20.6 %) | 48.8 (14.6 %) | 94.8 (10.3 %) | 190.0 (7.3 %) | 379.7 (5.2 %) | 760.9 (3.7 %) | 1521.4 (2.7 %) | 0.64 % |
| test002 | 256 x 256 | 3.5 (60.8 %) | 3.6 (43.2 %) | 3.9 (30.5 %) | 4.7 (21.6 %) | 6.1 (15.4 %) | 12.2 (10.9 %) | 24.3 (7.7 %) | 49.3 (5.5 %) | 98.7 (3.9 %) | 0.95 % |
| test002 | 1920 x 1080 | 9.1 (69.8 %) | 14.8 (49.4 %) | 26.2 (34.9 %) | 49.8 (24.6 %) | 96.9 (17.5 %) | 194.4 (12.4 %) | 388.9 (8.8 %) | 777.4 (6.2 %) | 1554.7 (4.5 %) | 1.09 % |

Reading of the tables, cube_turn: at 1920 x 1080 the medium relation gives an image 47.7 ms after the edit at 1.57 %
RMSE; the path tracer with the nearest time (8 samples, 46.7 ms) has 9.82 %, and reaches 1.8 % at 256 samples
(1,480 ms). At 256 x 256 the same path takes 42.2 ms at 2.01 %; the path tracer has 2.74 % at 128 samples (39.1 ms)
and 1.98 % at 256 (78.8 ms). The fast path's time is nearly independent of the image size (pixel pass 5 to 14 ms);
the path tracer's grows with the pixel count. A change of the camera alone needs the pixel pass only (5.6 to 6.9 ms
with one sample a pixel at 1920 x 1080, 9 to 14 ms with 2 x 2). The pixel-pass time at 1920 x 1080 varied between
runs of the same code by up to 3 ms.

Where the update's time goes (`results/coflo145/fast/kernel_time_run3.json`, `links_dev/fused_profile4.json`): the
GPU kernels alone take 4.8 ms of a 38 ms update with the medium relation and 21 ms of 76 ms with the fine one; the
rest is Dr.Jit 0.4.6 tracing the kernels again at every call (about 12 to 13 ms per update) and tensor
operations between the kernels (`_refine`, `_classify` outside the kernels). No local environment has a Dr.Jit with
frozen kernels (`dr.freeze`, 1.1 or later).

**Visible properties of the images** (for the owner's judgement; `evaluation/145/fast_path`): no noise; the indirect
light under and on the lower side of the sphere is smoother than the reference (the table has a quarter or a half
of a patch edge between its nodes); thin stripes in the penumbra of the objects' shadows on the floor (64 fixed
points on the light); single-pixel differences along object edges.

**Reviewer package.** `evaluation/145/fast_path/` (separate sub-folder; the files of `evaluation/145/` from section
10 are unchanged): `index.html`, `index.pdf` (8 pages), five figures, four full-size images of cube_turn at
1920 x 1080, `summary.json`, `manifest.json` with sha256. Status line: development, no frozen protocol.

**Not done at this point.** A frozen protocol and a confirmatory run; learned factors and view-dependent responses on
this path (the state here is the fixed Lambert control); the canonical read at the second hit; mesh objects; a far
tier (links grow about with the square of the patch count); larger scenes (LR3 scale); a relation update without
the per-call tracing overhead; the path tracer's own scene update time after an edit.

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

Package: `evaluation/145/first_hit_limits/` (two figures, `index.html`, `index.pdf`, `summary.json`, `manifest.json`).

## 14. Owner decisions of 2026-12-24, night (second set); atlas default; link coupling in the canonical composition (development)

**Owner decisions.**

- "atlas로 바꿔. 그리고 coupling 연결 작업 계속 진행해": a mesh surface is partitioned by the UV-informed atlas in its
  object frame by default (commit `4340cfac`: `SurfaceSpec` resolves `partition`, `frame`, `chart`, `sweep` left unset
  to the atlas in the object frame; naming `chart` or `sweep` selects the grid partition with its former defaults).
- Directive for the continuation of this worklog (verbatim):

  > First-hit Readout을 CoFLO의 새로운 실행 구조 후보로 채택하고 개발을 계속한다.
  > 1. 새로운 Geometry Relation을 Canonical CoFLO의 실제 Functional Transport Composition에 연결한다. 모든 개발은 coflo/ 내부에서 진행하며, experiments/에 별도의 프레임워크를 만들지 않는다.
  > 2. 기존 Spatial·Angular Functional Representation과 LOW + Single Flight + Global Factor 구조를 보존한다. 현재 Fast Path의 방향 독립적인 Radiosity State로 대체하지 않는다.
  > 3. First-hit Functional Readout을 구현한다. 이상적인 반사·굴절처럼 Delta Scattering이 발생하는 경우에는 물리적으로 경로를 연장하여 Non-delta Surface에서 State를 읽는 방식을 검증한다. 특정 재질이나 형상에 종속적인 우회 경로는 만들지 않는다.
  > 4. LOW와 Functional State 사이의 광수송 경로 소유권을 명확하게 유지하여 누락이나 중복 계산을 방지한다.
  > 5. Glossy, Mirror, Dielectric에 대한 실제 CoFLO 렌더링을 검증한다. 카메라에서 직접 관측하는 반사·굴절뿐 아니라 해당 표면이 Sender로 작용하는 Sharp Interreflection과 Caustic도 확인한다.
  > 6. 기존 Fidelity를 저해하지 않으면서 앞서 확인한 Fast Path의 성능상 이점을 확보하는 것을 목표로 한다. Angular Resolution의 일괄 확대나 불필요한 Bitwise 검증은 지양한다.
  >
  > 현재 비학습 Fast Path는 성능 및 품질 비교를 위한 내부 Baseline으로 보존한다. 새로운 독립 실험체를 만드는 것이 아니라 Canonical CoFLO 자체를 발전시키는 작업임을 명심한다.

**Link coupling (`coflo/transport/link_coupling.py`, canonical code).** `LinkCoupling(relation).apply(outgoing)`
returns the incident state C outgoing from a link relation built with `angles=True`, without tracing. Per entry the
relation now also stores the footprint's box inside the receiver bin (centre and half width in both bin coordinates),
the place of the departure direction inside the sender bin and the sender level (`ang`, seven numbers; tensor
reference and kernels, same values to 2e-4). The sender's radiance is the outgoing state's lumped radiance averaged
over the sender element's cell at that place in the bin; the flux is spread as a box over the receiver element's cell
and over the footprint's box, and projected on the incident state's hat nodes (per-cell angular accumulation, then
cells to spatial nodes). `compose._couple`, `compose.coflo_response` and `SceneState.build` take `coupling=`; with it
every coupling of the composition (first flight, learned Global part, explicit part) uses the relation. Not handled:
domain boundaries with ray interfaces and exit rays, charts with per-node masses (mesh surfaces), and mesh surfaces
as blockers.

**Comparison with the traced coupling** (`experiments/coflo145/coupling_check.py`, measurement script; fixture room,
288 patches, the fixture's compiled operators; source state and q = S s traced as before; traced reference = mean of
two couplings of 64 launches x 4 M rays, 12.1 to 12.6 s each on the RTX 5080; RMS difference relative to the RMS of
the reference at three groupings; `results/coflo145/links_dev/coupling_check1.json`).

| pose | setting | entries | apply | incident E1: patch / address / node | single = S E1: patch / address / node | flux ratio |
|---|---|---|---|---|---|---|
| rest | level 1 | 0.73 M | 21.0 ms | 2.00 % / 8.46 % / 43.6 % | 2.05 % / 2.06 % / 5.7 % | 0.9953 |
| rest | level 2 | 3.49 M | 156 ms (first call) | 1.18 % / 5.52 % / 34.9 % | 1.23 % / 1.24 % / 3.1 % | 0.9955 |
| cube_turn | level 1 | 0.73 M | 21.0 ms | 1.95 % / 8.31 % / 43.5 % | 2.00 % / 2.01 % / 5.7 % | 0.9951 |
| cube_turn | level 2 | 3.47 M | 58.0 ms | 1.17 % / 5.53 % / 35.0 % | 1.22 % / 1.23 % / 3.2 % | 0.9957 |
| test002 | level 1 | 0.71 M | 20.6 ms | 1.93 % / 12.89 % / 56.1 % | 1.89 % / 1.92 % / 9.1 % | 0.9976 |
| test002 | level 2 | 3.34 M | 56.0 ms | 1.36 % / 8.84 % / 42.5 % | 1.40 % / 1.42 % / 5.3 % | 0.9977 |

The traced reference against itself (its two couplings): incident 0.13 to 0.14 % per patch, 0.56 to 0.72 % per
address, 7.8 to 11.8 % per node; single 0.12 to 0.14 % per patch, 0.13 to 0.14 % per address, 0.4 to 0.5 % per node.
The per-node difference of the incident state is mostly a difference of single angular nodes that the response S
averages; total flux is 0.2 to 0.5 % low. Not compared here: images, the learned Global part, non-diffuse responses.
