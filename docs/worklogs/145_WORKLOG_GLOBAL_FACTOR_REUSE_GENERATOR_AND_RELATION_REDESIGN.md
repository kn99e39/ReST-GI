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

## 15. First-hit readout in the canonical camera; source state and learned Global part on the relation (development)

Everything in this section is canonical code (`coflo/`); `experiments/coflo145/` holds scene configuration,
measurement and report scripts only. No protocol was frozen; no threshold is applied.

**First-hit readout** (`coflo/rendering/transport_camera.py`, `TransportCamera.trace_first`, read by the existing
`read`). The state is read at the first hit whose response is not a delta distribution. A hit whose whole response
is a delta distribution in direction (the adapter's response reports it: `BsdfResponse.delta`, from the BSDF's
component flags) or that lies on the dielectric domain is continued by the physical response (the sampled delta
event, `dielectric_walk`) with its throughput T, up to `max_delta` events. Ownership of the light paths, by the
number n of scattering events that are not such camera-side events:

| buffer | content | owner |
|---|---|---|
| EMIT | emitters seen directly or through the delta chain | camera (LOW) |
| L1 | T x next-event estimate of the direct scattering at the read point y (n = 1) | camera (LOW) |
| H | T x B(y, w), B = Single-flight + Global outgoing states (n >= 2) | state |

L2 is not produced: n = 2 is the Single-flight state. The state composition itself is unchanged (`single`,
`explicit`, `learned` of `compose.coflo_response`); the second-hit camera (`trace`) reads the same states one hit
later. A response with both delta and non-delta components is read as a whole at the hit and not continued (its delta
part then has the state's resolution): splitting a state by lobe is not implemented. Tests
(`tests/test_coflo_first_hit.py`): with a state of radiance one, a diffuse first hit reads exactly one and EMIT + L1
equals a path tracer limited to direct light; with a mirror floor nothing is read on the mirror, every chain ends
either on a read surface or on the light (H / rho + EMIT / (rho L_e) = 1 per pixel), and EMIT + L1 equals a path
tracer limited to three vertices.

**Narrow lobes** (`trace_first(min_lobe=...)`, my decision, see the results below). The outgoing state of a surface
with a narrow reflection lobe holds a blurred reflection, so a read at such a hit loses what the second-hit camera
showed. With `min_lobe`, a hit whose lobe is narrower is continued like a delta event, with two differences that
keep the ownership: its direct scattering stays a next-event estimate at the hit, and an emitter met by the
continuation is not counted. The lobe width is measured, not taken from material parameters:
`coflo.physical.response_sampling.lobe_half_angles` samples each surface's physical response for light arriving 45
degrees off the normal and returns the half-angle of the cone about the mean reflected direction that holds half
the reflected flux (0 for a mirror, 45 degrees for a diffuse surface, about twice the roughness in radians for a GGX
lobe). The runs below use one direction bin of the carrier (22.5 degrees) as `min_lobe`; without `min_lobe` only delta
responses are continued (the literal reading of the directive).

**Source state from the relation** (`coflo/transport/link_coupling.py`). `LinkRelation(senders=, receivers=)`
restricts a relation to links between given surfaces. `scene_coupling(adapter, carrier, **settings)` builds the
relation among the carrier's surfaces with the scene's emitting surfaces as fixed blockers, and a second relation on
a carrier that holds the emitting surfaces after the carrier's own (`MeshSceneAdapter.emitters`: area emitters with
constant radiance on analytic shapes) restricted to the links that leave them. `LinkCoupling.source()` deposits
their flux with the emitted radiance: the source state s without rays. `LinkCoupling.update()` carries rigid edits
to both relations. `coflo_response` takes s from the coupling object when it has sources. Test: after an edit the
updated source equals a build at the new pose, and its total equals the analytic form factor of the floor within 5 %.

**Learned Global part on the relation.** `coflo.training.global_training.global_incident` accepts a
`PersistentGenerator` with geometry = (LocalGeometry, relation); with a relation built with `ordered=True` the
production composition (`coflo_response(generator=, geometry=, coupling=)`) then runs without a traced step.

**Response operator in rotation form** (`coflo/transport/operator.py`, `RotationOperator`). The direction bins are
rings of equal azimuth sectors with the same nodes in every sector, so the operator of a response that is invariant
under rotation about the normal depends on the two sectors only through their offset. `RotationOperator` stores the
compiled K averaged over the 16 rotations (same expectation, lower compile noise) and applies it per azimuth
frequency: 9 products of size [484, 196] in place of one of size [7744, 3136]. `apply_response` also applies the
spatial weights before the angular operator (49 to 25 rows). An anisotropic response must keep its dense K.

**Dielectric domain declared on a mesh-scene adapter.** `MeshSceneAdapter(dielectric=dict(shape_id, max_internal))`
makes the named transmissive shape a carrier surface and the adapter's dielectric domain.

**Spatial weights: sampling error per node** (`coflo/transport/operator.py`, `SpatialWeights(stratified=True)`).
The first first-hit images showed blotches on every diffuse surface and a star at the bottom of the sphere, with the
traced coupling and with the link coupling alike. Two causes I named without a separating test were wrong (sampling
noise of K: the rotation form removed a starburst on the wall but 512 -> 8,192 samples per node changed the image
error from 2.73 % to 2.70 %; the sphere's chart pole: not tested). The separating tests:

| read of the same state (diffuse, rest, links level2, camera 64 samples) | indirect RMSE | sphere | cube | room |
|---|---|---|---|---|
| as stored | 4.68 % | 5.65 % | 5.14 % | 4.14 % |
| angular nodes of each bin replaced by their mean | 4.67 % | 5.65 % | 5.09 % | 4.14 % |
| no direction dependence at all | 4.67 % | 5.65 % | 5.10 % | 4.14 % |
| one value per patch | 5.16 % | 8.47 % | 3.35 % | 4.05 % |

| spatial weights W, independent draws per incident node | indirect RMSE | sphere | cube | room |
|---|---|---|---|---|
| 16 (the measurement script's and the WL141 harness's value) | 4.60 % | 5.81 % | 4.77 % | 4.06 % |
| 256 | 3.19 % | 4.11 % | 3.48 % | 2.71 % |
| 2,048 | 3.09 % | 4.06 % | 3.28 % | 2.62 % |

The pattern is in the spatial part of the state and falls with the sample count of W. W is compiled per patch by
Monte Carlo; its error moves flux between the outgoing nodes of a patch and keeps the patch's total, so flux
totals, per-patch comparisons and the flux tests do not see it, and a read at the second hit integrates it away
(same state: 1.6 % at the second hit, 2.6 % at the first). For a constant incident density the error per outgoing
node is 7.3 % at 16 independent draws, 3.7 % at 64 (the default of the canonical training path and of the
Playground), 1.8 % at 256; with a jittered grid over each incident hat (`stratified=True`) 2.6 % at 16, 0.76 % at
64, 0.22 % at 256 (`tests/test_coflo_spatial_weights.py`). The default stays the independent draws (earlier runs
remain reproducible); the first-hit measurements below use the stratified weights with 256 samples. With them the
diffuse scene reads (camera 64 samples): first hit indirect 2.88 % (image 2.16 %), second hit image 3.18 %.
Why this was not caught earlier (owner's question, 12-24): the read was moved from the second to the first hit
without re-qualifying the sampling settings upstream, which had only been validated under a read that integrates
the state; and every check so far was an integrated quantity.

**Owner decisions and orders of 2026-12-25 (night to early morning), verbatim.**
- On who fast-forwards `Canonical_CoFLO` in this worktree to the peer session's merge of WL140 + WL144: "니가 해".
  I run it once my fix commits are merged there, the peer has sent its hash and test results, and nothing runs from
  the worktree; no push without an order.
- "first hit에서 나오는 artifact는 second hit으로 옮기면 많이 가려지는 것은 같았다만, 그렇게 되면 first hit에서 얻어낸
  성능상의 이점을 잃어버리게 되는거니?" My answer: the state build is the same for both; the loss is in the step
  from state to image (one more ray and one more shadow ray per camera sample, and an estimate that needs many
  samples). Owner: "좋아. 일단 그대로 진행하자."
- Placement: "가능하면 지금 작업 69번 서버로 이관해주라" (01:20), then "작업 다시 로컬로 돌려. 69번에서는 피어 세션이
  Generator 학습 붕괴 원인을 조사할거야." (about 04:35). run3 below ran on LabServer69 (RTX 3090), everything after
  it on the local PC (RTX 5080). Times of the two machines are not compared with each other.

**Defect workflow** (`wf_723e0959-ef9`, owner order of 12-24: "workflow를 써도 좋으니 일단 토큰 박아가면서 해결이라도
해보는게 좋겠네"). Five investigators, each followed by an independent verifier that re-measured with its own scripts
and references; the agents wrote only to a scratch folder and proposed changes, I applied them. Eight of ten agents
finished; the verifiers of items 3 and 4 stopped at the account's usage limit, so those two findings are an
investigator's alone.

| # | question | investigator's cause | verifier |
|---|---|---|---|
| 1 | radial streaks on diffuse surfaces at the first hit | Monte Carlo noise of the compiled angular operator K | confirmed (two poses, three random streams) |
| 2 | state too dark at contacts (floor next to the cube, bottom of the sphere) | hat supports that reach under the object; chart pole | locations confirmed; neither proposed change fit for canonical code |
| 3 | mean of the state's part 2 % low; error budget | covered supports (-1.24 points), coarse sender elements (-0.54 points) | not run |
| 4 | glass sphere: ownership and accuracy | ownership complete and exclusive; caustic limited by the receiver lattice; surplus energy from the glass as a link sender | not run |
| 5 | mirror and glossy surfaces as senders; second-hit camera 6 % dark with a mirror floor | sender elements chosen by geometry alone; the second-hit camera lacks the light a delta response reflects | partly holds |

*Item 1, applied (commit 1af35988).* `AngularCompiler.compile` drew 512 directions per incident node and spread them
over 7,744 outgoing nodes: an entry error of 2.6 times the mean entry, one fixed pattern per material group, read
directly at the first hit. A response that can be evaluated (`sample_density` and `eval_pdf` on the bound response;
`operator.DiffuseResponse`) is now integrated by two techniques combined with the balance heuristic: the drawn
directions and the midpoints of a raster over every outgoing bin. The hats are integrated over the raster cells
exactly (`hat_cell_means`), because the verifier found a fixed pattern of 3.5 to 8 % of the mean entry when a
midpoint raster does not line up with the outgoing lattice; with the exact cell means the fixed part is at most 0.3 %
for the lattices (7 to 13 nodes) and rasters (10 to 24 cells) tested. Delta events keep their drawn direction, a plain
callable is compiled as before, and every column is scaled to the flux of its drawn directions. Measured by the
verifier on the diffuse scene: direction-dependent part of the first-hit read 0.927 % -> 0.007 % of the mean
indirect light; second-hit images unchanged against the path tracer; mirror K unchanged (2.3e-7); glossy cube: no
harm and no gain at the first hit. Limits: learned responses and plain callables stay on the drawn directions alone;
the number of raster passes is a second accuracy setting for narrow lobes (GGX 0.10: operator error 12.3 % at 4
passes, 7.1 % at 16); the compile cost (321 M evaluations per material group) is not measured.
`tests/test_coflo_angular_compile.py` (6 tests).

*Item 2, not applied.* Both locations are real: the floor band next to the cube reads -0.045 of the image mean
(about -30 % at the contact line), the sphere has a dark spot at its chart pole. The lattice cannot hold the step of
light at the edge of an object's footprint (a unit step reads -0.37 / -0.25 / -0.13 in the first three bins). The
proposed "exposed node measure" removes the band only for the fixture's 1 cm gap (-0.0452 -> -0.0100); at gaps of
3 cm and 5 cm 77 % and 56 % of the band remain and the rule marks nothing, a wider rule over-corrects (+0.033), it
leaves a bright line (up to +0.11), makes the second-hit read near the contact worse (-0.003 -> -0.031) and does not
touch the tail 15 to 50 cm away. At the pole the readout explains under half of the deficit (-0.0105 of -0.023 with
exact moments), the spatial weights -0.004, about -0.008 is unexplained; the proposed pole readout over-corrects on
exact moments (+0.0165) and makes a glossy sphere's pole worse (-0.0885 -> -0.1403). Both stay open as limits of the
state's spatial lattice at steps of the illumination.

*Item 3, investigator only.* Error budget of one first-hit image at 64 samples (2.17 % rms): camera noise of the
direct light 1.74, mean offset -0.89, structure 1.00. The mean of the state's part moves from -2.01 % to -0.22 %
with the exposed supports (same mechanism as item 2; about half of that gain is the ceiling behind the lamp panel)
and with sender elements never coarser than one node interval (one transfer 0.9957 -> 1.0000; entries 3.49 M ->
13.33 M). Excluded by measurement: off-by-one in the orders, camera records, K reflectance, source, assembly,
truncation. The second change is available as `LinkRelation(min_level=)` and measured below; the first is not
applied (item 2).

*Item 4, investigator only.* Path classes E and D are exact and the caustic class is produced once, through the
state on the glass boundary. The caustic is inaccurate because it is stored on the receiver's lattice (floor in the
sphere's shadow: 67.8 % rms, mean +15.4 %; 5.99 % / +0.43 % when ray hits are read at the floor point). The link
coupling adds energy when the glass boundary is the sender (+4.3 % over all exits, +35 % in the reflected part),
removed by sender elements 16 times smaller. Proposals: ray-level records of the light of delta chains, read by the
camera (a structural change: reported to the owner, not added); the sender criterion (below); unbiased termination
inside the domain (17.00 -> 3.76 exit rays per boundary ray at unchanged flux).

*Item 5, verified in part.* The energy of the light a mirror or glossy floor sends is right within 1 to 3 %, its
pattern is not. Verified changes: (a) sender elements that follow the lobe width (below): mirror floor, three
views, image RMSE 3.35 -> 2.60 %, 10.34 -> 6.90 %, 10.10 -> 5.76 %, second pose 8.33 -> 3.84 %, entries +27 %; the
all-diffuse scene is unchanged, and the same refinement forced on a diffuse floor changes the image by at most
0.15 %, so the gain comes from the narrow response. (b) The second-hit camera has no term for the direct light that
a delta response at the second hit reflects; with the term the mean moves from -6.42 % to -0.46 % (view down at the
floor: -61.0 % -> -0.61 %) and the RMSE at 32 samples from 10.2 % to 28.0 %, because the light arrives as rare
bright samples. The verifier's corrections: the lobe rule stops at one bin although glossy 0.20 still gains from a
forced refinement (5.74 -> 5.16 %); the mirror cube in the fixture's view gets slightly worse (3.67 -> 3.75 %); what
remains on the ceiling is as large in the all-diffuse scene (8.46 / 10.82 % against 9.37 / 11.37 %); and on the
receiver side the defect is the footprint itself: near the normal the box in (cos, azimuth) covered at most 2 of
16 azimuth sectors where the light covers about 7, which puts 27 % of the flux of the patch under the light into
the wrong bin (9.4 % over the whole floor).

**run3: first-hit measurement after the K change** (LabServer69, RTX 3090, commit 1af35988, `first_hit_readout.py`,
256 x 256, camera 256 samples, K = 12 orders, rest pose, references 2 x 2,048 samples). Image RMSE / mean, relative,
reference noise removed. "firstx" = first hit with `min_lobe` of one direction bin.

| case | arm | first | firstx | second | state build |
|---|---|---|---|---|---|
| diffuse | traced | 1.24 / -0.51 % | | 1.62 / -0.31 % | 99.3 s |
| diffuse | links level2 | 1.51 / -0.92 % | | 1.68 / -0.53 % | 3.1 s |
| diffuse | links level1 | 1.67 / -0.97 % | | 1.69 / -0.51 % | 2.5 s |
| diffuse | links level1, learned Global | 2.51 / -1.81 % | | 1.87 / -0.82 % | 1.0 s |
| glossy floor 0.20 | traced | 1.44 / -0.42 % | 1.34 / -0.36 % | 2.39 / -0.24 % | 99.0 s |
| glossy floor 0.20 | links level2 | 2.11 / -1.20 % | 1.79 / -0.98 % | 2.49 / -0.65 % | 3.2 s |
| glossy floor 0.05 | traced | 2.56 / -0.33 % | 1.40 / -0.19 % | 7.37 / -0.06 % | 185.0 s |
| glossy floor 0.05 | links level2 | 3.87 / -0.94 % | 2.25 / -0.75 % | 7.48 / -0.41 % | 3.9 s |
| glossy cube 0.10 | traced | 2.93 / -0.75 % | 1.84 / -0.51 % | 2.88 / -0.36 % | 185.6 s |
| glossy cube 0.10 | links level2 | 4.07 / -1.22 % | 2.13 / -0.94 % | 2.96 / -0.61 % | 3.9 s |
| mirror floor | traced | 1.45 / -0.47 % | | 9.10 / -6.21 % | 186.2 s |
| mirror floor | links level2 | 3.72 / -0.93 % | | 9.63 / -6.43 % | 3.9 s |
| mirror cube | traced | 3.06 / -0.77 % | | 4.54 / -0.96 % | 186.7 s |
| mirror cube | links level2 | 3.39 / -1.18 % | | 4.64 / -1.19 % | 3.9 s |
| glass sphere | traced, 4 launches | 14.53 / +0.37 % | | 10.12 / -0.36 % | 44.0 s |
| glass sphere | links level2 | 17.88 / +0.62 % | | 10.13 / -0.15 % | 2,188.9 s |

The link relation took 0.8 to 2.0 s to build and holds 3,485,017 entries (level2) or 733,551 (level1). The camera
traced 16.8 M samples in 0.77 s (first hit) and 1.54 s (second hit) on the diffuse scene, 13.7 s and 21.9 s on the
glass scene. Two things stand out and are taken up below: the second-hit camera is 6 % dark with a mirror floor,
and the glass state with links took 36 minutes, 180 s for every application of the domain's response.

**Link relation** (commit 1cbdbe5a; `coflo/transport/links.py`, `links_kernels.py`, `link_coupling.py`).
- *Footprint around the normal.* A link deposits its flux in a box of the sender element's solid angle around its
  direction, in the receiver's (cos, azimuth) coordinates. The azimuth half-width was clamped to half a sector so
  that a window of three sectors sufficed; near the normal a solid angle far below a direction bin spans many
  sectors, and the clamp turned the box into a radial strip (the verifier's finding under item 5). The box may now
  span all sectors but one (`azimuth_sectors`, shared by the tensor and the kernel version: the kernel returns the
  box, the host cuts it into sectors; three sectors away from the normal, all of them near it). Entries +2.2 %.
- *Sender elements by lobe width.* `LinkRelation(lobe_s=, lobe_r=)`: per surface, the solid angle of its response
  lobe as a fraction of a direction bin; a sender element is split until its solid angle is below eps x bin x the
  smaller fraction of the link's two surfaces. `scene_coupling(lobes=, lobe_floor=1/4)` takes the half-angles of
  `lobe_half_angles` and applies the rule to the links that leave a narrow-lobe surface and to the light's links
  that arrive on it (the verifier measured no gain from the links that arrive from other surfaces). The floor 1/4
  is the investigator's value on this fixture; the verifier's limits stand: the rule stops at one bin, the lobe is
  one number per surface probed at 45 degrees, and the element size a mirror needs depends on the angular detail of
  the incident light, not on the lobe.
- *Least sender level.* `LinkRelation(min_level=)`, the second change of item 3, as an option (default off).

run4 (local RTX 5080; before = 1af35988, after = 1cbdbe5a, same references; first hit, 256 samples, links level2;
image RMSE / mean):

| case | before | footprint | + lobe rule | + least level 2 |
|---|---|---|---|---|
| diffuse | 1.51 / -0.92 % | 1.51 / -0.92 % | 1.51 / -0.92 % | 1.37 / -0.67 % |
| glossy floor 0.20 | 2.10 / -1.19 % | 2.07 / -1.25 % | 2.07 / -1.25 % | 1.73 / -0.76 % |
| glossy floor 0.05 | 3.85 / -0.93 % | 3.59 / -1.29 % | 3.39 / -1.04 % | 3.05 / -0.55 % |
| glossy cube 0.10 | 4.13 / -1.25 % | 4.09 / -1.25 % | 4.10 / -1.25 % | 3.62 / -1.01 % |
| mirror floor | 3.71 / -0.90 % | 3.09 / -1.31 % | 2.12 / -1.03 % | 2.06 / -0.88 % |
| mirror cube | 3.39 / -1.18 % | 3.25 / -1.16 % | 3.33 / -1.17 % | 3.23 / -0.91 % |
| entries (mirror floor) | 3,485,017 | 3,559,997 | 4,500,383 | 13,928,519 |

The footprint and the lobe rule help where a surface with a narrow lobe receives or sends light (mirror floor:
3.71 -> 2.12 %) and leave the diffuse scene as it was. With the footprint alone the mean of the two specular-floor
scenes moves down by 0.4 points while the RMSE falls. The mirror cube is slightly worse with the lobe rule than with
the footprint alone (3.25 -> 3.33 %), as the verifier saw. The least level lowers the mean offset by 0.2 to 0.5
points and the RMSE by 0.05 to 0.5 points for 3.8 times the entries: state build 2.2 s -> 7.1 s where it fits; on
most scenes it did not fit the 16 GB card and the state build took 12 to 128 s. It is not a default.

**Dielectric domain on the state interface** (`coflo/transport/domain.py`, `dielectric.py`, `ledger.py`). The
domain's response draws atoms from the incident state on its boundary and follows each through the domain. The
count was the composition's launches x packets (32 x 4,194,304 = 134 M atoms per application), a number chosen for
the rays of a whole scene, and every atom was carried through all 16 interior incidences, whatever flux it still
held. Two changes:
- `DielectricOperator(state_atoms=)`: the number of atoms drawn from the boundary state per application.
- `propagate_atoms(roulette=)`: after an interior reflection an atom whose flux is below roulette x its entry flux
  goes on with probability flux / (roulette x entry flux) and carries flux / probability; ended atoms leave the
  batch. Unbiased; the ledger gets a `roulette` row (flux ended less flux gained) and still closes exactly.
  Without `roulette` the function is unchanged (every batch keeps one row per incident atom, which
  `tests/test_coflo_mesh_domain.py` relies on). Rows per atom on a sphere: 17.00 without, 5.14 / 3.38 / 2.17 at
  0.01 / 0.1 / 1; total exits equal within 2e-4.
`tests/test_coflo_dielectric_roulette.py` (5 tests).

Glass sphere, links level2, roulette 0.1 (local RTX 5080; the 134 M row is run3 on the RTX 3090):

| atoms per application | first | second | state build |
|---|---|---|---|
| 134 M, no roulette | 17.88 / +0.62 % | 10.13 / -0.15 % | 2,188.9 s |
| 16 M | 17.59 / +0.50 % | 10.13 / -0.19 % | 62.7 s |
| 4 M | 17.54 / +0.47 % | 10.13 / -0.19 % | 17.3 s |
| 1 M | 17.57 / +0.42 % | 10.13 / -0.22 % | 6.0 s |

The image error does not depend on the atom count in this range: it is set by what the state can hold of the
caustic (item 4), not by sampling. Counting the smooth boundary as a delta response in the lobe rule gave no gain
(first hit 17.54 -> 17.76 %, mean +0.47 -> +0.43 %; floor 1/16: 17.76 %, +0.29 %; entries +3 % and +20 %), so the
measurement script passes the lobes as `lobe_half_angles` returns them (domain boundaries count as wide).

**Second-hit camera: light scattered by a delta response** (`TransportCamera._batch`, `_delta_light`). The camera
owns EMIT, L1 (direct light scattered at the first hit) and L2 (direct light scattered at the second hit, then at
the first). Both are next-event estimates, which are zero where the response is a delta distribution, and nothing
replaced them: with a mirror the light path light -> mirror -> surface -> camera had no owner. The delta direction
is now followed and an emitter it meets is added (to L1 at the first hit, to L2 at the second; the extra ray is
traced only when a batch has such hits). Tests (`tests/test_coflo_first_hit.py`, 2 new): with a mirror floor, and
with a diffuse floor and a mirror wall, EMIT + L1 + L2 equals a path tracer limited to three vertices within 3 %.
The term is unbiased and arrives as rare bright samples (the verifier measured 10.2 -> 28.0 % RMSE at 32 samples
while the mean moved from -6.42 % to -0.46 %).

**run5: all changes of this section together** (local RTX 5080, 2026-12-25 05:05:58 to 05:19:27; code: the tree of the
merge of this branch with WL140 and WL144 (8e772911, tree d94275e4) with the domain, camera and measurement-script
changes of this section on top, uncommitted at the time: diff kept as
`results/coflo145/first_hit_dev/run5/logs/uncommitted.diff`, sha256 f2585c6c49047bfe..., committed with this
section; `first_hit_readout.py`, seed 145900, 256 x 256, camera 256 samples, K = 12 orders, rest pose, operators
compiled with 512 draws per node, stratified spatial weights with 256 samples, references 2 x 2,048 samples; glass:
1 M atoms per application, roulette 0.1, boundary response LearnK with the WL130B network C2_SMOOTH_seed13001; the
learned arm uses the generator L_1 of dev3, not retrained, and holds orders <= 7 at the first hit, <= 8 at the
second). Image RMSE / mean, relative, reference noise removed.

| case | arm | first | firstx | second | relation | state build | entries |
|---|---|---|---|---|---|---|---|
| diffuse | traced | 1.23 / -0.52 % | | 1.62 / -0.31 % | | 81.9 s | |
| diffuse | links level2 | 1.51 / -0.92 % | | 1.68 / -0.53 % | 0.80 s | 2.3 s | 3,559,997 |
| diffuse | links level1 | 1.67 / -0.97 % | | 1.69 / -0.51 % | 0.87 s | 1.5 s | 751,848 |
| diffuse | links level1, learned Global | 2.49 / -1.78 % | | 1.86 / -0.81 % | 0.64 s | 0.6 s | 751,848 |
| glossy floor 0.20 | traced | 1.43 / -0.44 % | 1.32 / -0.35 % | 2.39 / -0.25 % | | 82.6 s | |
| glossy floor 0.20 | links level2 | 2.07 / -1.25 % | 1.72 / -0.99 % | 2.49 / -0.64 % | 0.81 s | 2.2 s | 3,559,997 |
| glossy floor 0.20 | links level1 | 2.45 / -1.24 % | 1.95 / -1.01 % | 2.55 / -0.59 % | 0.70 s | 1.5 s | 751,848 |
| glossy floor 0.05 | traced | 2.70 / -0.41 % | 1.39 / -0.22 % | 7.37 / -0.07 % | | 85.2 s | |
| glossy floor 0.05 | links level2 | 3.39 / -1.04 % | 1.84 / -0.72 % | 7.43 / -0.39 % | 0.86 s | 2.4 s | 4,500,383 |
| glossy floor 0.05 | links level1 | 3.99 / -1.20 % | 2.11 / -0.70 % | 7.44 / -0.32 % | 1.29 s | 1.5 s | 984,042 |
| glossy cube 0.10 | traced | 3.20 / -0.88 % | 1.84 / -0.50 % | 2.88 / -0.36 % | | 84.6 s | |
| glossy cube 0.10 | links level2 | 4.10 / -1.25 % | 2.11 / -0.93 % | 2.95 / -0.62 % | 0.86 s | 2.3 s | 3,588,462 |
| glossy cube 0.10 | links level1 | 4.49 / -1.36 % | 2.14 / -0.95 % | 2.94 / -0.59 % | 1.22 s | 1.5 s | 758,805 |
| mirror floor | traced | 1.45 / -0.46 % | | 9.82 / -0.25 % | | 84.3 s | |
| mirror floor | links level2 | 2.12 / -1.03 % | | 9.90 / -0.60 % | 0.85 s | 2.5 s | 4,500,383 |
| mirror floor | links level1 | 2.63 / -1.31 % | | 9.93 / -0.85 % | 0.70 s | 1.5 s | 984,042 |
| mirror cube | traced | 3.05 / -0.77 % | | 3.46 / -0.59 % | | 84.7 s | |
| mirror cube | links level2 | 3.33 / -1.17 % | | 3.57 / -0.83 % | 0.85 s | 2.3 s | 3,781,379 |
| mirror cube | links level1 | 3.80 / -1.37 % | | 3.77 / -0.91 % | 1.25 s | 1.5 s | 805,982 |
| glass sphere | traced, 4 launches | 14.55 / +0.35 % | | 10.12 / -0.35 % | | 19.0 s | |
| glass sphere | links level2 | 17.57 / +0.42 % | | 10.13 / -0.22 % | 0.81 s | 6.4 s | 3,559,997 |
| glass sphere | links level1 | 24.07 / -0.04 % | | 10.14 / -0.09 % | 0.65 s | 6.0 s | 751,848 |

The camera traced its 16.8 M samples in 0.48 to 0.59 s (first hit) and 1.04 to 1.08 s (second hit) on the scenes
without delta surfaces, 0.95 / 1.72 s with the mirror floor, 4.47 / 8.06 s with the glass sphere. Against run3 (same
settings, other machine): the second-hit camera with a mirror floor is no longer dark (mean -6.21 % -> -0.25 %) and
is noisier (RMSE 9.10 -> 9.82 %); with the mirror cube 4.54 / -0.96 % -> 3.46 / -0.59 %. What the images still
show, for the owner's judgement (package below): a noisy second-hit image with the mirror floor; a brighter patch in
the mirror floor's reflection near the lamp at the first hit; the dark line on the floor at the cube's contact
(item 2); blocks on the glossy cube's face where its own state is read at the first hit (gone with `min_lobe`); the
caustic under the glass sphere far too bright and wide at the first hit (item 4).

**The lobe rule under rigid edits** (`tests/test_coflo_links.py`, 11 tests). A scene coupling built with `lobes`
(mirror floor) and updated after a rigid edit holds the same links as a build at the new pose, on the edited carrier
and on a carrier made at that pose. The coefficients are not equal bit for bit: 1 of 23,377 entries without the lobe
rule and 9 of 36,013 with it differ by up to 1.4e-6 relative (single-precision rounding; the kernels see other
batches). This also holds without the lobe rule and was not visible in the earlier test of `scene_coupling`, which
compared the source state within 1e-4. Not pursued (directive, point 6).

**Time from a rigid edit to an image** (`compose_profile.py`, in run5; all-diffuse scene, the production composition
on the relation with the learned Global part: `LinkCoupling.update`, source from the relation, five applications of
S, three of C, the generator, assemble; median of 4 edits, milliseconds):

| relation | responses | update | source | S (5 x) | C (3 x) | generator | assemble | total |
|---|---|---|---|---|---|---|---|---|
| level1, 750,863 entries | dense | 82.2 | 6.1 | 296.5 | 70.5 | 19.1 | 14.0 | 489.0 |
| level1 | rotation form | 94.8 | 6.4 | 190.4 | 75.4 | 20.9 | 14.8 | 402.4 |
| level2, 3,548,190 entries | dense | 213.8 | 7.0 | 299.0 | 195.2 | 54.3 | 14.2 | 784.4 |
| level2 | rotation form | 209.4 | 6.7 | 177.6 | 196.6 | 53.8 | 13.8 | 661.6 |

**The remaining state as one state** (`coflo/transport/compose.py`, `coflo_total`, new; `coflo_response` and every
other function unchanged). The module text has said from the start that production couples G once; the code built
the state as its three parts (single, explicit, learned), each with its own response and coupling, because the
parts are measured on their own. A reader of the sum (the camera's H) needs R only:

    q = S s,   E1 = C q,   E = generator(geometry, s),   G = S (E1 + E),   R = S (E1 + C G)

three responses and two couplings in place of five and three. S and C are linear, so R is the same sum
single + explicit + learned. Test `tests/test_coflo_compose_total.py` (1 test): on a small room with a link
coupling, rotation operators and an untrained generator the two agree within 1e-5 of the sum. Dense states on the
device only: no state-layout path, and ray-interface domains are refused (`NotImplementedError`). Step times with
the new arm of `compose_profile.py` (results `results/coflo145/first_hit_dev/compose_total`, 05:54; median of 4
edits, milliseconds):

| relation | composition | update | source | S | C | generator | assemble | total |
|---|---|---|---|---|---|---|---|---|
| level1 | dense, three parts | 119.8 | 7.9 | 295.7 | 76.3 | 21.1 | 14.2 | 538.8 |
| level1 | rotation form, three parts | 125.0 | 8.0 | 178.9 | 78.5 | 20.3 | 14.3 | 426.7 |
| level1 | rotation form, one state | 85.8 | 6.0 | 110.6 | 47.8 | 19.8 | 9.6 | 280.9 |
| level2 | dense, three parts | 264.7 | 8.7 | 297.7 | 208.8 | 55.6 | 14.1 | 852.0 |
| level2 | rotation form, three parts | 214.9 | 6.8 | 178.5 | 197.7 | 53.9 | 14.2 | 666.4 |
| level2 | rotation form, one state | 263.9 | 9.3 | 110.6 | 140.3 | 54.5 | 11.4 | 591.8 |

The steps that changed are S (179 to 111 ms) and C (79 to 48 ms at level1, 198 to 140 ms at level2). The relation
update varies by tens of milliseconds between arms and runs of the same code (level1: 82 to 125 ms, level2: 209 to
265 ms over this run and run5), so the totals of two arms differ by more or less than the changed steps.

**Image error against the time per image** (`equal_time.py`, new; local RTX 5080, same code as run5 plus the
`reads` option below; results `results/coflo145/first_hit_dev/equal_time`, final run 05:45 to 05:47, earlier
attempts under its `logs/`). All-diffuse scene, rest pose, the state of the production composition (level1,
rotation form, learned Global part) built once; an image = the camera's first-hit pass (one light sample per camera
sample) + the read of the state. Path tracer: Mitsuba's path integrator on the same scene, view and path length
(orders <= 7), in calls of 16 samples. No denoiser on either side. Medians of three images after a warm-up image;
references 2 x 2,048 samples, their noise taken out. One rigid edit to the new state took 376 ms here (update 84,
source 6, S 178, C 72, generator 19, assemble 14). "Path tracer in the same time" is read between its measured
points.

First result, a read record for every camera sample (the camera as it was):

| resolution | camera samples | trace | read | image | RMSE / mean | path tracer in the same time |
|---|---|---|---|---|---|---|
| 256 x 256 | 1 | 9.7 ms | 8.0 ms | 17.6 ms | 14.39 / -1.83 % | 4.65 % |
| 256 x 256 | 4 | 9.5 ms | 11.8 ms | 20.7 ms | 7.47 / -1.80 % | 4.26 % |
| 256 x 256 | 16 | 11.0 ms | 27.0 ms | 38.0 ms | 4.23 / -1.77 % | 3.15 % |
| 256 x 256 | 64 | 20.8 ms | 102.9 ms | 123.6 ms | 2.93 / -1.79 % | 1.74 % |
| 256 x 256 | 256 | 66.7 ms | 388.7 ms | 454.7 ms | 2.50 / -1.79 % | below 0.97 % |
| 1440 x 1440 | 1 | 14.6 ms | 52.6 ms | 67.3 ms | 13.93 / -1.80 % | 10.10 % |
| 1440 x 1440 | 4 | 36.6 ms | 194.5 ms | 231.7 ms | 7.25 / -1.79 % | 5.02 % |
| 1440 x 1440 | 8 | 65.8 ms | 387.3 ms | 453.1 ms | 5.39 / -1.79 % | 3.54 % |

Path tracer, samples: milliseconds, RMSE. 256 x 256: 1: 4.2, 30.99 %; 4: 4.6, 15.53 %; 16: 6.3, 7.78 %; 64: 24.7,
3.89 %; 256: 98.7, 1.94 %; 1,024: 400.7, 0.97 %. 1440 x 1440: 1: 21.4, 30.86 %; 4: 37.2, 15.42 %; 8: 59.2, 10.91 %;
16: 105.4, 7.71 %; 64: 383.2, 3.85 %; 256: 1,498.7, 1.93 %; 1,024: 5,912.2, 0.96 %.

In this form the path tracer has the lower error at every time measured. What the numbers show: (a) a camera
sample costs 28 ns at 1440 x 1440 (232 ms for 8.3 M samples), a complete path of the path tracer 2.9 ns (383 ms
for 133 M); the read of the state is 85 % of the camera's time (23 ns per sample). (b) At equal sample counts the
CoFLO image has the error of the path tracer at about four times the samples (14.4 % at 1 against 15.5 % at 4;
7.5 % at 4 against 7.8 % at 16; 4.2 % at 16 against 3.9 % at 64): the state's part carries no noise, the camera's
direct light does (crops in the package: the noise sits in the lamp's penumbra and on directly lit surfaces).
(c) The error stops falling at 2.5 % (mean -1.8 %): the state's own error with the learned Global part (2.49 /
-1.78 % in run5). (d) At 256 x 256 one sample a pixel takes 17.6 ms where the path tracer takes 4.2 ms: fixed cost
of the camera's steps. A first attempt at 1440 x 1440 with 16 camera samples (33 M read records) filled the 16 GB
card and did not return within 3 minutes; I stopped it and limited the camera to 2^24 records an image.

**Fewer reads than camera samples** (`TransportCamera.trace_first(reads=)`, canonical; my decision from (a) and
(b)). The state is smooth over a pixel where the camera's direct light is not, so the pass now takes `reads`
samples a pixel with a read record and the rest for the camera's own part alone (EMIT, L1); `read` divides by the
records' count. Every sample is an estimate of each part by itself, so the image keeps its expectation and the path
ownership is as before. Test (`tests/test_coflo_first_hit.py`, 7 tests): with 2 reads of 64 samples, on a diffuse
and on a mirror floor, the read of a unit state and the camera's part agree with the full pass and with the path
tracer limited to direct light. Same measurement, one read a pixel:

| resolution | camera samples | trace | read | image | RMSE / mean | path tracer in the same time | path tracer needs for that error |
|---|---|---|---|---|---|---|---|
| 256 x 256 | 16 | 15.5 ms | 8.4 ms | 23.9 ms | 4.27 / -1.78 % | 3.95 % | 21 ms |
| 256 x 256 | 64 | 20.9 ms | 8.3 ms | 29.1 ms | 2.98 / -1.78 % | 3.59 % | 42 ms |
| 256 x 256 | 256 | 42.9 ms | 8.9 ms | 51.6 ms | 2.56 / -1.79 % | 2.71 % | 58 ms |
| 1440 x 1440 | 4 | 29.0 ms | 52.2 ms | 81.2 ms | 7.25 / -1.79 % | 9.02 % | 118 ms |
| 1440 x 1440 | 8 | 39.7 ms | 53.9 ms | 93.5 ms | 5.39 / -1.79 % | 8.29 % | 202 ms |
| 1440 x 1440 | 16 | 69.0 ms | 52.1 ms | 121.6 ms | 4.16 / -1.79 % | 7.13 % | 332 ms |
| 1440 x 1440 | 64 | 243.5 ms | 51.6 ms | 295.6 ms | 2.91 / -1.79 % | 4.42 % | 666 ms |
| 1440 x 1440 | 256 | 954.7 ms | 52.6 ms | 1,007.1 ms | 2.50 / -1.79 % | 2.36 % | 896 ms |

The error is that of the full read at the same sample count (7.25, 5.39 % at 4 and 8 samples in both tables). With
the state held, the CoFLO image now has the lower error at 1440 x 1440 between 81 and 296 ms (the path tracer needs
1.5 to 2.7 times the time for the same error); at 256 x 256 the two are close (0.9 to 1.4 times); at 256 samples
both meet the state's own error. For the first image after an edit the 376 ms of the state come on top, and the path tracer is
ahead: at 1440 x 1440 it reaches 3.38 % in the 497 ms of the 16-sample image (4.16 %) and 2.90 % in the 671 ms of
the 64-sample image (2.91 %, equal); at 256 x 256 it is below 1 % in that time. What is left in the camera's time: the
read of 2.07 M records takes 52 ms (25 ns each, torch, double precision; in a profile of mine 31 ms of it are
`SurfaceCarrier.address`, 22 ms `FunctionalField.radiance`, under 1 ms the weights and the sum per pixel), and the
camera's own part takes about 3 times what Mitsuba's path integrator limited to direct light takes in one kernel
(max_depth 2; 1440 x 1440: 20.8 ms
at 16 samples, 84.0 ms at 64, 333 ms at 256). Not measured: scenes of other size, other materials, a denoiser on
either side, an image sequence, the fine relation (level2: 662 ms per edit, state error 1.5 %).

**The same measurement with the state built as one state** (`equal_time.py`, `--composition one_state`, the default
from here on; results `results/coflo145/first_hit_dev/equal_time_one_state`, 06:00 to 06:02, the same reference
files; a first attempt, kept under its `logs/first_attempt`, overlapped at its end with a read profile of mine on the
same GPU and was repeated). One rigid edit to the new state took 276 ms (update 81, source 6, S 111, C 48, generator
19, assemble 9). The state is the same sum, and the image errors are those of the two tables above to the digits
shown; the image times at 1440 x 1440 are within 0.4 % of them (one read a pixel: 81.5, 93.4, 121.7, 296.6,
1,005.3 ms). First image after an edit at 1440 x 1440, one read a pixel, against the path tracer given the same
time (image + 276 ms):

| camera samples | image + edit | CoFLO RMSE | path tracer in that time |
|---|---|---|---|
| 4 | 358 ms | 7.25 % | 3.99 % |
| 8 | 370 ms | 5.39 % | 3.92 % |
| 16 | 398 ms | 4.16 % | 3.77 % |
| 64 | 573 ms | 2.91 % | 3.14 % |
| 256 | 1,282 ms | 2.50 % | 2.08 % |

At 256 x 256 the path tracer is at 1.1 % in the time of any first image after an edit (CoFLO 2.6 to 7.5 %).

**Camera: the sum of each pixel inside the kernel** (`TransportCamera._sum`, `_flush`, `_batch_first`; canonical).
The first-hit batch added its samples to the pixels with `_add`: the lanes to add were picked by compaction in
torch and their values gathered, so the kernel with the camera rays ran once for each mask and again for each set
of values (EMIT, L1, the read records, the continuation test). `_batch_first` now queues one scatter per channel
into a double-precision accumulator of the batch (`_sum`), schedules its masks and the fields of the read records
for the same evaluation, and adds the accumulators to the buffers before it returns (`_flush`). `_add` itself keeps
its contract (adds at once): the second-hit batch, the excursions, `_delta_light` and
`experiments/coflo144/path_orders.py` (which calls it from outside) are as they were. My first form changed `_add`
itself; the peer session pointed out that path_orders.py would then have added zeros without an error, and I had
told it there was no outside caller without having searched. The samples are unchanged: the image sums of L1 and
of the read agree in all 12 digits printed, before and after, at every sample count below. Pass time at
1440 x 1440, all-diffuse scene, one read record a pixel (`camera_pass_time.py`, results
`results/coflo145/first_hit_dev/camera_sums`; median of three images after a warm-up image, milliseconds):

| camera samples a pixel | 1 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|
| pass before | 13.8 | 26.8 | 38.9 | 67.9 | 236.3 | 922.9 |
| pass now | 7.1 | 11.0 | 12.6 | 19.7 | 60.7 | 214.2 |
| read of the state (unchanged) | 53.2 | 51.7 | 52.3 | 53.2 | 51.4 | 52.4 |
| Mitsuba path integrator, emitters and direct light only (max_depth 2) | 5.1 | 7.5 | 13.1 | 21.1 | 84.3 | 338.3 |

The read is now the larger part of an image up to 64 camera samples.

**Image error against the time per image, final form** (`equal_time.py` from the worktree at 8e772911 plus the
changes of this section; results `results/coflo145/first_hit_dev/equal_time_kernel_sums`, 06:19 to 06:21, the same
reference files; a run with the first form of the camera change is kept under its `logs/first_form`). One rigid
edit to the new state: 276 ms (update 84, source 7, S 109, C 47, generator 19, assemble 9). State held, one read a
pixel; "needs" = the time at which the path tracer reaches the CoFLO image's error, between its measured points:

| resolution | camera samples | trace | read | image | RMSE / mean | path tracer in the same time | path tracer needs |
|---|---|---|---|---|---|---|---|
| 256 x 256 | 4 | 7.8 ms | 7.8 ms | 15.8 ms | 7.45 / -1.78 % | 4.85 % | 7 ms (0.5 x) |
| 256 x 256 | 8 | 7.5 ms | 8.1 ms | 15.5 ms | 5.54 / -1.78 % | 4.89 % | 12 ms (0.8 x) |
| 256 x 256 | 16 | 7.9 ms | 8.4 ms | 16.4 ms | 4.27 / -1.78 % | 4.77 % | 21 ms (1.3 x) |
| 256 x 256 | 64 | 9.0 ms | 7.8 ms | 16.7 ms | 2.98 / -1.78 % | 4.73 % | 42 ms (2.5 x) |
| 256 x 256 | 256 | 14.0 ms | 10.0 ms | 23.9 ms | 2.56 / -1.79 % | 3.98 % | 57 ms (2.4 x) |
| 1440 x 1440 | 4 | 13.5 ms | 52.0 ms | 64.7 ms | 7.25 / -1.79 % | 10.33 % | 117 ms (1.8 x) |
| 1440 x 1440 | 8 | 14.3 ms | 52.9 ms | 67.3 ms | 5.39 / -1.79 % | 10.09 % | 201 ms (3.0 x) |
| 1440 x 1440 | 16 | 21.1 ms | 52.4 ms | 73.4 ms | 4.16 / -1.79 % | 9.56 % | 328 ms (4.5 x) |
| 1440 x 1440 | 64 | 63.0 ms | 52.5 ms | 115.4 ms | 2.91 / -1.79 % | 7.29 % | 658 ms (5.7 x) |
| 1440 x 1440 | 256 | 230.1 ms | 52.9 ms | 283.2 ms | 2.50 / -1.79 % | 4.50 % | 886 ms (3.1 x) |

First image after an edit (image + 276 ms) at 1440 x 1440, CoFLO against the path tracer given that time: 4
samples 341 ms, 7.25 against 4.08 %; 8: 343 ms, 5.39 against 4.06 %; 16: 349 ms, 4.16 against 4.02 %; 64: 391 ms,
2.91 against 3.79 %; 256: 559 ms, 2.50 against 3.16 %. At 256 x 256 the path tracer is at 1.1 % in the time of any
first image after an edit (CoFLO 2.6 to 7.5 %). A read for every camera sample (the camera as it was, with the new
sums): 1440 x 1440, 1 / 4 / 8 samples: 61.1 / 213.3 / 414.7 ms at 13.93 / 7.25 / 5.39 %, path tracer in the same
time 10.70 / 5.22 / 3.68 %. Path tracer (samples: ms, RMSE), 1440 x 1440: 4: 37.3, 15.42 %; 8: 59.2, 10.91 %; 16:
104.2, 7.71 %; 32: 196.9, 5.45 %; 64: 378.5, 3.85 %; 128: 748.1, 2.73 %; 256: 1,482.9, 1.93 %; 256 x 256: 16: 6.7,
7.78 %; 32: 12.2, 5.49 %; 64: 25.2, 3.89 %; 128: 49.7, 2.75 %; 256: 98.8, 1.94 %. The error floor of the CoFLO
image, 2.5 % with mean -1.8 %, is the state's own error (learned Global part, level1 links); the path tracer has
no such floor and is ahead beyond about 900 ms at 1440 x 1440. One scene, one view, one pose, no denoiser on
either side. The package shows this run.

**Reviewer package** `evaluation/145/first_hit_readout/` (builder `report145_readout.py` with the text fragment of
`report145_readout_text.py`; sources run5, its
`glass_traced_low`, `equal_time_kernel_sums` and, for the tables of its text, run4, run4_glass, `compose_total` and
`camera_sums`):
`index.html`, `index.pdf` (18 pages, each looked at), `summary.json`, `manifest.json` (sha256 of files
and sources); figures `01_relative_rmse_by_case_...`, `02_diffuse_...` to `08_glass_sphere_...` (reference, CoFLO
at the second and at the first hit, signed difference maps on one absolute scale, full scale 0.0568),
`09_image_error_against_milliseconds_per_image_...`, `10_crops_at_about_equal_time_...`. The earlier packages
`evaluation/145/`, `fast_path/` and `first_hit_limits/` are unchanged.

**Landing on `Canonical_CoFLO`** (owner, 12-25 night: "니가 해" = I run the fast-forward in the worktree myself once
the peer session has merged my fix commits, has sent its hash with test results, and nothing runs from the
worktree; no push). The peer session ("Canonical CoFLO 성능 최적화": WL140, WL144) merged 1cbdbe5a into its branch
`mesh_optical_domains` as 8e772911 (tree d94275e4) and reported for that commit, on LabServer69 (RTX 3090, Python
3.10, torch 2.3.1+cu121, one process per file): all `tests/test_coflo_*.py` files pass (angular_compile 6, atlas 28,
boundary_training 3, carrier_contract 22, first_hit 4, layout 19, layout_domains 6, links 10, materials_b2d 3,
mesh_carrier 10, mesh_domain 12, optical_room 2, package 6, persistent_generator 5, records 8, rotation_operator 2,
scene_state 5, spatial_weights 3, surfaces 3, transport_b1 4, transport_b2 5, transport_b2c 2, transport_b2c_atoms
12, transport_b2e 7; the 4 pytest-style functions of test_coflo_readout called directly, because `python -m
unittest` runs none of them; playground 17 on the local CPU). Its own open point: `test_coflo_layout_domains` had
one row at 1.080e-3 against the limit 1.054e-3 on vislab70 at 1ad177b7, and its repeat measurement is not in. At
06:13 on 2026-12-25 I ran `git merge --ff-only 8e772911` in the worktree (1cbdbe5a was its ancestor; the merge
touches no file of this batch's scripts, package or worklog), copied the changes of this section from the scratch
tree (same base tree d94275e4), and ran there (`results/coflo145/first_hit_dev/landing_check`):

- tests, final form of the camera change: test_coflo_first_hit 7, test_coflo_scene_state 5, test_coflo_transport_b1
  4, test_coflo_optical_room 2, test_coflo_transport_b2e 7, test_coflo_mesh_domain 12, test_coflo_compose_total 1,
  test_coflo_links 11, test_coflo_dielectric_roulette 5: all OK; with the first form also
  test_coflo_rotation_operator 2, test_coflo_spatial_weights 3, test_coflo_angular_compile 6: all OK.
  `tests/test_coflo_layout_domains.py` was not run by me (it did not finish within 170 s on the local PC earlier).
- `first_hit_readout.py` with run5's arguments and references, link arms: mirror floor, level2 2.12 / -1.03 % at
  the first hit and 9.90 / -0.60 % at the second, level1 2.63 / -1.31 % and 9.93 / -0.85 %; all diffuse, level2
  1.51 / -0.92 % and 1.68 / -0.53 %, level1 1.67 / -0.97 % and 1.69 / -0.51 %, learned level1 2.49 / -1.78 % and
  1.86 / -0.81 %. These are run5's numbers to the digits shown, with both forms of the camera change.

**Revisions.** cf3df9e2 first-hit readout, source from the relation, stratified spatial weights (design text at the
top of this section); 1af35988 angular compiler on the outgoing lattice (item 1); 1cbdbe5a link footprint, lobe rule,
least level; 8e772911 the peer session's merge of this branch with WL140 and WL144 (tree d94275e4, equal to my
scratch merge on which run4_glass, run5, compose_total and both equal_time runs ran); the dielectric domain's atom
count and roulette, the second-hit delta light, `trace_first(reads=)`, the in-kernel sums, `coflo_total`, the new
tests, `equal_time.py`, `camera_pass_time.py` and the new arm of `compose_profile.py` in the commit that carries
this section (on top of 8e772911). run3: 1af35988 on LabServer69 (RTX 3090). run4: 1af35988 (before) and 1cbdbe5a (after) on the local RTX 5080. Environment (local):
Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6. Nothing of this section was frozen as a protocol;
all runs are development runs on the fixture's rest pose with seeds used before.

**Limits and open items.**
- One fixture (room, sphere, cube, one lamp), one pose, one view; materials changed one surface at a time.
- Items 3 and 4 of the workflow were not verified (usage limit). Item 2 (contact band, chart pole) is open: no
  change fit for canonical code was found.
- The glass caustic at the first hit is limited by the receiver lattice (17.6 % image RMSE at any atom count); the
  proposed ray-level records of delta-chain light are a structural change and were not added (owner's decision).
- The lobe rule uses one lobe width per surface probed at 45 degrees and a floor of 1/4 found on this fixture; it
  does not act on glossy 0.20 and makes the mirror cube slightly worse.
- `min_lobe` continues narrow non-delta lobes in the camera; the directive's wording names delta scattering only
  (reported to the owner, open).
- The learned Global part was measured on the all-diffuse scene only (generator L_1 of dev3, not retrained).
- `tests/test_coflo_layout_domains.py` (WL144) did not finish within 170 s on the local PC; the peer session runs it.
- Camera: the read runs in torch (25 ns per record, 52 ms at 1440 x 1440) and is the larger part of an image up to
  64 camera samples; the second-hit batch still sums by compaction; the direct light takes one light sample per
  camera sample. The time of an edit (276 ms at level1, as one state: relation update 84, three responses 109, two
  couplings 47, generator 19) is the larger part of the first image after an edit up to 64 camera samples at
  1440 x 1440.
- `tests/test_coflo_transport_b1.py`, `test_lambert_operator_is_passive_and_projected_uniform` (WL139): its sampler
  draws `torch.rand` without a seed and its statistic lies at 0.014 to 0.033 against the limit 0.03 (12 repeats
  each with the angular compiler before and after 1af35988); it failed once in my eight runs of the file on
  2026-12-25. Not changed.
- `coflo_total` has no state-layout path and refuses ray-interface domains; it was measured on the all-diffuse scene
  with the link coupling only.
- Canonical default of `SpatialWeights` stays 64 independent draws (3.7 % per node); the measurements here use the
  stratified weights.

## 16. The first-hit order behind one canonical entry point (development)

**Owner question, 2026-12-25 about 06:35 (verbatim).** "일단 지금까지의 개발 내용은 다 Canonical CoFLO에 반영된거
맞지? 브랜치 말고, 우리 단일 소스코드에."

**What I answered, checked against the tree of fdbb9d1a.** `coflo/` imports nothing from `experiments/`. Three
things of this worklog were not in `coflo/`:

1. the non-learned fast path (`experiments/coflo145/fast_edit.py`): kept outside on purpose, as the internal
   baseline the directive of section 14 names;
2. the execution order itself. Every mechanism of sections 13 to 15 was canonical code, but only the measurement
   scripts called them in sequence (edit, `coupling.update()`, `coflo_total`, assembled readout, `trace_first`,
   `read`). No canonical object ran that order; `SceneState.build` and the Playground run `coflo_response` with the
   traced coupling and the second-hit `render()`;
3. the training loop of `PersistentGenerator` (`experiments/coflo145/train145.py`, `lib145.py`). The checkpoint
   L_1 of dev3 was trained on traced records, not on the link relation.

This section closes item 2. Item 3 and a change of the default path were not touched: a canonical trainer belongs
with training on the link relation, and which path is the default is the owner's adoption decision.

**The entry point.** `coflo/rendering/first_hit.py`, class `FirstHitRenderer` (new file, nothing else in `coflo/`
changed, no default changed):

| call | what it runs |
|---|---|
| `FirstHitRenderer(adapter, carrier, operators, spatial, generator, local, links=, lobes=, source=, coupling=, rotation=True, medium=, launches=, packets=, seed=)` | `scene_coupling(adapter, carrier, ordered=True, ...)`: the link relation among the carrier's surfaces and from the emitters; the responses in rotation form |
| `update()` | after rigid edits of the carrier: `coupling.update()` when a pose changed, `compose.coflo_total` (R = S (E1 + C G)), `readout.assembled`; returns the seconds per kind of step |
| `image(spp, seed, adapter=, reads=, batch=, max_delta=, min_lobe=)` | `TransportCamera.trace_first` and `read` on the held state: image = EMIT + L1 + H, with its parts and the seconds of the pass and of the read |
| `hold(state)` | holds a state built by other means (a diagnostic composition) for `image()` |
| `stale` | whether the carrier was edited after the state was built |

Choices made here (mine, within the directive):

- *Additive.* The adopted default path stays as it is. The module text says "candidate".
- *The production composition only.* `update()` needs a generator; a state of explicit orders (the diagnostic
  arms of `first_hit_readout.py`) can be shown through `hold()`.
- *One carrier.* The camera addresses the transport carrier itself, so an image at any view or resolution reads the
  same state without a copy; the camera's adapter can be another adapter of the same scene (its Mitsuba scene at
  the carrier's poses, as for every canonical camera).
- *Source state.* From the links that leave the emitters when the relation holds every emitter of the scene
  (`relation_holds_emitters`: the adapter lists analytic shapes with a constant radiance only); otherwise from traced
  packets (`source="traced"`), so that light of a mesh emitter or of the environment is not lost without notice.
- *Relation settings and lobe rule.* `links` goes to `LinkRelation` (its own defaults when absent). `lobes` is
  passed through and is not measured by the entry point: the lobe rule's floor is an open owner item (section 15).
- *Refused.* A scene with a medium boundary (`adapter.medium`): the camera reads n = 1 there from the state q, which
  the entry point does not keep. Domain operators (`medium=`) are passed to `coflo_total`, which takes the state
  interface only.

**Measurement scripts.** `experiments/coflo145/equal_time.py`: the edit and every CoFLO image go through
`FirstHitRenderer.update()` / `image()` (with `--composition parts` the three parts are built by hand, added and
handed over with `hold()`). `experiments/coflo145/compose_profile.py`: the arm "rotation, one state" and the camera
rows go through the entry point; `state_total` became `one_state(renderer, clock)`. `first_hit_readout.py` was not
switched: its arms compare things the entry point does not offer (traced coupling, explicit orders, the second-hit
readout on the same camera).

**Tests.** `tests/test_coflo_first_hit_renderer.py` (new, 3 tests; a closed room of six grey rectangles with a
ball and one light panel, 128 patches, 32 x 32 pixels, an untrained `PersistentGenerator`):

- the state and the image of the entry point against the same canonical calls made by hand: equal (limit 1e-5);
- a rigid edit of the ball, then `update()`: the state against a renderer built at the new pose differs by 2e-8 of
  its sum (limit 1e-5; the two poses differ by 1.2e-2), `stale` follows the edit, and the image through the moved
  scene's adapter differs by 1.6e-8 of the image mean;
- with a generator whose Global state is empty the state holds the orders n = 2 and n = 3 alone, so the image can
  be compared with a path tracer: the camera's part against the path tracer limited to direct light -0.02 %, the
  state's part against (three scattering events at most, less the direct light) -0.09 %, the image -0.04 %
  (limits 2 %, 3 %, 2 %; an order left out or counted twice moves the state's part by about 30 %); the same state
  with `source="traced"` (4 x 2^20 packets): its sum -0.8 % (limit 3 %); a traced source without packet counts is
  refused.

Run on the final code (local RTX 5080): test_coflo_first_hit_renderer 3, test_coflo_compose_total 1,
test_coflo_first_hit 7, test_coflo_links 11, test_coflo_scene_state 5, test_coflo_rotation_operator 2,
test_coflo_spatial_weights 3: all OK; test_coflo_package 6: OK (2 skipped). Other test files were not run
for this section (no existing file of `coflo/` changed).

**The numbers through the entry point.** `equal_time.py` with the arguments, seeds and reference files of
section 15's final run (`results/coflo145/first_hit_dev/equal_time_kernel_sums`), now through
`FirstHitRenderer` (`.../equal_time_entry_point`); all-diffuse fixture, level1 links, generator L_1:

- relation: 751,848 entries and 3,691 source entries in both runs;
- error of every CoFLO row at both resolutions: equal to the digits of the result files (1440 x 1440 with one read
  a pixel: 7.250, 5.390, 4.157, 2.911, 2.503 % at 4, 8, 16, 64, 256 camera samples, mean -1.787 to -1.790 %);
- images: the largest difference of a pixel between the two runs is 2.8e-7 of the image mean (stored as float32);
- seconds:

| | section 15 | entry point |
|---|---|---|
| edit to state | 275.9 ms | 285.6 ms (set pose 2.1, relation update 89.2, source 6.0, three responses 111.1, two couplings 48.5, generator 19.0, assemble 9.2) |
| 1440 x 1440, state held, 4 / 8 / 16 / 64 / 256 samples, one read a pixel | 64.7 / 67.3 / 73.4 / 115.4 / 283.2 ms | 65.8 / 66.7 / 75.7 / 118.7 / 286.5 ms |
| 256 x 256, the same | 15.8 / 15.5 / 16.4 / 16.7 / 23.9 ms | 16.8 / 16.8 / 19.4 / 18.2 / 25.8 ms |
| path tracer, 1440 x 1440, 4 / 16 / 64 / 256 samples | 37.3 / 104.2 / 378.5 / 1,482.9 ms | 38.6 / 103.3 / 382.6 / 1,488.5 ms |

Whether the entry point costs time was checked by running the script of fdbb9d1a and the new one in turn, with the
GPU otherwise idle:

- 1440 x 1440, 4 timed runs each, old / new / old / new: edit 284.6 / 276.7 / 279.5 / 280.1 ms; image at 16 samples
  74.3 / 74.8 / 77.3 / 75.9 ms, at 64 samples 118.7 / 116.9 / 117.2 / 115.7 ms, at 256 samples 289.3 / 290.4 /
  287.5 / 284.3 ms; path tracer at 64 samples 381.0 / 377.8 / 379.8 / 380.8 ms;
- 256 x 256, 12 timed runs each, old / new three times: image at 4 samples 20.5 / 15.9 / 16.3 / 15.9 / 15.8 / 16.2 ms,
  at 64 samples 21.9 / 16.9 / 17.5 / 17.1 / 16.4 / 16.8 ms, at 256 samples 27.3 / 22.3 / 21.6 / 22.1 / 21.3 / 22.0 ms;
  edit 286.5 / 309.8 / 277.5 / 277.4 / 277.3 / 276.5 ms.

The two scripts agree within the spread between runs. That spread is large on this PC: the first old run at
256 x 256 was about 30 % slower in every row including its path tracer row (6.2 ms against 4.6 to 5.6 in the other five runs), and my
first full run through the entry point had slower camera passes at 1440 x 1440 (132 and 334 ms at 64 and 256
samples) together with slower path tracer rows; the rerun in the table and the runs in turn did not. I did not
find what else used the machine in those runs; the first full run is kept under `logs/first_run`.

`compose_profile.py` through the entry point (`.../compose_entry_point`), arm "rotation, one state": level1
277.9 ms (section 15: 280.9), level2 516.1 ms (591.8; relation update 201.8 against 263.9), with the flux of the
state and the number of entries of section 15 (35.842789 and 750,863 at level1, 35.696354 and 3,548,190 at level2); camera
rows at 1440 x 1440: pass 8.2 ms and read 53.3 ms at 1 sample, 15.9 ms and 196.1 ms at 4 samples with every sample
read.

No image was made anew for the reviewer package: the images equal those of `evaluation/145/first_hit_readout`
(figures 09 and 10) to the difference above.

**Revisions.** The commit that carries this section, on top of fdbb9d1a: `coflo/rendering/first_hit.py`,
`tests/test_coflo_first_hit_renderer.py`, `experiments/coflo145/equal_time.py`, `compose_profile.py`. Runs on the
local RTX 5080 (Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3.5.1, Dr.Jit 0.4.6), development runs, nothing frozen.

**Limits and open items.**
- No default was changed: `SceneState`, the Playground and `render()` do not use the entry point.
- Not run through the entry point: a dielectric domain (no generator trained for the glass scene exists; `coflo_total`
  with a state-interface domain has no test), a mesh carrier (the link relation holds analytic surfaces only), any
  scene other than the fixture and the test room.
- The training loop of `PersistentGenerator` is still in `experiments/coflo145/` (item 3 above).
- The costs of section 15 stand: the read in torch (about 52 ms at 1440 x 1440) and the edit (about 0.28 s).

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
Figures and manifest: `evaluation/145/sss_state_diagnosis/` (sources `results/coflo145/first_hit_dev/sss_state_diagnosis/`).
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
- `evaluation/145/first_hit_readout` looked cleaner for three reasons that hold for its figures 02 to 08: its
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

## 18. Noise of the medium application, the unscattered crossing on the camera side, link coupling in the Playground (development)

Work under the owner's order of about 08:50 on 2026-12-25 (section 17, verbatim there). Everything here is the
canonical code in `coflo/` and `coflo_playground/`, run on the local RTX 5080 through the Playground backend
(no browser), 256 x 256, 64 camera samples, default cameras, start poses. Development runs, nothing frozen.
Figures and numbers: `evaluation/145/medium_noise_and_link_coupling/` (manifest with hashes); sources in the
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

## 19. Path orders against the references; the readout at the surface normal and at sphere poles (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/`, Playground backend), first-hit readout, link coupling
where the scene has it. Development measurements, no frozen protocol; draft budget (2^20 packets, one launch),
256 x 256, 64 camera samples, seeds 100 / 200 / 300. Figures and `numbers.json`:
`evaluation/145/readout_joins_and_path_orders/`; every number below is read from that file.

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

## 20. Link coupling on mesh surfaces; path orders of the cushion room (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/`, Playground backend), first-hit readout. Development
measurements, no frozen protocol; `cushion` scene (WL141A room, atlas partition, 285 patches), 256 x 256, 64
camera samples, seeds 100 / 200 / 300, draft budget unless a row says otherwise. Reference: Mitsuba path integrator
on the fixture's scene and sensor, `max_depth` 9 (8 interactions, the scene's stated depth; 32,768 spp) and
`max_depth` 2 (the camera's part; 16,384 spp). Figures and `numbers.json`: `evaluation/145/mesh_link_coupling/`;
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

## 21. Covered parts of a patch at contacts; the dark floor beside resting objects (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/`, Playground backend), first-hit readout, link coupling.
Development measurements, no frozen protocol; draft budget, 256 x 256, 64 camera samples. References as in
sections 18 and 20. Figures and `numbers.json`: `evaluation/145/contact_exposure/`; sources (not tracked):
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

## 22. The camera's direct light in the first-hit pass: stratified numbers and a shared estimate at narrow lobes (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/rendering/transport_camera.py`, `coflo/physical/emission.py`,
Playground). Development measurements, no frozen protocol; 256 x 256, 64 camera samples, draft states of section 21
(seed 100). Figures and `numbers.json`: `evaluation/145/camera_direct_light/`; sources (not tracked):
`results/coflo145/first_hit_dev/camera_direct_light/`. Every number below is read from `numbers.json`.

**1. What the draft images of the five scenes showed after section 21** (against the references of sections 18 to
21 and a new one for `glass` from the Playground's own view, Mitsuba path tracer, 16,384 spp). The state part of
`cushion` and `sss` has no feature that stands out. What does stand out is grain where the reference is smooth:
the light's reflection on the glossy floor of `area`, the cushion's soft shadow, the glossy wall of `near`. All of
it is in the camera's own part (emitters and n = 1), not in the state: in the reflection of `area` the
high-frequency content of the state part is 0.008 against 1.135 for the camera's part, in the cushion's shadow
0.0000 against 0.0085 (rms of the image minus its 5 x 5 median; `high_frequency_parts.log`, images of section 21).

**2. What changed** (`TransportCamera`, module text "The camera's direct light").

- *Stratified numbers.* The two numbers that pick the point on an area emitter at the first hit, and the two that
  draw the direction of a continuation there, each follow a (0, 2)-sequence over the samples of a pixel (index:
  the number of the sample; scrambled per pixel). They were independent draws. `TransportCamera(sequence=(key,
  first))` lets several cameras whose images are added share one sequence; the Playground engine passes it, so the
  frames added to one image are stratified together. `direct_light(..., sample=, density=)` takes the numbers and
  returns the density of the drawn direction.
- *A shared estimate at narrow lobes.* At a hit whose lobe is narrower than a direction bin the camera already
  continues the path with a direction drawn from the lobe, and the next-event estimate alone held the emitter's
  light. Where the response states the density of its own sampling (`eval_pdf`), the sources are area emitters and
  there is no environment emitter, the two now share that light by the balance heuristic: the next-event estimate
  is weighted by p_light / (p_light + p_lobe), and an emitter met by the continuation is counted in L1 with
  p_lobe / (p_lobe + p_light). The expectation is unchanged.
- Playground: the `area` scene binds the canonical `BsdfResponse` (the same calls to the scene's Mitsuba BSDFs as the
  fixture's response, plus `eval_pdf`), so that its glossy floor takes part.

**3. Noise of the camera's own part** (EMIT + L1), rms error in % of its mean against 4,096 samples of the adopted
estimator, mean of three seeds (`own_part_noise.json`).

| estimator (64 samples as four cameras of 16 unless said) | `area` | `cushion` | `near` | `sss` |
|---|---|---|---|---|
| independent numbers, next-event estimate alone (before) | 18.22 | 2.99 | 3.46 | 0.51 |
| stratified numbers, next-event estimate alone | 12.78 | 1.56 | 2.76 | 0.51 |
| independent numbers, emitter shared with the continuation | 12.78 | 2.99 | 3.46 | 0.51 |
| stratified and shared, one sequence over the four cameras (adopted) | 9.90 | 1.25 | 2.43 | 0.51 |
| stratified and shared, a sequence per camera | 10.17 | 1.56 | 2.76 | 0.51 |
| before, 32 cameras of 2 samples | 18.07 | 3.03 | 3.42 | 0.56 |
| adopted, 32 cameras of 2 samples, one sequence | 10.24 | 1.38 | 2.41 | 0.56 |
| time for 64 samples, before / adopted (ms) | 31 / 35 | 19 / 22 | 228 / 129 | 89 / 92 |
| mean of 4,096 samples, before / adopted | 1.25045 / 1.25044 | 0.11672 / 0.11672 | 0.92035 / 0.92036 | 2.38924 / 2.38925 |
| rms between those two means (%) | 3.23 | 0.43 | 0.72 | 0.14 |

Stratified numbers alone and the shared estimate alone each take `area` from 18.2 % to 12.8 %; together 9.9 %.
`cushion` (diffuse, one area light) falls from 2.99 % to 1.25 %, `near` (a point light; the numbers of the lobe
are stratified) from 3.46 % to 2.43 %. `sss` does not change: no first hit of this view has a narrow lobe or an
area emitter. With frames of 2 samples, as the Playground adds them, a shared sequence keeps the gain (1.38 %
against 3.03 % on `cushion`). The time of `near` in the first row was taken while kernels compiled; the other two
rows of `near` with independent numbers took 167 and 171 ms.
On the 32 x 32 test room of `tests/test_coflo_first_hit.py` with one camera of 64 samples (terminal output of a
development script, not kept in a file): a diffuse floor 1.05 % -> 0.14 %; a GGX floor of alpha 0.05 under the
light 40.6 % (before), 10.0 % (stratified alone), 21.1 % (shared alone), 8.1 % (both); every mean within 0.2 % of
the path tracer's.

**4. Images** (figures 01, 02). Total image against the path-traced reference, rms in % of the frame mean / mean
in %.

| scene | frame, before | frame, now | settled pixels, before | settled pixels, now |
|---|---|---|---|---|
| `area` | 16.66 / +0.19 | 8.78 / +0.16 | 14.29 / +0.13 | 8.46 / +0.16 |
| `cushion` | 1.95 / -0.70 | 1.23 / -0.70 | 1.94 / -0.70 | 1.22 / -0.70 |
| `near` | 64.13 / -1.61 | 64.11 / -1.60 | 7.46 / +0.81 | 7.27 / +0.83 |
| `sss` | 2.56 / -1.96 | 2.56 / -1.96 | 2.56 / -1.96 | 2.56 / -1.96 |
| `glass` | 14.61 / -0.40 | 14.48 / -0.39 | 13.89 / -0.37 | 13.88 / -0.37 |
{'share_of_image_mean': 0.14189125009817902, 'per_scene': {'area': 0.19374771906216287, 'cushion': 0.029999999999999995, 'near': 0.23482304232912832, 'sss': 0.5423796202416126, 'glass': 0.12025287848587245}}

The error maps of figure 01 use one scale, 14.2 % of each scene's image mean (0.03 in `cushion`).

**5. What is left to see in the draft images** (figure 01).
- `area`: the light's reflection on the floor is still grainy at 64 samples (figure 02). The floor's lobe is 0.043
  rad wide and the mirror image of the light lies below the frame: the visible reflection is the lobe's tail.
- `near`: on the right wall and the floor beside it the reference has its energy in isolated bright pixels
  (4,096 spp: mean 1.868, median 1.500 in the strip) and the draft shows a smooth glow (mean 1.751, median 1.950;
  `near_parts.py`). The light there has passed the narrow-lobe wall or the sphere; the reference has not settled,
  so this region is not judged.
- `glass`: the bright spot under the sphere is wider and dimmer than in the reference (the state holds it at the
  resolution of its lattice), and the walls show the slow blotches of the traced coupling at the draft budget.
- `sss`: 2 % below the six-interaction reference as a whole (section 19), a thin line at the shadow's edge
  (section 21).

**6. Tests.** `tests/test_coflo_first_hit.py`, two new: stratified numbers keep the direct light and lower its noise
below 0.4 of the independent draws, and four cameras of 16 samples that share the sequences are as good as one
camera of 64; a narrow lobe shares the emitter with its continuation (4,096 samples: same mean as the next-event
estimate alone within 0.5 % and as the path tracer within 1 %; lower noise at 64 samples). The nine tests of the
module pass, and the modules `first_hit_renderer` (3), `playground` (17), `medium_through` (3), `scene_state` (6),
`compose_total` (2), `exposure` (5).

**Revisions.** On top of dfac6311; the commit that carries this section. Environment as in section 18.

**Limits and open items.**
- The shared estimate needs `eval_pdf` on the response. The fixtures of `near` and `sss` (`ClosureResponse`) do not
  have it; their sources are point lights, where it does not apply.
- Stratified numbers are used at the first hit only; hits after a continuation draw independent numbers. The
  position of a sample inside its pixel is an independent draw as before (`adapter.rays`).
- The second-hit pass (`trace()`, `render(readout="second")`, `GlassCamera`) is unchanged.
- 64 samples of the camera's own part take 35 / 22 / 129 / 92 ms (`area`, `cushion`, `near`, `sss`; item 3); the read
  of 16 samples takes 40 / 335 / 53 / 62 ms (`draft_*.log`). More samples for the camera's part than for the read
  (`trace_first(reads=)`) would lower the grain of `area` further; the Playground does not use it.
- No HTML / PDF package for sections 17 to 22 yet.

**Addendum to section 22 (reviewer package, 2026-12-25).** `evaluation/145/playground_scenes/`: `index.html`,
`index.pdf` (30 pages, one figure a page; every page was rendered and looked at), `summary.json`, `manifest.json`.
The page shows the figures of the six section folders of sections 17 to 22 in place and takes its numbers from
their `numbers.json`; built by `experiments/coflo145/report145_playground_scenes.py`.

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
