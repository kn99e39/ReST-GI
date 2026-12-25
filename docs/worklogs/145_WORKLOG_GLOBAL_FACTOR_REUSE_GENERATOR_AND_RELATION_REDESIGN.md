# WL145 — Global-factor reuse: redesign of the Global generator and of the geometry relation

Append-only record. Sections are added in order; earlier sections are not rewritten.

**Split (owner decision, 2026-12-25).** Until this date this record held sections 0 to 30. The owner's order: "네가
evaluation에서 폴더 나눠둔 딱 저대로 worklog 번호도 나누면 돼. 중요한 전환이 포함된 작업이면 새 번호를(에: 146, 147), 이전 작업의 후속 작업 느낌이 강하면 suffix를(예:
145A, 145B) 추가하도록 해." It is now divided the way its evaluation folders were; which part is a new number and which a
suffix is my reading of that rule. Section numbers, text and results are unchanged, and only the paths of the moved
folders were updated in the text. The former folder is in parentheses.

| Record | Sections | Content | Evaluation folder (before) |
|---|---|---|---|
| WL145 | 0 to 10 | Global-factor reuse; the generator with pose-free factors; the link relation | `evaluation/145/` |
| [WL145A](145A_WORKLOG_RIGID_EDIT_TO_IMAGE_ON_THE_LINK_RELATION.md) | 11 and 12 | Time from a rigid edit to an image on the link relation | `evaluation/145A/` (`fast_path/`) |
| [WL145B](145B_WORKLOG_LIMITS_OF_A_READ_AT_THE_FIRST_HIT.md) | 13 | The link relation in `coflo/`; limits of a read at the first hit | `evaluation/145B/` (`first_hit_limits/`) |
| [WL146](146_WORKLOG_FIRST_HIT_READOUT_IN_THE_CANONICAL_CAMERA.md) | 14 to 16 | First-hit readout in the canonical camera; link coupling in the canonical composition | `evaluation/146/` (`first_hit_readout/`) |
| [WL146A](146A_WORKLOG_FIRST_HIT_DEFAULT_ORDER_AND_SSS_STATE_DIAGNOSIS.md) | 17 | First hit as the default execution order; read states; the sss diagnosis | `evaluation/146A/` (`sss_state_diagnosis/`) |
| [WL146B](146B_WORKLOG_MEDIUM_NOISE_AND_LINK_COUPLING_IN_THE_PLAYGROUND.md) | 18 | Noise of the medium application, the unscattered crossing on the camera side, link coupling in the Playground | `evaluation/146B/` (`medium_noise_and_link_coupling/`) |
| [WL146C](146C_WORKLOG_READOUT_JOINS_AND_PATH_ORDERS.md) | 19 | Path orders against the references; the readout at the surface normal and at sphere poles | `evaluation/146C/` (`readout_joins_and_path_orders/`) |
| [WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md) | 20 | Link coupling on mesh surfaces; path orders of the cushion room | `evaluation/146D/` (`mesh_link_coupling/`) |
| [WL146E](146E_WORKLOG_COVERED_PATCH_PARTS_AT_CONTACTS.md) | 21 | Covered parts of a patch at contacts; the dark floor beside resting objects | `evaluation/146E/` (`contact_exposure/`) |
| [WL146F](146F_WORKLOG_CAMERA_DIRECT_LIGHT_IN_THE_FIRST_HIT_PASS.md) | 22 | The camera's direct light in the first-hit pass: stratified numbers and a shared estimate at narrow lobes | `evaluation/146F/` (`camera_direct_light/`) |
| [WL146G](146G_WORKLOG_REVIEWER_PACKAGE_OF_THE_PLAYGROUND_SCENES.md) | addendum to 22 | Reviewer package of WL146A to WL146F on the Playground scenes | `evaluation/146G/` (`playground_scenes/`) |
| [WL147](147_WORKLOG_FRAME_TIME_OF_THE_FIRST_HIT_READOUT.md) | 23 to 30 | Frame time of the first-hit readout in the Playground | none yet |

Kept under the old name: commit messages up to d726a727 ("WL145 ... (section N)": the table gives the record), the
script folder `experiments/coflo145/`, the untracked output `results/coflo145/`, and the moved packages' own files
(pages, PDFs, manifests with their hashes), which still say WL145. The exception is WL146G, whose page links to the
figures of the other folders and was built again.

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

