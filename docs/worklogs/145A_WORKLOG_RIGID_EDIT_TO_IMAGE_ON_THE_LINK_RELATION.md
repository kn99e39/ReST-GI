# WL145A — Time from a rigid edit to an image on the link relation

Append-only record. Follow-up of WL145: its link relation inside one path from a rigid edit to an image, timed against
a path tracer.

**Split from WL145 (owner decision, 2026-12-25).** This file holds sections 11 and 12 of the former WL145 record. Its
evaluation folder is `evaluation/145A/` (before the split `evaluation/145/fast_path/`); that path is updated in the
text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in WL145A,
13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in WL146F,
the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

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

**Visible properties of the images** (for the owner's judgement; `evaluation/145A`): no noise; the indirect
light under and on the lower side of the sphere is smoother than the reference (the table has a quarter or a half
of a patch edge between its nodes); thin stripes in the penumbra of the objects' shadows on the floor (64 fixed
points on the light); single-pixel differences along object edges.

**Reviewer package.** `evaluation/145A/` (separate sub-folder; the files of `evaluation/145/` from section
10 are unchanged): `index.html`, `index.pdf` (8 pages), five figures, four full-size images of cube_turn at
1920 x 1080, `summary.json`, `manifest.json` with sha256. Status line: development, no frozen protocol.

**Not done at this point.** A frozen protocol and a confirmatory run; learned factors and view-dependent responses on
this path (the state here is the fixed Lambert control); the canonical read at the second hit; mesh objects; a far
tier (links grow about with the square of the patch count); larger scenes (LR3 scale); a relation update without
the per-call tracing overhead; the path tracer's own scene update time after an edit.

## Addendum (2026-12-25, after the split): the cause of the Mitsuba finding

"Mitsuba 3.5.1 finding" of section 12: the cause is known now. A switch of Dr.Jit spoils single-precision sums on this
PC's card ([WL147](147_WORKLOG_FRAME_TIME_OF_THE_FIRST_HIT_READOUT.md), addendum, item 1; found by the peer session). Calls of 16 samples with a box filter, as
used here, are right: colour and weight are off by the same factor, and the peer's check gives the same error with the
switch on and off.
