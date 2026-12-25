# WL146F — The camera's direct light in the first-hit pass: stratified numbers and a shared estimate at narrow lobes

Append-only record. Follow-up of WL146E: the grain that was left in the camera's own part of the image.

**Split from WL145 (owner decision, 2026-12-25).** This file holds section 22 of the former WL145 record. Its
evaluation folder is `evaluation/146F/` (before the split `evaluation/145/camera_direct_light/`); that path is updated
in the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in
WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in
WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

## 22. The camera's direct light in the first-hit pass: stratified numbers and a shared estimate at narrow lobes (development)

Date: 2026-12-25. Local RTX 5080, canonical code (`coflo/rendering/transport_camera.py`, `coflo/physical/emission.py`,
Playground). Development measurements, no frozen protocol; 256 x 256, 64 camera samples, draft states of section 21
(seed 100). Figures and `numbers.json`: `evaluation/146F/`; sources (not tracked):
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

## Addendum (2026-12-25, after the split)

The reference of `cushion` in item 4 is about 0.6 % too bright as a whole; estimate and effect on the numbers:
[WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md), addendum. The noise table of item 3 does not use a Mitsuba reference.

## Addendum 2 (2026-12-25): item 4 against the references rendered again

The addendum above is withdrawn: the reference that item 4 uses for `cushion` (`max_depth` 9) is right within 0.03 %
([WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md), addendum 2). Its row against the new image: frame 1.90 / -0.67 before and
1.16 / -0.67 now, settled pixels 1.89 / -0.68 and 1.15 / -0.67. The rows of `area` and `glass` were checked the same way
and do not change; those of `near` and `sss` do not use Mitsuba's film.
