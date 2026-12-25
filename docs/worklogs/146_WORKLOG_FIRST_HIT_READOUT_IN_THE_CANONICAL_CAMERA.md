# WL146 — First-hit readout in the canonical camera; link coupling in the canonical composition

Append-only record. New number: by the owner's directive in section 14 the first-hit readout becomes the candidate
execution structure of Canonical CoFLO, and all work moves into `coflo/`. The closing condition that the owner gave on
2026-12-25 (section 17, now in WL146A: first hit applied to Canonical CoFLO and no artifact seen on this project's
synthetic scenes) named WL145 when this work was still part of that record.

**Split from WL145 (owner decision, 2026-12-25).** This file holds sections 14 to 16 of the former WL145 record. Its
evaluation folder is `evaluation/146/` (before the split `evaluation/145/first_hit_readout/`); that path is updated in
the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11 and 12 in
WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in WL146E, 22 in
WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old name:
[WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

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

**Reviewer package** `evaluation/146/` (builder `report145_readout.py` with the text fragment of
`report145_readout_text.py`; sources run5, its
`glass_traced_low`, `equal_time_kernel_sums` and, for the tables of its text, run4, run4_glass, `compose_total` and
`camera_sums`):
`index.html`, `index.pdf` (18 pages, each looked at), `summary.json`, `manifest.json` (sha256 of files
and sources); figures `01_relative_rmse_by_case_...`, `02_diffuse_...` to `08_glass_sphere_...` (reference, CoFLO
at the second and at the first hit, signed difference maps on one absolute scale, full scale 0.0568),
`09_image_error_against_milliseconds_per_image_...`, `10_crops_at_about_equal_time_...`. The earlier packages
`evaluation/145/`, `evaluation/145A/` and `evaluation/145B/` are unchanged.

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

No image was made anew for the reviewer package: the images equal those of `evaluation/146`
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

