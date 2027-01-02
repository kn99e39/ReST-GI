# Values chosen by hand in Canonical CoFLO

Which numbers in the present code were set by a person, what each one does, whether a paper can defend it, and with what literature.

- **State of the code:** `Canonical_CoFLO` at `dc43c291` (2026-12-30), `coflo/` and [Architecture.md](Architecture.md); entries 3.14, 3.15 and the points of section 4 as worklogs 165 and 166 (2027-01-02) left them; what worklogs 170, 174, 178 and 179 brought (2027-01-03) is in 3.1 and section 4. What else differs from the present code is listed in worklog 164, section 8, and not corrected here yet. Collected by reading the module constants, the default arguments and the module texts, not by a tool that proves completeness: a value written into the middle of a function may be missing. Entries 3.14 and 3.15 and the ray for unseen patches in section 4 are from `f2fd2e95` (worklog 158E).
- **This file decides nothing.** It changes no value, and nothing in it is a plan. Gradings ("exposed", "can be defended") are my reading, not a verdict of a reviewer or of an experiment.
- **Living document.** When a value goes or its reason changes, its entry goes or changes with it.

## 1. How to read it

**What counts as a heuristic here.** A number that somebody picked, where another number would also run and would give another picture or another time. Three kinds are told apart:

| kind | what it does | what a paper owes the reader |
| --- | --- | --- |
| **bias** | the picture converges to something else when the value changes | an argument for the form, one value for all scenes, and a sensitivity test |
| **noise / time** | only variance or time changes, the mean stays | the value, and equal-time or equal-error comparisons |
| **follows** | the value comes out of another choice (section 5) | say what it follows from |

**What makes a value defensible.** Three published patterns, each checked in the paper itself:

1. *It has a meaning.* Lightcuts keeps the error of a cluster below 2 % of the pixel and derives that from Weber's law: the least visible change is a fixed share of the signal, just under 1 % in the worst case. "In our experience, an error ratio of 2% results in no visible artifacts across a wide variety of scenes and was used for all our results. Changing this value can be used to vary the tradeoff between performance and accuracy." [1]
2. *One value holds everywhere.* SVGF: "While a range of values for these parameters are effective, we found through experimentation that [σz = 1, σn = 128 and σl = 4] work well on all scenes we tested. For this reason, we do not expose these parameters to the user." [2]
3. *It sits on a plateau.* NeRF sets ten octaves and shows five and fifteen beside them: five are worse, "increasing the number of frequencies from 10 to 15 does not improve performance". [3]

A plain engineering threshold is accepted as well when it is stated: ReSTIR rejects a neighbour whose depth differs by more than 10 % or whose normal differs by more than 25°, and clamps the history to 20 times the current one, without a derivation. [4]

## 2. Overview

| no. | value | kind | exposed? | why |
| --- | --- | --- | --- | --- |
| 3.1 | which directions a state holds: `price` 4e-5, `HOLDS` 230 | bias | **high** | chosen on one scene; a visible defect in a second one |
| 3.2 | patch size, set scene by scene | bias | **high** | not one value for all scenes |
| 3.3 | rules of the partition (`AtlasOptions`) | bias | **high** | some twenty constants, no sensitivity test |
| 3.4 | tolerance of the kept factors, 0.1 | bias | **high** | sits in the central claim (reuse) |
| 3.5 | resolution of the states: 64 direction bins, 7 x 7 places | bias | medium | everywhere in the method; ordinary discretisation |
| 3.6 | covered parts: `reach` 0.03, `AROUND` 2, `floor` 0.15 | bias | medium; `AROUND` weak | `AROUND` counts things near a wall as covered (LR3) |
| 3.7 | joins between patches: angles, reach, two rounds | bias | medium | many small constants |
| 3.8 | smoothing of sky maps and chain records: 1σ, 1σ, 2σ; 1.5σ | bias | medium | a known statistical form; set on one scene |
| 3.9 | what a response may leave out: 1 %, 2 % | bias | low | has a meaning and a plateau is likely |
| 3.10 | size of the Global generator | bias | medium | ordinary, but without an ablation |
| 3.11 | training: loss weights, shares, schedule, range of placements | bias | medium | ordinary; the range of placements matters most |
| 3.12 | length of paths: 16 or 8 orders, 8 delta events, 64 internal hits | bias | low | ordinary truncation, must be equal for the reference |
| 3.13 | Reconstructor: filter size, passes, per scene, up to 64 samples | bias | medium | ordinary; "trained per scene" is the point to defend |
| 3.14 | links to chain surfaces: 4 times the solid angle (`COARSE`) | bias | **high** | a bare number, chosen by eye on one scene that has little of the light it concerns |
| 3.15 | chain surfaces and glass hold their flux alone | bias | medium | no number in it, but no bound either; not tested where it matters most |
| 4 | numbers of rays, points and passes | noise / time | low | the mean does not depend on them |

## 3. Values that change the picture

### 3.1 Which directions a state holds: `price` = 4e-5, `HOLDS` = 230

`coflo/transport/split_states.py` (`PRICE`, `HOLDS`, `worth`), `coflo/transport/lobes.py` (`STEPS`, `HATS`)

- **Role.** On a glossy patch a state can hold the light by direction, or only its sum. Each patch takes the form for which *(its area / area of a nominal patch) x albedo x share of light sent in a wrong direction + price x (numbers held + 230)* is least; the 230 are charged only to a form that holds more than the flux. `price` says how much a wrong direction may cost; 230 is the fixed cost of a patch that holds directions, in numbers. The nominal patch is a square of the least patch size of the whole carrier, so that much of the other surfaces enters.
- **How it was chosen.** 4e-5 on the Dining Room, from picture error against frame time (worklog 156); 230 from the frame times of four rules on the same scene. When it became the default LR3 had been looked at in part, BMW27 and the Spaceship not at all (156A).
- **Can it be defended?** The form, yes: it is the Lagrangian form of rate-distortion optimisation, and it reads no light and no pose. The value, not as it stands. In LR3 the rounded edge of the sofa's armrest is 15.2 % too bright with 4e-5 and 0.4 % too dark with 2e-5, at 2.5 % more memory; the error of the whole picture hardly shows it (7.75 against 7.69 %; light scattered twice, worklog 158A section 4). There is a cause in the form as well: the error counts by the patch's area, so small patches may be far off, and silhouettes are made of small patches.
- **Cite.** Ortega and Ramchandran [5] for the trade by a Lagrange multiplier, and for finding it from a budget instead of by hand. Ng et al. [6] for keeping the largest terms of light in a basis. Lightcuts [1] if the value is turned into a bound on a visible error.
- **Missing.** Values of a half and of twice on every scene, with the worst patch beside the mean. A budget of floats can take the place of the guess (`budget=`, worklog 170: it finds the price and reproduces its forms), but the peak memory does not follow the floats across scenes (the states are 0.2 to 3.9 % of it), so a budget in bytes has no base yet. If the argument of [1] is wanted: how an error on a patch relates to an error in the picture. Its 2 % is a share of the pixel, ours is a share of what falls on a nominal patch.

### 3.2 Patch size

Set by the scene's protocol: 0.25 in LR3, BMW27 and the Spaceship, 0.2 in Lego, 0.8 in the Dining Room (units of each scene); at most 4,096 patches a surface in the Spaceship's protocol, 256 in worklog 158 (`budget_sizes`, `coflo/physical/mesh_scene.py`)

- **Role.** How finely the surfaces are divided, and by that how finely light can vary. It drives memory, the time of a frame and what the generator is trained on. It is also the unit of other values: the nominal patch of 3.1, the lengths of 3.3, the reach of 3.6.
- **How it was chosen.** By hand for each scene.
- **Can it be defended?** As a resolution, like the voxel or probe spacing of other methods: yes. As a number that changes from scene to scene: hardly, unless one rule gives it (a share of the scene's extent, or a number of patches). A convergence test is the usual support; one exists for a grid partition only (worklog 144, 3.12).
- **Cite.** Hanrahan et al. [7], who refine until a bound on the error of the form factor holds, as the principled alternative. Its result depends on the arrangement of the surfaces, which ours must not, since the patches have to outlive an edit.
- **Missing.** One rule for all scenes, and error against patch size on at least two of them.

### 3.3 The rules of the partition

`coflo/geometry/atlas.py`, `AtlasOptions`: crease from 30°, shading normals split at 2°, curved from 30° over a patch size, no triangle more than 75° off its chart, parts below 0.25 patch merged, merges up to 2 patches, UV charts within a stretch and scale of 3, smoothing lengths 0.1 and 0.05 of a patch, and others

- **Role.** Where a surface is cut into patches: at creases, between flat and curved zones, along UV charts; and what is merged because it is too small.
- **How it was chosen.** During worklogs 141 to 143, by looking at partitions and at the error on a few objects. Lego uses 0.02 in place of 0.25 for the merging of small parts.
- **Can it be defended?** The approach, yes, by precedent; the numbers only by a test. The full argument, the literature and a draft of the ablation are in [PATCH_PARTITION_PRIOR_WORK_AND_ABLATION.md](plans/PATCH_PARTITION_PRIOR_WORK_AND_ABLATION.md) and are not repeated here.
- **Cite.** Face Cluster Radiosity, Hierarchical Face Clustering, Variational Shape Approximation, Multi-Chart Geometry Images (references there).
- **Missing.** The ablation, and one set of constants for all scenes or a reason for Lego's.

### 3.4 Tolerance of the kept factors: 0.1

`coflo/transport/kept_factors.py`, `FirstHitRenderer(factors=.1)`

- **Role.** After an edit the generator's factors c and a are made again on a patch only if its token has moved by more than 10 % (relative) or its frame has turned by more than 0.1 radian. Everything below is reused although it no longer holds exactly.
- **How it was chosen.** Worklogs 149 and 149A, on four small rooms: 0.02, 0.05, 0.2 and 0.4 were measured beside it. At 0.1 the largest deviation of the generated light was about 0.2 %.
- **Can it be defended?** Better than most: the error is bounded at every build and does not add up over edits, and a sweep exists. Two weak points. A distance between tokens has no physical meaning. And on a large scene it costs more than in the rooms: in BMW27, with the car moved by a tenth of its length, the light is 7.5 % off with kept factors and 4.7 % with all made anew; over eight random placements 7.1 and 6.5 % (development measurement, draft of worklog 160). The value stands in the middle of the claim that factors can be reused, so a reviewer will look here first.
- **Cite.** Ward et al. [8] and the literature on irradiance caching for reuse inside a tolerance that the user sets. ReSTIR [4] for stated thresholds of reuse.
- **Missing.** The sweep on LR3, BMW27 and the Dining Room: tolerance against error, against the share made again, and against time.

### 3.5 Resolution of the states

4 x 16 = 64 direction bins (`coflo/geometry/ports.py`, `SurfaceCarrier(nz=4, nphi=16)`); 7 x 7 places on a patch; 7 or 5 x 11 nodes within (`INCIDENT`, `OUTGOING` in `coflo/transport/layout.py` and others)

- **Role.** How finely a state tells places and directions apart. The width of a direction bin is also the measure for the rules of section 5: what is narrower than a bin is left to the camera, and what fills less than a bin is one link.
- **How it was chosen.** Taken over from worklog 139 and before; the same in all scenes.
- **Can it be defended?** Yes, as a discretisation with one value for all scenes. The usual support is a table with the next coarser and finer ones.
- **Cite.** Ng et al. [6] report how much of a basis suffices for photographed light; NeRF [3] for the form of the ablation.
- **Missing.** Half and twice the number of bins and nodes: error, memory, time.

### 3.6 Covered parts of patches: `reach` = 0.03, `AROUND` = 2, `floor` = 0.15

`coflo/transport/exposure.py` (`grid` 48, `scout` 12, `LIFT` 1e-3), `coflo/transport/exposure.cu` (`AROUND`)

- **Role.** A point of a patch counts as covered when another shape lies within 0.03 times the patch's size above it. Covered parts take no light and send none. `AROUND`: a point also counts as covered when it lies inside a thing, that is, when everything met around its normal within twice the patch's size is met from within (skirting boards, shelves, picture frames). The same length serves for a slab that is met from within on both sides at right angles to the normal (worklog 158F); that such a point lies in a closed mesh is no guess, that the slab is no room is. `floor`: a node of which less than 15 % is exposed takes the value of its neighbours. `grid` is the sampling of the test.
- **How it was chosen.** Worklog 146E, on a room with a cube on a floor: the reach is 0.18 of the distance between two nodes, so what it leaves out is finer than the state resolves.
- **Can it be defended?** Yes: it is tied to the resolution of the state, and the module text says how much light it leaves out for a flat cover. It is a switch, though: whether a patch is covered changes at once when things touch. **`AROUND` cannot be defended as it is.** It assumes that a room's walls are further away than twice a patch's size. In LR3 the sofa's back is 23 cm from the wall with patches of 22 cm, and 80 % of it counts as covered. With 0.5 in place of 2 the picture's error falls from 4.50 to 3.98 % (one trial, 2026-12-30, draft of worklog 160). A rule that tells a room from a thing without a length would replace it.
- **Cite.** I found no direct precedent for this value. It can be presented as a consequence of 3.5.
- **Missing.** A rule in the place of `AROUND`, and its test in every scene; a sweep of `reach` on LR3 and the Dining Room; a sequence in which two objects come together.

### 3.7 Joins between patches

`coflo/transport/borders.py`: smooth when normals agree within 0.15 radian, up to 0.6 where the surface bends; an edge counts within 0.05 of a node spacing; two rounds; `coflo/transport/readout.py`: `JOIN_OFFSET` 0.02, `CHART_FRAME_TOLERANCE` 0.05, `COVER` 0.3

- **Role.** Where two patches belong to one smooth surface the camera reads a common value at their border, so that the patches do not show.
- **How it was chosen.** Worklog 153, on objects of the Dining Room; a second round makes the steps half as large again, a third "blurs more than it joins".
- **Can it be defended?** In part. That smooth surfaces are joined and creases are not is ordinary. The two angles are of the same kind as the crease angle of 3.3 and belong in the same table. They touch the readout alone, not the transport.
- **Cite.** SVGF [2] and ReSTIR [4] for thresholds on normals (there between pixels).
- **Missing.** That the picture changes little when the two angles are halved or doubled.

### 3.8 Smoothing by the noise: 1σ, 1σ, 2σ for the sky, 1.5σ for the chains

`coflo/transport/sky_map.py` (`FAR`, layers of 7 x 7 nodes and 12 x 12 blocks), `coflo/transport/delta_chains.py` (`threshold`, grids of 2^2 to 2^7 cells); the sun as the brightest 0.1 % of the sphere (`coflo/physical/sky_light.py`, `share`)

- **Role.** Detail in a map of the light is kept only as far as it stands out of its own noise, measured on the rays. More σ: smoother and more bias; fewer: more blotches. `share` decides which part of the sky is sampled as a sun.
- **How it was chosen.** On the maps of the Dining Room against 256 rays a point (worklog 151); for the chains in worklog 146H.
- **Can it be defended?** Yes, better than its rank suggests: shrinking coefficients by a multiple of the noise is a standard method with a theory behind it, and the value is without a unit and does not know the scene. The multiples themselves were tuned on one scene.
- **Cite.** Donoho [9] for the threshold by the level of the noise; SVGF [2] for a filter that is steered by estimated variance.
- **Missing.** The same multiples checked on a second scene with a sky and on one with caustics.

### 3.9 What a response may leave out: 1 % and 2 %

`SplitResponse(tolerance=.02, reduce=.01)`; for media 0.5 % and 0.1 % (`coflo/transport/medium_factor.py`)

- **Role.** A compiled response is held by its singular directions; those below 1 % of the albedo are dropped. A response within 2 % of a diffuse one is treated as diffuse.
- **How it was chosen.** So that what is left out is of the size of the sampling noise of the compiled response (worklog 148B; Architecture.md).
- **Can it be defended?** Yes. It is a relative error with a meaning, one value for all scenes, and it is tied to a noise that is there anyway.
- **Cite.** Lightcuts [1] for the size of a relative error that is not seen; Ng et al. [6] for non-linear truncation.
- **Missing.** One line in a table: 0.5 and 2 % beside it.

### 3.10 Size of the Global generator

`coflo/transport/generator.py` (defaults of `GlobalGenerator`): tokens of 128 numbers, 3 rounds of messages, 16 channels, rank 24, 16 place modes. Set by the training drivers and kept in each scene's weights, not a default of `coflo/` (there `octaves=0`, `by_place=False`): 10 octaves of the position, place modes by patch (`experiments/coflo140d/train.py`, `coflo140e/train.py`, `DEFAULTS`)

- **Role.** What the learned part can express: rank and channels bound how much light can be told apart on its way through the common latent; octaves say how finely places are told apart.
- **How it was chosen.** Taken over from the scalar ECRO recipe and worklog 139; ten octaves in 140A, where patches a thousandth of the scene apart had to be told apart.
- **Can it be defended?** Yes, as every network size is: by an ablation. None exists for rank and channels.
- **Cite.** NeRF [3], whose ablation of the octaves is the pattern.
- **Missing.** Rank and channels at half and at twice. If the generator without position is adopted (draft of worklog 160; not part of the canonical code), the octaves of the present position and the tolerance of 3.4 fall away, and others come in their place: a bound of 0.98 on the light handed on per hop, the number of hops, rank 64.

### 3.11 Training

`coflo/training/global_training.py`: `floor` 0.05 in the loss (its default), the normalisers and `shares` as arguments. Set by the training drivers (`experiments/coflo140d/train.py`, `coflo140e/train.py`, `DEFAULTS`): Adam at 1e-3 falling to 1e-5, clip 10, `shares` (0.95, 8), loss divided by the prediction; 6,000 steps, 4 a record, on 1,500 placements drawn from a range

- **Role.** `floor` keeps dark patches from dominating a relative loss. `shares`: every step compares the patches that hold 95 % of the light and an eighth of the others in turn, with the same mean loss. The range says how far objects move in the training.
- **How it was chosen.** Schedule and floor from the scalar ECRO recipe; normaliser and shares in worklog 140A after trainings had collapsed; the ranges by hand for each scene (140B, 150).
- **Can it be defended?** The schedule and the clipping need no more than to be stated. `shares` changes the variance of the gradient and not its mean. **The range of placements is the one to defend:** outside of it the error grows (BMW27: 11 % for a shift of a quarter of the car's length, 35 % for half of it, with the present generator).
- **Cite.** Kingma and Ba [10] for the optimiser. *Neural Global Illumination* [11] says of itself that its results are plausible only in the space of views and lights that the training covers; that is the honest form of the statement.
- **Missing.** The range stated for every scene, results inside and outside told apart, and more than one seed.

### 3.12 Length of paths

16 orders in LR3, BMW27 and the Spaceship, 8 in the Dining Room (protocols); delta events of a chain: 8, with glass 8 more, 2 beside a generator (`GLOBAL_CHAIN`, `events`, `THROUGH`); 64 hits inside a glass object (`max_internal_hits`)

- **Role.** Where a path ends that would go on.
- **How it was chosen.** By memory and time; "the scene's own integrator depth (65) is out of reach for explicit composition" (protocol of LR3).
- **Can it be defended?** Yes, if the reference has the same length, which the protocols ask for, and if the paper states how much light lies beyond.
- **Cite.** No paper needed.
- **Missing.** For each scene the share of the light beyond the last order.

### 3.13 Reconstructor

`coflo/rendering/reconstructor.py`: three passes of 5 x 5 pixels at distances 1, 2, 4; images of up to 64 samples; trained with up to 4 samples a pixel, one network a scene

- **Role.** Takes the noise out of the finished picture. No state and no transport reads it.
- **How it was chosen.** From the denoising track (worklog 118A); 64 because pictures of that many samples were still seen to gain (155A).
- **Can it be defended?** The filter, yes. "One network a scene" has to be said openly in every comparison with a general denoiser such as OptiX, and results without it belong beside those with it.
- **Cite.** SVGF [2] for a filter of growing distance over few passes.
- **Missing.** A comparison with a network that was not trained on the scene shown.

### 3.14 Links to chain surfaces: `COARSE` = 4

`coflo/transport/cluster_relation.py` (`COARSE`, `ClusterRelation(unseen=, coarse=)`), `coflo/transport/cluster_relation.cu` (`Rule.times`)

- **Role.** One link stands for all light between two things as long as neither fills more than one direction bin of the other (section 5). Where the receiver is a chain surface (polished metal, glass), whose state no camera reads, both limits are four times as large: the receiver's bin and the sender's lobe. Beside it, a surface whose states hold no direction anywhere (3.15) counts as a sender without a lobe (`first_hit.py`, where the lobes of the scene are taken). Fewer links are made again after an edit.
- **How it was chosen.** Worklog 158E, on the Spaceship: 1, 4 and 16 were measured. With 4 the image without noise differs from that with 1 by 95 dB, at 22.6 in place of 23.9 ms a frame; with 16 by 62 dB, and .1 % of the light is lost, at 22.2 ms. Worklog 165, among pillars (12 and 18 % of the light scattered twice): 4 against 1 changes the image without noise by 0.1 % (67 dB), and a frame from 24.0 to 22.5 ms.
- **Can it be defended?** The direction, yes: such a patch holds no direction (3.15), so the bin, which gives the limit elsewhere, says nothing about it. The value, no: four does not follow from anything, and it takes away what makes the rule of section 5 strong, that its angle is not set by hand. In the Spaceship 1.4 % of the light is scattered twice and more, and this is the light that the links carry, so the image could hardly show an error.
- **Cite.** Barnes and Hut [12] for an opening angle as a parameter that trades error for time.
- **Missing.** A limit that follows from what a patch with its flux alone can tell apart, or the value 1. A scene in which much of the state's light passes over chain surfaces: in the Spaceship among pillars that light is 0.2 to 0.4 % of the image (worklog 165), so that scene cannot show much either.

### 3.15 Chain surfaces and glass hold their flux alone

`coflo/transport/split_states.py` (`SplitResponse(unseen=)`), `coflo/transport/state_matrix.py` (`StateMatrix.by_flux`), `coflo/transport/domain_factor.py`

- **Role.** On chain surfaces the camera goes on and never reads the state. Their patches hold the sum of the light and not its directions, whatever `price` (3.1) would say, and answer like a diffuse surface of the same albedo; the compiled response of a glass object answers flux with flux. The light of the sources that they mirror or let through sharply is not concerned: the ray records carry it.
- **How it was chosen.** Worklog 158E, on the Spaceship, where 3,161 of 4,551 patches are of this kind: 34.8 -> 30.0 ms for the metal and 29.5 -> 25.6 for the canopy; the image without noise differs by 75 dB and more, and by 66 and more. The Dining Room is as good against path tracing as before (39.67 dB), but has few such surfaces. Worklog 165, among pillars: against states that hold some 500 numbers on these patches the image without noise differs by 0.3 % (55 dB). Nearly all of that is the canopy's part (0.3 %; the metal's 0.1 %), in the cabin seen through the glass, up to 0.04 of the shown range over 8 x 8 pixels; neither is nearer to path tracing by more than seeds differ. The metal's part saves 4.8 ms of a frame there, the canopy's 5.3. Kept as it is by the owner's decision of 2027-01-02: where a choice of this kind does not show against path tracing, the frame time decides.
- **Can it be defended?** In part. That no camera reads these states is a fact, no number is set by hand, and the flux is kept. That light sent in a wrong direction does not show, since it is spread over what it lights, is an argument and not a bound. It also steps over the rule of 3.1, which weighs for every other patch whether a direction is worth its price.
- **Cite.** I have looked for no precedent.
- **Missing.** The error in a scene where much of the state's light passes over these surfaces: among pillars it is 0.2 to 0.4 % of the image, and the exception moves about as much of it as there is (worklog 165): a mirror wall in a room lit from the side would be such a scene. A form of 3.1 that counts how a wrong direction shows on a patch that is never read, in place of an exception: with ten times the price on these patches the frame took 30.4 ms, with the exception 30.0.

## 4. Values that change noise and time, not the mean

These need to be stated, not defended: more of them costs time and takes away noise. The reason for each is a measurement of time, mostly on the Dining Room or the Spaceship.

| value | where | role |
| --- | --- | --- |
| 2^21 points a build, dealt out by area; 36 x 36 cells a patch, of which one in 1, 4 or 9 is asked; 16 rays on glossy patches | `direct_source.py`, `kept_rays.py` (`STEPS`) | how many rays ask for the light straight from the sources (worklog 158: 2^20 to 2^22 give the same error without noise). Since worklog 166 also in scenes without an environment. Not noise alone: the cells asked are the same at every build, so on a patch that moves the flux is off by a fixed 0.6 % (LR3's sofa; 0.1 % with every cell, at 29.0 in place of 25.8 ms a frame), while the image is the same to 74 dB. Kept by the owner's decision of 2027-01-02 |
| 64 passes, 8 at the start | `standing_light.py` | how long the light on what stands is gathered |
| 64 directions asked of a candidate's response | `mesh_scene.py` (`MaterialGroups._answers`) | at setup: whether a patch that is to stand for its material answers at all (worklog 179: a patch under a face of its own surface answered nothing). 512 directions give the same on all 8,505 candidates of seven carriers |
| 64 and 4 rays into each of 32 x 16 fields, 1 on moving patches of chain surfaces, whose light the generator alone asks for; 2 % of a field's light always asked | `sky_map.py` (`look`, `again`, `dull`, `open`), `sky_light.py` | where rays to the sky go; the 2 % keep the estimate free of bias |
| 4 directions to the sun, 2 without one | `sky_map.py` (`suns`) | noise of shadows (worklogs 152, 158A) |
| 2^22 start points, 4 directions a cell | `delta_chains.py` | noise of caustics |
| non-diffuse from 2 % of the reflected flux, looked for within 22.5° | `transport_camera.py` (`COAT`), `response_sampling.py` (`CONE`) | when the camera estimates direct light in two ways |

Two are not quite free of bias and should be named when they matter: the 16 segments of a link and the 16 rays of a direction bin (`cluster_relation.py`) decide visibility by sixteenths and are the same at every build, so their error does not average out over frames. Worklog 174 measured them against finer sets (LR3, Spaceship among pillars; every order composed, no generator): 64 and 256 segments are nowhere nearer to path tracing; 256 rays a bin are nearer in LR3 by 0.03 of 5.35 points, at 68.9 in place of 25.8 ms a frame, and not among the pillars.

Behind options that are off by default, chosen by hand as well:

- **`budget=` (worklog 170, `split_states.within`).** Among steps of equal price the order is the index of the patch in the carrier (patches of equal area and material cannot be told apart otherwise; of two equal objects the first in the scene file gets directions first); what is left of the budget goes to every later step that still fits; `HOLDS` stays in the order of the steps (with 0 the frames were slower in two of three scenes).
- **`ClusterRelation(segments=, rays=, partial=)` (worklog 174).** The sets that can be asked (16 to 256 segments, 16, 64 or 256 rays), the one pattern by which the finer places hold the coarser ones, and the rule for `clear` with more rays (half of a cell's rays). None was varied.
- **`ClusterRelation(pairs="sparse")` (worklog 178).** The room of the moving places: those of the last update and an eighth more and 4,096; time and memory only.

## 5. Values that follow from something else

They look like heuristics and are not. In a paper they are strengths.

- **One link where neither end fills more than one direction bin of the other** (`ClusterRelation(eps=1., eps_r=1.)`, worklog 154B). The state cannot tell directions within a bin apart, so more links would carry nothing that it could hold. This is an opening-angle rule like that of Barnes and Hut [12], with the angle given by the resolution in 3.5 and not by hand. The exception for chain surfaces that receive is set by hand: 3.14.
- **The camera continues a path at a lobe narrower than one direction bin** (`min_lobe="bin"`): the same reason.
- **One spatial scale of the sampling grids** (36 cells as a multiple of the 6 intervals of a state, 12 blocks of the sky maps): divisibility.

Numerical guards and sizes of launches (`EPS`, `WELD`, `LIFT`, `LANES`, `CHUNK`, the number of six bodies whose inner relation is kept, and the like) change rounding, memory or time. They are not listed one by one.

## 6. What stands between the present state and a table in a paper

Facts, in no order of priority:

- Two values differ between scenes: the patch size (3.2) and one constant of the partition in Lego (3.3).
- Of the values with bias I found a measured sweep for three: the tolerance of the kept factors (3.4), on small rooms, `price` (3.1), on the Dining Room, and `COARSE` (3.14), three values on the Spaceship. None covers all scenes.
- The error of the whole picture does not find local defects. The armrest of 3.1 changes from 15 % to under 1 % while that number moves by 0.06 points. A sweep that reports the mean alone would not have shown it.
- Several values share one unit, the patch size or the direction bin. Stating that turns a dozen numbers into two choices and what follows from them.

## 7. Literature

*Read*: the passage used here was found in the paper's text. *Abstract*: only the abstract or the record was seen. Check every quotation against the original before a submission.

| no. | paper | seen |
| --- | --- | --- |
| 1 | Walter, Fernandez, Arbree, Bala, Donikian, Greenberg, *Lightcuts: A Scalable Approach to Illumination*, SIGGRAPH 2005 ([pdf](https://www.graphics.cornell.edu/~bjw/lightcuts.pdf)) | read |
| 2 | Schied et al., *Spatiotemporal Variance-Guided Filtering*, HPG 2017 ([pdf](https://cg.ivd.kit.edu/publications/2017/svgf/svgf_preprint.pdf)) | read; the symbols of the three parameters are lost in the extracted text and were put in from its order |
| 3 | Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, ECCV 2020 ([arXiv](https://arxiv.org/abs/2003.08934)) | read |
| 4 | Bitterli, Wyman, Pharr, Shirley, Lefohn, Jarosz, *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting*, SIGGRAPH 2020 ([pdf](https://cs.dartmouth.edu/~wjarosz/publications/bitterli20spatiotemporal.pdf)) | read |
| 5 | Ortega, Ramchandran, *Rate-Distortion Methods for Image and Video Compression*, IEEE Signal Processing Magazine 15(6), 1998 ([doi](https://doi.org/10.1109/79.733495)) | abstract |
| 6 | Ng, Ramamoorthi, Hanrahan, *All-Frequency Shadows Using Non-linear Wavelet Lighting Approximation*, SIGGRAPH 2003 ([pdf](https://cseweb.ucsd.edu/~ravir/papers/allfreq/allfreq.press.pdf)) | read in part |
| 7 | Hanrahan, Salzman, Aupperle, *A Rapid Hierarchical Radiosity Algorithm*, SIGGRAPH 1991 ([page](https://graphics.stanford.edu/papers/rad/)) | abstract |
| 8 | Ward, Rubinstein, Clear, *A Ray Tracing Solution for Diffuse Interreflection*, SIGGRAPH 1988 ([pdf](https://rose-hulman.edu/Class/csse/csse451/Papers-basic%20ray%20techniques/Ward-A%20ray%20tracing%20solution%20for%20diffuse%20interreflection.pdf)) | read in part; that the tolerance is set by the user is from Ward's later [course notes](https://cgg.mff.cuni.cz/~jaroslav/papers/2008-irradiance_caching_class/03-greg-ic.pdf), seen in a search result |
| 9 | Donoho, *De-Noising by Soft-Thresholding*, IEEE Trans. Information Theory 41(3), 1995 ([pdf](https://web.stanford.edu/dept/statistics/cgi-bin/donoho/wp-content/uploads/2018/08/denoiserelease3.pdf)) | read in part |
| 10 | Kingma, Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015 ([arXiv](https://arxiv.org/abs/1412.6980)) | abstract |
| 11 | Gao, Mu, Xu, *Neural Global Illumination: Interactive Indirect Illumination Prediction under Dynamic Area Lights*, IEEE TVCG ([pdf](https://cg.cs.tsinghua.edu.cn/people/~kun/2022neuralGI/NeuralGlobalIllumination.pdf)) | limitations read; volume and year to be looked up |
| 12 | Barnes, Hut, *A Hierarchical O(N log N) Force-Calculation Algorithm*, Nature 324, 1986 ([doi](https://doi.org/10.1038/324446a0)) | abstract; the opening-angle rule is from secondary sources |
