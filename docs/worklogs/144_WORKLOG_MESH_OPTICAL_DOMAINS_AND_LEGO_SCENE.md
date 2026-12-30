# WL144 — Optical Domains on General Meshes (Refraction and Media) and the Lego Scene

Status: IN PROGRESS (started 2026-12-24). The number is provisional; the owner decides classification.

## 0. Start record

- Owner order, 2026-12-24: 「3번은 네가 따로 할 수 있지? 진행해줘. 그리고 lego tractor scene이었나? 학습시켜서 검증
  진행하고. 그쪽도 SSS가 있는 것으로 알고 있어서 말이야.」 Item 3 is the statement given to the owner just before: the
  physics of glass and SSS uses the formula of the sphere, so refraction and media for general meshes have to be built.
- Worktree `C:/Projects/ReST-GI_wt144`, branch `mesh_optical_domains`, base `68cbb422` (`ecro_lr3_adapter`), because
  the scene harness and the scalable states of WL140 are on that branch only.
- Machine: development up to section 3.1 on the owner's local RTX 5080. Owner, 2026-12-24, after a review of the move:
  「70번 3090에서 진행해」. Everything from section 3.2 on runs on vislab70, RTX 3090 (`/ssd/nd/rest_coflo144`, Mitsuba
  3.5.1, Dr.Jit 0.4.6, torch 2.3.1), references and learned parts included. The WL140 Spaceship chain keeps running on
  LabServer69 meanwhile.
- Out of scope: the surface partition and the carrier files (WL141 to WL143), the replacement of the analytic shapes
  (on hold by the owner), Architecture.md.

## 1. General-mesh physics

| piece | file | what it does |
| --- | --- | --- |
| medium walk | `coflo/physical/tracing.py` `medium_walk_surface` | entry to first exit in any closed mesh by ray queries; extinction per channel; diffuse objects standing in the medium scatter inside the excursion; runs on live packets only |
| glass walk | `coflo/physical/tracing.py` `dielectric_walk` | several objects per scene, absorption inside |
| glass domain | `coflo/geometry/mesh_domain.py` `MeshDomain` | enter / leave / normal of `convex.Domain` for a closed mesh, so the atom composition (`propagate_atoms`, `DielectricOperator`) runs on meshes unchanged |
| scene adapter | `coflo/physical/optical_scene.py` `OpticalSceneAdapter` | a mesh scene whose named closed meshes are a medium or dielectrics |
| camera | `coflo/rendering/transport_camera.py` `medium_excursion` | optional: a first hit on the medium is the physical walk, as for glass, instead of a read of the lattice state |

Scenes that describe the medium by `center` and `radius` take the earlier code path.

Checks (`tests/test_coflo_mesh_domain.py`, 8 tests, 5 standard errors plus an absolute floor of 1e-3 or 2e-3):
mesh ball against the closed-form sphere (queries; smooth and rough glass; medium), torus with one extinction per
channel against Mitsuba `volpathmis`, a diffuse ball standing in a medium against `volpathmis`, exits name the triangle
they leave through. On the clear Lego glass part under a constant environment: Mitsuba path 0.3538, volpath 0.3529,
the walk 0.3520 (standard error 0.0007 each); with absorption 0.3254 against 0.3249.

### 1.1 Defects found on the way

1. Two scenes in one kernel. The boundary alone was first a scene of its own; a pending ray query of the caller's
   scene then shares a kernel with it, and Dr.Jit drops the query with a warning only. Wrong images resulted (red at
   0.20 of the reference). The walk now evaluates its inputs first.
2. Exit addresses. A departure from a medium or glass boundary carried the triangle of the ENTRY hit. On a mesh the
   triangle decides the patch, so states were deposited on wrong patches. Analytic spheres do not use the triangle.
3. The first version drew the free-flight channel uniformly; the product of the weights is then unbounded and rare
   packets dominate. The channel is now drawn in proportion to the packet's weights, which keeps their sum.
4. A division in the loss ledger used a mask of width one; the first reported loss shares were wrong by the packet count.

## 2. The Lego scene

Asset: `Lego` of relightable-neural-assets (commit 66b5b09), Adobe Research License: noncommercial research use, with the
notice kept in copies. It stays outside the repository. 4,198,552 triangles, eight materials.

### 2.1 What the asset's SSS is

The yellow parts use Blender's Subsurface Scattering node with the Christensen-Burley surface profile, scale 1 and
radius (1, 0.2, 0.1), which are the node's defaults, on walls about 0.0075 thick. The profile depends only on the
distance between two surface points, not on a volume. Rendered with Cycles (256 samples, clamping off), the image mean
is 0.170 / 0.065 / 0.0069 against 0.036 / 0.019 / 0.0054 for a diffuse material of the same colour: 4.7 times more
red light. It returns more than it receives, so it cannot be the target of a passive response.

Conversion (`experiments/coflo144/build_lego.py`, `lego_scene.py`): a homogeneous index-matched medium with isotropic
scattering, albedo and extinction from the asset's colour and radius ratio by Chiang, Kutz and Burley 2016, with one
declared length scale of 0.05: extinction 228 / 737 / 637, albedo 0.990 / 0.914 / 0.138. The scale is a choice of this
worklog: at 1.0 the walls are almost transparent. The image is therefore not the asset's own look.

### 2.2 What the geometry needed

- Only closed parts can hold a medium. 107 yellow parts are closed manifolds; 298 small ones (area 0.85) are not and
  are opaque yellow. The assembled parts run into each other: 28 % of points just inside the surface lay in no part or
  in more than one. The closed parts are joined by a boolean union.
- 5 % of the yellow surface faced another yellow part across a gap below 1e-4, the ray offset of this package and of
  Mitsuba. Packets jumped such gaps: about 4 % of the flux was lost per excursion from the second order on. Each part
  is grown by 1e-4 before the union (loss 0.7 %), and the medium's offset is 1e-5 in this scene (0.3 %).
- 3 % of interior rays meet another object standing in the yellow parts (axles, pins).
- 432 black and gray parts and one sand part were inside out and are turned.
- Simplifications: the 2 to 5 % glossy lobes are added to the diffuse colour, bump maps are left out, the glass tint is
  absorption in the volume, and one red glass part with a small opening is closed.

### 2.3 Physical check on the Lego scene (development, not a verdict)

Physical (light-traced) states read by the camera, 256 x 256, 64 samples per pixel, patch size 0.2 (3,093 patches),
against Mitsuba `volpathmis` (1,248 samples). Ratio of means, RGB: image 0.971 / 1.008 / 1.014; yellow
0.969 / 1.023 / 1.168; clear glass 1.074 / 1.067 / 1.203 (104 pixels); sand 0.978 / 0.987 / 0.993.

The owner judged the image too noisy (2026-12-24). Measured on neighbouring pixels, green channel, relative to the
part's mean:

| part | direct bands before | after (2.4) | reference |
| --- | --- | --- | --- |
| yellow | 2.40 | 0.64 | 0.52 |
| yellow, opaque parts | 1.57 | 0.47 | 0.40 |
| clear glass | 5.48 | 2.18 | 0.66 |
| black | 3.03 | 1.57 | 1.39 |

Before, 82 % of the yellow pixels had no first-order light at all: a packet that left the medium had to meet the 1 x 1
light by chance.

### 2.4 Connections to the light inside an excursion

`TransportCamera(connect=True)`: every event inside the medium, and every interaction with a rough glass boundary, is
connected to one point of the light; exits that meet the light by chance are then left out, except unscattered ones.
The mean is unchanged: medium 0.0204 / 0.0127 / 0.0072 against volpath 0.0202 / 0.0127 / 0.0072; rough glass
0.08078 (standard error 0.00010) against 0.08086 (0.00008) by chance. The default stays off, so earlier runs are
unaffected. After the change the image ratio is 0.961 / 1.014 / 1.009.

Two faults were found while checking the mean:

1. `dr.scatter_reduce` adds twice when its kernel also traces rays (Dr.Jit 0.4.6; three-line reproduction: 1,000
   lanes add up to 2,000). The walk now uses gather and scatter. The only other use in the package,
   `coflo/rendering/film.py`, evaluates its values first and is not affected.
2. A shadow ray that ended 1e-4 (relative) before the light was blocked by the light itself after Mitsuba's own origin
   offset; up to 58 % of one interaction's light was lost. The ends now follow Mitsuba (`spawn_ray_to`).

### 2.5 Column index of the mesh chart

The chart of the carrier sums over every triangle piece of a patch for each point. With 3,850 triangles per yellow
patch a ray from a patch cost 1 ms, which rules out states of this scene. `coflo/geometry/mesh_columns.py` cuts each
patch's sweep into 256 columns and visits the pieces of one column: 1,048,576 rays in 4.0 s, about 250 times faster.
Same addresses (20,000 of 20,000), coordinates within 1e-12; of 20,000 generated points 2 differ from the original
(by up to 0.045), and the new points of the same draw return to their own coordinates within 3e-14. The carrier file
belongs to WL141 and is unchanged; the index is applied from outside by `accelerate(carrier)`. Reducing the triangles
instead helps only 2 to 3 times at a tolerance of 1e-4 to 3e-4.

## 3. Learned parts

| part | what is learned | file |
| --- | --- | --- |
| diffuse parts | nothing new: the WL139 Phase C family compiler at reflectance 0.5, the colour enters as the patch scale | `lego_run.py` |
| yellow medium | scattering kernel on its 422 patches: exit position nodes per entry position node (3.1) | `lego_run.py kernel` |
| glass | boundary response at index 1.46, alpha 0.64 (WL130 form), used by both glass objects | `lego_run.py boundary` |
| Global | generator on this scene | `lego_run.py train` |

The Global training needed one addition. The responses of the medium and the glass are sampled and have no gradient, so
their patches would neither train the generator nor count in its loss. On those patches the generator's incident state
is compared with its physical counterpart e_3 + ... + e_(D-2) directly (`global_training.build_record` `boundary`).
The normaliser floor of Eq. 20 is a setting now (`floor`, default 0.05 as before). This scene uses 0.5: with 0.05 the
training collapsed on LR3 and BMW27 in WL140, and on LR3 the historical runs with 0.5 had 0 of 12 collapses against
6 of 12.

Development results: glass boundary, 6,000 steps, validation loss 0.0409, flat from step 2,000.

### 3.1 Medium kernel: two forms (development, local 5080)

One response of the optical boundaries to the same light-traced incident state e_2, 1,048,576 packets, relative L2 of
the outgoing state summed per (patch, direction bin) and per (patch, position node), and the RGB flux ratio
(`response_check.py`):

| part | arm | direction | position | flux |
| --- | --- | --- | --- | --- |
| yellow | physical against physical (noise) | 0.188 | 0.078 | 0.999 / 1.001 / 1.006 |
| yellow | atom kernel of WL139A (MLP), 1,500 steps | 0.382 | 0.482 | 0.991 / 0.994 / 1.004 |
| yellow | node kernel, 8,388,608 walks, 156 s | 0.153 | 0.074 | 1.004 / 1.002 / 1.008 |
| clear glass | noise | 0.019 | 0.011 | 1.000 / 0.999 / 1.000 |
| clear glass | learned boundary | 0.079 | 0.021 | 1.002 / 1.001 / 1.002 |
| red glass | noise | 0.037 | 0.017 | 1.000 / 0.998 / 0.997 |
| red glass | learned boundary | 0.105 | 0.035 | 1.006 / 0.997 / 0.996 |

The atom kernel gets the flux right and the exit position wrong. Light leaves a wall 0.0075 thick next to where it
enters, and which patch coordinates are next to each other depends on the chart of every patch; the network sees
positions in space only. (It was trained for 1,500 steps; a longer training was not tried.) The node kernel
(`coflo/transport/medium_nodes.py`) makes that correspondence the parameter set: a categorical response fitted to
physical walks by maximum likelihood, 2,904,282 entries here. It is a fitted table per asset, not a neural network, and
carries no claim beyond this asset. It leaves out that exits depend on the entry direction. It adds no sampling noise.

The row above does not show that the kernel is exact: both numbers contain the noise of a physical run. With that noise
taken out, the same rows give an error of about 0.05 in position and 0.08 in direction for the yellow parts (the clear
glass has 0.08 in direction as well). On a ball (`kernel_diag.py`, vislab70, scattered part, per channel R / G / B):

| entry light | walks | position | direction |
| --- | --- | --- | --- |
| from outside | 4 M | 0.014 / 0.015 / 0.024 | 0.050 / 0.070 / 0.110 |
| from outside | 24 M | 0.008 / 0.008 / 0.010 | 0.045 / 0.066 / 0.103 |
| uniform over entry directions | 4 M | 0.014 / 0.013 / 0.024 | 0.042 / 0.047 / 0.072 |
| uniform over entry directions | 24 M | 0.009 / 0.007 / 0.012 | 0.028 / 0.037 / 0.057 |

The position error falls with the number of walks; a direction error of 3 to 10 % stays. It belongs to the form of the
kernel, and it is largest in the channel with the lowest albedo, where single scattering has the largest share. The form
is kept and the walks go to 64 M; the state and camera rows of the protocol decide whether this is enough.

### 3.2 Global generator: first probe and the training records (development)

Probe on vislab70 (RTX 3090), 3,093 patches, 130 steps, a new record of 2 launches x 4,194,304 packets every 65 steps:
a record takes 113.7 s, 65 steps take 3 s, the validation record (8 launches) with its evaluation 308.6 s, peak 15.3 GB.
Validation after 130 steps: flux ratio 0.35 / 0.33 / 0.03 on the surfaces and 0.015 / 0.029 / 0.014 on the optical
boundaries, relative L2 0.9999.

What this does and does not show:

- The output fell far below the target. On LR3 a fall of this kind happens at steps 70 to 80 at both normaliser floors;
  at floor 0.5, which is used here, all runs of WL114B / 114C recovered later (WL140 5.18). 130 steps cannot separate a
  passing fall from a collapse.
- The relative L2 and the loss (145 at a nearly zero output) are mostly packet noise of the record: it has 6e8 nodes.
  `evaluate` now also reports `bin_l2`, the relative L2 of the flux per patch and angular bin.

Changes made for the next development run:

- The scene has one configuration, so its records differ only in their packets. Four records of 16 launches are built
  once, stored, and visited in turn for 500 steps each, in place of a new 2-launch record every 65 steps.
- A record's target is stored in units of 64 mean nodes. Before, the float16 values were in the scene's own units, where
  a packet's deposit approaches float16's smallest step as the number of packets grows (WL140 5.17 lists this
  rounding as a finding without a measured size).
- In the probe the validation record had the seed of the second training visit (1447000; the same overlap as in WL140
  5.17), so the validation numbers above are not independent of the training. The new records have separate seeds
  (training 1444000 + 1000 i, validation 1449000).

### 3.3 First state build: out of memory, and a bound on the exit rays (development)

The learned state build on vislab70 ended after 602 s without device memory, in the glass domain. `state_diag.py` (first
two bounces): the two dense states hold 13.1 GiB, the largest stage reaches 18.2 GiB on the device, and a bounce takes
about 60 s (medium 28 to 33 s, coupling 23 to 30 s, each glass part 1.4 to 1.9 s). Kept exit rays of the two glass parts:
4,980 and 13,668 after bounce 0, 93,345 and 451,266 after bounce 1.

A glass domain hands its exits to the next coupling as rays. A ray gives an exit at every internal hit, and an exit of
a mesh part can meet the glass again, so the number of rays had no bound. That this growth is what filled the
memory is my inference; the later bounces were not measured. `ExitRays.thin` now bounds the rays per boundary by
the packets of a launch: a ray of flux f stays with probability min(1, f / t) and is weighted by the inverse, by
systematic sampling. Strong rays are unchanged and the mean is kept (`test_thinned_exit_rays_keep_the_mean`, passed on
vislab70). The outgoing state itself receives every exit before the thinning.

### 3.4 First 3,000 steps on one stored record (development)

vislab70, record 0 and the validation record (16 launches each, 553 s and 560 s), the first 3,000 steps of the
20,000-step schedule, floor 0.5, 0.10 s per step, peak 10.2 GB. The stored target keeps the traced flux to 1e-6.

| step | surface flux ratio R / G / B | surface bin_l2 | boundary flux ratio R / G / B | boundary bin_l2 |
| --- | --- | --- | --- | --- |
| 500 | 0.75 / 0.14 / 0.14 | 0.897 | 0.42 / 0.07 / 0.35 | 0.851 |
| 1,000 | 0.29 / 0.20 / 0.08 | 0.941 | 0.23 / 0.20 / 0.25 | 0.842 |
| 1,500 | 0.96 / 0.80 / 0.19 | 0.765 | 0.74 / 0.93 / 0.43 | 0.565 |
| 2,000 | 0.76 / 0.69 / 0.31 | 0.784 | 0.75 / 0.89 / 0.59 | 0.506 |
| 2,500 | 0.67 / 0.59 / 0.39 | 0.813 | 0.88 / 0.96 / 0.64 | 0.466 |
| 3,000 | 0.83 / 0.82 / 0.55 | 0.747 | 0.96 / 0.95 / 0.60 | 0.467 |

The output falls and comes back; it did not collapse in these 3,000 steps (one seed). 252 of 3,093 patches have no
target light (8 %; LR3 39 %).

`bin_l2` contains the noise of the validation record. Two independent records (`record_noise.py`) give that noise as
0.705 on the surfaces and 0.341 on the boundaries (0.147 and 0.064 for the flux per patch). Taking it out in quadrature
leaves an error of the generator of about 0.35 on both at step 3,000. This is an estimate: it assumes that the two
records' errors are of equal size and that a few strong bins do not dominate it.

### 3.5 First complete state: where the image differs from the reference (development)

With the bound of 3.3 the physical arm's state (half 0) ran to the end: 1,637 s, of which 1,477 s for the states, 17.8 GB
of torch memory. Against the volpath reference (2 x 2,048 samples) the camera total is 0.953 / 1.016 / 1.012; on the
yellow parts 0.948 / 1.035 / 1.161. The arm uses physical medium and glass responses, so learning is not involved.

**Green and blue: the reference.** Mitsuba moves a ray by (1 + max |p|) x 8.9e-5 at every surface, 1.27e-4 on average on
the yellow parts, where the mean free paths are 4.4e-3 / 1.36e-3 / 1.57e-3; the first part of the medium is then skipped.
Our walk uses 1e-5. `offset_check.py`, first-order light of the yellow pixels: 1,094 / 565 / 44.3 at 1e-5, 1,090 / 544 /
41.2 at 1e-4, 1,088 / 531 / 38.8 at 2e-4. The reference is therefore too dark on the yellow parts in green and blue by
an amount of the size seen; red hardly changes.

**The walk loses nothing.** `walk_loss.py`, 323,594 camera entries: with albedo 1, 99.1 / 98.8 / 98.4 % leave, 0.012 % are
lost at the boundary, none remain after 512 collisions; the rest is absorbed by the opaque parts inside.

**Red, and every channel from order 3 on: the states.** `path_orders.py` traces the camera image order by order with
the same walks and without states (32 samples; sums over pixels, R / G / B; its standard error in parentheses for red):

| pixels | order | paths | state image |
| --- | --- | --- | --- |
| all | 1 | 1,805 / 1,130 / 388 (9) | 1,786 / 1,128 / 388 |
| all | 2 | 846 / 339 / 36.6 (32) | 860 / 325 / 36.1 |
| all | 3 | 415 / 93.4 / 3.4 (20) | 390 / 80.8 / 1.9 |
| all | 4 and up | 765 / 55.2 / 0.7 (70) | 525 / 46.1 / 0.4 |
| sand | 3 | 31.9 / 11.7 / 1.8 (2.2) | 22.1 / 6.2 / 0.7 |
| sand | 4 and up | 36.6 / 4.8 / 0.3 (4.3) | 25.2 / 3.2 / 0.1 |

Orders 1 and 2 do not read a state and agree. Order 3 is the first that does. The light-traced states of the same
patches are low on the sand as well (27.6 / 7.1 / 1.1), so the composition's operators are not the only cause. A
patch of 0.2 joins all surfaces of one direction class in its cell, seen and hidden ones; whether this resolution is the
cause is tested by `resolution_check.py` (running).

**The light-traced control cannot carry a verdict as it is.** One pixel holds 14 % and 100 pixels hold 61 % of its red
light of orders 4 and up at 2 launches. The protocol needs more launches for it, or the path orders as the reference.

### 3.6 Medium kernel with 67 M walks (development)

`kernel` on vislab70: 67,108,864 walks, 814 s, 4,150,800 entries. `response_check.py`, yellow parts: direction 0.143,
position 0.070, flux 1.006 / 0.998 / 0.987 (8 M walks: 0.154, 0.075). With the noise of the physical run (0.187, 0.078
between two of them) taken out in quadrature the error is about 0.055 in direction and 0.043 in position (8 M walks:
0.08 and 0.05). The glass rows are unchanged. All 12 tests of `test_coflo_mesh_domain` pass on vislab70, the revised node
kernel test and the thinning test among them.

### 3.7 Path orders with 288 samples, and with Mitsuba's ray offset (development)

`path_orders.py`, seeds 1 and 2 together (32 + 256 samples; sums over pixels, R / G / B, standard error for red):

| pixels | order | paths | state image |
| --- | --- | --- | --- |
| all | 1 | 1,794 / 1,130 / 386 (3) | 1,786 / 1,128 / 388 |
| all | 2 | 835 / 335 / 36.9 (9) | 860 / 325 / 36.1 |
| all | 3 | 426 / 94.7 / 3.5 (7) | 390 / 80.8 / 1.9 |
| all | 4 and up | 686 / 58.2 / 0.6 (15) | 525 / 46.1 / 0.4 |
| sand | 3 | 34.8 / 11.5 / 1.8 (1.6) | 22.1 / 6.2 / 0.7 |
| sand | 4 and up | 33.3 / 4.6 / 0.3 (1.5) | 25.2 / 3.2 / 0.1 |

The loss of the state image from order 3 on, seen at 32 samples in 3.5, stands at 288.

With Mitsuba's step off the medium boundary (1.27e-4 instead of 1e-5; 256 samples, seed 3) the total is 3,636 / 1,562 /
423 (standard error 18 / 2.7 / 0.8), at our step 3,741 / 1,618 / 427, and the volpath reference has 3,733 / 1,557 / 421.
Green goes from +4.0 % to +0.4 % of the reference, blue from +1.5 % to +0.5 %; this supports 3.5's reading that the
reference is too dark there. Red falls by 2.8 %, away from the reference; it is not explained (the red noise of the
reference was not estimated here).

### 3.8 The build of records 1 to 3 hung for 45 minutes (operation)

`c_paths_s2` ran on the same card as the record build and took the memory the build needed. Dr.Jit 0.4.6 does not
report this: its allocator waits in a spin lock (GPU at 0 %, one core at 100 %). The build was killed by hand and
restarted alone at 19:45:36 (server clock) with a time limit and retries: 1,761 s for the three records. The finished
record 0 and the validation record were kept. The error was mine: the same hang had occurred before on another server.
Since then nothing runs beside a step that needs more than half of the card.

### 3.9 Full training, dev.json: collapse at step 2,964 (development)

20,000 steps on four records (floor 0.5, lr 1e-3, clip 10), 2,814 s. The generator's output is zero from step 4,000's
validation on:

| step | validation loss | surface flux ratio | boundary flux ratio | surface bin L2 |
| --- | --- | --- | --- | --- |
| 2,000 (selected) | 78.71 | 0.51 / 0.47 / 0.27 | 0.57 / 0.58 / 0.45 | 0.862 |
| 4,000 | 78.87 | 6e-7 / 2e-7 / 1e-11 | 3e-8 / 1e-8 / 9e-12 | 1.000 |
| 20,000 | 78.87 | 4e-21 / 8e-30 / 0 | 2e-22 / 5e-31 / 0 | 1.000 |

The step history: the median gradient norm is 0.2 to 0.27 from step 500 on, and no step from 300 to 2,850 exceeds 2.4.
Then, at ordinary losses (56 to 122): 174 at step 2,933, 15 at 2,950, 11 at 2,953, 6 at 2,960, **9,890 at 2,964**, 314 at 2,965,
1,160 at 2,967; below 1e-3 for the first time at step 2,977, and near 1e-6 from step 3,200.

- This is the death without a loss spike of BMW27 (WL140 5.19), at floor 0.5. The floor removes the start's collapse, not
  this one. The 3,000-step probe of 3.4 ended before it, on other records in another order; it could not show it.
- The clip threshold of 10 is about 40 times the ordinary norm.
- The live generator lowers the loss by 0.2 of 78.9 (0.25 %): almost all of the loss is the noise of the targets' nodes.
- The learned state of the selected (step 2,000) generator was not built; I stopped the step.

Two variants run next on the same records, seed and step count: `dev_a.json` (lr 3e-4, clip 1) and `dev_b.json` (lr
1e-3, clip 1). WL114B had no death in 12 runs at lr 3e-4. Both are training settings; Eq. 20, its floor and the generator's
structure stay as they are.

### 3.10 Order 3 against the patch size, grid partition (development)

`resolution_check.py`: order 3 of the image read from light-traced states (16 launches, two halves) over the path-traced
order 3 (R / G / B, mean of the halves):

| patch size | patches | all pixels | sand |
| --- | --- | --- | --- |
| 0.8 | 288 | 0.85 / 0.74 / 0.55 | 0.67 / 0.55 / 0.45 |
| 0.4 | 914 | 0.87 / 0.78 / 0.60 | 0.66 / 0.55 / 0.48 |
| 0.2 | 3,093 | 0.94 / 0.82 / 0.66 | 0.73 / 0.61 / 0.57 |
| 0.15 | 4,806 | 0.90 / 0.88 / 0.70 | 0.68 / 0.63 / 0.59 |

The states come nearer to the paths with smaller patches, slowly, and far from them on the sand. Hypothesis, not tested
yet: a grid patch joins faces that are hidden between touching parts with faces that are seen, so the flux of the seen
ones is spread over the area of both. `near_surface_check.py` tests it with one set of deposits read at patch sizes down
to 0.025.

### 3.11 End of the two training variants (development)

Both ran 20,000 steps (6,270 s each, side by side on the 3090) without a collapse. Last validation:

| variant | surface flux ratio | surface bin L2 | boundary flux ratio | boundary bin L2 | largest gradient norm after step 500 |
| --- | --- | --- | --- | --- | --- |
| a: lr 3e-4, clip 1 | 0.94 / 0.97 / 0.94 | 0.6910 | 1.01 / 1.01 / 0.98 | 0.3595 | 1.5 |
| b: lr 1e-3, clip 1 | 0.97 / 1.00 / 1.01 | 0.6898 | 1.02 / 1.02 / 1.00 | 0.3433 | 1.6 |
| noise of the records | — | 0.705 | — | 0.341 | — |

One run per variant. Logged norms are every 100th step, so a single larger step could be missing. Variant b is used for the
next training on this scene. No image was made from either generator.

### 3.12 Order 3 against the patch size down to 0.025, grid partition (development)

`near_surface_check.py`: the same second-order deposits (16 launches of 1 M packets, two halves) read with one number per
patch, over the path-traced order 3 (576 spp), mean of the halves (R / G / B):

| patch size | patches | all pixels | sand | black |
| --- | --- | --- | --- | --- |
| 0.2 | 3,093 | 0.91 / 0.78 / 0.43 | 0.55 / 0.44 / 0.30 | 0.54 / 0.49 / 0.50 |
| 0.1 | 9,421 | 0.89 / 0.81 / 0.47 | 0.58 / 0.48 / 0.34 | 0.49 / 0.54 / 0.55 |
| 0.05 | 32,643 | 0.93 / 0.91 / 0.74 | 0.77 / 0.78 / 0.73 | 0.58 / 0.65 / 0.71 |
| 0.025 | 122,342 | 0.98 / 0.93 / 0.81 | 0.87 / 0.82 / 0.78 | 0.63 / 0.74 / 0.78 |

The missing light comes back as the patches shrink, on the sand most of all, so the loss belongs to the patch and not to the
light tracing or the camera. The check does not say why a patch loses it: a small patch no longer joins separate faces, and it
also follows the true variation of the light over one face. Atlas arms that keep faces apart at an unchanged patch size
separate the two (4.3). One number per patch ignores the in-patch lattice and the directions; for deposits on the medium
and the glass it is an approximation.

## 4. The merged package and the atlas partition

Owner, 2026-12-24 evening: merge first, then continue on the atlas partition (WL141A; default of `Canonical_CoFLO` since
4340cfac, owner decision of the same day).

### 4.1 Merge

Branch `mesh_optical_domains`: my work was committed (b565d7b7) and `Canonical_CoFLO` a28ed136 merged into it. The branch
carries WL140 (a288a317, through ecro_lr3_adapter), which was not on `Canonical_CoFLO`. `Canonical_CoFLO` itself was not
touched; the uncommitted work of the WL145 session is not in the merge.

- Carrier files (`geometry/mesh.py`, `surfaces.py`, `atlas.py`, `lines.py`, `physical/mesh_scene.py`): the version of
  `Canonical_CoFLO` as it is.
- `transport/compose.py`, `scene_state.py`: both options, `layout=` (WL140) and `coupling=` (WL145); the two together are
  refused. `transport/field.py`: WL140's lattice classes and host storage, with the node masses of weighted charts (WL141)
  in `radiance`.
- Playground: the version of ecro_lr3_adapter with the atlas default of 4340cfac.
- `geometry/mesh_columns.py`: the column index now also covers atlas charts (`ColumnAtlas`). CPU check on a torus, a ball
  and two Lego parts, 5,000 to 20,000 points each: every patch equal, points within 1.2e-13, v within 6e-16.
- An atlas chart is not uniform in area along u. The draws of `medium_training.py` and of `ballistic_matrix` that are
  meant uniform in area now go through `field.area_uniform`.
- `experiments/coflo144`: a protocol names its partition (`"mesh"`); the development protocols so far say `grid`. Finished
  carriers are stored (`lego_run.carrier`), since an atlas of these meshes takes minutes.
- The scripts of WL140 and others that build a mesh scene without naming a partition get the atlas on this package. Their
  frozen runs used their own snapshots and are not affected; a repeat of them has to name `grid` (WL140's scripts do since 4.5).

Tests of the merged package. On vislab70 (`chain70f.sh`, folder `repo_atlas`), 21 files, 19 passed at once:

- `transport_b2e`: `test_ray_interface_conserves_flux` failed (1.9e-2 against 1e-5), with the same number on the code
  before the merge. Cause: the bound on the kept exit rays of 3.3; the test asked for exact flux from 65,536 rays thinned to
  1,024. Measured: without thinning the kept rays agree within 7e-8; with thinning to 1,024 the mean over 64 seeds is 0.0 / 0.05
  / 0.13 % (standard error 0.2 %) and single draws are off by up to 4 %. The test now runs at a bound that does not thin,
  with its tolerance unchanged; 7 of 7 pass. I had not run this file when I added the bound.
- `playground`: could not be imported, the folder is not in the server copy. Run locally: 17 of 17 pass.
- `readout`: its four tests are plain functions that `unittest` does not collect (0 tests run). Called directly on the
  CPU: 4 of 4 pass.

### 4.2 What the atlas does to the Lego parts at patch size 0.2 (CPU count)

| part | triangles | grid patches | atlas patches | of these packed | atlas, `min_fraction` 0.02 |
| --- | --- | --- | --- | --- | --- |
| black | 221,282 | 380 | 371 | 344 | 1,306 |
| black_open | 49,776 | 72 | 72 | 72 | — |
| brown | 19,802 | 90 | 104 | 90 | 243 |
| light_brown | 11,052 | 90 | 86 | 83 | — |
| glass_clear, glass_red | 18,512 | 30 | 30 | 30 | — |
| gray | 367,180 | 375 | 360 | 356 | 1,138 |
| gray_open | 388,824 | 306 | 295 | 289 | — |
| yellow_solid | 151,972 | 340 | 333 | 294 | 450 |
| sand | 147,690 | — | 473 | 270 | 948 |
| yellow | 1,623,664 | 422 | 571 | 470 | 2,601 |

A chart smaller than a quarter patch (`min_fraction` 0.25) is packed: the small charts of one grid cell and one normal
class become one patch. The faces of these parts are nearly all smaller than that at 0.2, so the default atlas joins the
same separate faces as the grid does, with about as many patches. Keeping them apart needs a smaller `min_fraction` or
smaller patches, and both raise the count: 2.0 to 3.5 times on black, brown, gray and sand. The states are dense (4.2 MB
per patch for the outgoing and incident state together) and took 18 GB at 3,093 patches; domain operators are not supported
on the per-patch lattices or host storage of WL140.

The atlas of the yellow part took 24 minutes on one local CPU process, for either setting.

### 4.3 State layouts with media and glass (implementation in `coflo/`)

Reason: keeping separate faces apart needs several times the 3,093 patches, and the dense states of those take 18 GB already.
WL140's layout spends few nodes on diffuse patches, but refused scenes with domain operators.

- `transport/field.py`: `FunctionalField.rows(patches)` (values, rows and lattice of the class that holds these patches) and
  `compact(patches)` (their rows alone, to draw from). The medium operators (`medium.py`, `medium_nodes.py`), the dielectric operator
  (`domain.py`) and the exit-ray bookkeeping of `compose.py` read and write through them, not through a dense array.
- `compose.py`: a layout with domains is accepted when the boundary patches of every domain are on the reference lattices
  (`StateLayout.from_groups(fixed=...)`, the rule WL140's protocol already states); otherwise it is refused, as are
  host-resident states with domains.
- `training/global_training.py`: `build_layout_record` takes the boundary target and the floor of `build_record`. Its target
  blocks are now stored in units of 64 mean nodes; WL140's runs stored them in the scene's units (WL140 5.17 lists what that
  costs) and are not changed. `portable()` saves a layout record without the carrier; loading it on another layout is refused.
- `lego_run.py`: a protocol's `"layout"` names the file with the layout rule (WL140's `protocol_retention.json`).

Check on a small scene (a box of diffuse walls, a glass ball, a scattering ball; 54 wall and 12 boundary patches; 2 launches
of 1 M packets), relative L2 of the flux per patch against the dense states:

| states | q | b_2 | b_3 |
| --- | --- | --- | --- |
| dense, built again with the same seed | 0 | 2e-5 to 8e-4 | 2.4e-3 to 3.5e-3 |
| layout with reference lattices everywhere | 0 | 2e-5 to 9e-4 | 2.0e-3 to 4.3e-3 |
| layout, walls at (2, 2) angular nodes | 0 | 5.8e-3 | 5.6e-3 |
| dense, another seed | 7.2e-3 | 6.5e-3 | 7.7e-3 |

The builds are not repeatable to the last digit on this device, dense or not. A first run had the walls' (2, 2) operator compiled with 256 samples per
node; the flux of b_2 on the two balls was then 0.5 to 0.7 % low, with two seeds. With 16,384 samples it is within 0.05 %, so
that was the compilation's noise. New tests: `tests/test_coflo_layout_domains.py` (5, all pass on vislab70).
Regression of the files this touches (12 test files: layout, boundary training, mesh domain, b2c, b2e, b2c atoms, b2, b1, scene state,
optical room, records, package) on the same machine: all pass.

### 4.4 Medium kernel on many patches (implementation), and the queued atlas runs

`fit_nodes` accumulated the exit positions in a table of every entry node times every exit node: 14,700 bytes times the square of the
number of patches, 2.6 GB for the 422 grid patches of the yellow part but 99 GB for the 2,601 patches of the atlas with separate faces. It now
keeps only the pairs that occur. On synthetic walks the kernel is the same as before (largest difference 5e-7 of the largest value, all other
tables equal); `test_node_kernel_follows_the_physical_medium` passes on vislab70.

`dev_e2.json`, `dev_e3.json`, `dev_e4.json`: atlas with `min_fraction` 0.02 at patch size 0.2, 0.3 and 0.4, WL140's layout rule, the training settings
of `dev_b.json`. `chain70i.sh` builds the physical state of the finest one that fits the card, then with it the kernel, the records, the training and one
learned state. Queued behind chains G and H. Development, no frozen protocol.

### 4.5 Merge for the landing on `Canonical_CoFLO`

Owner, 2026-12-25: the WL144 code lands together with WL140. Merged against cf3df9e2 (first-hit readout, link sources, stratified
spatial weights, rotation operators of WL145). Beyond the three textual conflicts the combination needed:

- The camera's list of dielectrics (this batch) also in `trace_first` and `lobe_half_angles`, which assumed one.
- `RotationOperator` in the state-layout path (`_apply_blocks`, `response_block`); `LayoutSpatial(stratified=)`.
- Refused, not silently wrong: a source state from a coupling object, or a `PersistentGenerator`, on a state layout.
- `experiments/coflo140/*.py` name `partition="grid"`, the partition WL140 ran on.

New tests: `test_rotation_operators_on_mixed_lattices`, `test_first_hit_camera_passes_the_glass_of_a_scene_with_domain_lists`.

Tests of this merge on vislab70 (`repo_land`, 25 files): 23 pass. `package` needed the older experiment folders, absent from the new server
folder; with them it passes. `layout_domains`: 5 of 6 pass; `test_reference_lattices_everywhere_equal_the_dense_states` failed by 1.080e-3 against
1.054e-3 on b_2. Its limit is three times the distance of two dense builds plus 1e-3, and that distance was 2e-5 in this run, 8e-4 in
others (4.3). Whether the merge adds anything is not decided by one pair: `layout_repeat.py` (4 + 4 builds) is queued as `chain70j.sh`. The test
is unchanged until then.

### 4.6 Separate faces and order 3 (development, chain G)

`near_surface_check.py` as in 3.12, one number per patch over path-traced order 3 (mean of the halves, R / G / B):

| partition | patches | all pixels | sand | black |
| --- | --- | --- | --- | --- |
| grid 0.2 | 3,093 | 0.91 / 0.78 / 0.43 | 0.55 / 0.44 / 0.30 | 0.54 / 0.49 / 0.50 |
| atlas 0.2 (default) | 3,395 | 0.92 / 0.79 / 0.46 | 0.63 / 0.47 / 0.34 | 0.56 / 0.52 / 0.54 |
| atlas 0.2, separate faces | 8,693 | 0.93 / 0.83 / 0.53 | 0.67 / 0.54 / 0.41 | 0.56 / 0.57 / 0.60 |
| atlas 0.3, separate faces | 3,457 | 0.87 / 0.75 / 0.47 | 0.65 / 0.53 / 0.37 | 0.51 / 0.57 / 0.54 |
| atlas 0.4, separate faces | 1,727 | 0.85 / 0.74 / 0.44 | 0.63 / 0.48 / 0.34 | 0.54 / 0.53 / 0.50 |
| atlas 0.1, separate faces | 37,454 | 0.95 / 0.86 / 0.62 | 0.72 / 0.59 / 0.49 | 0.60 / 0.67 / 0.70 |

Joined faces explain a part of the missing light and not the larger part: on the sand red goes from 0.55 to 0.67 at 0.2, and to 0.87 only with
grid patches of 0.025. The hypothesis of 3.10 is supported as one contribution.

### 4.7 The layout on the Lego scene, and the first state on separate faces (development, chains H and I)

Layout, grid 0.2, against the dense states of the same seeds: states in 188 s instead of 1,477 s, torch peak 7.0 instead of 17.8 GB. Image
flux of b_2 1.001 / 1.003 / 0.940 and of b_3 1.005 / 0.994 / 0.989 of the dense run's; 8 x 8 blocks differ by 11 % and 9 %. The two
runs do not share their random numbers after the first draw, and no second dense seed exists to say how much of this is noise.

Atlas 0.2 with separate faces (`dev_e2`, 8,693 patches, 2,645 of them on boundaries) fits the card: 20.2 GB, states 193 s. Physical
arm, half 0, image flux over the path orders (R / G / B):

| pixels | order 3, grid | order 3, separate faces | orders 4 and up, grid | orders 4 and up, separate faces |
| --- | --- | --- | --- | --- |
| all | 0.92 / 0.86 / 0.56 | 0.94 / 0.91 / 0.75 | 0.73 / 0.81 / 0.58 | 0.69 / 0.80 / 0.64 |
| sand | 0.66 / 0.53 / 0.41 | 0.86 / 0.74 / 0.63 | 0.73 / 0.67 / 0.44 | 0.77 / 0.73 / 0.48 |

Camera total against the reference (one half, 8 x 8 blocks, noise included): 0.107 grid, 0.115 separate faces; flux 0.953 / 1.016 / 1.012 and
0.948 / 1.019 / 1.014. Order 3 gains, the total image does not. The paths of orders 4 and up are too noisy to rank the two (their two
halves differ by 100 % in blocks).

Cost: the atlas carrier took 2 h 7 min to build (five builds side by side), the kernel 4,750 s (843 s on the grid), one training record 2,000 s, of
which 1,500 s are the form factors (4,096 rays a patch); on the grid a record took about 350 s. The time is not attributed further.

### 4.8 The trained Global generator on separate faces: training, memory, first rendered result (development, chains I to L)

**Repeat spread of the layout test (chain J, vislab70).** Four dense and four layout builds of the small scene of `tests/test_coflo_layout_domains.py`:
b_2 differs by 6e-4 to 1.3e-3 between two dense builds and by 4e-4 to 1.9e-3 between a dense and a layout build. The 1.080e-3 of 4.5 lies inside
the spread between dense builds; the merge is not needed to explain it. The test's limit was not changed.

**Training** (`dev_e2`: 8,693 patches, state layout, 4 records of 16 launches, floor 0.5, clip 1, 20,000 steps, 3,657 s, one seed). No collapse.
Validation record at the last step: flux 0.926 / 0.971 / 0.949, loss 85.7, relative L2 of the bins 0.79, which holds the noise of the record as well.

**Memory.** The learned state ran out of memory twice on the RTX 3090, and two changes of the package removed it:

- *Exit rays of the glass* (chain I). An atom gives an exit at every internal hit, and the rays were thinned only after the last chunk; about 126 M rays
  were held. `ExitRays.bound` thins to 4 x the budget whenever more than 8 x are held while rays are added. It keeps the mean and adds
  sampling noise (`test_exit_rays_bounded_while_they_are_added_keep_the_mean`).
- *Boundary rows of a state* (chain K, 4.47 GiB). `FunctionalField.compact` copied the rows of a domain. Consecutive rows are now read in place;
  the result is for reading only (`test_compact_rows_are_read_in_place_where_they_are_consecutive`).

With both, each half of the learned arm runs through: production states 1,440 s and 1,407 s, torch peak 18.41 GB.

**Image against the path-traced reference** (256 x 256, 12,632 pixels on the model, two halves of 32 camera samples a pixel, reference 2 x 2,048
samples; eps is the block metric of `stats_b.debiased` over the two halves, with its bootstrap standard error; `lego_run.py score`):

| camera image | eps | se | flux R / G / B |
| --- | --- | --- | --- |
| learned, production composition (trained Global generator) | 0.026 | 0.011 | 0.973 / 1.025 / 1.012 |
| learned local responses, explicit orders | 0.030 | 0.011 | 0.958 / 1.026 / 1.012 |
| physical control, explicit orders | 0.046 | 0.007 | 0.939 / 1.020 / 1.012 |
| control: light-traced states | 0.059 | 0.014 | 0.945 / 1.016 / 1.011 |
| camera part alone (EMIT + L1 + L2), no state | 0.251 | 0.015 | 0.699 / 0.934 / 1.005 |

| production composition by part | pixels | eps | se | flux R / G / B |
| --- | --- | --- | --- | --- |
| sand | 3,121 | 0.013 | 0.010 | 0.971 / 0.990 / 0.997 |
| yellow (medium) | 5,057 | 0.024 | 0.013 | 0.972 / 1.047 / 1.149 |
| yellow_solid | 348 | 0.069 | 0.010 | 0.946 / 1.029 / 0.966 |
| gray_open | 497 | 0.036 | 0.023 | 0.957 / 0.985 / 0.993 |
| glass_clear | 104 | 0.000 | 0.086 | 0.882 / 1.034 / 1.006 |

Observations.

1. The arms are not ranked by these numbers. The light-traced control, which holds no learned part, has the largest eps, with two launches of 2 M
   packets a state; the states' own noise is part of every row. Orders 3 and up alone, production against light-traced: eps 0.16, se 0.11.
2. The Global part is a small share of this image: orders 3 and up carry about 10 % of the image flux. An image error of 0.026 says little about
   the generator's own error.
3. The blue of the yellow medium is 14 to 15 % too bright in every arm, and 13.8 % too bright in the camera part alone. It comes from the camera's
   own paths or from the reference, not from a state and not from training. Not attributed.
4. The glass part cannot be judged: red / green / blue 1.01 / 1.20 / 1.22 in one half and 0.75 / 0.87 / 0.79 in the other.

Limits: development run, no frozen protocol, one scene pose, one view, one training seed; the second-hit camera order (`trace()`), not the first-hit order that
became the default in 41740cdb. Data: `results/coflo144/dev_e2` on vislab70, copy of the states' images and `lego_compare.png` in the same folder of the main checkout.

### 4.9 Wrong single-precision sums on the RTX 5080: cause (measurement, 2026-12-25)

Owner request: reproduce the loss of the single-precision scatter-add reported in worklog 147 (section 30, item 2). It is reproduced, and it is
the same fault as item 1 of section 2.4. **Correction to that item:** the doubling does not belong to Dr.Jit 0.4.6 on every card. Neither
RTX 3090 shows it.

**Cause.** `JitFlag.AtomicReduceLocal` of Dr.Jit is on by default. For float32 adds alone it calls a generated function, `reduce_add_f32`,
that adds up the lanes of a warp before the write to memory. In a kernel that traces rays this gives wrong sums on the local RTX 5080
(driver 610.88, Windows). The text of the function is the same on the RTX 3090 (driver 550.54.15, Linux), where every sum is right. Card, driver
and system are not separated, and which instruction behaves differently was not examined.

Sum divided by the exact sum, 2^20 lanes, Cornell box, RTX 5080 (`experiments/coflo144/scatter_reduce_probe.py`, 3 draws):

| lanes a cell | float32, switch on | float32, switch off | float64 and uint32, switch on |
| --- | --- | --- | --- |
| 4 | 2.000 | 1.000 | 1.000 |
| 16 | 2.000 | 1.000 | 1.000 |
| 256 | 1.50 | 1.000 | 1.000 |
| 65,536 | 0.08 to 0.09 | 1.000 | 1.000 |

Float32 is also exact with the switch on when the values are evaluated (`dr.eval`) before the scatter, so that the scatter runs in a kernel
without ray tracing. Evaluating only the output buffer does not help. The number of depths, a mask, the kind of loop and the length of the
kernel play no part.

**Mitsuba's film** has the same fault. Relative RMSE of one `mi.render` call on the RTX 5080 (256 x 256, path depth 6, reference 3,200 samples):

| samples in the call | box, switch on | box, switch off | gaussian, switch on | gaussian, switch off |
| --- | --- | --- | --- | --- |
| 1 | 1.263 | 1.263 | 0.855 | 0.812 |
| 16 | 0.320 | 0.320 | 0.464 | 0.195 |
| 32 | 0.207 | 0.207 | 0.456 | 0.135 |
| 64 | 0.365 | 0.157 | 0.342 | 0.098 |
| 1,024 | 0.515 | 0.045 | 0.225 | 0.026 |

With the switch off the numbers equal those of the RTX 3090. Up to 32 samples a call and with a box filter, colour and weight are both exactly
doubled and the image is right. This is the "Mitsuba 3.5.1 finding" of worklog 145A (section 12). Mitsuba's light tracer, whose film is not divided
by a weight, comes out 1.91 to 1.96 times too bright on the RTX 5080. With the switch off it equals the RTX 3090.

**Code of this repository.** `TransportCamera` adds in double precision or in torch. `coflo/rendering/film.py` evaluates its values first; run on the
RTX 5080 its pixels agree with sums taken in numpy within 1.6e-7. `image()` of `experiments/coflo145/first_hit_limits.py` does neither: on the RTX
5080 its images are exactly 2 times too bright, and equal within 3.3e-6 after division by the mean, so relative errors between them are unaffected.
Older experiment scripts that were run on the RTX 5080 were not examined one by one. No switch is set in the package. Raw outputs:
`results/coflo144/dev_scatter/`.

### 4.10 The rule of the layout test (2026-12-25)

**Failure.** On the candidate for the merge (36d7040d with the change of this worktree) 33 of 34 test files passed on vislab70.
`test_reference_lattices_everywhere_equal_the_dense_states` of `tests/test_coflo_layout_domains.py` failed on b_2: distance 1.797e-3 against a limit
of 1.256e-3. The same program had passed on d726a727; 36d7040d changes only comments in `coflo/` and `coflo_playground/` (compared by syntax tree).
It is the check that already failed once in 4.5.

**Cause: the rule.** The limit was 3 x the distance of one pair of dense builds + 1e-3, and that distance is itself a matter of chance: 5e-6 to
1.5e-3 over 20 pairs. The limit therefore lay anywhere between 1.0e-3 and 5.5e-3. `layout_repeat.py 5` applies the rule to every choice of three
builds, one process for each version of the code:

| third build | with the change of this worktree | without it |
| --- | --- | --- |
| a layout build | fails in 20 of 100 | fails in 2 of 100 |
| a dense build (no layout anywhere) | fails in 2 of 60 | fails in 0 of 60 |

The choices of one process share their builds, so 20 against 2 does not compare the two versions. `layout_bias.py 8` does, with 8 seeds each:

- *The change has no part in it.* `ExitRays.bound` was called 1,584 times in this scene and never thinned. The distance of b_2 between a dense and a
  layout build of one seed is 9.6e-4 on average with the change (3.6e-4 to 2.3e-3) and 1.05e-3 without it (3.5e-4 to 1.8e-3).
- *Noise, not an error of the layout.* The mean of the 8 differences is 4.2e-4 for b_2 and 1.6e-3 for b_3; noise alone gives 4.0e-4 and 1.25e-3.
  Without the change: 3.1e-4 and 1.4e-3 against 4.1e-4 and 1.3e-3. Total flux, layout minus dense: -1.6e-5 +- 1.6e-5 (b_2), -5.7e-5 +- 3.4e-5 (b_3).
  An error below about 4e-4 (b_2) or 1.5e-3 (b_3) of the patch flux would not have been seen.

**New rule**, chosen from these spreads and that of chain J (4.8), before the checks below. The scale is the distance to a build with another seed,
which is stable (6.3e-3 to 9.0e-3): b_2 below 0.5 and b_3 below 0.8 of it, and new, the total flux of both within 5e-4. The limit of b_2 is now 3.9e-3 to
4.0e-3, inside the range it had by chance; that of b_3 is 6.2e-3 to 7.3e-3 (before 6.2e-3 to 1.6e-2).

**Checks.** Nine repeats in three processes: all pass, largest values 1.74e-3 (b_2), 5.1e-3 (b_3), 1.8e-4 (total flux). A layout build whose wall
reflectance is wrong by 0.3 % or by 0.1 % is rejected: its total flux in b_2 is off by 5.4e-3 and 1.9e-3.

### 4.11 Defect of the Lego reference: the red lamp (2026-12-26, found in the work of 140A)

**What is wrong.** `glass_red` absorbs green and blue and lets red pass: its extinction for red is exactly 0. Mitsuba's `volpathmis`, which renders the reference R0 (`reference.py`), loses the light of such a channel; `volpath` returns NaN there.
On the lamp of the cab (some 30 pixels at 256 x 256) R0 has a red radiance of 0.045. With a thousandth of the largest extinction in that channel it has 0.221, and with the tint put on the interfaces in place of the volume as well.
The package does not read these volumes; its images were right and the reference was not.

**Repair.** `lego_scene.py` gives every channel at least a thousandth of the largest extinction, and `reference.py` switches `AtomicReduceLocal` off (4.9). New references with the seeds and samples of the old ones (2 x 2,048 a pixel):
`results/coflo140a/lego_reference/R0_h{0,1}.npz`. The old ones stay where they are (`results/coflo144/dev/`). 99 % of the pixels are equal bit by bit; red is brighter by 0.16 % over the image, nine tenths of it on the lamp.

**What it changes.** The scores of this worklog were taken against the old reference. The development images of `dev_e2` against both:

| | whole image, relative error | light R / G / B | red lamp, light R / G / B |
| --- | --- | --- | --- |
| learned boundaries, old reference | 0.0300 +- 0.0113 | 0.958 / 1.026 / 1.012 | 4.50 / 0.87 / 0.96 |
| learned boundaries, repaired | 0.0298 +- 0.0114 | 0.957 / 1.026 / 1.012 | 0.86 / 0.87 / 0.96 |
| physical boundaries, old reference | 0.0464 +- 0.0071 | 0.939 / 1.020 / 1.012 | 3.82 / 0.86 / 0.96 |
| physical boundaries, repaired | 0.0469 +- 0.0069 | 0.938 / 1.020 / 1.012 | 0.74 / 0.86 / 0.96 |

No statement of this worklog on the whole image changes. A statement on the red lamp alone would have been wrong.

### 4.12 Defect of the Lego reference: thin yellow layers over opaque parts, and the blue of the yellow parts (2026-12-26, found in the work of 140A)

**How it was seen.** In a picture of 512 x 512 the six holes in the end plate of the bucket are dark red in the reference and as bright as the plate in CoFLO, also in the light that the camera traces alone, without a state. At the bottom of a hole stands an
opaque yellow disc, 1.5e-4 under the surface of the yellow body: the parts were grown by 1e-4 before their union (2.2).

**Cause.** Mitsuba starts a ray (1 + max |p|) x 8.9e-5 off the surface that it leaves, here up to 1.8e-4. A path that leaves such a disc starts beyond the yellow layer, in the open, and `volpathmis` goes on as if it were in the medium, which takes the green and the
blue. On all yellow parts the same offset skips the first part of the medium. 3.5 and 3.7 had read this from the package's own walk with other offsets; here Mitsuba itself is asked.

**Test.** The constant part of the offset shrinks against a larger scene. `lego_scene.build(enlarge=100)` has all lengths times 100 and the extinctions divided by 100: the same picture, but the offset on the yellow parts is 4.1e-5 of the scene and no longer 1.29e-4 (means).
`volpathmis`, scalar variant on the CPU, 256 x 256, two runs of 512 samples each:

| light of a CoFLO picture (140A, Lego, half 0) over Mitsuba's, R / G / B | whole image | yellow parts |
| --- | --- | --- |
| scene at its own size, offset 1.29e-4 | 0.978 / 1.027 / 1.012 | 0.979 / 1.054 / 1.138 |
| 100 times as large, 4.1e-5 | 0.974 / 1.002 / 1.002 | 0.975 / 1.010 / 1.043 |
| on the line through these two, offset 0 | 0.972 / 0.991 / 0.998 | 0.973 / 0.991 / 1.004 |
| on the parabola with a third size (one half, 2.18e-4), offset 0 | 0.969 / 0.990 / 0.997 | 0.971 / 0.989 / 0.998 |

In the holes (36 pixels), red / green: 0.136 / 0.015 at its own size, 0.516 / 0.126 at 100 times, 0.501 / 0.131 at 10,000 times; CoFLO 0.430 / 0.114.

**Observation 3 of 4.8 has its cause.** The blue of the yellow parts was not 14 to 15 % too bright in CoFLO; it was that much too dark in the reference.

**Repair.** `reference.py` renders the scene 100 times as large (`--enlarge`, 100 by default). New references with the seeds and samples of the old ones: `results/coflo140a/lego_reference_x100/` (`R0_h{0,1}.npz`, 256 x 256, 2 x 2,048 samples; `total_512_h{0,1}.npz`, 512 x 512,
2 x 1,024). The old ones stay where they are. What is left of the offset still costs the new reference, by the line above, about 1 % of the green and 0.5 % of the blue of the whole image, 2 % and 4 % on the yellow parts.

**What it changes.** The pictures of 4.8 against both references, relative error of 8 x 8 blocks of the sum of the channels:

| | old reference | rendered 100 times as large |
| --- | --- | --- |
| production composition, learned boundaries | 0.0256 +- 0.0113, light 0.973 / 1.025 / 1.012 | 0.0338 +- 0.0108, light 0.968 / 0.998 / 1.003 |
| physical control, explicit orders | 0.0464 +- 0.0071, light 0.939 / 1.020 / 1.012 | 0.0588 +- 0.0070, light 0.934 / 0.994 / 1.003 |

The errors grow: too little red in the picture and too little green in the reference had cancelled in the sum. Green and blue are now right, and 3 % of the red are missing in the production composition, 7 % in the control; 3.5 and 3.7 place that in the states from
the third event on. The control is above the tolerance of 5 % against the new reference, and was below it against the old one.

**Raw data removed on 2026-12-30** (as in worklog 140A, last note). On LabServer69 `~/rest_coflo144`: the carriers and the records of `dev_e2`. On vislab70 `/ssd/nd/rest_coflo144`: the carriers and `dev/records`, so the links `dev_a/records` and `dev_b/records` lead nowhere. The records of `dev_e2` (train 0 to 3, validation) are left on vislab70 alone. Lists of the files: `results/cleanup_20261230/*.tsv` on the owner's PC (untracked).
