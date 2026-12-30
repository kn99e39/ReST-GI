# 140A — Training of the Global generator on the mesh scenes (LR3, BMW27, Spaceship, Lego)

Provisional number (the owner decides the classification; my reading: a follow-up of WL140, whose three scenes ended without a working Global state).
Sections 1 to 6 are the development; section 7 is the frozen protocol, its amendments and its results. Nothing is adopted.

## Summary

State of 2026-12-26. The confirmatory runs ended at 21:45 of the server's clock (7.6).

**Verdicts of the protocol.** V2 to V8 are supported: the full procedure learns all four scenes, with both seeds. V6 and V7 are not judged on BMW27 (too few pixels carry the light). **V1 is not supported**: with the original loss the light goes out early on
LR3, BMW27 and Spaceship, but on LR3 and Spaceship part of it is back at step 1,000, where the protocol asked for less than 10 % (38 % and 56 %). Followed to 6,000 steps (Amendment 1, 7.7), LR3 recovers and is learned with the original loss too (patch error 0.070 against 0.065); BMW27 and Spaceship are not (0.98 and 0.99 against 0.45 and 0.41).

| patch error, two seeds | full procedure | corrected loss, 48 patches a step | without learning | bound of V3 |
| --- | --- | --- | --- | --- |
| LR3 | 0.011, 0.011 | 0.065 | 0.047 | 0.04 |
| BMW27 (without the 2 brightest patches) | 0.039, 0.036 (0.040, 0.039) | 0.448 (0.467) | 0.347 (0.380) | 0.10 |
| Spaceship, surfaces (without the 2 brightest patches) | 0.013, 0.006 (0.050, 0.047) | 0.413 (0.697) | 0.948 (0.543) | 0.20 |
| Spaceship, glass canopy (without the 4 brightest patches) | 0.033, 0.041 (0.026, 0.030) | 0.217 (0.249) | not applicable | 0.10 |
| Lego, surfaces | 0.063, 0.065 | 0.129 (20,000 steps, WL144's settings) | not applicable | 0.14 |
| Lego, medium and glass | 0.020, 0.020 | 0.077 (the same) | not applicable | 0.05 |

**What stopped the trainings.** Four properties of the procedure, none of them of a scene. Each was changed by itself and measured:

| | what it did | change | section |
| --- | --- | --- | --- |
| 1 | the loss divides the error of a patch by its target, so the cheapest way down is to turn all light off | divide by the prediction, held fixed (WL118C's PRD) | 2 |
| 2 | a step compared 48 patches of up to 17,797, and neighbouring patches looked alike to the generator | compare the light of all patches in every step; read the position in ten octaves | 5.4 |
| 3 | the 16 modes of a patch start equal and stay equal, so the light lay evenly over every patch | modes that start as places of the patch, a comparison per place, and what each place sees as an input | 5.5 |
| 4 | a dark patch counted as much as a bright one: on BMW27 6 % of the patches carry 80 % of the light and had 6 % of the loss | a patch counts by its light | 5.6 |

**What the development had** (one training a scene, the same settings everywhere; errors free of the noise of the traced light):

| | error of the light per patch | without learning | where on a patch the light lies: 0 = as traced, 1 = no knowledge | before: Eq. 20 as in WL140 and WL144 |
| --- | --- | --- | --- | --- |
| LR3 | 0.018 | 0.047 | 0.43 | no light |
| BMW27 | 0.038 | 0.350 | 0.36 | no light |
| Spaceship with its glass canopy: surfaces / glass | 0.016, without the two patches that hold 91 % of the squared light 0.061 / not above the noise | 0.949, 0.538 / not applicable | 0.07, without the two 0.37 / 0.36 | no light (without the canopy) |
| Lego, surfaces / medium and glass | 0.064 / 0.020 | not applicable | 0.61 / 0.48 | 0.173 / 0.085, light 5 % low |

**Spaceship has its cockpit back.** The glass canopy takes part in the transport, in the states, in the training and in the picture (5.10); before, it was left out and black. **The gloss on BMW27's bonnet** was lost by the camera's estimate of the direct light, not by the
generator; repaired for every surface with a coat (5.11).

**What this does not show.** One geometry and one lighting per scene: that the weights serve an edited scene is not tested (8). Development measurements of 2026-12-28 (10): in LR3 the trained generator follows moved furniture (picture 1.5 to 2.2 % off, 1.6 at rest); in BMW27 it fails on the moved car after 1 % of its length (patch error 4 -> 61 and 135 %), because of the ten octaves of the position, which also make the factors of moved patches invalid. In the pictures of BMW27 and Spaceship the learned part is a small share of the light, so their total images are right without it as well.

## 0. Start record

| | |
| --- | --- |
| Order (owner, 2026-12-25 about 17:50, verbatim) | "넌 지금까지 확인 된 붕괴 원인들을 기반으로 우리가 확보한 Scene들에 대한 학습을 가능하게 하는 것에 집중하도록 해." |
| Meaning taken | Make the training of the Global generator work on the scenes at hand. "Works" is read as: the generator gives the light of the scene, not only that it survives. The WL144 main experiment is postponed. |
| Orders of 2026-12-26 (verbatim) | "학습이 끝난 결과물은 로컬로 가져와서 렌더링 해줄래? 결과가 어떻게 나왔는지 내 눈으로 보고 싶어서 말이야"; about 05:05: "될 수 있으면 Spaceship에 glass 렌더 가능하게 만들어서 학습시켜봐. 난 저 부분을 그냥 검은색으로 넘기려고 저 Scene을 가져온게 아니야." |
| Code | worktree `ReST-GI_wt144`, branch `mesh_optical_domains`: all development runs and pictures of section 5 at e74cdddf (WL146D) plus the uncommitted changes listed in section 6; since 2026-12-26 08:36 the same changes on 4c1a0cc1 (results of WL149A), since 09:13 on 20523cd6 (WL148B), since 11:18 on 5ff5e564 (WL149B), see section 6 |
| Machine | LabServer69, RTX 3090 (named by the owner); development data in `~/rest_coflo140/dev/gen` and `~/rest_coflo140/dev/bmw_collapse` |
| Pictures of finished trainings | the owner's RTX 5080 (second order); page `evaluation/140A/local_render/index.html` of the main checkout |
| Not touched | the frozen WL140 snapshots, checkpoints and results; the mesh carrier, the atlas, the assembled readout (`coflo/transport/readout.py`) and `persistent_generator.py` (another session's files) |

Terms. `b_n`: light leaving the surfaces after event n. `E1 = C S s`: the incident Single-flight state. The generator predicts the incident Global state E;
its training target is `Yg = b_3 + ... + b_14 = S E` from light tracing (depth 16). **Patch error**: relative L2 over the patches of the flux of Yg, computed
from two independently traced halves, `sqrt(sum (x - y_a)(x - y_b) / sum y_a y_b)`, so the noise of the reference does not enter. **Control**: the same
transport with the compiled responses and no learning.

## 1. Where the work starts

WL140 trained `GlobalGenerator` on LR3, BMW27 and Spaceship; all three trainings collapsed to zero light (140, 5.12, 5.19, 5.23). Known before this work
(140, 5.17, 5.18, 5.26, 5.27):

- the untrained output is about equal on all patches, so dark patches dominate the start;
- the loss is flat toward zero light and zero is absorbing;
- floor 0.5 with gradient clip 1 avoids the collapse. LR3 is then learned (patch error 0.071 after 6,000 steps); BMW27 is not (the brightest 5 % of the
  patches, 78 % of the light, stay at 0.24 to 0.43 of their target).

These are conditions and symptoms. Section 2 gives the property of the loss they come from.

**Prior work in this repository.** The change of section 2 is not new here. WL118C (scalar ECRO, BMW27) attributed that collapse to the same denominator, from the side
of the target's noise, and froze the detached prediction in its place as the candidate PRD. PRD removed the collapse on 3 of 3 seeds and did not learn BMW27 (relative
L1 1.23 to 1.38 on held-out items, worse than zero output); its gate failed and nothing was adopted. WL118L then found variants of BMW27 where Eq. 20 rates an unbiased
prediction right (best scale near 1) and the training goes dark all the same, and left the reason open. What this batch adds: the part of the pull that comes from
the errors of the prediction itself and needs no noise (2.1), one-change tests on CoFLO's generators (2.2 to 2.4), and whether the training then *learns*. The first of
these would explain WL118L's open point; that is a reading, no scalar ECRO training was repeated here.

## 2. The loss itself prefers no light

### 2.1 Derivation

Eq. 20 divides the error of a patch by the patch's mean *target* (plus a floor). Take predictions that are off by a factor r on each patch, r different from patch to
patch, and ask for the best common brightness c of the whole prediction. For patches above the floor the loss is `E[(c r - 1)^2]`, smallest at `c = E[r] / E[r^2]`. For
log-normal r with median 1 and variance v of log r:

| the error is divided by | loss of a patch | stationary common brightness (errors of the prediction, variance v) | where a patch settles, over the mean of its targets (noise of the target, variance w) |
| --- | --- | --- | --- |
| the mean target (Eq. 20) | (x - y)^2 / y^2 | exp(-3 v / 2) | exp(-2 w) |
| the mean prediction, held fixed (PRD of WL118C) | (x - y)^2 / x^2 | exp(+v / 2) | 1 |
| both, held fixed: x (x + y) / 2 | 2 (x - y)^2 / (x (x + y)) | 1 | exp(-w / 2) |

Under Eq. 20 a patch that is too bright costs without bound and one that is too dark costs at most 1. While the errors still spread over orders of magnitude, the
loss is therefore lowered fastest by turning the whole scene down; close to zero the gradient by brightness vanishes too, and the training does not come back.
The known conditions fit: a larger floor takes the dark patches, where the spread is largest, out of the sum; a small clip slows the walk to zero.

The same property makes Eq. 20 unfit to *select* a checkpoint. On BMW27 (atlas patches, floor 0.5) a generator without any light scores 0.67, the compiled
responses, which carry the right light, 5.2 with 2 x 2 cells and 2.9 with 4 x 4 cells.

Without noise the three forms agree where the prediction equals the target: they weight the way there, not the solution. The last column is the second
property: the targets are light-traced, and a weight that contains the target follows its noise, so a target that is too bright by chance counts less and the
patch settles below the mean of its targets. The first effect ends when the errors of the prediction have come together; this one stays to the end of the
training. Only the prediction in the denominator is free of it, because its gradient is linear in the target.

### 2.2 Test on the canonical generator, LR3

`GlobalGenerator`, LR3 on the grid patches of WL140, the setting that collapsed (floor 0.05, clip 10, lr 1e-3), one fixed record of 4 launches, seed 1404000, the same weights and patch
draws; only the normaliser differs. 1,500 steps.

| normaliser | predicted / target flux of the batch at step 100 / 700 / 800 / 1,450 | flux of the whole scene at the end, R / G / B | patch error |
| --- | --- | --- | --- |
| target (Eq. 20) | 0.001 / 0.012 / 1e-7 / 1e-10 | 5e-10 / 2e-12 / 2e-12 | 1.000 |
| prediction | 1.11 / 0.95 / 1.23 / 0.91 | 0.991 / 1.024 / 1.005 | 0.135 |

One seed and one scene; the pair differs in nothing else.

### 2.3 Test on the canonical generator, BMW27

The setting of WL140's frozen training (grid patches, floor 0.05, clip 10, lr 1e-3, 4 launches a record, a fresh record every 363 steps), the same weights,
records and patch draws; only the normaliser differs. Predicted over target flux, summed over the batches of a range of steps, and the largest gradient norm in it:

| steps | target (Eq. 20) | prediction |
| --- | --- | --- |
| 0 to 20 | 1.06, 2.4e3 | 1.06, 1.6 |
| 20 to 50 | 0.75, 2.6e3 | 0.77, 2.8 |
| 50 to 100 | 0.18, 1.8e3 | 0.55, 14 |
| 100 to 200 | 0.0015, 0.41 | 1.16, 15 |
| 200 to 300 | 0.0038, 0.23 | 1.9, 12 |
| 300 to 400 | 0.0051, 0.21 | 1.10, 8.9 |
| 400 to 500 | 0.0082, 1.1 | 1.19, 12 |

The gradients of thousands that WL140's collapses began with do not occur with the prediction in the denominator. The batches hold 48 of 17,400 patches whose light spans
orders of magnitude, so single ratios scatter. The second run was stopped at step 510 to free the device; how well it learns is the subject of section 5.

### 2.4 Which of the two other forms

Relation generator of section 3 (light alone, start E1, cells 4 x 4, floor 0.5, clip 1, lr 3e-3, seed 0) on BMW27, atlas patches, 400 steps, stored light-traced halves:

| normaliser | patch error after 100 / 200 / 300 / 400 steps | flux R / G / B at the end |
| --- | --- | --- |
| target (cells 2 x 2) | dead at step 20 to 40 | 0 |
| prediction | 0.565 / 0.338 / 0.348 / 0.351 | 0.951 / 0.941 / 0.928 |
| symmetric | 0.523 / 0.458 / 0.423 / 0.416 | 0.814 / 0.814 / 0.791 |

The symmetric form stays dark, as the last column of 2.1 says for targets with this much noise (the squared relative error of one half's target against the other's
is 1.0 per direction bin here). **Used from here on: the prediction.**

### 2.5 Which checkpoint is kept

Neither form of the loss is fit to select. Eq. 20 prefers dark generators (2.1). The form with the prediction, on targets with noise of relative variance s^2, is smallest
at a brightness of 1 + s^2, so the lowest validation loss can belong to a generator that is too bright. The drivers therefore select by `patch_l2`, the relative L2 of
the flux per patch against a fixed validation record: its noise adds the same amount to every candidate.
Lego selects by the flux per direction bin (`bin_l2`). In both, the number is that of the surfaces: the patches of glass and medium, where E itself is compared, do not take part in the choice.

## 3. A generator that carries the light between patch cells

A candidate beside `GlobalGenerator`, which stays as it is (`coflo/transport/relation_generator.py`, `cell_relation.py`, `cell_response.py`).

### 3.1 Why

`GlobalGenerator` hands the light of the whole scene to its receivers through one common latent vector, 24 numbers per colour channel; the geometry between the
patches enters the features only. With floor 0.5 and clip 1 it stays alive on BMW27 and learns the average, not the bright patches (140, 5.27). In the
candidate the light itself moves between the patches over a relation; what is learned is what a surface does with the light that arrives.

### 3.2 What it computes

- Every patch is cut into cells: k x k places times its 64 direction bins.
- **Exchange K** between cells, in flux per unit radiance, from the geometry alone: 4,096 rays per patch, each kept with its address at both ends. A ray from a to b says
  the same as one from b to a, so both count: `K[a, b] = (n_ab + n_ba) / (r_a + r_b)`. K is symmetric and does not contain any material or light.
- **Transport**: `b_(n+1) = R' K (b_n / m)`, with m the exposed measure of a cell, repeated up to the path length of the state. E is what the same rays carry to
  their ends, deposited on the incident lattice of the patch there at full resolution.
- **Learned response** `R'[o, i] = a'(i) softmax_o(log s[o, i] + n(o, i))`: two small networks (11,206 numbers in all) read the response descriptors of a material and
  the two directions, no position, no patch, no light.
  - `prior="descriptor"`: the response is learned from the light alone; untrained, every surface is the same grey diffuse material.
  - `prior="compiled"`: a bounded correction of the compiled response; untrained it is the control.
- **Start** (`start=`): from the source state s, or from E1, which the composition has at full resolution before it calls the generator.

By construction the output is linear in the light, not negative, and no material returns more light than it receives.

### 3.3 Errors of the relation found by one-step tests, and their repair

Each step (e_2 from q, b_2 from e_2, ...) was compared with the traced state of the same order, so an error shows where it arises.

| found | repair |
| --- | --- |
| Light was multiplied up to 152 x on tiny patches: one lucky ray of a large neighbour decided their exchange | exchange counted from both ends (3.2) |
| Patches under a picture that touches the wall (gap 0 mm) received light | a ray is dark when a packet sent back along it does not arrive where it started; a place whose rays are all dark is hidden; radiance is flux over the *exposed* part |
| Addresses of the rays in the wrong frame, mirrored azimuth, too few directions, noise of the relation reused in every order | tested as causes of the remaining error and refuted (direction parts 2 and 4 per bin change the patch error by less than 0.01; the reused noise is below 1 % of the flux at 4,096 rays) |

## 4. Patches that hold several layers

With the relation right on LR3 (control 0.049), BMW27 and Spaceship still gave 0.82 and 0.70. Cause: the grid partition that WL140's scenes are fixed to. There
a patch is (class of the normal, grid cell); on a model with layers close behind each other one patch then holds several of them, interleaved in its (u, v). Light that
the visible layer receives leaves from the hidden ones too, and a cavity such as a headlight reflector keeps it.

| grid patches | with over a tenth of their area in several layers | share of the area | share of the control's squared error on them |
| --- | --- | --- | --- |
| LR3, 6,734 | 102 | 0.9 % | under 10 % |
| BMW27, 17,400 | 2,040 | 6.6 % | 84 to 86 % |
| Spaceship, 16,328 | 1,124 | 0.1 % | 70 to 77 % |

The atlas partition (default for meshes since 2026-12-24) makes connected parts patches. The same control on it, patch error (cells 4 x 4 unless named):

| scene | patches grid / atlas | grid, from s / b_2 | atlas, from s / E1 / b_2 | atlas, cells 8 x 8, from s / E1 / b_2 |
| --- | --- | --- | --- | --- |
| LR3 | 6,734 / 7,052 | 0.049 / 0.042 | 0.055 / 0.047 / 0.047 | 0.044 / 0.038 / 0.038 |
| BMW27 | 17,400 / 17,797 | 0.815 / 0.650 | 0.438 / 0.351 / 0.344 | 0.338 / 0.291 / 0.287 (four ray sets in turn) |
| Spaceship | 16,328 / 16,300 | 0.697 / 0.304 | 0.358 / 0.212 / below its noise | 0.194 / 0.205 / 0.064 |

The Spaceship numbers have a reference noise of 0.30 (8 launches a half) and are rough.

What is left on BMW27: one object, `lightsReflector__00` (148 patches of rough chrome, a cavity), holds 82 % of the squared error at 1.75 x its light (from s). Patches
of the atlas kind `packed` (small separate pieces side by side in one patch) carry 21 % of the light and 59 % of the squared error; without packing the scene would have
70,078 patches instead of 17,797.

## 5. Development results

One seed each, tuned on the scenes themselves: they set the protocol of section 7 and are not its evidence. All trainings here divide by the prediction and run
on the atlas patches.

### 5.1 The canonical generator, LR3

`GlobalGenerator`, floor 0.05, clip 10, lr 1e-3, 3,000 steps, a fresh record of 4 launches every 500 steps; the numbers are against one fixed validation record of 4
launches, whose noise is in them.

| step | light, predicted / traced, R / G / B | patch error | error of all state values |
| --- | --- | --- | --- |
| 500 | 1.245 / 1.064 / 1.027 | - | 0.425 |
| 1,000 | 1.096 / 0.954 / 0.942 | - | 0.304 |
| 1,500 | 0.975 / 1.073 / 1.012 | 0.126 | 0.287 |
| 2,000 | 1.036 / 1.095 / 1.026 | 0.114 | 0.281 |
| 2,500 | 1.003 / 1.022 / 1.003 | 0.093 | 0.275 |
| 3,000 | 1.027 / 1.024 / 1.018 | 0.094 | 0.275 |

The settings are those WL140's frozen training collapsed with. The run was stopped twice (step 500 to share the device, step 1,500 by its memory limit, see 5.7) and
went on from its checkpoints.

### 5.2 The relation generator

Light alone (`prior="descriptor"`), start E1, cells 4 x 4, floor 0.5, clip 1, lr 3e-3, 400 steps, stored light-traced halves; control: the compiled responses without learning.

| scene | patch error, trained / control | error per patch and direction cell, trained / control | light R / G / B, trained |
| --- | --- | --- | --- |
| LR3 | 0.068 / 0.047 | 0.071 / 0.048 | 0.989 / 0.983 / 0.981 |
| BMW27 | 0.351 / 0.351 | 0.457 / 0.393 | 0.951 / 0.941 / 0.928 |
| Spaceship | 0.243 / 0.212 | 0.334 / 0.288 | 0.966 / 0.961 / 0.959 |

From the light alone the generator comes as far as the compiled responses do, not further. Starting from the compiled responses on BMW27, training adds nothing either
(0.351 before, 0.325 after 100 steps, 0.340 after 400; per direction cell 0.393, 0.393, 0.406). What is left there is the error of the relation between cells, not of the
responses: the headlight reflectors have 0.39, the other materials with much light 0.07 to 0.13.

### 5.3 Lego: medium and glass on meshes

`GlobalGenerator` on the Lego scene of WL144 (yellow bricks with subsurface scattering, clear and red glass, diffuse bricks; atlas patches; learned boundaries) with WL144's
stored records (four of 16 launches), seed and settings (floor 0.5, clip 1, 20,000 steps). Only the normaliser differs from the run of WL144. Light, predicted / traced, against the same validation record; error per
patch and direction with the noise of that record in it:

| step | Eq. 20: light R / G / B, error (surfaces) | Eq. 20: light, error (medium and glass) | prediction: light, error (surfaces) | prediction: light, error (medium and glass) |
| --- | --- | --- | --- | --- |
| 1,000 | 0.55 / 0.37 / 0.08, 0.914 | 0.35 / 0.32 / 0.33, 0.857 | 1.14 / 0.98 / 0.81, 0.846 | 0.93 / 0.94 / 0.92, 0.578 |
| 2,000 | 0.75 / 0.36 / 0.09, 0.879 | 0.50 / 0.40 / 0.32, 0.717 | 0.88 / 0.98 / 1.13, 0.830 | 0.69 / 0.87 / 1.08, 0.650 |
| 3,000 | 0.71 / 0.54 / 0.28, 0.862 | 0.93 / 0.74 / 0.50, 0.534 | 1.22 / 1.15 / 0.90, 0.843 | 1.35 / 1.54 / 0.99, 0.659 |
| 5,000 | 0.77 / 0.74 / 0.40, 0.837 | 0.77 / 0.80 / 0.60, 0.528 | 0.91 / 0.97 / 1.13, 0.808 | 1.05 / 0.96 / 1.11, 0.476 |
| 10,000 | 0.85 / 0.89 / 0.77, 0.799 | 0.95 / 0.95 / 0.86, 0.445 | 0.98 / 0.96 / 1.02, 0.791 | 0.95 / 0.90 / 0.92, 0.445 |
| 15,000 | 0.93 / 0.94 / 0.91, 0.791 | 0.97 / 0.96 / 0.88, 0.428 | 1.00 / 0.99 / 0.97, 0.787 | 1.02 / 1.00 / 0.94, 0.425 |
| 20,000 | 0.93 / 0.97 / 0.95, 0.789 | 0.95 / 0.98 / 0.95, 0.421 | 1.00 / 1.01 / 1.01, 0.786 | 1.00 / 1.01 / 1.03, 0.420 |

With floor 0.5 and clip 1 Eq. 20 does not go dark here, it starts dark (blue at 0.08 to 0.09 for 2,000 steps) and needs 10,000 to 15,000 steps to come back; at the end it is 3 to 7 % short of light,
on the side the last column of 2.1 gives. With the prediction in the denominator the light is right from the start and exact at the end; the errors per direction are lower by the same step until about step 10,000
and equal after that. Most of what is left in them is the noise of the validation record.

Noise-free, from two records of independent packets (as in 5.5), with the full procedure of 5.8 beside them. Surfaces are 6,048 patches, medium and glass 2,645; on those the generator gives E itself.

| Lego, relative L2 | steps, time | surfaces: flux per patch | per place | per bin | inside the bins (even light 0.267) | medium and glass: flux per patch | per place | per bin | inside the bins (even light 0.474) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Eq. 20 (WL144) | 20,000 | 0.173 ± 0.015 | 0.324 | 0.143 | 0.275 | 0.085 ± 0.006 | 0.440 | 0.178 | 0.478 |
| prediction, nothing else changed | 20,000 | 0.151 ± 0.011 | 0.289 | 0.109 | 0.253 | 0.079 ± 0.005 | 0.422 | 0.178 | 0.463 |
| full procedure (5.8) | 6,000, 15 min | **0.122 ± 0.016** | **0.218** | **0.067** | **0.177** | **0.054 ± 0.005** | **0.225** | **0.144** | **0.356** |

Light of the last row, predicted / traced: 0.995 / 0.993 / 0.996 on the surfaces, 0.993 / 0.992 / 0.988 on medium and glass; with Eq. 20 0.928 / 0.969 / 0.950 and 0.947 / 0.983 / 0.955. The full procedure is the first here that
learns something about the inside of the bins. By part, the patch error is lowest on the sand-coloured base (0.087) and the yellow medium (0.054), and highest on the black parts (0.35, 0.33), which hold little light.

### 5.4 BMW27, and a step that sees every patch

`GlobalGenerator` with the settings of 5.1 (floor 0.05, clip 10, lr 1e-3, 3,000 steps, a record of 4 launches every 500 steps), three trainings with the same records, patch draws and validation record.
Their initial weights differ: `scene_train.py` did not seed them until this batch found it (5.7), so the table compares single trainings and is not a one-change test in the strict sense; the protocol's pairs are.
Light, predicted / traced, R / G / B, and patch error; the noise of the validation record is in the error (0.089 by itself):

| step | 48 patches a step | the flux of every patch as well | that, and the position in 10 octaves |
| --- | --- | --- | --- |
| 500 | 0.62 / 0.42 / 0.43, 0.881 | 0.97 / 0.95 / 0.98, 0.664 | 0.89 / 0.90 / 0.93, 0.523 |
| 1,000 | 1.00 / 0.77 / 0.81, 0.743 | 1.06 / 1.01 / 1.03, 0.478 | 0.97 / 1.08 / 1.08, 0.449 |
| 1,500 | 1.36 / 0.99 / 0.98, 0.802 | 1.22 / 1.02 / 0.99, 0.476 | 0.97 / 0.94 / 0.96, 0.385 |
| 2,000 | 1.08 / 0.91 / 0.93, 0.658 | 0.94 / 0.99 / 0.98, 0.406 | 1.01 / 0.91 / 0.92, 0.327 |
| 2,500 | 0.99 / 0.98 / 1.01, 0.663 | 1.06 / 1.11 / 1.07, 0.423 | 1.04 / 1.06 / 1.06, 0.291 |
| 3,000 | 1.05 / 1.03 / 1.07, 0.628 | 1.02 / 1.03 / 1.02, 0.379 | 1.03 / 1.04 / 1.02, 0.304 |

**48 patches a step.** The light no longer goes out, and the patch error falls slowly and unsteadily. A step compares 48 of 17,797 patches: 500 steps are 1.35 passes over the scene (LR3: 3.4). The generator has one
set of weights for all patches, so each step also changes the patches it does not look at. The sender summary of all patches is computed in every step all the same.

**Every patch.** `train(every_patch=True)` (6) adds the flux of **every** (patch, direction bin) to every step. The flux of S E in a bin is linear in the generator's mode coefficients; with the operators summed over
the nodes of an outgoing bin beforehand no state is formed. The 48 patches stay for the distribution inside a bin, with weight sqrt(48 / patches).

**Octaves.** The generator reads the position of a patch in units of the scene's half extent, 8.9 units in BMW27; neighbouring parts of the car differ by about a thousandth of that. Networks of this kind
follow such steps badly from the plain numbers. `GlobalGenerator(octaves=10)` reads sin and cos of 2^k pi x beside them, the usual remedy for networks that take coordinates. The error is lower at every validation of the
pair, by 0.03 to 0.14.

**The mean of the records.** The run with octaves ends higher (0.304) than it stood 500 steps before (0.291): with a small rate it follows the noise of its last record. The fluxes per bin of a record are 14 MB on BMW27, so
those of all records of a configuration are kept and their mean is the target of the comparison of all patches (`Record.pool`). The packets of the records are independent; after six records the noise of the target is
down by 2.4. All trainings from 5.5 on have it; no run here tests it alone.

**What the two parts of a step weigh.** `gradient_noise.py` on two records and 16 patch draws, for the generator with octaves before and after its training:

| norm of the gradient | 48 patches, nodes: signal / noise of a draw | all patches, bins: signal / noise of a record | weight of the first | its noise times the weight | seconds a gradient |
| --- | --- | --- | --- | --- | --- |
| before the training | 1.01 / 0.37 | 0.73 / 0.012 | 0.052 | 0.019 | 0.39 and 0.50 |
| after it | 5.3 / 27.4 | 0.91 / 1.27 | 0.052 | 1.43 | the same |

At the end a step of 48 patches carries five times as much noise as signal, one of all patches 1.4 times. With the weight sqrt(48 / patches) both parts bring noise of the same size, as intended. The two kinds differ in time: the
patches of the first are drawn anew in every step, the noise of the second stays for the 500 steps of a record. That is the part the mean of the records takes down.

**Noise-free errors** of these generators are in the first table of 5.5 and in 5.6 (patch error of the third: 0.299 ± 0.023; the control without learning 0.351).

**Spaceship** with the third of these procedures (every patch, octaves; 16 launches a record). Patch error at the validations, with their noise (0.18): 0.446 / 0.322 / 0.266 / 0.207 / 0.216 / 0.233 after 500 / 1,000 / … / 3,000 steps, light within 5 % from step 500 on. Against two records of independent packets, noise-free: patch error **0.102** at step 2,000 (the selected
one) and 0.146 at step 3,000; the control without learning has 0.212. The backdrop, 79 % of the light, is right to 0.04; 83 % of the squared error lies on the aluminium hull (1,666 patches, 17 % of the light, own error
0.16). That the last thousand steps make it worse fits the table above: few packets reach the dim parts here, and the 48 patches of a step, compared node by node, bring mostly their noise.

### 5.5 The light lay evenly over every patch

The numbers so far are fluxes per patch or per (patch, direction bin). `evaluate_nodes` compares the state itself, every node of it, with two records of independent packets that no weight was fitted to
(`node_error.py`), so the noise of the records drops out. "Inside": every bin of the prediction is given its traced flux first, so only the way the light lies inside the bins counts.

| BMW27, relative L2 | all nodes | fluxes per bin, as a part of it | inside the bins |
| --- | --- | --- | --- |
| before the training (output scale only) | 1.002 | 0.672 | 0.667 |
| 48 patches a step | 0.875 | 0.495 | 0.660 |
| every patch | 0.788 | 0.373 | 0.659 |
| every patch, octaves | 0.770 | 0.349 | 0.659 |

| LR3, relative L2 | all nodes | fluxes per bin, as a part of it | inside the bins |
| --- | --- | --- | --- |
| before the training | 0.805 | 0.719 | 0.228 |
| 48 patches a step | 0.129 | 0.083 | 0.092 |
| every patch, octaves | 0.096 | 0.030 | 0.090 |

No training taught anything about the inside of the bins; on both scenes this is now the larger part of the error of the state. From the records alone, on the CPU: the light inside a bin differs by *place* on the
patch, hardly by direction, and light that is even over each patch leaves this much of it out (relative L2, places only):

| | LR3 | BMW27 | Spaceship |
| --- | --- | --- | --- |
| even light over every patch | 0.08 | 0.62 | 0.24 |
| one profile per patch, the same for all its directions | 0.01 | 0.30 | below the noise |
| share of the 100 worst patches in it, their share of the light | 83 %, 3 % | 94 %, 39 % | all, 7 % |

These are patches with a bright corner (car body beside the lights, 4.5 times the mean at one end and nothing at the other), patches that are half covered (LR3, 0 / 0 / 0.06 / 2.0 / 2.9 across a patch), and the
floor around the ship. In an image, even light on them looks like tiles.

**Why.** The generator writes the light of a (patch, bin) as a sum of 16 shared node modes. All 16 start even, up to random parts of a tenth, so they get nearly the same gradient, and they stay alike: in every trained
generator each of the 16 has the same profile over the patch, between 0.7 and 2.4 of even light (the rim nodes of a hat lattice hold half the light of an inner one, which modes that are even *per node* do not know), and no raw value has left ± 1.1
after 3,000 steps (they start within ± 0.5). On Lego, after 20,000 steps, one mode of 16 has a shape of its own. Sixteen equal modes are one mode, and it is even: such a generator cannot say where on a patch the light is, whatever the loss asks.
Besides, the loss hardly asks: only the 48 patches of a step are compared node by node, at a signal of a fifth of its noise (5.4).

**Two changes.** `GlobalGenerator(by_place=True)`: the 16 modes start as 4 x 4 places of the patch, hats that add up to even light; the function and its weights are what they were, only the start of the
modes differs. `train(places=True)`: the comparison of every patch in every step also takes the flux at each place node of a patch, summed over all directions; it is linear in the same coefficients as the flux per bin and costs next to nothing.

**What 4 x 4 places can hold.** The best combination of these 16 hats, fitted to the traced light of every patch (CPU, two records of independent packets, so free of their noise), leaves out 0.015 of it on LR3, 0.055 on Spaceship and
0.134 on BMW27, where even light leaves out 0.10, 0.34 and 0.61; per place and direction bin the numbers are the same up to 0.01 (even light up to 0.07). The form is not what limits the numbers below.

**Result on a small room.** `dev_room_atlas.json`, 488 patches, one seed, the same records for all rows; noise-free as above, standard errors 0.002 (patch) to 0.006:

| | flux per patch | flux per place | flux per bin | all nodes | inside the bins | time |
| --- | --- | --- | --- | --- | --- | --- |
| before the training | 0.504 | 0.539 | 0.500 | 0.474 | 0.130 | |
| even modes, octaves, 48 patches node by node and all per bin, 3,000 steps | 0.016 | 0.124 | 0.025 | 0.133 | 0.132 | |
| modes by place, and all patches per place too | 0.015 | 0.052 | 0.027 | 0.060 | 0.058 | 412 s |
| the same without the 48 patches (`chunk=0`) | 0.013 | 0.050 | 0.025 | 0.058 | 0.056 | 93 s |
| that, 6,000 steps | 0.004 | 0.030 | 0.016 | 0.041 | 0.040 | |
| light spread evenly inside the bins | | | | | 0.130 | |

The generator now knows where on a patch the light lies. The comparison of single nodes adds nothing beside the two sums over all patches and takes three quarters of the time: from here on a step compares
**the fluxes of all patches only**, per direction bin and per place. What it no longer asks is how direction and place go together inside a patch.

On LR3 the first change lowers the error per place from 0.106 to 0.079 and that inside the bins from 0.090 to 0.059, where light spread evenly has 0.085; leaving out the 48 patches changes nothing (table below).

**What a place sees.** Which part of a patch gets the light follows from what that part sees, and nothing the generator read said so: a patch is its centre, normal, size, material and the fractions F, who sees whom on average. `GlobalGenerator(sight=32)`
reads it: for each of the 4 x 4 places of a patch and each of its 64 direction bins, the patch that a ray from there meets, or that the ray leaves the carrier or ends in the dark. The rays are those of F, which are traced once per
configuration anyway. Every patch shows the others 32 learned numbers; a receiver reads what lies in each of its direction bins, and each place what is seen from there. On the small room, 3,000 steps with `chunk=0`: per place
0.050 -> 0.036, per bin 0.025 -> 0.019, per patch 0.013 -> 0.012.

**LR3**, 3,000 steps, one seed, the same records for all rows, noise-free (standard errors 0.001 per patch and bin, 0.001 to 0.004 for the others):

| | flux per patch | flux per place | flux per bin | all nodes | inside the bins |
| --- | --- | --- | --- | --- | --- |
| even modes, octaves, 48 patches node by node and all per bin | 0.033 | 0.106 | 0.035 | 0.096 | 0.090 |
| modes by place, and all patches per place too | 0.035 | 0.079 | 0.037 | 0.069 | 0.059 |
| the same without the 48 patches (`chunk=0`) | 0.034 | 0.079 | 0.036 | 0.069 | 0.060 |
| that, and what a place sees (`sight=32`) | 0.027 | 0.050 | 0.028 | 0.040 | 0.030 |
| light spread evenly inside the bins | | | | | 0.085 |

What a place sees halves the error of the light's distribution over a patch, and the flux of the patches gains as well: until then a receiver knew by F *which* patches its rays meet, but not *in which of its directions*.

### 5.6 A dark patch counted as much as a bright one

Where the squared error of the light per patch lies on BMW27, for the generator with octaves of 5.4 (patch error 0.30; two records of independent packets):

| patches in the order of their light | share of the light | share in the loss | share of the squared error | their own error |
| --- | --- | --- | --- | --- |
| the brightest 10 | 0.127 | 0.001 | 0.326 | 0.247 |
| the next 90 | 0.284 | 0.005 | 0.450 | 0.326 |
| the next 900 | 0.388 | 0.051 | 0.215 | 0.377 |
| the next 3,000 | 0.172 | 0.169 | 0.008 | 0.348 |
| the other 13,797 | 0.029 | 0.775 | 0.001 | 0.780 |

| material | patches | share of the area | share of the light | share of the squared error | its own error |
| --- | --- | --- | --- | --- | --- |
| chrome inside the headlights | 479 | 1.5 % | 40 % | 74 % | 0.298 |
| car body | 2,284 | 8.8 % | 27 % | 23 % | 0.320 |
| floor | 4,608 | 57 % | 15.5 % | 0.3 % | 0.213 |
| chrome trim, mirrors, exhaust | 721 | 1.9 % | 10.5 % | 1.8 % | 0.206 |

The headlights are lamps in small housings of rough chrome. The light of the third bounce and later, which is what the generator has to give, goes round in them: their brightest patches carry up to 280 times the mean light per
area. A thousand patches, 6 % of all, hold 80 % of the light and 99 % of the error, and the loss gives them 6 % of its attention: it divides the squared error of a patch by the square of its light, so every patch
counts alike, one with a millionth of the light as much as one with a hundredth. The other 94 % are the small and dim parts of the car.

**Change.** `train(by_light=True)`: the squared error of a patch is divided by its light once instead of twice; that is, its relative squared error counts by the share of the light that the generator gives it, held fixed like the
denominator. With x the prediction, y the target of a patch and m the light of the mean patch, a patch adds (x - y)^2 / (x m).

- It is the weight that the counting of packets asks for. The targets are sums of packets, so their variance grows with the light; divided by the light once, every patch brings the same noise.
- A common factor c on predictions that are off by r on each patch comes to rest at c = sum(y) / sum(r y), where **the total light is right**, however far the predictions scatter. In the terms of 2.1: Eq. 20 leaves
  exp(-v) of the total light, the prediction in the denominator alone exp(+v), this form 1.
- The gradient stays linear in the target: a patch settles at the mean of its targets, as before.
- An image counts patches in this way too.

It is only defined where a step compares all patches (with 48 of them, the bright ones would be missed in most steps).

**LR3**, the change alone (3,000 steps, the same seed and records, no `sight`, noise-free as in 5.5):

| | flux per patch | flux per place | flux per bin | all nodes | inside the bins | time |
| --- | --- | --- | --- | --- | --- | --- |
| every patch counts alike | 0.034 | 0.079 | 0.036 | 0.069 | 0.060 | 951 s |
| a patch counts by its light, dim patches in turn | 0.024 | 0.074 | 0.026 | 0.060 | 0.056 | 776 s |

The total light is no reason for the change on this scene: it is within 1 % from step 500 on when all patches count alike, and with the change it was 4 % too bright at one early validation (step 1,000), 0.1 % at the end.

**BMW27**, the change alone (3,000 steps, the same seed and records, no `sight`). Light, predicted / traced, R / G / B; errors against the validation record, whose noise is in them (0.089 per patch):

| step | every patch counts alike: light | per patch | per place | a patch counts by its light: light | per patch | per place |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.84 / 1.27 / 1.28 | 0.593 | 0.807 | 0.95 / 0.91 / 0.92 | 0.232 | 0.631 |
| 1,000 | 1.07 / 1.08 / 1.08 | 0.338 | 0.662 | 0.90 / 0.89 / 0.90 | 0.188 | 0.436 |
| 1,500 | 0.98 / 0.97 / 0.97 | 0.249 | 0.627 | 0.99 / 0.97 / 0.96 | 0.115 | 0.363 |
| 2,000 | 1.01 / 1.00 / 1.00 | 0.239 | 0.603 | 1.02 / 1.01 / 1.01 | 0.092 | 0.330 |
| 2,500 | 1.01 / 1.00 / 1.01 | 0.195 | 0.579 | 1.01 / 0.99 / 1.00 | 0.089 | 0.323 |
| 3,000 | 1.01 / 0.99 / 1.00 | 0.186 | 0.573 | 1.00 / 0.99 / 0.99 | 0.089 | 0.321 |

Noise-free, as in 5.5 (standard errors 0.006 to 0.03):

| BMW27 | flux per patch | flux per place | flux per bin | all nodes | inside the bins |
| --- | --- | --- | --- | --- | --- |
| even modes, octaves, 48 patches node by node and all per bin (5.4) | 0.299 | 0.645 | 0.533 | 0.767 | 0.659 |
| modes by place, all patches per bin and place, every patch counts alike | 0.175 | 0.558 | 0.481 | 0.722 | 0.622 |
| the same, a patch counts by its light, dim patches in turn | 0.052 | 0.284 | 0.181 | 0.494 | 0.471 |
| light spread evenly inside the bins | | | | | 0.657 |

This is the first training here whose light lies on the right patches of BMW27: the control without learning has 0.351 per patch.

**Time where the light is.** Two savings follow from the same count:

- The generator sums up the source state over all (patch, direction bin) pairs. That state is light straight from the emitters, and few pairs hold any: 2 % on LR3, 12 % on BMW27, 70 % on Spaceship. The others add zero and
  are no longer evaluated. The function is the same (tested in value and gradient).
- `train(shares=(0.95, 8))`, only with `by_light`: every step compares the brightest patches, those that hold 95 % of the light (BMW27 3,101 of 17,797, Spaceship 5,944 of 16,300), and one of eight random groups of the others in
  turn, which counts eightfold. Over eight steps the mean loss and its gradient are those over all patches (tested). The validation takes all patches as before.

BMW27, two trainings side by side on one RTX 3090: 0.59 s a step with both savings, 0.90 s with the first alone. The 3,000 steps of the first took 32 minutes, those of the generator with octaves of 5.4 (48 patches
node by node beside the fluxes, neither saving; other jobs on the card as well) 52 minutes.

### 5.7 What stopped or slowed the trainings besides the loss

| found | effect | repair |
| --- | --- | --- |
| The validation record was traced at the first validation, beside the training record on the device | LR3 stopped at its memory limit at step 1,500 | traced once before the training; its target waits in host memory |
| The patch fractions F, an input of `GlobalGenerator`, need the start of every ray on its patch, found by a search over the triangles of an atlas patch | about 200 s on LR3, 600 s on BMW27, 1,300 s on Lego, for the training and again for the validation; three quarters of the time of a Lego record; 1.3 GB twice on BMW27, which stopped there | traced once per scene, kept beside the carrier and shared by training, validation and evaluation |
| Operators that live in host memory leave up to 4 GB of copies on the device | BMW27 stopped at its memory limit when its second record was traced | given back before a record is traced |
| The part of a prediction that all receivers share was computed again for every 64 of them | about 4 min per validation on LR3 | computed once per evaluation |
| The sender summary of all patches was held for the backward pass | 12.8 GB on BMW27 | computed in parts, evaluated again in the backward pass: 6.6 GB |
| The noise-free evaluation traced its second half beside the relations between cells and the summed responses of the first | BMW27 stopped at its memory limit | both halves are traced first and wait in host memory |
| `scene_train.py` drew the initial weights from an unseeded generator; the seed of a training named its patch draws only. This holds for WL140's trainings too | trainings with the same seed start from different weights and cannot be repeated exactly. Not touched: the pairs of 2.2 and 2.3 (both arms start from one file of weights) and Lego (`lego_run.py` seeds them) | the weights follow `training.seed`; `--initial` starts from the weights of an earlier run |
| After the first saving of 5.6 the generator added rows of a table in float32 in the order in which the device happened to take them | equal calls differed in the eighth digit and the gradient of the node modes by up to 5e-4 between two ways of one step; two tests that ask for equality failed | such sums are made in float64 (`rows_of`); a new test asks for bitwise equal output and gradients of equal calls on a GPU. On BMW27 the gradient norm of two equal first steps still differs in the seventh digit. The trainings named `light3` of 5.6 ran before this repair |
| The record that only the evaluation of Lego reads was traced into states on the device (5 and 6 GB) | the evaluation stopped at its memory limit beside a training | its states are traced into host memory; tested on records with a boundary |
| `sight` gave each of the 16 places its part as softplus(raw) over the mean over the places. A common level of raw changes nothing, so no gradient holds it | on BMW27, together with `by_light`, the lowest level went from 0.5 to -15 in 210 steps and to -88 at step 302; the mean was then 1e-39, no longer a normal float32, and every weight was NaN one step later (followed call by call in a repetition of the run). The training went on without a word | the parts come from logarithms (`log_softplus` and a softmax: the same function, at any level); a training stops at the first gradient that is not finite, before the step is taken; both tested |
| The incident state, the target on the boundary of a glass or a medium, was traced onto every patch of the scene; the boundary alone reads it (77 of 16,377 patches in Spaceship) | Spaceship with its canopy stopped three times at its memory limit while its first records were traced | kept on the surfaces of the boundary alone (5.9) |
| The training let go of a record before it traced the next one, but not of the responses that `shares` had arranged for it | they stayed on the device beside the new record. Spaceship with its canopy stopped at steps 1,500 and 5,000 (limit 11 GB; the second time the process still ran the code of before the repair) and went on from its checkpoints | both are given back first; no number changes |
| A state in host memory collects its packets on the device, up to 2 GB of them, before they are put on; with packets of equal light every order has millions, and a record has two such states | the first record of Lego of this kind stopped at its limit of 9 GB, three times | half a gigabyte for each state of a record, put on parts of the state of the same size (`PENDING`): 6.7 GB; the same state within 2e-7 of its largest value |

The second row is also a cost of the canonical generator outside of training: F belongs to a configuration, so an edit of the geometry asks for it again. The
time goes into the search for the starts, not into the rays. The relation of section 3 draws 256 starts per patch and shares them between its rays.

### 5.8 The settings for all scenes

Two rules were written down before the numbers they needed were there (one seed, 3,000 steps, noise-free errors of `node_error.py`):

- `sight` joins when it lowers LR3's error per place by a tenth or more and the patch error is not higher by more than 0.005;
- `by_light` with `shares` joins when LR3's errors per patch and place are not higher by more than 0.005, and the patch error of BMW27 is lower by a tenth or more than that of the best training before it.

The second rule first named the run with all patches alike as BMW27's comparison. That was changed to the generator with octaves of 5.4 before a validation of the new run had been read, so that the decision did not wait an hour for a
control; the control was trained all the same (5.6). The first application of the rules went wrong: the noise-free errors of BMW27 stopped at a memory limit, the script decided without them against `by_light` and began to train; that run was
ended after half a minute and the rules applied again with the numbers. The first training of BMW27 with both changes then ended in NaN (5.7) and was started again after the repair. Both changes joined: LR3 0.079 -> 0.050 per place with `sight`, 0.034 -> 0.024 per patch with `by_light`; BMW27 0.299 -> 0.052 per patch.

The settings of all four scenes, the same everywhere: `every_patch`, `places`, `chunk=0`, `by_light`, `shares=(0.95, 8)`, the prediction as the normaliser, floor 0.05, clip 10, lr 1e-3, targets from the mean of the records;
generator with `octaves=10`, `by_place`, `sight=32`. One training each (BMW27 and Lego 6,000 steps, LR3 and Spaceship 3,000), noise-free errors with their standard error:

| | flux per patch | flux per place | flux per bin | all nodes | inside the bins (even light) | light R / G / B | time on an RTX 3090 beside another job |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LR3 | **0.018** ± 0.0003 | 0.046 ± 0.002 | 0.020 | 0.033 | 0.029 ± 0.001 (0.085) | 1.001 / 1.001 / 1.001 | 15 min |
| BMW27 | **0.027** ± 0.010 | 0.218 ± 0.014 | 0.088 ± 0.023 | 0.453 ± 0.032 | 0.442 ± 0.033 (0.657) | 1.000 / 0.990 / 0.991 | 84 min |
| Spaceship | **0.117** ± 0.024 | 0.265 ± 0.032 | 0.270 ± 0.092 | 0.161 ± 0.072 | 0.077 ± 0.102 (0.253) | 1.03 (mean) | 29 min |
| Lego, surfaces | **0.122** ± 0.016 | 0.218 ± 0.008 | 0.067 ± 0.046 | 0.186 ± 0.021 | 0.177 ± 0.022 (0.267) | 0.995 / 0.993 / 0.996 | 15 min |
| Lego, medium and glass | **0.054** ± 0.005 | 0.225 ± 0.008 | 0.144 ± 0.012 | 0.408 ± 0.024 | 0.356 ± 0.024 (0.474) | 0.993 / 0.992 / 0.988 | |

The flux per patch beside what the scenes had before (noise-free, the same records):

| flux per patch | 48 patches a step, corrected loss | every patch, octaves | chosen settings | no learning: compiled responses over traced rays |
| --- | --- | --- | --- | --- |
| LR3 | 0.093 | 0.033 | 0.018 | 0.047 |
| BMW27 | 0.628 | 0.299 | 0.027 | 0.351 |
| Spaceship | not trained | 0.146 (step 2,000: 0.102) | 0.117 | 0.212 |

On Spaceship the light per patch does not tell the two procedures apart: the generator with octaves was better at step 2,000 than at its end (5.4), and against fresh packets (8 launches a half) the kept checkpoints have 0.107 ± 0.042 and 0.100 ± 0.065. What
tells them apart is where on a patch the light lies.

For Spaceship the record of 16 launches is too noisy to say from "inside the bins" whether the generator knows where on a patch the light lies. `evaluate_nodes` therefore also gives the error of the flux per place after every patch of the prediction
has been given its traced flux, and the same for light that is even over the patch (`profile`, `flat`): 16 numbers a patch in the place of a few thousand. The ratio of the two is 0 for the
traced light and 1 for a generator that knows nothing of the places:

| ratio (`profile_share`) | 48 patches a step, corrected loss | every patch, octaves | chosen settings |
| --- | --- | --- | --- |
| LR3 | 1.031 ± 0.006 | 1.015 ± 0.005 | **0.429** ± 0.021 |
| BMW27 | 0.995 ± 0.004 | 0.995 ± 0.005 | **0.359** ± 0.020 |
| Spaceship | not trained | 1.024 ± 0.005 | **0.589** ± 0.053 |
| Lego, surfaces | 0.949 ± 0.010 | not trained | **0.665** ± 0.026 |
| Lego, medium and glass | 0.969 ± 0.009 | not trained | **0.505** ± 0.022 |

Before 5.5 no generator knew it on any scene, whatever its error per patch. All numbers of this section are Spaceship without its canopy; 5.10 has it. The carriers of all runs up to here, and that of 5.10, were built before the ends of mesh charts were repaired in
the atlas (commit 67176ffe of the other session, 2026-12-26).

### 5.9 Training targets traced with packets of equal light

The targets are traced from the emitters. Every emitter gets the same number of packets, whatever its power, and a packet keeps its light until it leaves the scene. In Spaceship a packet of the environment (47,000 W launched, 16,900 W landed, nearly
all of it on the two backdrops) then carries 300 times the light of a packet of the two area lights and 68,000 times that of the red lamp in the cockpit, and 99 % of the light is gone after the first interaction. Of 4.2 M packets a launch 700,000 reach
the third interaction, the first one that the target counts; their light is worth 447 packets of equal light, 114 at the fourth and 18 at the fifth. No event of any material has a weight above 1: the unevenness comes from the emitters alone.

`trace_light(..., population=N)` replaces the packets before every interaction by about N of equal light: a strong one by copies that part at the interaction, a weak one by nothing or by one with more light, so that the expected light of
each is kept (`even_out`). From the first order that the target counts on, a packet keeps the light it stands for and their number falls with the light. Tests: `tests/test_coflo_even_packets.py` (light by surface and order against runs of 32 times
as many packets: differences of 1.05 standard errors in the mean square, 40 values).

Finding the patch of a packet cost 0.5 s a call and next to nothing a packet, because every surface of the scene is visited (87 in Spaceship), and it was called for every order of every launch. The packets of all orders and launches are now put on
the fields together (`probe_states`). Spaceship with its canopy, two launches of 4.2 M packets:

| | seconds a launch | noise of the target, all patches (L2) | noise of a typical patch |
| --- | --- | --- | --- |
| as before | 9.9 | 0.306 | 0.459 |
| packets put on the fields together | 2.9 | 0.306 | 0.459 |
| and 1.0 M packets of equal light | 3.0 | 0.281 | 0.124 |
| and 4.2 M packets of equal light (used from here on) | 3.9 | 0.188 | 0.065 |
| and 8.4 M packets of equal light | 5.0 | 0.158 | 0.048 |

A typical patch has the noise of 50 times as many launches of the old kind. What is left in the L2 lies on the large bright patches of the backdrops, whose light has few ancestors after the first interaction.

The other scenes have emitters of one kind, and gain less (4.2 M packets a launch, the packets put on the fields together in both rows):

| | seconds a launch | noise, all patches (L2) | noise of a typical patch | L2 at equal time (10 s) |
| --- | --- | --- | --- | --- |
| LR3, two launches, as before | 6.5 | 0.0124 | 0.0107 | 0.0142 |
| LR3, 4.2 M packets of equal light | 4.5 | 0.0114 | 0.0108 | 0.0108 |
| BMW27, one launch, as before | 6.2 | 0.172 | 0.421 | 0.135 |
| BMW27, 4.2 M packets of equal light | 11.3 | 0.115 | 0.148 | 0.122 |

Lego, whose light goes through a medium and glass (one launch of 4.2 M packets, beside another job on the card):

| | seconds a launch | surfaces: noise, all patches / typical patch | at equal time (10 s) | boundary of medium and glass: noise, all patches / typical patch | at equal time (10 s) |
| --- | --- | --- | --- | --- | --- |
| as before | 19.6 | 0.481 / 0.551 | 0.674 | 0.280 / 0.409 | 0.392 |
| 4.2 M packets of equal light | 31.5 | 0.049 / 0.073 | 0.087 | 0.019 / 0.042 | 0.034 |

The light is the same within 0.7 % and 0.5 %. The gain is the largest of all scenes: at equal time the noise is lower by 7.7 on the surfaces and by 11.5 on the boundary. The generators of 5.4 to 5.8 were trained on four stored records of WL144 (16 launches each, of the old kind),
which are read again and again: their mean still has 0.087 of noise on the surfaces, not far below the error that was left there (0.122). Records of the new kind are therefore made for Lego as well (5.12).

The states of a glass or medium boundary have the incident state as their target. It was traced onto every patch of the scene and read on the boundary alone; it is now put on the boundary's surfaces only, and the light that arrives elsewhere is
added up for the floor of the loss (`probe_states(only=)`, tested in `tests/test_coflo_boundary_training.py`). The training of Spaceship had stopped three times at its memory limit in this place: a record took 10.1 GB, the whole training with its records 8.6 GB after it.

### 5.10 Spaceship with its cockpit canopy

The canopy of Spaceship (shape `Glass`: a closed shell of 14,464 triangles, about 0.01 thick, GGX rough dielectric of roughness 0.01, index 1.5) had no part in the transport up to here. The protocols of WL140 name no transmissive shape; one
that is not named ends the light and the camera path that meet it, and the canopy was black in every picture. The owner's order of 2026-12-26: the canopy is to be rendered and trained, not passed over as black. The scene enters the confirmatory
experiment with it.

What a protocol now says is `glass: {shape: {ior, alpha, max_internal}}`; nothing in the code knows the scene.

- **State.** The patches of the canopy (77 of 16,377) are carrier patches as those of any object. A complete excursion through the glass, from the entry to the exit, is one interaction, as in WL101 and WL144. They belong to no material group, and
  the generator is compared there on the incident state E itself, as on the boundaries of 5.3.
- **Response.** The composition sends E through `DielectricOperator` with the boundary network of WL144, trained for this roughness and index in 135 s (`experiments/coflo140/glass.py`). Light of the first order on the canopy (1.65 M rays): the
  learned response returns 1.005 of the light of the physical walk, the composition with the exact boundary law 1.005; error of the flux per patch 0.225 and 0.229, where two walks differ by 0.277. Light of the second order: 0.998 and 1.006;
  0.115 and 0.112, two walks 0.143.
- **Camera.** The second-hit readout reads the states at the second surface of the camera path. An excursion through glass on the way was counted as its first surface, and what stands behind the glass was then read one interaction too
  early. `TransportCamera(glass_through=True)` follows the path through up to eight excursions without counting them; light that reaches the first surface through glass is met by the continued path and by a connection from the emitter's side, joined
  by the balance heuristic. `tests/test_coflo_glass_through.py`: light scattered once 0.998 of the path tracer behind a dome, 1.000 beside it; the whole picture with physical states 0.996 and 0.998 (the way it was before: 0.967 and 0.997).
- **States by windows.** `windows.py` builds the states of a scene with glass within the memory of a desktop card; the glass takes its incidence as rays. `tests/test_coflo_scene_glass.py` compares them with the composition.
- **References.** `parts_reference.py` splits a path-traced picture into the parts that the readout has (light of one event, of two, what the states hold, the Global part). The whole is also compared with Mitsuba's path tracer, which knows
  nothing of this split.

*Light lost inside the glass.* The walk through the glass ended after 32 hits. In a thin shell some light is guided along: 0.6 % of the rays that meet the canopy were still inside. Under an even sky, where nothing rare hides an error, a
picture behind a thin dome of the same glass was 1.42 % ± 0.02 % darker than Mitsuba's; with 128 hits 0.28 % ± 0.04 %, with 1,024 hits 0.24 % ± 0.05 %. The limit is 128 from here on (walk, operator, camera). What is left at
1,024 hits is not explained.

*Time.* Every round of the walk was a kernel of its own over all packets of the launch. They now run as one recorded loop (`RECORD_WALK` in `coflo/physical/tracing.py`), lane by lane with the same result (`tests/test_coflo_dielectric_walk.py`):
light tracing of one launch in Spaceship 11.2 s -> 1.2 s. With the changes of 5.9 a record of 16 launches takes 97 to 112 s in the training, beside another job on the card; before both changes 713 s.

**Training** (`dev_spaceship_glass_chosen.json`): the settings of 5.8, 6,000 steps, a record of 16 launches with packets of equal light every 500 steps, one seed. Against the validation record, whose noise is in the errors; light predicted / traced, mean of the channels:

| step | surfaces: light | per patch | per place | canopy (E): light | per patch | per place |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.947 | 0.093 | 0.184 | 0.878 | 0.144 | 0.289 |
| 1,000 | 0.980 | 0.049 | 0.134 | 1.005 | 0.075 | 0.225 |
| 2,000 | 1.005 | 0.053 | 0.123 | 1.039 | 0.082 | 0.217 |
| 2,500 (kept) | 1.008 | 0.045 | 0.115 | 1.015 | 0.059 | 0.213 |
| 4,000 | 1.007 | 0.050 | 0.111 | 1.030 | 0.071 | 0.214 |
| 6,000 | 1.009 | 0.055 | 0.113 | 1.036 | 0.070 | 0.214 |

The lowest error per patch is that of step 2,500; from step 1,000 on the numbers move within the noise of the record, so which step is kept is close to a draw. The training was stopped twice by its memory limit (5.7) and went on from its checkpoints.

**Errors against fresh packets** (16 launches a half, two halves, seed 1701000; free of the noise of the traced light, which is 0.033 per patch for their mean):

| | light R / G / B | per patch | without two patches | per patch and direction | per place | where on the patch (`profile_share`), without two patches |
| --- | --- | --- | --- | --- | --- | --- |
| surfaces, kept weights (step 2,500) | 0.995 / 0.999 / 1.001 | 0.032 +- 0.012 | 0.084 +- 0.016 | 0.062 +- 0.026 | 0.072 +- 0.021 | 0.097 +- 0.034, 0.468 +- 0.032 |
| surfaces, last weights (step 6,000) | 0.998 / 1.001 / 1.002 | 0.016 +- 0.012 | 0.061 +- 0.019 | 0.044 +- 0.021 | 0.050 +- 0.021 | 0.072 +- 0.031, 0.373 +- 0.024 |
| surfaces, without learning (knows no glass) | 0.771 / 0.804 / 0.790 | 0.949 +- 0.038 | 0.538 +- 0.038 | 0.949 +- 0.038 | | |
| canopy (E), kept weights | 0.993 / 0.985 / 0.989 | not above the noise, +- 0.028 | | 0.151 +- 0.037 | 0.077 +- 0.013 | 0.443 +- 0.047 |
| canopy (E), last weights | 1.009 / 1.008 / 1.009 | not above the noise | | 0.089 +- 0.051 | 0.056 +- 0.015 | 0.357 +- 0.058 |

(Five of the 77 patches of the canopy hold 5 % or more of its squared light each; without them 0.023 +- 0.014 per patch and 0.357 +- 0.099 with the last weights.)

*Two patches decide the error of this scene.* The floor under the cockpit, patches 3164 and 3165 of 16,300, holds 91 % of the squared flux and 11 % of the light. It is the light of the ceiling lamps that falls through the canopy: two walls of glass and the floor are three
interactions, so it is part of the training target, and ten times brighter there than on the patches beside them. The light is right: the traced light of three and more interactions on the two patches is 0.97 and 1.02 of that of a path tracer that
starts on the floor and counts the same way (red; a development check on 64 x 128 cells of the floor). The by-order reference pictures count the passes through glass differently (light seen through glass keeps its number) and show this light in the first order.
A relative L2 over all patches therefore says how well these two are met, and little of the other 16,298. The evaluation now has a second set of errors without the patches that hold 5 % or more of the squared flux by themselves (`training_eval.py`,
"rest"; LR3 and Lego have none, BMW27 four, Spaceship without its canopy three), and a criterion has to be met by both.

*Which weights are kept.* The kept weights are those with the lowest error per patch on the validation record. On this scene that number is the noise of the record on the same two patches, and against fresh packets the last weights are better in every row. On Lego (5.8) the
last and the kept weights are equal within the error; on LR3, BMW27 and Spaceship without its canopy the kept weights are the last ones. The learning rate falls to a hundredth by the end, and no training with the corrected loss has gone dark late.
The protocol therefore takes the last weights of every training and selects nothing.

**Pictures** (RTX 5080, two halves with seeds of their own; 32 launches a state and half; 1,024 samples a pixel and half for the camera's own part, the states read with 64, with 256 where glass is seen first). Light, picture over reference, and relative error of 8 x 8 blocks,
free of the noise of both sides; the parts against the split reference with 128 hits inside the glass, the whole image against Mitsuba's path tracer with paths of up to 128 events:

| second hit | share of the light | light | error |
| --- | --- | --- | --- |
| whole image | 1 | 0.9993 | 0.0014 +- 0.0013 |
| without the Global part | | 0.9990 | 0.0018 +- 0.0013 |
| light of three events and more | 0.7 % | 0.924 | 0.261 +- 0.021 |
| without the Global part | | 0.875 | 0.277 +- 0.019 |
| the Global part alone (five events and more) | 0.04 % | 0.868 | 0.310 +- 0.018 |
| the same, from the generator that was trained without the canopy (5.8; against the reference with 32 hits) | | 1.93 | 6.98 |

*The reference of WL140 is too dark behind the glass.* Its paths end after 16 events, and Mitsuba counts every pass through a glass surface as one. The same script with the same seeds and up to 128 events (`reference.py --depth 128`, 13 minutes) gives 1.0 to 1.5 % more light behind the glass and 0.1 %
more in the whole image. It is the reference of the whole image of Spaceship from here on; that of WL140 stays as it is. Behind the glass (37,864 pixels) the picture has 0.997 of its light, error 0.008 +- 0.003 (first-hit readout 0.994 to 0.996, 0.011 +- 0.002); the split reference, whose walk
ends after 128 hits, has 0.997 as well. The generator trained without the canopy gave 0.25 / 0.07 / 0.08 of the Global light
there, and five times the red on the whole image, spread over the hull; the one trained with it 0.91 / 0.86 / 0.87.

The whole image is right with and without the Global part, which is 0.04 % of it: only the row of the Global part says something about the generator. 13 % of its light are missing there. The generator's own output has the right light in total (table above), and the
physical parts of three and four events, which hold nothing learned, miss 7 % in the same picture (error 0.27); how much of the 13 % comes from the composition and how much from where the generator puts its light was not separated.

### 5.11 The gloss on the bonnet of BMW27

The owner saw the first pictures of BMW27 (local render, both halves, 256 samples a pixel) and asked why the gloss on the bonnet is missing. It was not missing but broken into single white pixels, and neither the generator nor the patches had a
part in it: 99.9 % of the light of the highlight is light of one event, the lamp seen in the paint. That light is the camera's own and was a next-event estimate alone: points drawn on the lamp. The paint is a rough plastic of roughness 0.01 over a
strong diffuse base; a point of the lamp falls into the reflection of a pixel so rarely that most pixels show the base alone and a few are far too bright. On the 5,568 pixels of the highlight (path tracer above 1): mean 0.95 of the path
tracer's, median 0.54 against 1.35, the brightest 5 % of the pixels carry 41 % of the light.

The first-hit readout did follow the reflection to the lamp, but at narrow lobes only, and showed the same speckle. Its measure of the lobe, the cone that holds half of the reflected flux, is that of the base: 17 % of the flux lie in the coat of such a
paint, the half-angle is 38 degrees, the limit is one direction bin (22.5 degrees).

Now a surface whose response has a part that is not diffuse (more than 2 % of its flux, `scene_coats` in `coflo/physical/response_sampling.py`, measured on the response, no name of a material or scene) has its direct light estimated by directions
towards the emitters and by a direction drawn from the response, joined by the power heuristic: at both hits of the second-hit readout, and at the first hit of the other one. Diffuse surfaces keep the next-event estimate; the second estimate would
double their noise (tested). The expectation is the same: `tests/test_coflo_first_hit.py`, a room with a coated floor and one with a coated wall, 0.999 and 1.002 of the path tracer, noise at 64 samples 0.80 -> 0.33 and 1.12 -> 0.26, first-hit
readout 0.60 -> 0.29. `view_run.py --light N` takes the camera's own part with samples of its own, without reads of a state.

BMW27 again (local, both halves, 1,024 samples a pixel and half for the camera's own part; the states and the generator are the same ones):

| highlight of the bonnet, 5,568 pixels | light (path tracer = 1) | median (path tracer 1.348) | the brightest 5 % of the pixels carry | distance to the path tracer, pixels |
| --- | --- | --- | --- | --- |
| second hit, before (256 samples) | 0.950 | 0.537 | 41 % | 1.80 |
| second hit, now | 0.999 | 1.351 | 6.5 % | 0.019 |
| first hit, before (256 samples) | 1.014 | 0.527 | 42 % | 1.91 |
| first hit, now | 1.000 | 1.351 | 6.6 % | 0.019 |

The rows differ in the samples as well: eight times the samples lower the noise by a factor of 2.8, the rest of the factor of 95 is the second estimate. Whole image: light of one event 0.9999 (before 0.993), of two 1.0006 (0.970); the pass takes 7 to 67 s on the
RTX 5080. The total image of BMW27 now has an error above its noise, 0.0100 +- 0.0024 (without the Global part 0.0124 +- 0.0028).

What is left in the picture of BMW27 is not the generator's. Light of three and more events differs from the path tracer by 0.358 +- 0.067, and 95 % of the squared error lie in 20 of the 3,600 blocks of 8 x 8 pixels, all in the two headlights:
polished reflectors that focus light, seen through no glass in this variant. The physical parts (Single-flight and explicit) carry 0.768 of that light there where light tracing gives 0.86; a patch of the reflector and its direction bins are coarser
than the focus. The Global part alone has 0.868 of its light and an error of 0.276 +- 0.022.

Against the path-traced pictures split by parts (2 x 1,024 samples, `parts_reference.py`, scored by `view_score.py`; until then the Global part was compared with a light-traced state): the Global part alone 0.032 +- 0.001 on LR3, light 0.980; on BMW27 0.52 +- 0.09, light 0.68, on
too few pixels to be judged (`n_eff` 8), most of it in the headlights. The two path tracers agree: whole image 0.0006 +- 0.0007 on LR3, not above the noise of 0.014 on BMW27.

The numbers of 5.1 to 5.10 on states and generators do not contain the camera and stand as they are. What changes is the noise of the pictures and of the errors taken from whole pictures.

### 5.12 Lego against its reference by orders, and records with less noise

Picture of 512 x 512 on the RTX 5080 (two halves; 16 launches of the states, 512 samples a pixel and half for the camera's own part, second-hit readout) with the generator of 5.8 (WL144's stored records). References: by orders `path_orders.py`, the whole image Mitsuba on the scene
100 times as large (144, 4.12), both with 2 x 1,024 samples a pixel. Light R / G / B; error of 8 x 8 blocks without the noise of both sides:

| interactions from the camera | given by | share of all light | light, picture / reference | error |
| --- | --- | --- | --- | --- |
| 1 | the camera | 0.480 / 0.697 / 0.904 | 1.001 / 1.001 / 1.001 | 0.003 +- 0.001 |
| 2 | the camera | 0.222 / 0.207 / 0.086 | 1.000 / 1.002 / 0.997 | not above the noise, +- 0.007 |
| 3 and 4 | Single-flight and explicit states | 0.182 / 0.082 / 0.009 | 0.940 / 0.929 / 0.733 | 0.180 +- 0.010 |
| 5 and more | the Global part | 0.115 / 0.014 / 0.000 | 0.934 / 0.770 / 0.499 | 0.191 +- 0.012 |
| 3 and more | both | 0.298 / 0.096 / 0.010 | 0.938 / 0.905 / 0.728 | 0.157 +- 0.010; without the Global part 0.401 +- 0.009 |
| whole image | | 1 | 0.975 / 1.002 / 1.004 | 0.043 +- 0.003; without the Global part 0.104 +- 0.004 |

Lego is the scene in which the learned part is seen: 11 % of the red light. What is wrong in the picture is the light read from the states. On the yellow parts, which carry 85 % of the red light of three and more interactions, it is 0.95; on the opaque sand board under the tractor
0.79 / 0.73 / 0.60. That is no loss of the composition and nothing learned: the states traced with light and read by the same camera, without an operator, a coupling or a generator (WL144's control, 256 x 256, two launches a half), have 0.78 / 0.62 of the path tracer's green and
blue light on the board, the composition with physical responses 0.76 / 0.62 (the red of that control is too noisy to say anything). It is the resolution of the state on these patches or the way it is read: a patch of the board covers studs with their tops and sides, and the
camera path meets the sides.

**Records of its own** (`dev_e2_even.json`). Eight records of 4 launches with packets of equal light (5.9), a validation and an evaluation record of 8, in the place of WL144's four of 16 launches. They take the inputs of the generator that need 25 minutes of rays from WL144's
validation record. Noise of the flux per patch in one record, from the difference of two of a kind (relative L2):

| | launches | time for a record | surfaces | boundary of medium and glass |
| --- | --- | --- | --- | --- |
| WL144's | 16 | 32 min, of it 25 for the fractions between the patches | 0.195 | 0.097 |
| packets of equal light | 4 | 2.8 min | 0.022 | 0.009 |

The light of both kinds is the same within the noise of the old ones. The mean that the training learns from (5.4) has 0.098 of noise on the surfaces with WL144's four, 0.008 with the eight.

**Training on them**: everything else as in 5.8 (6,000 steps, one seed, 16 minutes beside BMW27 on the card), each record read three times for 250 steps. Both generators against the same two records of low noise, which neither was trained on (the validation record of the new run and
the evaluation record; errors free of their noise, last weights):

| | light R / G / B | per patch | per patch and direction | per place | where on the patch (`profile_share`) |
| --- | --- | --- | --- | --- | --- |
| surfaces, WL144's records | 0.995 / 1.003 / 1.009 | 0.105 +- 0.005 | 0.105 +- 0.005 | 0.216 +- 0.007 | 0.649 +- 0.025 |
| surfaces, records of its own | 1.008 / 1.003 / 1.008 | **0.064** +- 0.003 | 0.064 +- 0.003 | 0.185 +- 0.006 | 0.614 +- 0.025 |
| medium and glass, WL144's records | 0.999 / 1.001 / 0.998 | 0.049 +- 0.003 | 0.134 +- 0.009 | 0.219 +- 0.008 | 0.495 +- 0.018 |
| medium and glass, records of its own | 1.001 / 1.001 / 1.008 | **0.020** +- 0.001 | 0.089 +- 0.002 | 0.202 +- 0.008 | 0.475 +- 0.019 |

The noise of the four stored records was a good part of what the generator had learned. (5.8 has 0.122 and 0.054 for the first and the third row, against the older, noisier records.) By part of the scene the yellow bricks are at 0.020, the sand board at 0.047; the black parts,
which hold little light, stay at 0.33. The protocol gives Lego records of this kind for every seed.

**BMW27 on such records** (`bmw27_population`; 6,000 steps, one seed; against fresh packets, 16 launches a half): per patch 0.038 +- 0.004 (trained on the earlier records 0.042 +- 0.003), per patch and direction 0.105 +- 0.005 (0.122 +- 0.006), per place 0.215 (0.219), `profile_share` 0.360 (0.365);
without the two patches that hold 5 % or more of the squared light 0.041 (0.044). The light of both is 1.6 to 2.1 % above that of these packets. A small gain: the noise of its records was not what limited BMW27.

## 6. Code

Everything is in the canonical package (`coflo/`) or in the drivers of WL140 and WL144; no other framework, nothing imported from `experiments/`.

**Moved onto the newest canonical commit** (owner, 2026-12-26 about 08:33, verbatim: "렌더링은 가장 최신의 149~149A 코드를 사용해줄래? 아니면 지금까지도 그렇게 해오고 있었니?"). Up to then the work stood on WL146D; 146H, 147A, 148, 148A, 149 and 149A were missing.
The changes were put on 4c1a0cc1; both sides had changed `transport_camera.py` (eight places, resolved by hand) and `tracing.py` (no conflict). WL148B (20523cd6) followed at 09:13 without a file in common. What this does and does not bring to the four scenes:

- common parts (carrier, tracing, camera, readout) are the newest;
- the reuse of the generator's factors after an edit (WL149, 149A) has nothing to do in a picture of a scene that is not edited;
- the build of the states on the link relation without rays (WL148, 148A, 148B) refuses these scenes: `_couple` and the source state raise on a `StateLayout`, the lattices per material that keep 7,000 to 17,800 patches within a card, and `FirstHitRenderer` on a
  medium boundary (Lego). Their states are built with the traced coupling as before;
- partitions kept before the move serve on: built again by the newest code LR3 (7,052 patches) and BMW27 (17,797) are the same to the last bit, the small glass scene but for 1e-7 in one tangent table; Spaceship (16,377) as well, except that the lookup tables of two of its 86 parts have one row fewer, with the same points, frames and addresses at 400,000 random places of each; Lego (8,693) in the same way: one table of one of its 11 parts has a row more, points and addresses at 60,000 places are the same.

Tests of the merged code on the RTX 5080 (2026-12-26, 09:16:04 to 09:21:19, 25 files, base 20523cd6): 21 passed. The other four:

| test | what it was |
| --- | --- |
| `test_coflo_even_packets` | Dr.Jit 0.4 on Windows ends the process when an array that lies in torch's memory is handed back to torch; an input of the test did that, no program does. The test makes its own arrays now and passes |
| `test_coflo_scene_glass`, the split reference against Mitsuba's path tracer | the sum of the parts 1.4 % above the path tracer, on the RTX 3090 (before the move) 1.0001 +- 0.0004 with the same shares. Expected cause: the film's float32 sums on this card (144, 4.9), which the test did not guard against. It does now; to be repeated |
| `test_coflo_kept_factors` (the other session's) | 2.19 where 2.09 is allowed, 2e-5 of the largest value: the generator adds the senders up in parts and partly in float64, so the two sides round differently. That session has set the allowance to 3e-5 |
| `test_coflo_delta_chains` (the other session's) | NaN in the light of the ray records after an edit; the same without the changes of this work, at 20523cd6 itself. That session found the cause in the test: it compared a part of the buffer that nobody writes or reads; the light itself is finite |

On the RTX 3090 (11:15 to 11:26 of the server's clock, base 5ff5e564, WL149B, after three more commits of the other session without a file in common) all 33 test files pass, the four above among them.

| file | change |
| --- | --- |
| `coflo/training/global_training.py` | `NORMALISERS`, `error_scale`, `train(normaliser=)`, `evaluate(normaliser=)`; default `"target"` = Eq. 20, so every frozen protocol reads as before. Records hold the floor of their normaliser; records saved without it recover it on loading, and a record can be read with another floor than it was built with (`Record.set_floor`, `FileRecords(floor=)`). The training history holds the predicted and the traced light of every step: a training that goes dark is seen at once, the loss does not show it. The part of a prediction that all receivers share is computed once per evaluation (before: once per 64 patches; LR3 about 4 min per validation). `Record.keep_on_host()` holds a validation record's target in host memory. `OnlineRecords(relations=)`: several sources share the relations of a configuration that does not change. Staged operators are given back before a record is traced (5.7) |
| the same, `train(every_patch=)` | the comparison of all patches per direction bin in every step (5.4): `BinResponse`, `predict_bins`, `bin_loss`, `Record.pool`; `evaluate_bins` and `bin_fluxes` use the same sums, so a validation on BMW27 no longer decodes 17,797 states. Default off: a frozen protocol reads as before |
| the same, `train(places=, chunk=0)` | the comparison per place node of every patch (5.5): `place_nodes`, `Record.places`, `place_fluxes`. Default off. `chunk=0`: no comparison of single nodes. `evaluate_nodes`: errors of the state node by node from two records, free of their noise, with a jackknife standard error |
| the same, `train(by_light=, shares=)` | a patch counts by its light (5.6), the bright patches in every step and the dim ones in turn (`StepShares`, lists of patches in `BinResponse`). Default off. A resumed training has the same groups |
| the same, every training | ends with an error at the first gradient that is not finite (5.7) |
| `coflo/transport/generator.py` | `octaves=` (default 0: the generator as it was; older checkpoints load); `by_place=` (default off): node modes that start as places of the patch (`place_modes`, 5.5); `sight=` (default 0): what the places of a patch see (5.5); `coefficients` apart from `decode`; equal calls give equal numbers on a GPU (`rows_of`, 5.7); the parts of the places from logarithms (`log_softplus`, 5.7); the sender summary is computed for the (patch, bin) pairs that hold light only (5.6), in parts that are evaluated again in the backward pass: same function, 6.6 instead of 12.8 GB on BMW27; `factor_inputs`, `factors`: the four factors of any patches and all that they are functions of, for a state built again after an edit (asked for by the work on kept factors, not used here) |
| `coflo/transport/cell_relation.py`, `places_seen` | what each of the 4 x 4 places of a patch meets in each of its 64 direction bins, from the rays that give F |
| `coflo/transport/relation_generator.py`, `cell_relation.py`, `cell_response.py` | the candidate generator of section 3 |
| `coflo/training/targets.py` | target kinds `E1` (incident Single-flight state) and, on boundaries, `Eg`; `probe_states(population=)`: packets of equal light; `probe_states(only=)`: the incident target on some surfaces alone; the packets of all orders and launches are put on the fields together (5.9) |
| `coflo/physical/tracing.py` | `trace_light(population=, settled=)` and `even_out` (5.9; default off); the walk through a dielectric as one recorded loop (`RECORD_WALK`, on: the same exits lane by lane, 5.10) |
| `coflo/physical/response_sampling.py` | `scene_coats`: the share of a surface's reflected flux that is not diffuse, measured once per scene together with the lobes (5.11) |
| `coflo/rendering/transport_camera.py` | `glass_through=` (default off): the second-hit readout sees through glass (5.10); direct light by two estimates on surfaces that are not diffuse, in both readouts (on, 5.11); `trace(reads=0)`, `trace_first(reads=0)`: the camera's own part without reads of a state |
| `experiments/coflo140/scenes.py`, `scene_run.py`, `scene_train.py` | protocols with a `base`; atlas partition of the WL140 scenes on their frozen material groups and lattices; normaliser, selection number and single settings from the protocol or `--set`; `--stop` for a control that is followed for its first steps only; carrier and patch fractions kept per scene; `--records` keeps the traced states of the records by seed, so trainings that differ in the normaliser only read the same files; the initial weights follow the seed, `--initial` takes them from a file (5.7). `dev_room_atlas.json`: the small room of 5.5 |
| `experiments/coflo140/glass.py`, the entry `glass` of a protocol | the glass objects of a scene: their patches, the boundary network of an (index, roughness), the operators, the check of the learned response against the walk (5.10). `atlas_spaceship_glass.json`: Spaceship with its canopy; `dev_spaceship_glass_chosen.json`: its development training; `dev_glass.json`: the small scene of the tests |
| `experiments/coflo140/windows.py`, `view_run.py` | the states of the composition built a window of patches at a time, none held in full, and the pictures of both readouts from them: scenes with 17,000 patches on a desktop card of 16 GB and a few GB of host memory. No state is replaced by a traced one |
| `experiments/coflo140/parts_reference.py`, `view_score.py`, `view_page.py` | the path-traced picture split as the readout splits it; the errors of a picture against it and against WL140's reference; the page the owner looks at |
| `experiments/coflo140/relation_train.py` | training of the candidate |
| `experiments/coflo140/training_eval.py` | what a trained generator has learned: its own output against the light it is trained to give, fresh packets, two halves; the primary number of this batch; the errors of the state node by node, those of every material, and the light on the patches as the camera sees it |
| `experiments/coflo140/node_error.py` | `evaluate_nodes` of several generators on the two kept records of a scene that no weight was fitted to |
| `experiments/coflo140/gradient_noise.py` | signal and noise of the gradient of either part of a step, from two records of independent packets |
| `experiments/coflo140/tail_run.py` | image, state and patch rows of several generators with states held in full, on the seeds of `coflo_response`; the tool of the development numbers before `view_run.py`, not part of the protocol. Spaceship without its canopy is also taken against the reference without the light that meets the glass (`reference_split.py`) |
| `experiments/coflo140/training_run.py`, `training_cap.py`, `training_summary.py`, `training_report.py` | runner of the protocol in two lanes, limit on torch's memory, verdicts, package |
| `experiments/coflo144/lego_run.py`, `dev_e2_{prediction,fluxes,sight}.json`, `evaluate_e2{,_fluxes,_sight}.json` | normaliser, selection number, floor, `every_patch`, `places`, `by_light`, `shares`, the step at which a control ends (`stop`) and the generator's arguments from the protocol; the development protocol of WL144 with the normaliser as the only change, and with the procedure of the other scenes; `evaluate`: the noise-free errors of several generators on the surfaces and on the boundaries of medium and glass; `state` and `score` take several generators |
| `experiments/coflo144/view_lego.py`, `path_orders.py`, `reference.py`, `lego_scene.py` | pictures of Lego on a desktop card; the walk over the orders as a function; references without the wrong sums of 144, 4.9, with the light that Mitsuba's `volpathmis` lost in the red lamp (144, 4.11), and rendered 100 times as large, because Mitsuba's ray offset jumps over the thin yellow layer above opaque parts (144, 4.12) |
| tests | new: `test_coflo_relation_generator.py`, `test_coflo_training_normaliser.py`, `test_coflo_every_patch.py`, `test_coflo_even_packets.py`, `test_coflo_glass_through.py`, `test_coflo_scene_glass.py`, `test_coflo_generator_factors.py`; additions to `test_coflo_layout.py`, `test_coflo_layout_domains.py`, `test_coflo_boundary_training.py`, `test_coflo_transport_b2.py`, `test_coflo_dielectric_walk.py`, `test_coflo_first_hit.py` |

## 7. Protocol

FROZEN on 2026-12-26, 13:43 of the server's clock (7.2), before any run of it. What changes after that is an amendment, added below and dated; nothing above it is rewritten.

Files: `experiments/coflo140/protocol_training.json` (runs, thresholds), `experiments/coflo144/train_{eq20,few,canonical_1,canonical_2}.json`,
`evaluate_training.json` (Lego), `experiments/coflo140/freeze_training.json` (hashes of all code and settings). Runner: `training_run.py`, two lanes on one
RTX 3090.

| | LR3, BMW27, Spaceship | Lego |
| --- | --- | --- |
| Scene | as in WL140; Spaceship with its glass canopy (5.10) | as in WL144; the reference of the whole image is the repaired one (144, 4.12) |
| Patches | atlas partition, materials and lattices of WL140 | atlas partition and learned boundaries of WL144 |
| **Full procedure**: the settings of 5.8. Every step compares the flux of the patches per direction bin and per place with the mean of the records so far (all bright patches, the dim ones in turn); a patch counts by the light the generator gives it; the generator reads the position in ten octaves and what each of the 16 places of a patch sees, and its node modes start as places | two seeds | two seeds |
| **Corrected loss alone**: the error divided by the prediction, 48 patches a step, the generator of WL140 | the first seed again: same records and patch draws, as many steps | the first 1,000 steps of WL144's schedule |
| **Original loss** (Eq. 20), everything else equal to the row above: the procedure of WL140 and WL144 | the first seed again, followed to step 1,000 | the same |
| **No learning**: the compiled responses over the relation of section 3 | one; in Spaceship it loses the light that meets the canopy | not applicable (no medium, no glass) |
| Settings | floor 0.05, clip 10, lr 1e-3: those WL140 collapsed with; 6,000 steps, a record of 4 launches (Spaceship 16) every 500, traced with 4.2 M packets of equal light (5.9) | full procedure: the same, on eight stored records of 4 launches with such packets, each read three times for 250 steps (5.12); the two others: floor 0.5, clip 1 and the stored records of WL144 |
| Seeds | none used in the development | the same; every seed of the full procedure has records of its own. The inputs of the generator that need 25 minutes of rays (the fractions between the patches, what their places see) are WL144's estimate. The two other procedures read WL144's records |
| Weights | the last ones of every training; nothing is selected (5.10) | the same |

The trainings of the first seed form a ladder: the procedure of WL140, then the corrected loss as the only change, then all other changes of section 5 together. The development runs of section 5 take those one by one; the protocol does not
repeat that. On Lego the generators that enter the evaluation beside the full procedure are the two of 5.3, trained to the end (20,000 steps) with WL144's settings; the protocol only repeats their first 1,000 steps with a new seed, for V1.

The relation generator of section 3 is not part of the protocol: from the light alone it comes as far as the compiled responses and no further (5.2). It stays a result of the development; the compiled responses remain as the row without learning.

What is measured:

- the light during the training;
- the generators' own output against light traced with fresh packets (16 launches a half, Spaceship 64; errors free of the noise of both sides), per patch, per place and node by node;
- the pictures of the composition (`view_run.py`; Lego: WL144's program) in the second-hit and the first-hit readout, two halves with seeds of their own, no state replaced by a traced one. 16 launches a half; 1,024 samples a pixel and half for the camera's
  own part; the states are read with 128 samples a pixel and half (Spaceship 64, and 192 more where glass is seen first). Lego: 8 launches a half, 256 x 256 pixels, 32 samples a pixel and half for both. The whole image is compared with WL140's path-traced reference (Spaceship: the same script with paths of up to 128 events, 5.10; Lego: the repaired one, 144, 4.12); the light of three events and more from the camera, and the
  Global part alone (b_4 + ... read at the second hit: five events and more), with path-traced pictures split in the same way (`parts_reference.py`).

| | statement | holds when |
| --- | --- | --- |
| V1 | the original loss makes the light of the canonical generator go out, the corrected one does not | light at step 1,000 under 0.1 of the traced light with the original loss (Lego, whose settings keep it from going out: under 0.5), between 0.5 and 2 with the corrected one; everything else of the pair is equal |
| V2 | on the scenes with many patches (BMW27, Spaceship) the corrected loss is not enough and the full procedure learns more | patch error of the first seed at the end lower by 0.05 or more than with the corrected loss alone; seeds, records and number of steps are equal |
| V3 | the full procedure learns the light of every scene, on every seed; the patches of glass and medium are judged apart | patch error plus two standard errors at most the bound of the scene (below), light of every channel within 10 %; over all patches, and again without the patches that hold 5 % or more of the squared light by themselves (5.10) |
| V4 | it knows where on a patch the light lies | error of the light per place, each patch with its traced flux, over that of light spread evenly over the patches: `profile_share` (5.8) plus two standard errors at most 0.8, all scenes, the patches of glass and medium apart; both sets of patches as in V3 |
| V5 | it is no worse than the control without learning, which moves the light over traced rays and applies the compiled responses | patch error at most that of the control, both sets of patches (three scenes of WL140; the control knows no glass) |
| V6 | in the pictures the generator's part alone is nearer to the light it stands for than no light | relative error of the image of b_4 + ... under 1, second hit |
| V7 | with the generator's part the light of three bounces and more is nearer to the reference than without it | relative error under that without the part, second hit |
| V8 | the total image with a trained generator is adequate, in both readouts | three-state rule of WL140 on the total image |

V6 and V7 are apart because the explicit third bounce has errors of its own, which the generator cannot repair (8). V6 to V8 ask for enough pixels that carry the light (`n_eff` of 20 or more); below that a row is reported and not judged.

Bounds of V3. One rule for all scenes: twice the development value of the last weights with its two standard errors, of the worse of the two sets of patches, rounded:

| | development | bound |
| --- | --- | --- |
| LR3 | 0.018 +- 0.0003 | 0.04 |
| BMW27 | 0.041 +- 0.004 | 0.10 |
| Spaceship, surfaces | 0.061 +- 0.019 | 0.20 |
| Spaceship, glass | 0.023 +- 0.014 | 0.10 |
| Lego, surfaces | 0.064 +- 0.003 | 0.14 |
| Lego, medium and glass | 0.020 +- 0.001 | 0.05 |

The development has one seed a scene; how much another seed changes is not known, hence the factor of two. In V4 the development has 0.36 to 0.61.

The thresholds of V3 and V4 were chosen with the development numbers of section 5 in view. The protocol therefore does not ask whether such numbers can be reached, but whether the procedure reaches them again: with new weights, new packets and new draws, on every seed.

### 7.1 Trial of the whole protocol

The same graph of steps with trainings of 20 steps and one launch, on Spaceship and Lego, on the merged code (2026-12-26, 13:01 to 13:36 of the server's clock; `smoke_training.json`; no result). Found and repaired before the freeze:

- the validation of a training that compares single nodes gave no error per patch on a scene with glass, and the training stopped at its first validation (`evaluate`, tested now in `test_coflo_every_patch.py`);
- the pictures of Lego need 18.3 GB of torch's memory and had a limit of 19; it is 21.5 now, the step runs alone on the card;
- the limits of the other steps were set a little above what each allocates, so that two of them fit the card together;
- a row of a picture whose light lies on too few pixels was judged although this section says it is not (`training_summary.py`).

### 7.2 Freeze

| | |
| --- | --- |
| Time | 2026-12-26, copy made 13:43:01, first run 13:43:16 (LabServer69's clock, 3 min 27 s behind the local one) |
| Code | 5ff5e564 (`Canonical_CoFLO`, WL149B) with the uncommitted changes of section 6; 366 files, 77 of them changed against that commit; copy `~/rest_coflo140/frozen_140A` on LabServer69, which later deployments do not touch |
| Hashes | `experiments/coflo140/freeze_training.json`, sha256 of every file (LF) of the copy, equal to the worktree; its own: fbf8c8130168891a556ce7fd0c37c87c5e9c46d6ab417ac1495a54f1e998996c |
| Protocol | `experiments/coflo140/protocol_training.json`, sha256 f5833eefe9867eadcfc1a6c5b135d2877f381462b5215587bb06ee14e44bd506: 34 steps in two lanes |
| Machine | LabServer69, RTX 3090 (driver 550.54.15), Python 3.10, torch 2.3.1 cu121, Mitsuba 3.5.1, Dr.Jit 0.4.6 |
| Tests | on the frozen code: the ten files that the changes after the full run (33 files, 11:15) touch, all pass (13:39 to 13:43) |
| Taken over | the partitions, patch fractions and what the places see (three scenes: of the development; Lego: WL144's estimate), WL140's materials and lattices, the boundary networks, the references (`results/coflo140a/reference/`, WL140's, `lego_reference_x100`) |
| Runs | detached on the server (`final.sh`): both lanes, a step that fails is tried three times, what still failed once more after both lanes have ended, then `training_summary.py`. No verdict is read from an unfinished lane |

### 7.3 Amendment 1 (declared 2026-12-26, 14:55 of the server's clock)

*What is known at this moment:* three of the 34 steps have ended, all of LR3. With the original loss the light of LR3 went out as in the development (predicted over traced light of the patches drawn: 0.001 at steps 100 to 200, 0.004 to 0.013 up to step 900) and then came back: 0.80 over steps
900 to 1,000; on the validation record 0.009 at step 500 and 0.28 / 0.40 / 0.45 at step 1,000. V1 asks for less than 0.1 at step 1,000, so it will not hold on LR3. In the development (2.2, a fixed record of the old kind, 1,500 steps) the light did not come back. No training with the original
loss on BMW27, Spaceship or Lego has begun.

*What is added:* the trainings with the original loss on LR3, BMW27 and Spaceship are followed to their full 6,000 steps, from copies of their folders at step 1,000, with the same seeds, records and settings, and their last weights are evaluated on the packets of the protocol's evaluation. This is to
show whether a training whose light has come back learns the scene, beside the training with the corrected loss alone, which differs from it in the loss only. It runs after the protocol (`amendment1.sh`).

*What does not change:* V1 to V8, their bounds, and everything else of the protocol. The rows of this amendment decide no verdict; they are reported whatever they show.

### 7.4 Amendment 2 (2026-12-26, 15:27 of the server's clock): memory limits and order of the steps

The evaluation of LR3 stopped twice at its limit of 8 GB of torch's memory while it traced its first record; no number had come out. The limits of 7.1 were taken from what earlier evaluations had allocated, and left too little room beside it. Changed: the four evaluations run last in their
lanes and alone on the card, with 14 to 16 GB; the trainings of Spaceship have 10.3 GB in the place of 9.5. Seeds, launches, arms, settings, bounds and verdicts are the frozen ones; `make_limits.py` writes the file from the frozen protocol and stops if anything else differs
(`final_limits.json`, sha256 dd89d2d08bd767b0ef091af53a0629398e41df3bc4f6796b20039446e25eef46). The code is the frozen copy. The runners were exchanged at 15:26:55; the training of BMW27 that was running went on untouched, the finished steps were kept. An evaluation reads the generators and packets of its own seed, so its place in the
order changes no number.

### 7.5 Amendment 3 (2026-12-26, 18:34 of the server's clock): memory limit of the Lego trainings

`lego_records_1` stopped at its limit of 8 GB before its seventh record; the second try kept the six that were there and built the other three (records have seeds of their own). `lego_canonical_1` stopped after 200 to 300 steps at its limit of 11.8 GB (11.09 allocated, 11.79 reserved);
there was no checkpoint and no validation number yet. Changed: the four Lego trainings have 16 GB in the place of 11.8. The running lanes read their limits when they were started, so this holds from the second pass on, which the chain makes by itself for the steps that failed three times; no other training is
on the card then. Seeds, records, steps, settings, bounds and verdicts are the frozen ones, the code is the frozen copy (`final_limits.json`, now sha256 1428cee330a2341230afa6d37c509c5d4ea5250d30ac84e155f8ee272a041c0f; the file of Amendment 2 is kept beside it).

### 7.6 Results of the protocol

Ended 2026-12-26, 21:45:34 of the server's clock. All 34 steps have a result: 28 in the first pass, the two Lego trainings and the four steps that need them in the second (7.5). `summary.json` and `summary.out` in `results/coflo140a/final`; verdicts by the frozen `training_summary.py` on the frozen
`protocol_training.json`.

| | verdict | LR3 | BMW27 | Spaceship | Lego |
| --- | --- | --- | --- | --- | --- |
| V1, light at step 1,000: original / corrected loss | **NOT SUPPORTED** | **0.375** / 1.031 | 0.018 / 0.513 | **0.561** / 1.030 | 0.236 / 0.759 |
| V2, patch error, first seed; allowed | SUPPORTED | not asked | 0.039 (0.040); 0.398 (0.417) | 0.013 (0.050); 0.363 (0.647) | not asked |
| V3, patch error, two seeds | SUPPORTED | 0.011, 0.011 | 0.039, 0.036 (0.040, 0.039) | 0.013, 0.006 (0.050, 0.047); glass 0.033, 0.041 (0.026, 0.030) | surfaces 0.063, 0.065; medium and glass 0.020, 0.020 |
| V4, `profile_share` | SUPPORTED | 0.40, 0.40 | 0.36, 0.36 (0.36, 0.37) | 0.08, 0.09 (0.37, 0.37); glass 0.31, 0.41 (0.30, 0.32) | surfaces 0.62, 0.60; medium and glass 0.45, 0.46 |
| V5, patch error of the control | SUPPORTED | 0.047 | 0.347 (0.380) | 0.948 (0.543) | not asked |
| V6, picture of the Global part alone | SUPPORTED, not judged on BMW27 | 0.032, 0.032 | (0.505, 0.510; n_eff 8) | 0.326, 0.311 | 0.145, 0.141 |
| V7, picture of three bounces and more; without the Global part | SUPPORTED, not judged on BMW27 | 0.025, 0.025; 0.583 | (0.350, 0.349; 0.432; n_eff 13) | 0.186, 0.185; 0.206 | 0.151, 0.149; 0.610 |
| V8, whole image, second hit / first hit | SUPPORTED | 0.016, 0.016 / 0.049, 0.049 | 0.010, 0.010 / 0.006, 0.006 | 0.000, 0.000 / 0.014, 0.014 | 0.032, 0.032 |

In brackets: without the patches that hold 5 % or more of the squared light. Standard errors are in `summary.json` and in the package.

**V1, the negative result.** On the three scenes of WL140 the original loss does turn the light off: 0.009, 0.041 and 0.009 of the traced light at step 500. On BMW27 it stays off (0.018 at step 1,000). On LR3 and on the surfaces of Spaceship part of it comes back between steps 500 and 1,000.
On Spaceship it comes back on the wrong patches (patch error 0.99) and the canopy stays dark (0.003). The statement was made from development runs in which the light stayed out for 1,500 steps on a fixed record of the old kind; the protocol's runs read a new record every 500 steps, traced with packets of equal light. Which
of these differences lets the light return was not tested. What remains supported by the pairs: with everything else equal, the original loss loses the light within the first few hundred steps and the corrected one does not. That the collapse is final is wrong as a general statement (7.7).

**What the numbers do not carry.** (own reading, apart from the verdicts)

- V7 on Spaceship holds by 0.02 with a standard error of 0.05 on each side. The rule compares the two values and does not ask for a significant difference; this scene adds no evidence to V7. The Global part alone is off by 0.31 to 0.33 in Spaceship's picture and 11 % too dark, ten times LR3's error.
- The whole images of BMW27 and Spaceship are adequate without a generator as well (0.012 and 0.000). V8 says something about the generator on LR3 (0.365 without it) and, by way of V7, on Lego.
- LR3's first-hit image passes with 0.0491 and 0.0495 at a tolerance of 0.05.
- On the small parts of Lego in black, brown and light brown the full procedure is no better than the corrected loss alone (patch error 0.21 to 0.39 against 0.19 to 0.42). They carry little light; the gain on the surfaces comes from the board (0.044, 0.049 against 0.101) and the solid yellow bricks (0.058, 0.060 against 0.133).
  On the solid yellow bricks blue is 10 to 11 % low. In the picture of the Global part alone blue is 22 to 23 % low, green 8 %, red 2 % high.
- On the canopy of Spaceship the light per patch and direction is off by 0.13 (0.15 without the brightest), four times the error per patch; node by node it is not known (0.73 to 0.76).
- The two seeds differ by less than their standard errors almost everywhere. They share the scene, the settings and the inputs traced once per scene; they are no test of another geometry (8).

**Against the development.** All values lie at or below the development's (LR3 0.011 for 0.018, BMW27 0.040 for 0.041, Spaceship 0.050 for 0.061, glass 0.026 to 0.041 for 0.023, Lego 0.063 and 0.020 for 0.064 and 0.020), but for the glass, whose difference is within the noise.

**Generators** (last weights, sha256): LR3 68a8a499..0d90, f1107303..5c96; BMW27 d7eb326f..732a, 7d633d98..225a; Spaceship 6c858d9c..94f9, 17bafacc..fc2a; Lego 9d8cce2d..bf7e, 434251e5..6845. On LabServer69 under `~/rest_coflo140/dev/gen/results140a/final` and `~/rest_coflo144/results/coflo140a/final`.

### 7.7 Results of Amendment 1

The chain started at 21:45:36 and skipped its trainings: the copied folders held the weights of step 1,000 under the name of finished ones. It evaluated LR3 on those and was stopped at 21:48. The output is kept apart (`final_amendment1_not_continued`) and is no result. It was started again at 21:48:09 with that one file
removed from the copies (`amendment1_again.sh`); the trainings go on from the checkpoint of step 1,000.

Ended 2026-12-26, 22:35:28. Last weights, the packets of the protocol's evaluation; these rows decide no verdict. Both trainings of a pair have 48 patches a step, 6,000 steps, the same seeds, records and settings.

| after 6,000 steps | light, original loss (R / G / B) | patch error, original loss | patch error, corrected loss |
| --- | --- | --- | --- |
| LR3 | 0.998 / 0.994 / 0.989 | 0.070 +- 0.002 | 0.065 +- 0.002 |
| BMW27 (without the 2 brightest) | 0.279 / 0.151 / 0.138 | 0.981 +- 0.004 (0.976 +- 0.004) | 0.448 +- 0.041 (0.467 +- 0.044) |
| Spaceship, surfaces (without the 2 brightest) | 0.612 / 0.683 / 0.662 | 0.987 +- 0.012 (0.870 +- 0.024) | 0.413 +- 0.050 (0.697 +- 0.176) |
| Spaceship, glass (without the 4 brightest) | 0.016 / 0.021 / 0.020 | 0.998 +- 0.001 (0.997 +- 0.001) | 0.217 +- 0.029 (0.249 +- 0.034) |

On LR3 the light comes back in full (0.009 at step 500, 0.375 at 1,000, 0.885 at 1,500) and the scene is learned nearly as well as with the corrected loss: there the original loss costs time, not the result. On BMW27 the light creeps from 0.018 to 0.19 and lies on the wrong patches; on Spaceship
it stands near 0.6 from step 1,000 on and is as wrong at the end as at the beginning, and the canopy stays dark. So the original loss does not teach these two scenes within 6,000 steps. Whether they would come later is not known; BMW27's light was still rising at the end. One seed a scene.

For the first cause of the summary this means: dividing by the target does turn the light off, on every scene. Whether the training gets out again depends on the scene, and "zero is absorbing" (section 1, from WL140) is too strong: LR3 leaves it.

### 7.8 Pictures of the final generators on the owner's computer

2026-12-27, 13:53 to 14:48, RTX 5080: the first seed's last weights of the four scenes, two halves each, with `view_run.py` and `view_lego.py` of the worktree (states a window at a time). Page: `evaluation/140A/local_render/index.html`. Seeds, samples and program differ from the protocol's pictures; these rows decide no verdict. Relative error of the
whole image, with / without the Global part: LR3 0.016 / 0.365, BMW27 0.010 / 0.012, Spaceship 0.001 / 0.002 (+- 0.001), Lego (512 x 512) 0.043 / 0.104. They agree with 7.6 where both have the row; Lego has another resolution and number of samples there (0.032 +- 0.009).

## 8. Limits and open points

- **Rays per configuration.** The canonical generator reads the patch fractions F (Eq. 21) and, with `sight`, which patch each of the 16 places of a patch meets in each of its 64 direction bins, both from the same kind of rays; the relation
  generator reads its exchange K. All are traced once per configuration, so none of the generators here gives the light of an edited geometry without tracing. These rays say who sees whom, they carry no light. The default path of the
  Playground scenes takes F from its link relation without rays (WL148, not merged here); nothing there gives what a place sees yet, so a generator with `sight` would need that first. Without `sight` the light lies less well on the patches
  (LR3: 0.074 to 0.079 per place in the place of 0.050) and everything else of the procedure stays.
- **One configuration per scene.** Every training here has one geometry and one lighting. That the weights serve an edited scene is not tested; a generator that reads the position in ten octaves may well have learned the scene by heart.
- **The image shows less than the state.** What the camera sees of the generator is its output sent once more over the coupling and reflected (S C S E), which averages the light of a patch over everything the patch shines on. An error of
  where the light lies inside a patch is therefore mostly gone in the image; an error of the flux of patches or directions is not.
- **The relation generator and the control without learning have no medium and no glass.** On Lego neither can be used; on Spaceship they lose the light that meets the canopy, by way of which 61 % of the reference's light from the third bounce on comes (140, 5.23).
- **The total image says little on two scenes.** The part a Global generator gives (b_4 on) is 58 % of the image's light of three and more bounces in LR3, 15 % in BMW27 and 4 % in Spaceship without its canopy (state rows of
  140). With the canopy it is 0.04 % of all light in Spaceship's picture. On these two the total image is adequate without a generator, and only the errors per patch and place and the picture of the Global part alone say what it has learned.
- **Errors of the explicit bounces.** On Spaceship the composition puts light on patches that lie against other parts of the ship and get none in the light-traced state
  (development trial, one launch: patch 6323 gets 0.03 of the second-bounce flux against 0.000003; patches 7441 and 7442 the tenfold third bounce). A state node whose hat reaches under the neighbouring
  part spreads its light there, and the traced coupling sends it out again; the link coupling leaves such covered parts out since 146E, the traced coupling does not.
- **Two readouts, one of them unfinished.** The pictures are read at the second hit, as in WL140, and at the first, the canonical default since 2026-12-25. For states on per-patch lattices of meshes the first-hit readout does not join the nodes of neighbouring patches
  yet, so their edges can be seen. Lego has the second hit alone: `view_lego.py` reads no first-hit state at a medium.
- **Detail finer than a patch.** On the studded board of Lego 21 to 40 % of the light read from the states is missing, with light-traced states as with the composition (5.12). No generator can repair that; the patches or the readout would have to change.
- **BMW27's light of three bounces and more is not evaluable by the three-state rule.** It is carried by few pixels (`n_eff` 11 to 13 here, 10 to 15 in WL140): the polished reflectors of the headlights, where the physical parts of the composition already differ from the
  path tracer (5.11). Its image rows are reported as measured.

## 9. What an adoption would touch

No choice of this batch about the training or the generator is a default: each is an argument whose default is the behaviour before it, so all frozen protocols read as they did. Two changes work by themselves. The camera estimates the direct light on surfaces that are not diffuse in two
ways (5.11): the expected picture is the same, its noise is lower, and a picture made before cannot be repeated bit by bit. The walk through a dielectric is one loop: same numbers. An adoption, which is the owner's, would concern:

| what | where it stands now | what the full procedure puts there |
| --- | --- | --- |
| the loss, Eq. 20 | squared error of a node over the square of the patch's mean target | squared error of the flux per direction bin and per place, over the light the prediction gives the patch, held fixed (5.6); the denominator without the last step is WL118C's PRD |
| what a step compares | 48 patches, node by node | all patches (the dim ones in turn), their fluxes, against the mean of the records so far |
| what the generator reads, Eq. 21 | position, frame, area, response descriptors, F | the same, the position in ten octaves, and what the 4 x 4 places of a patch see |
| node modes | 16 alike at the start | 16 places of the patch at the start |
| which weights are kept | those with the lowest loss on a fixed record | the last ones (5.10); a selection, where one is wanted, by the relative L2 of the flux per patch, not by the loss (2.5) |
| patches of mesh scenes | atlas is the default since 2026-12-24; WL140's protocols are fixed to the grid | atlas (section 4) |
| training records | every emitter gets the same number of packets | packets of equal light before every interaction (5.9) |
| glass shapes of a mesh scene | end the light and the camera path unless a protocol names them | named in the protocol, their patches in the transport (5.10) |

## 10. Trial merge on Canonical, and what the trained generators do when an object moves (2026-12-28, development measurements)

The owner asked for a prediction of what a merge of the 140A generator would do. No protocol was frozen, no verdict is given, nothing was trained and nothing was merged. Code: an export of `Canonical_CoFLO` at `7d155a09` with the files of this worktree put on top, without a branch
(LabServer69 `~/rest_coflo140/dev/merge/tree`; Canonical alone beside it in `tree_canonical`). Machine: LabServer69, RTX 3090, driver 550.54.15, torch 2.3.1, from 10:10 of its clock on; the tests also on the owner's RTX 5080 (2026-12-27, 20:33 to 20:42) and first trials of the moves there (2026-12-28, 10:00 to 10:09). Scripts and raw
numbers: `results/coflo140a/merge_prediction/` (not tracked). Pictures: `evaluation/140A/merge_prediction/`.

### 10.1 The merge itself

- No file is changed on both sides. Of the 58 test files (51 of Canonical, 7 of this batch) all pass on the 5080. On the 3090 56 pass; `test_coflo_scene_kernel` fails there with Canonical's own code as well, always by the same number (its bound was too tight; mended on Canonical in `b5ee2b24`), and `test_coflo_transport_b1` draws without a seed and fails by chance with both.
- The trained generators need no new training: at rest the merged code gives patch errors of 0.0114 and 0.0113 on LR3 (7.6: 0.0113, 0.0112), 0.0652 with 48 patches a step (0.0652).
- One training record of LR3 as `scene_train.py` makes it (4 launches, alone on the 3090, two runs each): 36.4 and 35.4 s before, 21.9 and 21.4 s merged, the same totals to the last digit. The gain is Canonical's address kernel (WL150A). The records are 24 to 35 % of the time of a training (7.6), so a training would take about 10 to 14 % less time.
- **Section 9 says that the noise of the direct light on surfaces that are not diffuse is lower. That is not so everywhere.** In the Playground's `area` room it is higher: rms over the picture 0.561 -> 0.615 and, with other seeds, 0.559 -> 0.612 of the mean (16 samples a pixel; the same mean, the same median noise). `near` is as it was. The camera pass takes as long as before in both.
- A generator with `sight` does not run on Canonical's fast path: `keeps_factors` refuses it, the link relation gives no `reach`, and split states end with an error. No wrong numbers.

### 10.2 The generator's own light after a move

Objects are moved in the loaded scene. The inputs come from the same rays as at rest, carried along with the objects; source state and target are light-traced at the new pose (two halves of 8 launches). Errors are noise-free relative L2 of the flux per patch (S E against b_3 + ..), in %. *Object*: the patches that moved. *Around*: standing patches of which more
than 2 % of the 1,024 rays of `reach` meet something else than before. *Kept as it was*: the generator's light of the pose of the training. *Held*: all factors new, but sin and cos of the position octaves taken where the patch stood. *Older*: the generator without octaves, places and sight, trained with the corrected loss on 48 patches a step (7.6). Two numbers: seed 1 and seed 2 of the full procedure.

LR3 (7,052 patches; at rest 1.1, older 6.5):

| move | patches of the object | traced light changes: all / object / around | all: kept as it was / 140A / held / older | object: kept as it was / 140A / held / older | around: kept as it was / 140A / older | c, a made again on the object: 140A / held / older |
| --- | --- | --- | --- | --- | --- | --- |
| table 2 cm | 90 | 0.2 / 0.7 / 2.1 | 1.1 / 1.2 / 1.1 / 6.5 | 1.7 / 3.4, 3.5 / 1.6, 1.7 / 6.7 | 4.2 / 3.6, 3.3 / 6.7 | 10, 12 / 0 / 0 % |
| table 5 cm | 90 | 0.1 / 0.5 / 2.2 | 1.1 / 1.2, 1.1 / 1.1 / 6.5 | 1.7, 1.8 / 4.9, 3.1 / 1.6, 1.7 / 6.8 | 3.4 / 2.6 / 6.1 | 8, 4 / 0 / 3 % |
| table 50 cm | 90 | 1.0 / 5.1 / 3.0 | 1.5 / 1.3 / 1.3 / 6.6 | 4.9 / 6.4, 6.3 / 5.8, 4.8 / 8.9 | 3.2 / 1.8, 1.7 / 3.8 | 42, 33 / 10, 8 / 6 % |
| table turned 30 degrees | 90 | 0.3 / 3.9 / 1.4 | 1.2 / 1.2 / 1.1 / 6.5 | 4.7 / 3.6, 5.0 / 2.8, 3.3 / 8.2 | 2.5 / 2.1, 2.0 / 5.1 | 100 % each |
| sofa 5 cm | 914 | 1.8 / 3.9 / 3.1 | 2.1 / 3.1, 2.4 / 1.3, 1.2 / 6.6 | 4.4 / 12.0, 9.4 / 3.2, 2.6 / 9.5 | 3.3 / 4.1, 3.0 / 5.3 | 57, 50 / 0, 1 / 6 % |
| sofa 40 cm | 914 | 6.2 / 16.3 / 7.5 | 6.3 / 3.4, 2.9 / 2.2, 2.0 / 6.4 | 16.4 / 13.8, 11.5 / 5.9, 5.1 / 9.2 | 7.5 / 3.0, 2.5 / 4.2 | 77, 72 / 24, 19 / 35 % |
| vase 30 cm | 40 | 2.5 / 43.1 / 20.6 | 2.7 / 1.4 / 1.3 / 6.7 | 46.4, 50.7 / 14.8, 9.2 / 15.9, 9.4 / 14.2 | 20.6 / 6.4 / 17.7 | 55, 65 / 35, 30 / 52 % |
| picture 10 cm | 90 | 2.7 / 0.6 / 10.2 | 2.9 / 1.8, 1.7 / 1.4 / 6.8 | 1.6, 1.8 / 12.0, 12.9 / 7.5, 8.7 / 23.5 | 10.2 / 4.1, 3.6 / 6.7 | 44, 42 / 37, 26 / 37 % |
| plant 30 cm | 229 | 1.7 / 15.3 / 7.7 | 2.1 / 1.2 / 1.2 / 6.5 | 16.5, 17.6 / 8.4, 11.4 / 7.7, 7.1 / 13.7 | 7.9 / 2.2, 2.1 / 8.8 | 38, 26 / 2, 1 / 2 % |

BMW27 (17,797 patches; at rest 4.3, 3.8, older 45.2), one of the two cars:

| move | patches of the car | traced light changes: all / car / around | all: kept as it was / 140A / held / older | car: kept as it was / 140A / held / older | c, a made again on the car: 140A / held / older |
| --- | --- | --- | --- | --- | --- |
| 1 % of its length | 6,534 | 0.0 / 0.0 / 4.1 | 3.5, 2.7 / **60.7, 135.2** / 3.6, 2.7 / 45.5 | 3.3, 2.4 / 62.4, 139.1 / 3.4, 2.4 / 45.8 | 56, 49 / 0 / 0 % |
| 10 % of its length | 6,534 | 15.7 / 15.7 / 19.5 | 14.1, 14.5 / 67.4, 62.5 / 15.6, 15.1 / 48.8 | 14.0, 14.5 / 69.0, 63.9 / 15.8, 15.3 / 49.1 | 87, 71 / 3, 4 / 4 % |
| turned 15 degrees | 6,534 | 9.5 / 9.4 / 16.4 | 10.5, 10.1 / 62.7, 100.9 / 17.6, 15.3 / 52.9 | 10.4, 9.9 / 64.6, 104.0 / 18.1, 15.7 / 53.5 | 100 % each |

- **Trained on one arrangement, the generator follows what a move does to the surfaces around the object** (LR3: 3 to 21 % off when nothing is done, 2 to 6 % after). This comes in through the form factors, the reach and the source light.
- **The light of the moved object itself gets worse, and the position octaves are why.** The shortest octave repeats every 1.3 cm in LR3, so a small move gives the network positions it has never seen. In LR3 that costs up to 9 points on the object (sofa 5 cm: 12.0 against 3.2 with the octaves held). In BMW27 the generator fails altogether after 1 % of the car's length, although the light has hardly changed: 8 to 71
  patches, nearly all of them parts of the headlights, hold nine tenths of the error, and their colours go astray. With the octaves held where the patches stood it does not fail. Holding them is a diagnosis, not a repair: on BMW27 the held generator does not follow the larger moves better than its light at rest does.
- **The same octaves make the factors of a moved object invalid without a physical reason.** The car moved by 1 % changes the traced light by less than can be measured here; half of its patches lose c and a (tolerance 0.1), none without octaves or with the octaves held. With `sight`, a must be made again also where what is seen in the direction bins has changed: 0.3 to 18 % of all patches in
  LR3, 33 to 58 % in BMW27. Judged by the token alone, as `KeptFactors` does today, patches around the object would get 11.3 % in place of 6.4 (vase) and 5.9 in place of 2.2 (plant).
- Section 8 supposed that the generator "may well have learned the scene by heart". For the position of the parts that move this is what happens; for the light around them it is not.

### 10.3 The picture

LR3 with moved objects, drawn as in 7.6 (16 launches, 128 samples a pixel and half) against path tracing of the moved scene (512 samples a half, 16 bounces); relative error of the whole image in 8 x 8 blocks, %, second hit / first hit:

| | at rest | sofa 5 cm | sofa 6 cm | sofa 7 cm | sofa 40 cm | table 50 cm |
| --- | --- | --- | --- | --- | --- | --- |
| 140A, seed 1 | 1.55 / 4.91 | 1.80 / 5.13 | 1.83 / 5.21 | 1.93 / 5.34 | 2.19 / 5.69 | 1.52 / 4.85 |
| older | 1.93 / 5.48 | 1.91 / 5.50 | 1.92 / 5.52 | 1.93 / 5.50 | 2.15 / 5.72 | 1.91 / 5.46 |
| without Global part | 36.5 / 48.6 | 36.6 / 48.7 | 36.6 / 48.7 | 36.6 / 48.7 | 36.8 / 48.8 | 36.6 / 48.7 |

- Little of the object's error is seen: the camera reads the generator's light after it has gone once more from patch to patch, and most of the error of the sofa lies on patches that the camera does not see (its back, its inside).
- At rest and with the table moved the full procedure is 0.4 points better than the older generator, with the sofa moved it is not.
- No flicker was found: from 5 to 6 to 7 cm the picture around the sofa changes by 0.84 % a frame in path tracing, 0.88 with the 140A generator, 0.85 with the older one (second hit, noise-free rms). The light that the sofa sends changes by 13 to 14 % a frame inside the state (traced: 1.1 %).
- BMW27 with one car moved by 1 % of its length, drawn in the same way (second hit / first hit): 140A 1.14 / 0.68 %, older 1.11 / 0.68, without the Global part 1.26 / 0.73 (+- 0.24 / 0.06); at rest 0.99 / 0.61 (7.6). Moved by 10 %: 1.13 / 0.63, older 1.08 / 0.63, without 1.32 / 0.68 (+- 0.16 / 0.06). The generator's part is 0.15 % of the light of that picture. What fails is in the headlights, where its part reaches 28 to 34 % of the
  brightness of a block: enlarged, they show a faint green and purple tint that the reference does not have. Whether such a failure would show in a scene that is lit mainly by later bounces was not measured.

### 10.4 What was done wrongly on the way

The first run on BMW27 moved both cars together and left their chassis (`Platform`) and four blocks each (`Cube`) behind. Its numbers are not used (`edits_bmw27_wrong_parts.json` on the server).

### 10.5 Limits

Two scenes, one arrangement of training each, one lighting; two seeds of the full procedure, one of the other generators; rigid moves only. Pictures with seed 1 alone. The form factors and the reach come from rays, not from Canonical's link relation, and the states from the traced coupling: Canonical's fast path itself was not run with these generators. A generator with octaves that was trained on many
arrangements exists for the Dining Room (WL150: 2.7 % on arrangements it had not seen); it still makes the factors of most moved patches again (230 of 298 in the median, measured by the session of WL150B). Whether training on many arrangements would mend BMW27 is not known.

Pixel filter (checked in the code on 2026-12-28): the path-traced pictures and the pictures of the readout take their samples from the same function of the adapter (`rays`, uniform inside the pixel, which is a box filter), on all four scenes and in the pictures of 10.3. The film filters of the scene files are not used. No difference of pixel filters is therefore in the errors of this worklog.

**Raw data removed on 2026-12-30** (the owner asked for unused data on the servers to be cleared; removed by another session from a list of this one). On LabServer69: the development records `dev/gen/results140a/records_{lr3,spaceship,spaceship_glass}/record_*.pt`, large files of `dev/gen/cache` and the tensors `target_dn`, `ladder_*`, `relations_*`, `rays_*`, `cells_lr3` of `dev/bmw_collapse`; `~/rest_coflo144/results/coflo140a/lego_even_records`. They can be made again from their seeds. Kept: everything under `final` (records, evaluation records, weights, verdicts), all weights and result files. Lists of the files: `results/cleanup_20261230/*.tsv` on the owner's PC (untracked).

**Further raw data removed on 2026-12-30, by the owner's decision as another session reports it, without a comparison with copies** (this replaces what the note above says of `final`). LabServer69: `records` and `evaluation_records` of BMW27, LR3 and Spaceship under `dev/gen/results140a/final`, and `lego_records_1`, `lego_records_2` under `~/rest_coflo144/results/coflo140a/final`. So the verdicts can be checked against the records only after these have been traced again from their seeds with the frozen code. Left: the weights (`canonical_*`, `lego_canonical_*`), the evaluations (`*_training_eval`, `*_view_*`), `summary.json` and the logs. Lists: `results/cleanup_20261230/` on the owner's PC (untracked).
