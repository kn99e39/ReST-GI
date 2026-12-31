# Worklog - WL123B Continuous Sender Reconstruction

## 1 Question and scope

Owner brief of 2026-12-09. Suffix follow-up to the ECRO output-loss diagnosis in WL123A. Test how much of that loss follows from the
piecewise-constant reader of the unchanged SA1m1 glass sender and R1 room cells. The owner authorised the local RTX 5080. This is an
experiment-local exact-source and exact-local-transport comparison on the existing branch and worktree. No external neural-method
comparison is involved.

WL115 compared piecewise-constant and bilinear readers of the same SSS state. Its per-neighbour direction rebinning is carried over
as a geometric rule. WL119B supplies the original R1 ownership and valid-set oracle. WL120 and WL123 establish the role of the
sender and room readout. WL123A's refinement and one first-order additive term are historical context with separate probe runs.

## 2 Stage A implementation and frozen decision

B uses the original piecewise-constant reader. S uses centred spatial hats and the PC direction read in each neighbour's frame.
A uses centred angular hats in cosine elevation and periodic azimuth in the owning cell. SA combines them, R interpolates room
positions on the same stationary face, and SAR combines SA and R. Surface charts use existing equal-area sphere/cap coordinates and
rim coordinates. Azimuth wraps across a seam. The reconstructed value tends to the relevant ring average at a pole. Lens faces and
room surfaces remain separate. Spatial weights taper to zero at the neighbour centre-frame horizon over one existing direction-ring
width and are renormalised. When none are supported, use the original owning PC address. The same physical query direction is evaluated
independently in each neighbour frame.

The existing entries are original conditional valid-set means. The hats treat them as centre values. Each oracle probe chooses an
existing slot once using these weights, then performs the original conditional-valid draw in that slot. On class-1 entry the R1
walk continues from the chosen slot's draw. On class-2 direct glass reads it works per original camera probe replica. This realizes
the weighted sum of original values in expectation, subject to reported finite rejection exhaustion. Choosing a fresh slot on each
retry would incorrectly weight entries by their valid fractions. A class-1 room field with a different sender read is the result of
applying the unchanged propagation rule to that sender, with the same room geometry and quadrature, and carries no extra input state.
The opaque control keeps its original intermediate reader.

Implementation and numeric gate are in the versioned Stage A protocol. The original 0.05 HIGH adequacy threshold and WL123A
camera/reference contracts apply. A practical candidate needs a meaningful HIGH gain beyond paired uncertainty and a spatial shape
gain on at least one loss ROI, with the frozen spill, regression and exhaustion checks. Quality metrics use the original WL123A
workloads and two camera and probe replicas, with identical trajectories to the exact/PC anchors if camera replay matches.
Caller-provided inputs are geometry/query coordinates, original table entries or their unchanged oracle, and no learned or added
radiance terms. The measure diagnostic separately estimates cell-mean changes and cosine-weighted flux. Warm isolated timing measures
the address/stencil step and RGB gathers. Deployed memory, update cost and frame time require Stage B evidence.

Dev checks cover constant and linear fields, source scale/superposition on materialised values, same-face isolation, direction frame
rebinning, positive weights, normalisation, angular seam/pole, spatial pole, centre encodings and a deterministic-table vs stochastic-mixture
comparison. Reduced-budget and full-budget dev runs are separate from primary evidence. The test implementation and protocol are frozen
before the primary chain. Raw outputs stay under the new ignored results/sr123b/ root.

## 3 Preflight and execution record

The preflight passed 54 focused checks. In full-budget development runs (256 x 256 pixels, 64 spp, four probe replicas per read),
S1 ZC and L1 VTLL took 194.4 s and 207.4 s with overlapping local jobs. Their PC class-1 arms processed 1,858,866 and 850,933
object entries, respectively. No entry exhausted in any of their class-1 arms. S0 ZC and O0 V0 also ran at reduced budget.
Two preflight implementation defects were caught before the freeze (the room layout field order and the Dr.Jit point-array
orientation). A separate materialized-slot smoke verified that measure and isolated timing execute on the 5080.

Stage A freeze 164e9f18. The detached chain started on 2026-12-09 at 15:50 KST in d01 with four workers and the same 152 camera/probe
passes as WL123A Stage A. A camera replay that differs from the original WL123A sample record recomputes both exact and PC anchors
on the current paths, following the frozen protocol. The first lens jobs used that fallback. These paired comparisons need no
assumption of bitwise reproduction across independent Mitsuba lens scene builds.

The chain completed all 152 passes at 17:39:59 KST and finished the analysis and both cost diagnostics at 17:41:31 KST.
Both legacy anchors were reused for 40 of 76 workload/view pairs. A pair is counted as reused here only when both seeds
passed the camera replay check. The camera and probe experiments used 16 sphere caustic views, 20 lens through-focal views,
and 40 room views, each with two replicas. The final chain recorded zero missing workloads and all 54 focused checks passed.
The exact-probe reference passed all four gated ROI contracts. Its energy ratio was 0.99929 to 0.99981 relative to camera R1 HIGH.
The largest candidate read or pooled entry exhaustion was 4.65e-9, below the 1e-3 ceiling. The largest exact-reference read
exhaustion was 3.48e-5.

## 4 Measurement

Debiased relative L2 at the original SA1m1/R1 resolution. The two target rows use exact source and exact local transport.
The HIGH tolerance is 0.05. Complete-image errors include the shared LOW contribution.

| Metric and ROI | B | S | A | SA | R | SAR |
|---|---:|---:|---:|---:|---:|---:|
| HIGH, sphere floor caustic | 0.4247 | 0.4915 | 0.4373 | 0.5007 | 0.4248 | 0.5007 |
| HIGH, lens through-focal | 0.6073 | 0.6144 | 0.6649 | 0.6701 | 0.6631 | 0.7063 |
| Complete image, sphere floor caustic | 0.0569 | 0.0659 | 0.0586 | 0.0671 | 0.0570 | 0.0671 |
| Complete image, lens through-focal | 0.5256 | 0.5317 | 0.5754 | 0.5799 | 0.5738 | 0.6113 |
| HIGH, sphere stationary receiver | 0.0194 | 0.0213 | 0.0203 | 0.0221 | 0.0195 | 0.0221 |
| HIGH, lens stationary receiver | 0.0125 | 0.0129 | 0.0160 | 0.0163 | 0.0127 | 0.0163 |
| HIGH, opaque receiver control | 0.0053 | 0.0053 | 0.0053 | 0.0053 | 0.0059 | 0.0059 |

- **Sphere.** The effect is concentrated in class-2 direct glass reads. Class-2 error is 0.4682 with B, 0.5417 with S, 0.4821
  with A, and 0.5518 with SA. The combined HIGH error increased by 0.0667 for S (paired 95% CI 0.0660 to 0.0674) and 0.0126
  for A (0.0120 to 0.0132). Room-only interpolation changed combined HIGH by less than 0.0001, within paired uncertainty.
- **Lens.** Class-1 intermediate consumption carries the measured through-focal effect. Its errors equal the combined HIGH
  entries in the table. Class-2 error for that view lacks evaluable signal. Sender angular interpolation increased error by
  0.0576 (paired 95% CI 0.0570 to 0.0582), room spatial by 0.0558 (0.0553 to 0.0562), and both sender axes plus room by 0.0990
  (0.0986 to 0.0995). Intermediate sender reads therefore transmit changes to the image, with worse fidelity in these variants.
- **Controls.** Every arm remained adequate on stationary sphere, stationary lens, and both opaque control ROIs under the frozen
  HIGH rule. The smaller receiver errors do not change the outcome on either target ROI.

### 4.1 Structure and cell means

The image diagnostics use the locked ROIs and mean split-seed HIGH luminance. On the sphere, moving from B to SA lowered the
target-region flux from 76.4% to 68.5% of exact and the 99th-percentile luminance from 46.1% to 38.4%. Unit-mass spatial L1
increased from 0.3157 to 0.3558. The excess flux outside the target remained about 11–12% of exact target flux. On the lens,
SAR lowered target flux from 70.4% to 65.7% of exact and the 99th-percentile luminance from 67.2% to 62.2%. The outside-ROI
flux error, expressed relative to exact target flux, changed from -0.055 to -0.554. B to SA gave a small lens shape-only L1
decrease (0.2349 to 0.2345), accompanied by a higher HIGH error and a larger outside-ROI flux deficit. The diagnostics show
attenuation and redistribution of the concentrated response. They provide no evidence of recovering the missing transport.

Materialized-table checks used S128 and L132 with 256 table draws and 32 separate measure draws per original slot. SA changed
the area- and sample-weighted relative L1 of the class-1 cell means by 38.2% for the sphere and 42.7% for the lens. The class-2
changes were 18.6% and 13.4%. SA class-1 cosine-weighted integrated flux was 99.97% and 98.10% of B, respectively. Room
interpolation changed room means by 6.0% and 3.8%, with area-integrated ratios of 1.00096 and 0.99985. Approximate aggregate
conservation on these fixtures coexists with substantial local cell-mean shifts. Lookup weights are nonnegative and normalized,
and the isolated materialized gathers remained nonnegative. Source scale and superposition were verified on materialized values
in the focused checks.

### 4.2 State and cost

All arms read the same number of radiance entries. The float32 RGB state is 31,488 bytes for the sphere, 62,208 for the lens,
and 6,912 for the modeled opaque room control. Stage A derives addresses from live queries. It did not store continuous query
metadata in an ECRO runtime relation.

The table reports warm synchronized medians over nine repeats on the RTX 5080. Sender timings use the class-1 materialized
sender tables. Positive tap counts are before merging duplicate addresses. Scratch is the explicitly materialized address and
weight array size, including padded taps.

| Field and query batch | Arm | Address build (ms) | RGB gather (ms) | Mean / max positive taps | Stencil scratch (MiB) |
|---|---|---:|---:|---:|---:|
| Sphere sender, 65,536 queries | B | 0.485 | 0.045 | 1.0 / 1 | 0.25 |
| Sphere sender, 65,536 queries | S | 6.373 | 0.259 | 4.9 / 12 | 6.50 |
| Sphere sender, 65,536 queries | A | 0.972 | 0.393 | 6.0 / 20 | 10.00 |
| Sphere sender, 65,536 queries | SA | 13.597 | 4.221 | 31.1 / 160 | 130.00 |
| Lens sender, 147,456 queries | B | 0.673 | 0.047 | 1.0 / 1 | 0.56 |
| Lens sender, 147,456 queries | S | 7.555 | 0.319 | 3.9 / 12 | 14.63 |
| Lens sender, 147,456 queries | A | 1.115 | 0.379 | 6.0 / 20 | 22.50 |
| Lens sender, 147,456 queries | SA | 21.293 | 7.373 | 23.7 / 240 | 292.50 |
| Stationary room, 18,432 queries per fixture | B | 0.009–0.011 | 0.067–0.082 | 1.0 / 1 | 0.07 |
| Stationary room, 18,432 queries per fixture | R | 1.048–1.181 | 0.163–0.186 | 4.0 / 4 | 0.56 |

For the class-2 direct read, SA address build / gather was 13.491 / 4.745 ms for the sphere and 20.787 / 6.942 ms for the lens,
at the same query counts. Within the primary oracle runs, median probe time per pass was 20.71 s for class-1 B and 36.47 s for
class-1 SAR. Those probe times include exact transport and four-way concurrent execution. The isolated timings exclude
intersection generation, resident relation updates and full transport application. The implementation's materialized scratch
is also distinct from an optimized fused lookup's temporary storage.

## 5 Interpretation and unresolved questions

The existing coarse averages can be readdressed without adding radiance values or learned parameters. Neither interpolation
axis nor their combination recovered the sharp response. WL123A's fine representations remain separate historical context.
Their lower errors show what finer measurements can preserve, while WL123B shows how these particular same-state reconstruction
rules behaved. This experiment leaves open whether another reconstruction rule using the same averages would succeed.

Practical-source and finite EXC behavior, existing learned checkpoint and generator output reuse, and deployed runtime are
unverified. A static inspection of the WL117 LR3 runtime found that its resident relation stores hit IDs and direction bins.
The eager relation builder computes ray endpoints before that reduction. No dielectric runtime relation was modified, and
persistent metadata size, update cost, rigid-edit behavior and end-to-end frame time remain unmeasured.

## 6 Architecture verdict and reproducibility

Frozen Stage A outcome **A_STOP**. No arm reached the meaningful-improvement gate on either target. Completion class **C**
for the tested reconstruction, based on exact-source oracle fidelity with the original state. Stage B was not admitted.
There is no candidate adoption or validated dielectric deployment claim.

- Implementation and gate freeze `164e9f18` on `ecro_dielectric`, worktree `d01`. [Protocol](../../experiments/ecro_sr123b/protocol_stageA.json).
- Local RTX 5080, Mitsuba 3.5.1 `cuda_ad_rgb`, 256 x 256, 64 spp, four draws per read, two camera/probe replicas and four workers.
  Workload and camera/probe seed definitions are in the protocol and [WL123A plan](../../experiments/ecro_oi123a/protocol/planA.json).
- Preserved files under `results/sr123b/primary/` include `stageA.json`, `tests.json`, `chain.status`, all paired render/probe arrays,
  and `measure_S128.json` / `measure_L132.json`. The render arrays contain the exact reference, all compared arms, and class-specific
  contributions. The standalone reviewer package was pending at the time of this Worklog entry.

**Note, 2026-12-31.** Sections 3 to 6 were written on 2026-12-09 in the worktree `d01` and never committed; they are added here as they stood, with the reviewer package `evaluation/Summary_18~125/123B` and its script `experiments/ecro_sr123b/review/package.py`. On that day the owner had the worktree and its raw data deleted to free space: the files under `results/sr123b/primary/` named above no longer exist; `stageA.json`, `chain.status` and the two `measure_*.json` are in the package.
