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
