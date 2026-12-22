# WL139C — Attribution of the residual SSS patch-boundary and within-patch artifacts

## Authorization and classification

- Owner request (2026-12-23, after the WL139B final report), translated from Korean: "As you know, the patch-boundary artifacts and the artifacts inside patches are recognisably still unsolved. A causal attribution of them is needed."
- Owner classification (2026-12-23): number 139C. It is a dependent follow-up of WL139B, on the same records and fixtures.
- Carried constraints from the WL139B brief, as no new brief relaxes them:
  - no medium-kernel or generator training;
  - no architecture or capacity sweeps;
  - no patch or angular resolution change;
  - no sphere- or scene-specific paths;
  - no physical production fallback;
  - no R0 substitution;
  - no promotion of any variant;
  - no change of the central contract;
  - no successor.
- Diagnostic readouts and operators live in `experiments/coflo139c/`, not in `coflo/`.
- Machine: LabServer69, the frozen 70c51f37 copy `~/rest_coflo139a/repo`. The local `coflo/` carries uncommitted WL140 edits by a peer session and is not used.

## Starting point (WL139B record)

- C1 (v2 product everywhere) and C2 (physical medium everywhere) remove the large rings and wedges of C0. With the physical b6 added, total is ADEQUATE (C1 0.020, C2 0.020 on sss:0).
- Residual structure is still visible: faint boundary steps and within-patch texture over the sphere.
- Cross-half systematic residual of the total + b6 at the medium ROI (sss:0), as a fraction of the mean R0 luminance:
  - C0 19.5 %;
  - C1 3.1 % (independent-half correlation 0.32);
  - C2 2.2 % (correlation 0.09, so mostly the physical-walk Monte Carlo noise).
- The WL139A physical-on-lattice states (`results/coflo139a/diag_medium`, phys_q + Y2 + Yh + b6) are too noisy to resolve structure at this level: residual rms 24 % of the mean, no systematic part detectable.

## Representation and readout (from code, 70c51f37)

- State: `FunctionalField(carrier, 5, 11)`. Per address (patch, direction bin) it holds a tensor-product multilinear hat lattice over the local coordinates q = (u, v, zz, pp), with (5, 5, 11, 11) nodes.
  - Addresses are independent: no continuity is imposed across patch or bin boundaries.
  - Deposits splat flux onto the 16 stencil nodes, which estimates the moments m_i = ∫ φ_i f dq.
- Readout (`FunctionalField.radiance`, used by `TransportCamera.read`):
  - lumped-mass density Σ_i (m_i / ∫φ_i) φ_i(q), divided by patch area × bin projected solid angle;
  - at a lattice edge node the one-sided hat gives m_0 / ∫φ_0 = f(0) + f′h / 3 for a linear f, a gradient-proportional bias that changes sign across a boundary;
  - interior nodes give a local average, a second-order smoothing.
- Address coordinates:
  - sphere patches are an equal-area (φ, y) grid;
  - direction bins are nz = 4 rings, uniform in cos² θ (projected solid angle), times nphi = 16 azimuth sectors around the local azimuthal tangent;
  - zz and pp are uniform in projected solid angle, so the measure normalisation is consistent.
- Seen from the camera at medium-first pixels, the readout direction sweeps across the bins:
  - the ring boundaries (cos θ = 0.25 / 0.5 / 0.75) map to concentric circles;
  - the sector boundaries map to radial lines;
  - the spatial patch boundaries are the (φ, y) grid lines on the sphere.

## Protocol (frozen before the runs, 2026-12-23)

### Hypotheses (each with its distinguishing test)

- H1, lumped-mass readout bias: the readout of the stored moments causes boundary steps and within-address texture.
  - Test: the same states read with (a) the production lumped readout and (b) a consistent-mass readout. The consistent readout applies the exact inverse of the 1-D hat mass matrix along each of the four axes, then evaluates the same hat basis; it reproduces any multilinear field exactly.
  - (c) An address-uniform readout (address total only) is a bound on what the within-address lattice carries.
- H2, representation at this lattice: address-independent hat projection, with no cross-boundary continuity, at the fixed (5, 5, 11, 11) nodes and 4 × 16 bins.
  - Test: physical transport deposited directly on the same lattice (P, light-traced b1 … b6), read with the same camera records under all three readouts.
  - Structure present in P under the consistent readout comes from the representation at this resolution, not from any operator. Resolution itself is not varied (carried constraint).
- H3, intermediate re-projection and resampling: every composed state is projected and redrawn before the next coupling or medium application.
  - Test: C2 (physical medium per application, functional coupling) against P (one physical trace); structure in C2 beyond P.
- H4, v2 medium operator: C1 against C2, beyond C2's noise.
- H5, Monte Carlo noise: structure that does not correlate between independent halves.

### Measurements

- Per-pixel address maps from the camera's x1 records: the modal patch, ring and sector, and the number of distinct patches, rings and sectors per pixel. Pixel classes:
  - spatial-boundary pixels (more than one patch);
  - ring-boundary pixels;
  - sector-boundary pixels;
  - interior pixels (one address).
- Boundary-step excess:
  - For adjacent pixel pairs inside the medium ROI whose modal patch, ring or sector differ, the debiased squared residual step is the cross-half product of the step, s_h0 · s_h1.
  - Its mean minus the same mean over adjacent same-address pairs is the excess. It is reported as a fraction of the mean R0 luminance at the medium ROI: sqrt(max(excess, 0)) / mean.
  - SE comes from patch-clustered resampling.
- Systematic residual (cross-half) and the stats_b debiased rel-L2 at the medium ROI, per arm and readout. The b6 share comes from P's own b6 under the same readout, so every arm has order support b1 … b6.
- Figures:
  - residual maps (mean of halves) per arm and readout, on one scale, with the patch, ring and sector boundaries overlaid;
  - the boundary-step excess per class.

### Arms (sss:0 pose A, Phase D seeds as WL139B main, so the camera records are identical)

| arm | what is composed |
|---|---|
| C0 | WL139 medium everywhere |
| C1 | v2 product everywhere |
| C2 | physical medium everywhere |
| P | physical light-traced outgoing states on the lattice: q = b1, Y2 = b2, Yh = b3 … b5, b6 |

- Readouts: L (production lumped), K (consistent), U (address-uniform).
- Budget:
  - C arms at the Phase D budget (32 × 4,194,304 packets);
  - P at 16× the launches (512 × 4,194,304), so its noise falls about 4× below the WL139A diag;
  - camera 64 spp per half, two halves.
- Reproducibility check: the lumped reads of C0 / C1 / C2 must equal the WL139B main reads within 1e-6 relative (same seeds, same code).

### Reading rules (frozen)

- A step or structure term is "present" when its excess exceeds 2 SE.
- H1 is supported for a class when P (or C1 / C2) shows a present excess under L and the excess under K falls below 2 SE or by more than half.
- H2 is supported for a class when the excess remains present in P under K.
- H3 is supported when C2 − P excess (under the same readout) is present.
- H4 is supported when C1 − C2 excess is present.
- Where two hypotheses cannot be separated, the record says so.

## Focused checks before the run

- Consistent readout on an analytic multilinear field (moments computed exactly): it reproduces the field to round-off, while the lumped readout shows the edge bias f′h / 3.
- Address-uniform readout equals the address mean.
- Lumped readout through the diagnostic path equals `FunctionalField.radiance`.

## Amendment 1 (2026-12-23, before the full run): machine and launch split

- Machine: the owner placed WL139C on the local RTX 5080 (16 GB), not on LabServer69 ("왜 69번 써? 넌 5080 쓰기로 했잖아"). Nothing of WL139C ran on 69.
  - Code: `coflo/` from a frozen export of 70c51f37 (`results/coflo139c/frozen_coflo_70c51f37`, `git archive`).
  - The record stores the resolved package path.
  - Env: `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1).
  - v2 kernel copied from 69 (`results/coflo139a/atom_v2/atom_kernel.pt`, sha256 3543db4c…, the file WL139B used).
- Memory:
  - The diagnostic readouts transform the stored moments in place, chunk by chunk, and restore them from a host copy.
  - The measured torch peak is about 12 GB. It comes from the composition steps and does not depend on packets per launch.
- Launch split, at the same total budgets:
  - C arms 128 launches × 1,048,576 packets (= 32 × 4,194,304);
  - P 2,048 launches × 1,048,576 packets (= 16 × the C budget).
  - The camera records are unchanged (same camera seeds as WL139B main). The composed states use other random streams than WL139B main, and the machine differs.
  - The frozen reproducibility check (lumped reads equal to WL139B main within 1e-6) therefore cannot apply. It is replaced by a statistical check: each C arm's lumped eps at the medium ROI must lie within 2 combined SE of its WL139B main value.
- Focused checks passed on the 5080:
  - selftest: the consistent readout reproduces the analytic multilinear field to 9.5e-7 (float32 moments); the lumped edge bias is 0.0544 against the predicted f′h / 3 = 0.0543; the uniform readout equals the address mean to 1e-7;
  - smokes `results/coflo139c/smoke*`: 15 medium calls, finite reads.
- First full attempt, 03:18–03:21: CUDA out of memory in the C1 single step, at the medium operator's draw (`results/coflo139c/main_failed_oom_0321`, logs kept).
  - Torch had 12.4 GB at the C1 q step. Dr.Jit's malloc cache from the coupling traces was not flushed between steps, and at 64 spp the camera adds to it.
  - Fix: `release_device_memory()` (torch cache and Dr.Jit malloc cache) before and after every coupling, surface response and medium application.
  - P now uses 2,048 launches × 1,048,576 packets, the same total.
  - Nothing else changed.

## Pause (2026-12-23, owner decision)

- Owner, before 03:38:28: "139C는 잠시 중지. Glass Scene을 우선해서 학습 진행해보자." The GPU goes to a glass-scene checkpoint
  for the CoFLO Playground (a tool, not a WL139C measurement).
- The full run `results/coflo139c/main` (relaunched 03:23:42 after the OOM fix) was stopped at 03:38:28 during half 0, after
  the C0, C1 and C2 arms had finished and while the P arm ran. `run.status` records `paused_by_owner`.
- Nothing of half 0 was saved: `run_half` writes its reads only at the end of a half. The log `run_h0.log` (UTF-16) keeps
  the per-step memory probes, for example C2 at 03:32:57 (124.7 s, torch 7.04 GB, peak 11.3 GB).
- The OOM fix held through C0, C1 and C2 of half 0 (C1 single is where the first attempt failed).
- Resuming means rerunning the whole run with the same command; the protocol and Amendment 1 are unchanged.
