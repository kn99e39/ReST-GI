# WL120 pre-freeze development notes (development runs are not evidence)

All development runs used LabServer69 with development seeds (seed120 base + 80, or the dev120.py base 1209000000) and reduced budgets,
except where noted. Roots: ~/rest_oc120/dev (smokes, dev120.py), devrun, devchain1, devchain2, devB3, devchain3, devdbg.

## Values seen before the freeze (exposure)
- dev120.py smokes (S V0 at 4 and 64 spp, LZ V0 64, M V0 32, L V0 32, LZ VCL 32): ROI-mean ratios of every OCQ arm to WL119B pt. At 64 spp on
  S_V0: ocq_x 0.9976 (receiver) / 1.0003 (floor caustic); floor caustic ocq_S1 0.9693, ocq_S2 0.9973, ocq_S4 1.0012, ocq_Sd1 1.0013;
  first-order coarse_m1 map 0.9020. LZ_V0 receiver ocq_x 0.9942; LZ_VCL annulus ocq_x 0.9995, ocq_S1 0.9991. These are ROI means at low
  spp, not the debiased block metric; the primary seeds differ.
- Lens class-2 reads: 44 % of the branch throughput on TIR-carrying branches (LZ_V0, 64 spp); residual throughput after 16 internal
  reflections 0.17 % (-> KMAX 32 with a 1e-6 truncation; residual 3e-5 afterwards).
- E1 development run (jobs120 e1 sph, dense reference kappa 256): C8 bin 1.085 / patch 0.350; F1_8 0.662 / 0.455; F1_dense 0.585 / 0.501;
  X8 0.685 / 0.555; EXC8 0.698 / 0.542; opq8 0.340 / 0.091; dense-reference A/B noise 0.252 (bin). The arms read on the ECRO state rays
  (C8, F1_8, X8, EXC8, opq8) are deterministic given the WL119A state-ray seed 86001 and the held-out C2 lights, which the primary run uses
  as well: these development values are effectively the primary values of those arms against a kappa-256 reference.
- Bench development run (64 spp reads): S_V0 / LZ_VCL G lookups 4 ms per 2^20 reads; OCQ_x 86 ms (LZ_VCL), OCQ_x_all 230 ms, OCQ_m1 L72_m4
  20 ms; internal hits per read 8.7 (LZ_VCL); class-2 reads per camera sample 0.052 (LZ_VCL); map m1 bytes (coarse_m4 4.6 MB, spr_m4
  73.4 MB, L72_m4 15.5 MB, L72x4_m4 247.7 MB). The camera rays per pixel-sample were not inspected before the ray-budget rule was set.

- Development chain 3 GATE1 (1/16 budget: 32 spp per seed; development seeds), debiased block metric on the gated ROIs:
  S_VCS floor caustic: G 0.127 (f8_m4) to 0.481 (coarse_m1), all INADEQUATE; ocq_x 0.004; ocq_S1 0.091 (INADEQUATE), ocq_S2 0.022,
  ocq_S4 0.007, ocq_Sd1 0.007; m1_spr_m4 0.041, m1_f8_m4 0.025 (ADEQUATE), m1_coarse_m1 0.131, m1_coarse_m4 0.146, m0 maps 0.16-0.36.
  S_VCC ceiling: ocq_S1 0.532, ocq_S2 0.237, ocq_S4 0.120 (+-0.048), ocq_Sdd1 0.113, ocq_x 0.054 (+-0.045); G 0.0-0.15 (mostly
  PRECISION_LIMITED). S_V0 receiver - caustic: every arm <= 0.14 (G coarse 0.14; ocq_S1 0.038), all NOT_EVALUABLE at this budget.
  GATE1 outcome at this budget: B gate pass, H_MAP INCONCLUSIVE, input INCONCLUSIVE (no stop).

- Development chain 3 E1 (sphere; kappa-1024 dense reference with development seeds; Cpush with development seeds): Cpush bin 0.0104
  [0, 0.029] / patch 0.0023; C8 1.040 / 0.257; F1_8 0.691 / 0.539; F1_dense 0.589 / 0.504; X8 0.713 / 0.612; EXC8 0.723 / 0.600;
  opq8 0.341 / 0.090; dense-reference noise 0.140 / 0.038. Seen after the H_COMPOSE (c) rule was written.

- Development chain 3 final labels at 1/16 budget (precision-limited; not evidence): optical CONDITIONAL, H_MAP INCONCLUSIVE, input
  INCONCLUSIVE, output NOT_SUPPORTED, H_EFF CONDITIONAL, H_REUSE CONDITIONAL, H_COMPOSE INCONCLUSIVE, lens SUPPORTED; Phase 1 not
  demonstrated. The chain ran end to end (B, maps, D1, GATE1, D2: 38 jobs, E, final) with 0 failed jobs.

- Development chain 3 descriptive rows (1/16 budget) seen before the freeze: LZ_VTL through_focal c1_S1 0.436, c1_S4 0.096, c1_Ddd1
  0.027, c1_Ddd4 0.007 (LZ_P_VTL 0.471 / 0.104 / 0.025); LZ_VCL annulus ocq_x 0.005, ocq_S1 0.062, ocq_S4 0.007, G lens 0.31 / 0.20,
  m1_L72_m4 0.035, m1_L72x4_m4 0.024; LZ_rot_VCL annulus canonical maps 0.027 / 0.016; M_V0 receiver - caustic ocq_S1 0.001, G coarse
  0.077; L_V0 receiver ocq_S1 0.014; bench ray ratios 0.053 (S_V0) and 0.130 (LZ_VCL) against the 0.25 budget set earlier.

## Decisions taken after development values (before the freeze)
1. **Input interface (design change).** The design's input interface was the receiver-side gather on the ECRO state rays (C8). The E1
   development values showed that the 8-ray quadrature cannot carry the focused first-event dielectric field (C8 1.085 bin), whatever the
   sender representation. The candidate's input interface became the light-side push through the exact correspondence (Cpush); C8 stays
   as a descriptive arm. The dense reference was raised from kappa 256 to 1024. The H_COMPOSE (c) rule (Cpush vs opq8 + 0.02 at patch and
   bin level) was written after opq8's development value was seen and before any Cpush value.
2. **H_MAP rule details** (storage-matched comparison, S_G_MAX = 6,291,456 B, paired floor-caustic CIs) were coded after the coarse_m1 map's
   development ROI ratio (0.90 at the floor caustic) was seen.
3. **Contract-test tolerances (stageB120).** Development chains 1-2 failed tests whose tolerances ignored Mitsuba's float32 / ray-offset
   precision: (a) T3 (float64 analytic sphere): TT differs by ~0.15 mm / 1e-3 rad because Mitsuba spawns every secondary ray ~1e-4 m off the
   surface; the test became a 99th-percentile characterisation (5e-3 m, 1e-2 rad, 5e-3 tau; S105 2.7 mm at q99 near its critical angle);
   (b) T1 (enumeration vs the native BSDF chain): identical on the sphere and the slab (<= 2e-8), but deep TIR chains in the faceted lens
   diverge chaotically (development: 4 of 262,137 chains > 1 mm; aggregate branch mass equal); the test became shallow-branch frequencies +
   >= 98 % exit identity within 1e-2 + aggregate mass; (c) T6 (reciprocity): the nearest-ray matching picked the wrong branch on closed
   triangular orbits in the sphere; now the same branch index is compared from the exact exit point, branches with <= 2 internal
   reflections, >= 98 % within 1e-2 and q99 |d tau| <= 1e-2 (round trips carry two ray offsets: 69 % within 1e-3, 99.5 % within 1e-2);
   (d) T7 (rigid transforms): map plumbing tested at order 0 (first-order finite-difference derivatives amplify float32 coordinate
   differences at branch discontinuities); exact enumeration >= 95 % identity within 1e-2 (development 0.985-0.990); (e) T11: >= 99 % within
   1e-3 m / 1e-2 (pose-dependent ray offsets); (f) T5: 1e-3 (grazing float32 refraction on the lens mesh at IOR 1.0: 2e-4 rad);
   (g) T12: <= 0.5 % re-validated exit states at sharp edges. Development chain devB3: all tests pass under the final tolerances.
4. **External ladder extended to 3.125 cm (level 8).** The ceiling reads see the floor caustic through the sphere, and the development
   ceiling values (ocq_S4 0.120) showed that the relocated resolution requirement (the room representation of the caustic) is not
   characterised by the 25 / 12.5 / 6.25 cm ladder. Level 8 (3.125 cm) was added to the OCQ external ladder and to the class-1 through-lens
   diagnostic (c1_S8) to measure how far the requirement moves. The input-sufficiency rule now treats any refined level (2, 4, 8) as
   CONDITIONAL; this change was made after the development values above and can change the input label (and the STOP_INPUT branch) of the
   primary run. The H_MAP byte-matched rule was left unchanged (at matched slot counts the development maps are far better than the
   grid; at matched bytes they are not clearly better: matched-slot results are reported descriptively).
5. **Execution.** Final analysis rows computed per view in a process pool (the single-core version was too slow for 19 views x all ROIs
   x arms with bootstrap); GATE1 restricted to the gated ROIs; primary concurrency raised from 3 to 4 processes for D1 / D2 (development:
   3 processes used 12 GB and 85-91 % GPU on the lens views).
6. **Bugs fixed** (development): enumerate_branches padding width for IOR 1.0 (early break); CorrMap.save without its directory; E1 numpy on
   one CPU core (-> torch on the GPU); final labels after a stop (STOP_B -> NOT_EVALUABLE, STOP_MAP / STOP_INPUT -> later stages NOT_RUN);
   H_MAP without map rows -> NOT_EVALUABLE.

## Pre-freeze adversarial review (2026-12-06, no new measurement) and dispositions
Five read-only reviewers (physics, maps / E1, rules / statistics, brief compliance, execution) reported 50 findings; one refuter per
finding re-read the code (snapshot of the reviewed state): 39 CONFIRMED, 9 REFUTED, 2 UNCERTAIN. Dispositions (index: verdict ->
action):
- 0 (physics summary, CONFIRMED): no physics / estimand defect in the OCQ reads; correction of record: the WL119B lens PLY has
  Mitsuba-computed vertex normals (smooth shading; measured on LZ: shading vs facet normal mean 0.12 deg, max 0.46 deg), not facet
  normals as lens_b's docstring says; OCQ, pt and the references use the same shading frames -> documented (corr120, plan section 3).
- 1 (CRN wording, CONFIRMED) -> docstrings corrected: pt120 and the OCQ arms use independent streams (CRN only among OCQ arms).
- 2 (unrouted throughput, CONFIRMED) -> per-pixel aux images 'drop' / 'thr' and the per-ROI unrouted share.
- 3, 15 (H_COMPOSE (c) asymmetric / vacuous, CONFIRMED) -> (c) rescored: Cpush_D at a declared 2^18 pairs per light, one realisation,
  against opq8 on ECRO's own state rays, paired bootstrap CI non-inferiority (+0.02), sphere and lens, patch and bin; (a) documented as
  a structural premise (not a runtime test).
- 4 (X8 chain noise, CONFIRMED) -> documented (X8 descriptive).
- 5, 40, 36 (state-ray provenance, CONFIRMED) -> the kappa-8 arms now use ECRO's own state rays (default_rng(86001) over N x K lanes);
  Stage C control gaps documented (X / EXC descriptive; built ECRO fields not read: Phase 2; single flight not re-measured).
- 6 (map stencil across absent branches, REFUTED: declared design, tau -> 0 is the physical limit) -> an interim one-sided-difference
  change was reverted; maps keep state-validity masking.
- 7, 43 (E1 resume, CONFIRMED) -> skip on the json, written last.
- 8, 20, 23 (optical label forced NOT_SUPPORTED by zero-signal ROIs; multiplicity, CONFIRMED) -> O contract on material ROIs only
  (class-2 share >= 0.01, finite statistics, launch-jackknife SE) at a familywise Bonferroni z; non-finite eps -> NOT_EVALUABLE.
  Development chains 1-3 could not show this: at 1/16 budget every row used the block-bootstrap fallback.
- 9 (Phase-1 cost conjunct vacuous, CONFIRMED) -> H_EFF must be SUPPORTED; missing bench -> NOT_EVALUABLE.
- 10, 25 (relocation and storage form, CONFIRMED) -> refined room fields charged in the ECRO slot form; relocations named in the gate;
  room-field and glass-table construction estimates and the push cost measured in the bench.
- 11 (H_MAP storage / practical field, CONFIRMED) -> H_MAP labelled object-local; practical arms map x S<l> for every map within the
  storage bound; H_MAP_practical (brief Q3) required in the Phase 1 gate.
- 12 (lens (ii) storage, CONFIRMED) -> storage-matched against the lens grids.
- 13, 26 (H_MAP frontier crossing; STOP_MAP stops all, CONFIRMED) -> NOT_SUPPORTED only by dominance (a grid of equal or smaller
  storage at least as good); STOP_MAP stops only the maps.
- 14 (H_REUSE single pair, CONFIRMED) -> every evaluable pair must keep ADEQUATE; PRECISION_LIMITED -> INCONCLUSIVE.
- 16, 17 (missing inputs; blocker naming, CONFIRMED) -> NOT_EVALUABLE paths; NOT_RUN separated from blockers; causes from the rules.
- 18 (materiality / lens ROIs, REFUTED: WL119B measured LZ_VCL annulus 0.43, floor_near 0.19 class-2 shares) -> the lens decision
  ROIs were nevertheless made mechanical (every material ROI of LZ_V0 and LZ_VCL), removing the post-exposure choice.
- 19, 22, 48 (references not anchored, CONFIRMED) -> pt120 vs the camera's class-2 HIGH on every material ROI, c1_pt1 vs class-1 HIGH
  on the through ROIs, Q vs P for LZ_rot_VCL (WL119B Stage A rule); an unqualified reference makes dependent rows not evaluable.
- 21 (E_cam missing, REFUTED: fig120 renders it) -> a descriptive eps_cam per row added.
- 24 (bench views, CONFIRMED) -> S_V0, S_VCS, S_VCC, LZ_VCL.
- 27 (level 8 without hypothesis, CONFIRMED) -> rationale stated (relocation measurement, not a rescue); protocol text regenerated.
- 28 (development exposure, CONFIRMED) -> listed in the protocol; development E1 lights 96-127 from now on.
- 29 (TIR / F4c, REFUTED: F4c is class-1 HIGH; TIR-heavy ROIs carry ~0 class-2) -> camera TIR and F4c buckets kept; per-ROI shares
  reported (descriptive).
- 30 (lens E1 unused, CONFIRMED) -> in H_COMPOSE (c).
- 31 (reference independence, REFUTED) -> no change.
- 32 (lens identity thresholds trigger a global STOP_B, REFUTED: one candidate; dev rates far below the thresholds) -> an interim
  per-object scoping was reverted; STOP_B stays global.
- 33 (controls without decision role, CONFIRMED) -> protocol 'controls': the null views enter the O-contract scan; O_V0 descriptive.
- 34 (output docstring, REFUTED) -> per-level semantics kept, wording clarified.
- 35 (point estimates, REFUTED for the old scoring) -> the new (c) is CI-based anyway.
- 37 (no external-geometry reuse view, REFUTED: out of the H_REUSE scope) -> LZ_P_V0 added as descriptive Stage E evidence only.
- 38, 49 (stops not implemented, CONFIRMED) -> STOP_ORACLE / STOP_REUSE final markers; STOP_EXPLICIT structural; plan and protocol agree.
- 39 (seed regime, CONFIRMED) -> ROOT/DEV recorded, a mismatch refused; final checks every camera-pass seed.
- 41 (glass-table estimate, CONFIRMED) -> warm-up, production width (2 chunks of 2^22 lanes), labelled estimate.
- 42 (ERR trap in $(...), UNCERTAIN) -> substitutions end in '|| true'; flock on ROOT; TERM / HUP trap stops the process group.
- 44 (SCALE 0, CONFIRMED) -> numeric 1..64.
- 45 (CUDA import in final, UNCERTAIN) -> views120 (pure data); the analysis imports no CUDA library.
- 46 (bench wall time / exclusivity, CONFIRMED) -> labelled wall time; GPU apps recorded before / after; contention-measured timings
  labelled.
- 47 (hashes not verified, CONFIRMED) -> DEV 0 starts verify the code against protocol/oc120.json and the inputs against their hashes.
- Also found while amending: stageB120's final print crashed on the new 'groups' entry after contract.json was written (development
  chain 4, retry passed) -> fixed.

## Development chain 4 (after the review amendments; development seeds, 1/8 budget: 2 launches per seed; E1 development lights 96-127)
Seen before the freeze (development exposure):
- Stage B: every contract test passed (sphere, lens, slab groups). GATE1: b_gate passed (z 2.99 over 18 tests; the jackknife path
  exercised). S_VCS floor caustic: ocq_x 0.0003, ocq_S1 0.097 (INADEQUATE), ocq_S2 0.024, ocq_S4 0.006, ocq_S8 0.002; m1_coarse_m1
  0.155, m1_coarse_m4 0.174, m0_coarse_m1 0.394; practical map arms m1_coarse_m1_S1 0.207, m1_coarse_m4_S1 0.223, _S2 0.187; G f8_m4
  0.150, spr_m16 0.194. S_VCC ceiling: ocq_S1 0.53, ocq_S2 0.23 (INADEQUATE), ocq_S4 0.09 / ocq_S8 0.018 (PRECISION_LIMITED), maps
  0.05-0.07 (PRECISION_LIMITED). S_V0 receiver - caustic: every OCQ level <= 0.023 (ADEQUATE), maps 0.026-0.046, m0 0.06-0.07.
- E1 (development lights): sphere Cpush_D 0.044 bin / 0.016 patch (one realisation), opq8 0.337 / 0.092, C8 (ECRO's own state rays)
  1.13 / 0.32, Cpush_D - opq8 -0.29 [-0.32, -0.27] (bin); lens Cpush_D 0.021 / 0.000, opq8 0.350 / 0.094, C8 2.20; push 0.25-0.29 s per
  light at 2^18 pairs, 1.2-1.7 s at 2^22 (under contention).
- Bench: ray ratios exact 0.053 (S_V0), 0.305 (S_VCS), 0.046 (S_VCC), 0.130 (LZ_VCL); map 0.013 / 0.075 / 0.011 / 0.024; GPU exclusive.
- Final labels at this budget (not evidence): optical NOT_SUPPORTED, H_MAP INCONCLUSIVE, input INCONCLUSIVE, H_EFF CONDITIONAL,
  H_REUSE NOT_SUPPORTED (label-preservation rule), H_COMPOSE INCONCLUSIVE, lens NOT_EVALUABLE.
- The optical NOT_SUPPORTED came from O-contract failures on four small-share ROIs (S105_V0 walls, S_moved_V0 walls, L_V0 ceiling, S_ZC
  walls) and five reference-contract failures; with 2 launches per seed the launch-jackknife SE was unreliable (e.g. L_V0 ceiling: jackknife
  SE 0.015 vs block-bootstrap SE 0.095; several SEs exactly 0).
- Full-budget check (development seeds, 512 spp = 16 launches per seed; views S105_V0, L_V0, S_moved_V0): every material ROI passed the O
  contract and the reference contracts (e.g. L_V0 ceiling ocq_x 0.031 +- 0.088, energy 0.979 +- 0.019). No rule was changed for this.
- H_REUSE: at 1/8 budget the label-preservation rule failed on S_moved_V0 receiver - caustic (m1_coarse_m4: 0.043 at S_V0, a marginal
  ADEQUATE with a block-bootstrap value of 0.065, vs 0.065 at S_moved_V0) and on LZ_rot_VCL floor_near (m1_L72_m4: 0.039 at LZ_VCL vs 0.055
  at the rotated pose) while T7 / T11 passed; at full budget S_moved_V0 m1_coarse_m4 is 0.070-0.075 on its receiver ROIs.
  Decision taken after these values (disclosed): label preservation measures how the representation's adequacy depends on the
  configuration, which reuse cannot remove; it is not a test of reuse. H_REUSE now compares reused and rebuilt state: state level T7 / T11,
  scene level the canonical map through the rigid transform vs the same map rebuilt in the translated scene (S_moved, LZ_moved; 4 maps
  added to stage M; arms rb_<map>), paired on the same reads, CI upper bound <= 0.01 on every material ROI. Label preservation is reported
  descriptively. Rotation rests on T7 (a rebuilt lens map is not definable in the WL119B lens layout at a rotated pose).
- Concurrency: D1 and D2 raised from 4 to 6 processes (GPU memory ~3.4 GB per camera pass, ~2 GB per E1 job; 6 processes at 100 % GPU).
- Development chain 5 (same budget, the final code) checks the rebuilt-map path end to end; a second adversarial review (4 lenses +
  refuters) reads the amended code before the freeze.

## Correction to earlier items of these notes
- Item 5 of "Decisions taken after development values" ("primary concurrency raised from 3 to 4") and disposition 13/26 are superseded:
  the runner now schedules up to 6 processes under an estimated GPU-memory budget (below).
- Item 6 ("STOP_MAP / STOP_INPUT -> later stages NOT_RUN") describes the development-time fix; in the frozen chain STOP_MAP stops only
  the maps (see below) and STOP_INPUT stops the chain.
- Disposition 14 (H_REUSE every-pair label preservation) is superseded by the reused-vs-rebuilt rule (development chain 4 section).

## Development chain 5 (the reuse-control maps added; development seeds, 1/8 budget, D1 / D2 at 6 processes)
- Stage B, maps (17 incl. the 4 rebuilt in the translated scenes) and D1 ran; GATE1 as chain 4 (b_gate passed; H_MAP / input
  INCONCLUSIVE). In D2 six lens camera passes ran at once and filled the 24 GB GPU (24,227 MiB at 99 % for ~1.5 min); the two
  LZ_moved_VCL passes then hung for four hours (100 % CPU, 0 % GPU, no output). Run alone, the same passes finished in 30-50 s (32 and
  64 spp), so the hang followed the memory exhaustion, not the new code path. The chain's TERM trap did not act because bash defers a
  trap while a foreground child runs; the process group was killed by hand.
- Changes (execution only): the runner schedules by an estimated GPU-memory budget (lens camera pass 5 GB, other camera pass 3.3 GB,
  E1 3.5, bench 6, maps 3, references 2.5, contract 3; budget 20.5 GB of 24) and kills a job after 2 h (it then fails and is retried
  once); the chain runs long steps in the background with `wait`, so TERM / HUP / INT stop the group at once.

## Second adversarial review (2026-12-06, read-only, no new data)
Four reviewers (rules; analysis; E1 / bench / jobs; execution / protocol) reported 32 findings on the amended code; refuters checked 20
(16 confirmed, 0 refuted; the other 12 could not be checked by a refuter because of a usage limit and were checked by hand against the
code). Dispositions:
- Lens transfer could never be SUPPORTED / CONDITIONAL (confirmed, high): the mechanical lens ROI set included LZ_V0 annulus (0 full
  blocks) and floor_near (5), whose rows use the block bootstrap, so their reference stayed unqualified and their arms NOT_EVALUABLE ->
  the lens decision ROIs are the material ROIs with launch-jackknife support; the excluded ones are listed; a measured ocq_S<l*>
  failure on a qualified ROI is no longer hidden by an unqualified one.
- Phase-1 blocker attribution (confirmed): H_EFF names 'computational cost' only when an adequate configuration fails a cost bound
  (otherwise 'external-field sufficiency' or unresolved evidence); the optical label is CONDITIONAL only when H_MAP is measured CONDITIONAL
  / NOT_SUPPORTED and ocq_x is ADEQUATE on every gated ROI (INCONCLUSIVE otherwise); a Stage B failure only on a reference contract makes
  optical NOT_EVALUABLE ('reference not qualified'); derived labels (H_MAP_practical without a decisive map, optical derived from H_MAP)
  name no blocker of their own.
- The O scan ignored the reference qualification (confirmed) -> it covers material jackknife rows with a qualified reference; the rest
  are listed as not scanned; the contract-scan support (launch jackknife) is now stated in the frozen texts.
- STOP_MAP had no effect (confirmed) -> implemented: map arms leave H_EFF, the practical frontier, STOP_ORACLE and lens (ii); H_REUSE
  (stored maps) NOT_RUN. The H_MAP precedence (SUPPORTED > CONDITIONAL > NOT_SUPPORTED) is stated.
- Stop markers came from pre-override labels (confirmed) -> STOP_ORACLE / STOP_REUSE derive from the final labels.
- H_REUSE could be SUPPORTED without a lens pair (confirmed) -> at least one evaluable pair per translated object.
- eps_cam / var_ratio used a different block set on bootstrap rows (confirmed) -> not reported for bootstrap rows.
- Seed key collision crc32 % 997 of S_VCS and S_ZC_l129 (confirmed) -> unique per-view keys (views120.view_key, linear probing;
  only S_ZC_l129 changes).
- Temporaries matched the analysis globs (confirmed) -> hidden (dot-prefixed) temporaries and exact-name globs.
- The protocol described the reverted map-stencil rule (confirmed) -> text corrected.
- gpu_exclusive read True on a failed query (confirmed) -> None when unknown; pids with non-numeric memory kept.
- The glass-table warm-up used other kernels (unverified, checked by hand: true) -> warm-up with the timed arguments.
- Development exposure record incomplete (confirmed) -> chain 4, the full-budget check, chain 5 and both reviews listed.
- DEV 0 accepted with SCALE > 1, and OC120_DEV defaulted to evidence outside the chain (unverified, true) -> refused; regime() also
  checks the frozen 512 spp for DEV 0. The full-budget check was confirmed to have run on development seeds (stored dev = 1).
- ALLDONE after a failed final analysis (unverified, true) -> FAILED; stale analysis / verdicts removed before the final analysis.
- Input hashes not frozen, code checked only at start, relative ROOT, refusals without a marker, inherited lock fd, raw hash list not
  produced, development roots packaged without notice (unverified, true) -> input sha256 in the protocol and verified at DEV 0 starts,
  code re-verified before every stage, absolute ROOT, ROOT/REFUSED, lock fd closed in children, raw-result sha256 list written by the
  chain, regime shown in the package (development roots refused unless forced).
- D2 memory risk (unverified, true; it caused the chain-5 hang) -> the GPU-memory budget above.

## Development chain 6 and the third (diff-focused) review
- Chain 6 (the second-review fixes; development seeds, 1/8 budget): every stage completed, 0 failed jobs; D2 under the memory budget
  peaked at 16.7 GB (mean GPU utilisation 62 %); H_REUSE reused-vs-rebuilt pairs 12 (sphere) + 8 (lens), every difference within
  +-4e-4 (SUPPORTED at that budget); the lens decision set excluded LZ_V0 annulus and floor_near as intended; 16 figures and the raw-result
  hash list were written. Its O-contract failures (S_moved_V0 walls, L_V0 ceiling, S_ZC_l128 walls) are the 2-launch jackknife artefact
  already resolved by the full-budget check. No rule was changed for these values.
- Third review (two reviewers on the diff, refuters; no new data): 15 findings, 11 confirmed, 4 refuted. Fixed: the H_EFF blocker cause
  is passed to Phase 1 only without a chain stop; a measured O failure now precedes a reference-only gate failure in the optical label
  (also under STOP_B); the 'external-field sufficiency' cause of H_EFF is judged over the evaluated practical arms only; the class-1
  reference contract uses the launch-jackknife support like class 2 (excluded ROIs listed); regime() also checks the E1 results' dev
  flag and light set; the package refuses a development root before copying anything; a refused duplicate launch leaves the live ROOT
  untouched (lock first); refuse() stops the GPU logger; bench exclusivity requires a successful compute-apps query. Refuted (no change):
  the optical blocker skip, the 'missing' input hash (the chain refuses on it), the off-gate reference failure being descriptive.
