
# Worklog 124 — Functional Spatial Refinement

## 2026-12-10 · Research direction and design freeze

The owner proposed replacing CAR-16’s 16 spatial child factors with a learned continuous output over the same active sub-cell. This is a regular worklog because it introduces a distinct representation and asks whether it can replace CAR-16 under a controlled comparison. The experiment branches from `ecro_lr3_adapter` at `a9dcb5d0` into `codex/wl124-fsr`. The owner selected the local RTX 5080. Implicit Boundary-based Functional Transport remains a reserved direction.

### Representation

Let j denote the dense 4 × 4 sub-cell, x its normalized coordinate, and d one of the 64 original angular bins. The original weight w_j blends the dense factor with the active term, a tensor product of degree-one spline basis functions.

```text
CAR:  B(x,d;s) = (1-w_j) a_sub,j(d)^T y(s) + w_j a_child,j,address(x)(d)^T y(s)
FSR:  B(x,d;s) = (1-w_j) a_sub,j(d)^T y(s) + w_j Σ_k φ_k(x) [A_j,k(d)^T y(s)]
y(s) = y_single(s) + y_global(s)
```

The two spline resolutions use 3 × 3 and 4 × 4 knots. FSR9 uses 56.25% of CAR’s active coefficients. FSR16 matches the active coefficient count. The basis uses fixed uniform knots with zero per-geometry knot parameters. The learned head has a shared MLP and an eight-dimensional embedding per knot. Its inputs are the frozen ECRO geometry token, original direction embedding, parent positional embedding and geometry descriptor, and knot descriptors derived from the original geometry-only child descriptor samples. It generates RGB rank-16 factors through softplus. Convex weights and nonnegative activations preserve nonnegative radiance. Zero and superposition follow from the linear source application. Continuity is local to each active sub-cell. The original support and blend can still produce jumps across sub-cell and patch boundaries.

The matched discrete arm trains the same MLP with a 16-entry learned position embedding and the exact native child descriptors. Both trained arms use the same optimizer, physical coordinates, train/validation geometries, light indices, and freeze policy for each seed. Seeds 1 and 2 freeze their own CAR1 or CAR2 checkpoints through the shared transport path. The supervised outputs are event 3, events 4–24, and their sum. Each arm selects the checkpoint by its own validation HIGH error from the same maximum optimization exposure. Keeping the backbone fixed isolates the output parameterization and makes feasibility conditional on information available in the current activation.

```mermaid
flowchart LR
  SRC[Original source table] --> U[Original c and parent sender u]
  U --> BQ[Original intermediate Bq]
  BQ --> CG[Original geometry relation gather C_G]
  CG --> Y1[Single HIGH activation]
  U --> GP[Original Q and P]
  GP --> YG[Global HIGH activation]
  Y1 --> Y[Shared receiver activation y]
  YG --> Y
  G[Geometry and material token] --> CAR[CAR 16 child factors]
  G --> FSR[FSR 9 or 16 knot factors]
  Y --> D[Dense 4 by 4 radiance]
  Y --> CAR
  Y --> FSR
  CAR --> PC[One addressed child]
  FSR --> FUNC[Four-tap continuous query]
  X[Camera path capture with spatial coordinate and angular bin] --> PC
  X --> FUNC
  PC --> W[Original CAR geometry weight and dense blend]
  FUNC --> W
  D --> W
  LOW[Original physical LOW] --> FRAME[Image]
  W --> FRAME
```

### Stage A · Selection-only physical characterization

I used independent halves of the archived 32 × 32 WL115 transport integrals on six SELECTION fixtures. The pilot retains up to 384 high-variation rows per fixture where every fine cell has at least 98.5% valid draws. Across fixtures the median spatial range was 0.43–0.74 times the row mean. The median ratio of larger to smaller directional gradient energy was 1.47–3.21. Median curvature is not estimated by this pilot. Pooled finite-difference second-to-first RMS was 1.36–1.50, including Monte Carlo noise. The outer one-cell ring held the sampled maximum in 52–87% of rows. These deliberately selected rows identify stress patterns and do not estimate their scene prevalence.

| Fixture | Split RMS | Constant | PC16 | FSR9 | FSR16 |
|---|---:|---:|---:|---:|---:|
| F0 | .0681 | .1660 | .0780 | .0719 | .0681 |
| F1 | .0507 | .1110 | .0617 | .0628 | .0573 |
| F2 | .0629 | .1752 | .0957 | .0999 | .0846 |
| F3 | .0964 | .1687 | .0856 | .0776 | .0771 |
| SEQ_A_lift_3 | .0676 | .1443 | .0744 | .0701 | .0672 |
| SEQ_C_independent_3 | .0488 | .1075 | .0600 | .0681 | .0556 |

The pilot uses footprint integrals with the exact integrated hat design. PC16 and the splines were each fit to one reference half and evaluated against the other. FSR16 was better than PC16 on these six selected fixtures, while FSR9 was mixed. Compact support and nonnegative blending made bilinear hats a tractable choice for anisotropic variation with bounded interpolation cost. Degree-one affine terms lack the local freedom seen in the pilot. Radial functions or higher-order splines would change the conditioning and query stencil and are outside this fixed capacity ladder.

WL118I evaluated a joint local spatial/angular basis and reconstruction. This model changes the spatial output only while keeping the angular bin fixed. WL123A’s signed first-order residual lacked a positivity guarantee. WL123B interpolated previously estimated cell averages. WL123C queried pretrained discrete heads between addresses. WL124 supervises newly generated positive coefficients using fresh radiance at fixed, jittered positions.

### Contracts, estimator and execution

Stage B fits physical point targets at a fixed position, samples the original angular bin and traces the original physical probe under the WL115 validity measure through event 24. The independent test positions and path replicas allow paired comparisons. The primary metric includes the split reference and fit noise, and preserves negative signed cross-error if Monte Carlo variation exceeds the resolution of the fit. Inference never reads these physical point banks. Validation draws use independent path halves. Outside learned point qualification the approved 3% image gate retains the original full-image WL115 masks, region definitions and budgets.

The experimental renderer precontracts tiles of source-independent factors into compact RGB knot values on the GPU. Each query evaluates only the active child or the four neighboring knots, after the original LOW capture. The first affine projection is split into spatial/geometry and angular parts for both matched arms. Mitsuba imports the CUDA table directly, and the receiver state uses the inherited renderer’s capture coordinates and bins. The stage comparison times geometry builds, source updates, coefficient generation/contraction, individual HIGH lookup, full frames, and measured memory with the same hardware and schedules.

Development validation on the 5080 used an F0 point bank with 36,864 coordinates per split and 128 draws per half. The split RMS was 5.75%, while the signed cross-errors were small and negative for all three fits. The primary freeze increases path draws to 512 per half without changing the basis or thresholds. A representative 8,192-coordinate, four-light training shard ran in 6.7 s. A separate two-geometry development check trained and rendered all three heads. Development GPU tests reproduced the inherited activation exactly on N5 and matched direct and precontracted output within 3.0e-7 relative error. The point result and small training smoke establish estimator and execution bring-up only.

The frozen settings, criteria, and repeat counts are in [protocol124.json](../../experiments/ecro_fsr124/protocol124.json). The runner records the exact commit, input hashes, renderer versions, and stage timings. Reproduce with the local CUDA environment:

```powershell
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_fsr124/run124.py C:/Projects/ReST-GI/results/fsr124/primary
```

## 2026-12-10 · Execution amendment 1

The measurement path now applies the inherited geometry blend to the active RGB coefficients once after contraction. The partition of unity makes this commute with continuous evaluation. PC16 uses one child tap for active queries and FSR uses four knot taps. Both use a masked dense fallback. This common execution optimization avoids paying for an extra full-rate dense gather on active queries. It changes neither the factors nor the fitting and decision rules. Geometry/source state and coefficient ownership are the same.

The initial freeze at `2804eceb` supplies point generation, fitting and training. This amendment supplies the bench and renderer. No primary runtime or image result existed when the amendment was applied. The repeated 5080 GPU contract measured preblend differences of at most 2.39e-7 absolute and direct versus precontracted differences below 3e-7 relative. The original and amended contract reports are kept separately.

The paired historical comparison audit and reviewer export run after the original primary suite completes. They check the existing CAR1/CAR2 paired streams, compare the learned heads and the physical oracle at common held coordinates, verify coordinate permutation and revisit behavior, and assemble comparison figures and reproducibility files.

Benchmark accounting records the resident relation layout, shared-network weights and buffers, original decoder descriptors and device-side patch/address arrays alongside RGB tables, factor tiles and allocator peaks. Single-arm benchmarks contract the required dense fallback and active table. The coarse isolation arm remains in the full quality suite.

## 2026-12-10 · Stage B physical qualification

The five frozen fixtures each contributed 36,864 fit and 36,864 disjoint held positions. Each bank used two independent halves of 512 direction/path draws per position. Geometry-only selection included floor, sphere and other-material domains, with all 64 retained angular bins. Held energy coverage was 100% on the sampled domains, and the probes recorded zero inside-origin or below-floor violations. Total point sampling and fitting took about 621 s on the local RTX 5080.

The following are noise-debiased relative RMS percentages for unblended active-domain output. Historical controls use the original physical U tables. Matched PC16 and FSR use the same newly generated fit points.

| Fixture | Historical coarse | Historical dense 4 × 4 | Historical CAR-16 | Matched PC16 | FSR9 | FSR16 | Reference split noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| F4 · HELD_SEEN | 28.98 | 10.07 | 5.05 | 3.48 | 1.90 | 1.03 | 4.00 |
| N5 · corner contact | 22.66 | 9.41 | 5.41 | 4.28 | 3.14 | 2.29 | 3.76 |
| N6 · centre contact | 43.17 | 11.48 | 8.58 | 5.36 | 4.04 | 3.60 | 7.29 |
| N7 · 8 mm lift | 24.12 | 6.23 | 3.36 | 1.53 | unresolved | unresolved | 3.29 |
| N8 · 45 mm lift | 30.04 | 6.99 | 4.44 | 2.23 | 1.07 | unresolved | 3.78 |

Both spline configurations pass the frozen held-point L1 and flux checks in all five fixtures. Raw held L1 is lower for both in all five, including the noise-limited cases. FSR9 uses 9 versus 16 coefficient vectors per bin and domain. FSR16 improves the signed cross-error in all five at the same local coefficient count. The signed estimates below zero for N7 and FSR16 on N8 are retained in the raw evidence and do not resolve their absolute RMS. The largest 99th-percentile KKT residual across these fits was 7.34e-6. FSR9 also lowers raw boundary-band L1 on all five fixtures. FSR16 slightly increases this value on N6 (7.05% versus 7.03% for PC16). This supports representation efficiency within the sampled active domains. Rate, accuracy of the shared learned activations, and the original complete-image gate are separate measurements.

The supplemental review includes a reserved-seed held light on the fixed N5 geometry and camera. This independently varies illumination from geometry, with its own paired reference and 256², 1,024-spp diagnostic workload. It does not enter the frozen acceptance counts.

## 2026-12-10 · Learned training and execution

The RTX 5080 generated all 96 training and 16 validation geometries with four lights per geometry. The frozen geometry/source snapshots supply descriptors and activation inputs. New physical targets use 8,192 exact positions per geometry, 64 paths per training query and two independent 128-path validation halves. Training targets took 709.6 s and validation targets 275.6 s. The frozen-backbone batch used the common OWN objective, 2,048 positions per optimizer step, and the same sampled geometry, light and positions for each arm.

| Frozen CAR seed | Matched steps | PC16 validation relative L1 | FSR9 | FSR16 | Optimization wall time |
|---|---:|---:|---:|---:|---:|
| 1 | 12,288 | 5.922% | 5.885% | 5.883% | 138.8 s |
| 2 | 14,336 | 5.868% | 5.840% | 5.839% | 161.5 s |

All three arms plateaued under the frozen rule on both seeds. Training OWN loss fell from about 0.0144 to 0.0111 for seed 1 and 0.0142 to 0.0110 for seed 2. The heads have 44,464 / 44,408 / 44,464 trainable parameters for PC16 / FSR9 / FSR16. Peak allocated PyTorch memory during head optimization was 70.6 MiB per training process after shared activations were cached to host.

The bench measures a synchronized, randomly ordered single-arm workload of 256 × 256 pixels at 64 spp for each frame, with seven repetitions per arm and seed after one warmup. Isolated HIGH lookups use the same capture layout at 16 spp, three launches per repeat. Geometry edit rebuilds the registered SEQ_E contact-slide state. The light update changes source intensity on the resident SEQ_E start geometry. Times are medians. The warm state inventory below includes the representation payload. Driver memory includes the device's shared process load. Raw geometry-stage keys inherited from WL117 end in _ms but were converted to seconds for JSON alongside the other phases.

| Seed | Arm | HIGH lookup ms | Complete frame ms | Light update to frame ms | Geometry edit to frame ms |
|---|---|---:|---:|---:|---:|
| 1 | PC16 | 0.332 | 48.91 | 69.55 | 1052.32 |
| 1 | FSR9 | 0.531 | 47.36 | 64.29 | 1038.89 |
| 1 | FSR16 | 0.526 | 47.47 | 69.97 | 1067.59 |
| 2 | PC16 | 0.305 | 48.46 | 70.30 | 1059.01 |
| 2 | FSR9 | 0.530 | 47.95 | 65.15 | 1060.00 |
| 2 | FSR16 | 0.572 | 48.47 | 70.96 | 1048.17 |

| Arm | Active RGB MiB | Dense + active + lookup layout MiB | Itemized resident transport payload MiB |
|---|---:|---:|---:|
| PC16 | 13.72 | 28.77 | 336.93 |
| FSR9 | 7.72 | 22.77 | 330.92 |
| FSR16 | 13.72 | 28.77 | 336.93 |

FSR9 reduces active RGB payload by 43.75%, the complete readout representation by 20.9%, and the listed full transport payload by 1.8%. Light-update coefficient generation, materialization and contraction took 6.36–6.37 ms on FSR9 versus 12.02–12.62 ms on PC16, with the FSR9 node descriptors adding approximately 0.46–0.49 ms. The isolated lookup increases by 60–74% for FSR9 and 58–87% for FSR16. FSR9 light-update-to-frame improves by about 7–8% with complete-frame and edit changes under 4%. Its frozen execution boundary passes on readout state alone. FSR16 does not demonstrate the required 10% benefit in any measured dimension.

Shared geometry preparation dominates first edited frames. The registered edit uses approximately 27–28 ms for context, 65–76 ms for relation rays, 48–51 ms for dense descriptors, 48–51 ms for support, 101–103 ms for child descriptors, and approximately 684–709 ms for the first frame on the newly built context. Median PyTorch peaks are about 572 MiB on light updates and 2,545 MiB on geometry edits across all arms. Driver sampling finds no repeatable peak reduction. The trial JSON retains timing spread, per-stage components, raw state categories and memory samples.

## 2026-12-10 · Integrated quality and decision

The primary runner completed in 2,676 s. It rendered two trained seeds and two paired 4,096-spp, 512 × 512 streams per view for 3 HELD_SEEN and 16 FRESH views. FRESH includes the eight original SEQ_E geometry states. The maximum relative LOW pairing error was 1.22e-8. The historical CAR checkpoint reproduced the archived CAR1/CAR2 HIGH streams within 1.98e-8 relative L1. Historical trained B1/B2, inherited coarse and dense outputs, and the original physical dense and CAR streams are all reported.

| Seed | Arm | Median near HIGH L1 | R1L failing windows | Complete historical gates |
|---|---|---:|---:|---:|
| 1 | Historical CAR1 | 2.422% | 3,010 | 0 / 19 |
| 1 | Matched PC16 | 2.442% | 10,852 | 0 / 19 |
| 1 | FSR9 | 2.439% | 10,321 | 0 / 19 |
| 1 | FSR16 | 2.442% | 10,166 | 0 / 19 |
| 2 | Historical CAR2 | 2.446% | 4,234 | 0 / 19 |
| 2 | Matched PC16 | 2.483% | 20,026 | 0 / 19 |
| 2 | FSR9 | 2.474% | 19,757 | 0 / 19 |
| 2 | FSR16 | 2.470% | 19,708 | 0 / 19 |

The integrated evaluation uses historical B1/B2 for WL115 learned R5 and PC4-oracle for its physical counterpart. The original analysis with matched-PC R5 is preserved in `quality.json`, and the historical-control analysis is `quality_historical.json`. The prospective matched acceptance comparisons still use PC16. Changing the historical R5 comparator does not change the combined absolute gate outcome in this suite. The original physical CAR oracle passes every requirement in 2/19 views.

Both splines meet the matched near HIGH, opaque HIGH, silhouette, and off-target error limits in 38/38 evaluated view/seed pairs. Each exceeds the allowed local R1L failing-window count in 4/38. For FSR9 those pairs are seed 1 F4_W2 (95 → 102) and SEQ_E state 4 W0 (494 → 523), and seed 2 N7_W0 (613 → 701) and N7_W2 (199 → 245). FSR16 exceeds the limit in seed 1 F4_W2 (95 → 140) and N5_W2 (1,088 → 1,212), and seed 2 N7_W0 (613 → 678) and N7_W2 (199 → 219). Aggregate window counts improve slightly against the matched arm, and the historical trained CAR counts remain substantially lower than the newly fitted arms. The N5 near crop shows a persistent positive HIGH residual along the floor contact in the three matched heads. The comparable change more often appears in small regions and residual maps than in the complete LOW+HIGH images.

On N5_W0 the paired physical event-3 and event-4–24 images measure the two OWN outputs separately. Single-output near HIGH L1 is about 2.95–3.11%, global-tail error about 2.42–2.47%, and numerical closure of the two learned images is below 2.9e-8 relative L1. The reserved same-geometry light gives near HIGH L1 of 4.430% and 4.346% for FSR9 across the two seeds, compared with 4.432% and 4.352% for matched PC16 and 4.398% and 4.322% for the historical anchor. The original 512-pixel mask helper had a size-bound erosion in this 256-pixel supplemental diagnostic. The diagnostic now evaluates its unchanged world-space near predicate directly. The primary masks and images are preserved.

At the exact held probe positions, the matched learned heads give 5.66–13.77% L1 across arms/fixtures, while paired physical fits give 2.91–6.89%. Limited spline expressivity alone cannot account for this gap. The current frozen activations, geometry-only coefficient generator and sampled OWN training pipeline have not been separately intervened on, so the gap does not identify which of them binds. FSR9's physical boundary-band benefit does not establish global continuity. The candidate is continuous inside an active sub-cell, and the original geometry-weighted support and patch boundaries remain.

### Architecture verdict

| Question | Bounded finding |
|---|---|
| Physical representation efficiency | **Supported** on the sampled active domains. FSR9 uses fewer local coefficients with improved held-point fidelity. FSR16 improves held-point fidelity at the same coefficient count. |
| Learned representation viability | **Trained and executable.** Both seeds plateau and meet broad image error margins. Both spline configurations miss full learned non-inferiority on R1L. |
| Execution efficiency | **Supported for FSR9 readout storage.** The complete readout is 20.9% smaller, and whole listed transport payload is 1.8% smaller. The individual HIGH lookup is 60–74% slower. The complete light-update improvement is 7–8%, and no peak-memory gain was resolved. FSR16 misses the execution-benefit criterion. |
| Absolute physical adequacy | **Not demonstrated.** Both FSR arms pass 0/38 complete original gates. The qualified historical learned CAR anchor also passes 0/38 under this suite. |
| Preserved ECRO contract | **Supported in tested scope.** Native activation equality, baseline replay, support-off, permutation invariance, ownership closure, exact zero and distinct-source superposition are verified. Maximum decoded source-superposition relative error is 1.94e-7. Revisited contracted tables reproduce within 5.83e-7 relative. |

**Replacement decision: not supported for the tested spline family and frozen backbone.** FSR9 qualifies as a compressed experimental decoder on the sampled domains. The comparison leaves open the achievable image accuracy under alternate continuous supervision or separately isolated shared-activation constraints. Implicit Boundary-based Functional Transport remains a reserved research direction.

### Reproduction and evidence

Point targets and learned runs use the `2804eceb` freeze. Render and benchmark execution use the amended path from `48531889` with the complete state inventory at `2a991739`. Historical R5 replay uses `6e1627c4`, and the separate decoded-source contract is `5f4b1626`. The input manifest identifies all archived training geometry snapshots, references, checkpoints and renderer versions. Raw targets, stage markers, checkpoint/resume files, paired image arrays and audit logs are under `C:/Projects/ReST-GI/results/fsr124/primary`.

[Reviewer packet](../../evaluation/124/index.html) includes shared-scale residual maps, near crops, radial profiles, separate OWN views, training curves, stage costs and the full paired regional metrics. The [packet manifest](../../evaluation/124/manifest.json) hashes the portable files. Run the main script as shown above, then run `finish124.ps1` with the same output path and the Stage A JSON produced by `characterize124.py` on `results/ecro_sr115/primary/stageA/conF` to reproduce the reviewer package.
