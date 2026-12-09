
# Worklog 125 — Implicit Boundary-based Functional Transport

## 2026-12-10 · Research direction and prospective freeze

The owner requested the second research hypothesis after WL124. This is an independent regular batch. It starts from LR3 `bdcf9184` in `codex/wl125-ibft` and uses the local RTX 5080. The question is whether boundary-aware functional communication can preserve joint spatial/angular information when the field is transferred to, consumed by, and projected at another interaction.

### Evidence informing the design

WL115/WL116 show the value and limits of conditional spatial output refinement on the SSS fixtures. WL117 provides the original positive `a` and `c` generator and the synchronized native comparison path. WL118I's joint BMW27 basis showed small angular recovery, and independent positive fitting only partly reduced smoothing. WL119B makes the optical event partition and emitter ownership explicit. WL120 measures room/optical correspondence loss, with unresolved input-field effects. WL121 shows concentration-specific first-flight gains from relationship-centric modeling. WL122 demonstrates that directly composed and consecutively projected operators have different errors. WL123 finds source-information loss smaller than the whole output-chain loss on the two dielectric concentration workloads. WL123A shows that signed first-order output is limited in capacity and positivity. WL123B's interpolation of archived means fails its qualification. WL123C evaluates existing checkpoints at continuous addresses; it has no newly trained continuous communication. WL124's spatial oracles improve, but the final-only learnt variants miss full R1L non-inferiority.

WL125 preserves the native full renderer and tests a new source-to-receiver route. It uses original analytic deterministic Fresnel branches to qualify an independent optical oracle component, authenticates the qualified sharp-panel physical probes, then tests a separately learned SSS route. The optical oracle is an independent component measurement. The learned implementation covers the SSS/opaque room workload.

### Domain, boundary lifecycle and state

Use the unchanged patch lattice. Group each original 2 × 2 angular group into one of 16 domains. Its coordinates are normalized patch u and v, elevation in linear cosine, and azimuth. For a room irradiance component after a Lambert receiver, the state uses spatial coordinates because Lambert reflection discards output-angle dependence by definition.

For normalized coordinate `x` in a domain define `s = 0.5 + n dot (x - 0.5)`. The per-domain plane normal is a uint8 code into a fixed 16-vector L1-normalized dictionary, and the offset is fp16. Plane fitting uses the source-independent free-space endpoint, surface class, material/finiteness, and registered geometry rays. The optical object uses the dominant valid Fresnel exit's room address as a geometry guide. Five threshold samples between .25 and .75 are tested with a minimum 12.5% proposal support on each side. Choose the largest reduction in geometry-feature variance, with a fixed plane when the guide is flat. Current radiance, evaluation queries and camera visibility are outside this fit. There is one plane per coarse domain.

IBFT2 stores one region indicator on each side. IBFT4 stores two linear hats per side in normalized projected distance. Their positive partition of unity allows a discontinuity at the plane and independent slopes on both sides. A ramp can capture smooth variation along the projection and a cut can capture one sharp seam. Oblique normals can couple spatial and angular coordinates. A single plane and two ramps impose measurable limits on multiple disjoint boundaries, angular peaks narrower than the regional support and curved silhouettes. Splitting the plane or increasing the number of regions after results would be another capacity decision.

Use original 64 scalar bins for the main matched transport control. Include a 16-domain scalar arm, a fixed one-axis plane at the same four-coefficient layout, and the eight-child regular subgrid as an upper budget bracket in optical and glossy qualification. Comparisons account for sparse operator memory and every additional boundary, descriptor, factor or temporary payload. Numerical allocation overhead and hardware memory sampling are reported separately.

### Algebra and ownership

Let `L(x,w;s)` be the incident field, where the final argument is the physical light configuration. `b_j = ∫ L phi_j dμ` are **flux moments** from finite physical samples. Their lumped measures are `m_j = ∫ phi_j dμ`. Oracle reconstruction is `sum phi_j b_j/m_j`. Mass-lumping is a positive approximation to inverting a coupled Gram matrix. It exactly preserves constant fields under consistent quadrature and can smooth nonconstant signals. Zero-measure coordinates contribute zero.

In the optical oracle, each relation sample maps through exact Snell/Fresnel branches to an output location. For a mass vector the sampled operator integrates `psi_i(mapped x) T(x) phi_j(x) / m_j` under the input measure, including escaped paths in the normalization. It produces receiving moments. The second operator uses the original cosine-sampled Lambert response and a second free-space flight. The singular local map branches with point correspondence; it is not represented as a smooth angular density. Geometry and material are rebuilt under the tested edit. Runtime applies two resident GPU CSR operators and discards the acquisition rays. Independently traced holdout fields separate first-stage source encoding and reprojection from full sequential composition. The integrated oracle measures a WL122 B1-type path family; an absolute 0.05 component screen does not establish the full dielectric camera HIGH gate.

In the learned ECRO path, `c_j(G)` acts on incident moments, `u = sum c_j b_j`, and `B_q,j = a_j(G)^T u`. The local response is conceptually `a c^T`; free-space `C_G` is a separate fixed operator built from original ray geometry, cosine quadrature and both endpoint stencils. Its rows are receiver moment coordinates. For sender radiance coefficients the scatter weight is `phi_recv(r) * w_r * phi_send(r)`, without sender moment normalization. Then `y_single = sum c_j E_j`. The unchanged native source branch supplies the existing Q/P multi-flight activation. The existing final CAR readout uses `y_single + y_global` with shared original ownership. Candidate supervision combines physical Bq at exact relation hits, projected receiver moments and inherited event-3 physical targets. A positive matched residual generator uses only frozen geometry tokens, boundary metadata and nearby inherited factors. It retains rank 16 and learns both c and a. The inherited CAR checkpoint remains an independent anchor. Retaining the native global path limits state savings even when a local branch is compressed.

```mermaid
flowchart LR
  L[Physical incident sample] --> N[Native directional source moments]
  L --> S[IBFT flux moments]
  G[Geometry and material] --> B[Source-independent boundary and hats]
  B --> S
  B --> M[Learned a and c]
  S --> U[Local activation u]
  M --> U
  U --> O[Outgoing functional sender coefficients]
  O --> R[Original relation rays and both endpoint stencils]
  B --> R
  R --> E[Receiver incident moments]
  E --> Y[Receiver single activation]
  M --> Y
  N --> Q[Preserved native Q and P path]
  Y --> D[Existing CAR HIGH readout]
  Q --> D
  L0[Physical LOW] --> I[Image]
  D --> I
```

### Development qualification and primary replication

The 5080 smoke ran two-trial float64 optical operator composition, positive analytic boundary and occluder contracts, the WL123C E2_T1 pinned-ray inspection, matched physical label generation, a short differentiable sparse communication train, and full camera prefix/lookup integration at 64². Native source and activation replay matched the original within 4.44e-8 relative L1 on N5. Distinct-source superposition was within 3.8e-8 before final linear readout, and zero was exact. These are development checks. Primary runtime and physical gates are fixed in [protocol125.json](../../experiments/ecro_ibft125/protocol125.json).

```powershell
& C:/Projects/ReST-GI/external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_ibft125/run125.py C:/Projects/ReST-GI/results/ibft125/primary
```

Primary evidence uses independent quadrature and physical draw seeds. Its input manifest records archive hashes, exact checkout, runtime and driver. Each stage writes a completion marker. A new seed attempt starts the deterministic training trajectory if the previous attempt did not finish. Source geometry and two registered lights each are distinct across the 32 training and eight validation geometries. The original procedure is available for reproduced states, and the planned rigid edit measures actual boundary and coefficient changes.

## 2026-12-10 · Optical precision diagnostic declaration

In the primary raster references the second-receiver split L1 is about 12–16% on LZ/S, and the 48-proposal room operator has a potential sampling-variance floor. Before attributing the composition result, run a separately labelled precision diagnostic on the same S/LZ cases. Object proposals increase from 512 to 2,048 per domain, room proposals from 48 to 384 per cell, and physical reference proposals from 4,194,304 to 8,388,608 per half. Keep all candidate and comparison layouts, lights, stages and physical measures. Report whether these changes account for the failure and preserve primary outcomes separately. The diagnostic emits the original 128-pixel VTL lens view of the isolated component and the peak location, neither of which changes the frozen primary decision.

## 2026-12-10 · Optimization sensitivity declaration

CAR1 reached the registered plateau. CAR2 improved the matched holdout composite by 1.50–1.59% in the final checkpoint window, above the 1% plateau rule. Run a separate CAR2 replay with the identical source archives, initial seed, loss, optimizer, case order and four arms. Evaluate at a minimum of 6,144 and maximum of 8,192 updates with the same 512-step checkpoints and 1% rule. Render F4_W0, N5_W0 and N8_W0 at the unchanged image protocol for each longer-horizon arm. This is a diagnostic of optimization sensitivity. The primary checkpoint and measurements are kept, and the diagnostic does not expand the architecture or tune on FRESH images.

For the sharp panel, an independent nonnegative least-squares diagnostic uses the same geometry boundary and the same fit/held ray split to estimate how much the lumped accumulation contributes. The per-source optimized coefficients are oracle-only and cannot establish the source-linearity claim. The optical precision diagnostic also records physical input flux outside the centre-frame hemisphere.

### Render-loop cleanup correction

The first primary renderer wrote both qualified F4_W0 streams before stopping in per-view cleanup. A benchmark edit had captured the prefix of the render-loop local name and attempted to release nonexistent variables. Restore cleanup of the render state and its actual representation map. The saved F4_W0 arrays and all preceding evidence are reused by the resumed runner. No estimator, gate, target, model, camera, or timing sample was changed.
