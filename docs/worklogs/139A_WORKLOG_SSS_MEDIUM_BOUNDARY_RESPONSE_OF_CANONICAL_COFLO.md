# Worklog 139A — SSS medium-boundary response of the canonical CoFLO framework

> Append-only execution record. Written for the research owner and later agents.

## Authorization and classification (2026-12-22)

- The owner proposed fixing the SSS sphere problem before WL140 and approved this batch as **WL139A** ("그래 139A로 진행해", 2026-12-22).
- WL139A is a dependent follow-up of WL139 Stage 2 Phase D. Phase D is frozen and complete (protocol dc7ef390, results 1071d105), so the problem cannot be fixed inside it as an amendment. WL139's frozen verdicts and records stay unchanged.
- WL140 (mesh carrier and scalable state) has not started; it starts only on the owner's order.
- Machine: local RTX 5080 (allowed for WL139 by the owner). Branch `ecro_lr3_adapter`. Raw output `results/coflo139a/` (gitignored); reviewer artifacts `evaluation/139A/`.

## Brief (written by the agent on the owner's instruction; the owner may amend)

### Problem

WL139 Phase D, secondary rows on the WL101 SSS sphere's own pixels (camera rays that first hit the medium boundary, 12,227 pixels at 256 × 256):

| band | eps | SE | n_eff | energy ratio | verdict |
|---|---|---|---|---|---|
| n1 | 0.188 | 0.017 | 24 | 1.045 | INADEQUATE |
| n2 | 0.099 | 0.007 | 65 | 1.033 | INADEQUATE |
| n ≥ 3 | 0.104 | 0.003 | 140 | 0.926 | INADEQUATE |
| total | 0.107 | 0.006 | 56 | 0.988 | INADEQUATE |

- At these pixels every band, n1 included, is read from the medium's outgoing states: q for n = 1, the Single-flight state for n = 2 and the Global states for n ≥ 3. n1 involves no generator; it is the learned medium kernel M applied to the physical source state.
- The surface pixels lit through the medium are ADEQUATE (surface ROI n ≥ 3 0.020; surface → medium → surface sequence 0.0087).
- In the B2c development check the same reading already gave eps 0.168 (NOT_EVALUABLE at that precision), while the boundary totals of M s matched physical b_1 within 0.4 %.

### Current-state facts relevant to the fix

- `ScatterKernel` (coflo/transport/medium.py): entry → exit address kernel K0 with first-moment entry terms g. The within-address exit distribution (5 × 5 spatial × 11 × 11 angular nodes) is a mixture of 16 shared node modes weighted by the **exit address only**; it does not depend on the entry address or on the incident state.
- At medium-first pixels the CoFLO readout covers orders 1 … D − 1. R0 there is the original pt100 renderer with D = 6 (h = events 3–6). The Phase D protocol declared this ("truncated the same way, or the deficit is reported").
- Historical SSS lineage (ECRO, WL100–WL113): first and second camera interactions were physical, so the sphere's own pixels were not the problem. The recorded failure was the HIGH overbrightness at the sphere–floor contact. Its blocking mechanism was the spatial resolution of the higher-order outgoing radiance on the lowest-ring patches (4 × 4 sufficient post hoc). The Mandatory SSS Gate stayed NOT_RESOLVED (WL112, WL113). Phase D did not score the contact region separately.

### Required development

1. **Attribution** (development diagnostics, not evidence). Separate the n1 error into lattice representation and readout (physical b_1 on the same lattice, read at x1), the learned kernel (learned against physical b_1 in state space), and within the kernel its address totals against its within-address exit profile. Separate the n ≥ 3 energy deficit into the declared order-D truncation and the rest.
2. **Fix** in the canonical package `coflo/`, matched to the attribution. The fix must be general: no sphere-specific or scene-specific shortcut, no physical fallback that hides the learned medium response (M_ball stays the declared physical part and is reported separately), and no change to WL139 checkpoints for agreement. A retrained medium kernel is a new checkpoint; the WL139 kernel is kept.
3. **Frozen requalification** on protocol frozen before any evidence run:
   - primary: the sss medium-boundary ROI (n1, n2, n ≥ 3 with the truncation handled as declared, total) at the WL139 Phase D configurations and poses, and the sphere–floor contact region of the historical gate;
   - regression: every WL139 Phase D primary row of the sss family not worse under the frozen delta rule, and I5 bitwise requalification;
   - the WL139 metric (stats_b debiased, 0.05, SE ≤ 0.015, n_eff ≥ 20) unchanged.

### Scope boundary and DO NOT

- Do not change other families' learned components, the generator architecture or Phase D results.
- Do not import experiments/ into `coflo/`; do not reintroduce model86; do not start WL140 work (mesh carrier, state scaling).
- No uncontrolled capacity sweeps: any representation change is decided from the attribution and recorded before the frozen run.
- No automatic successor batch.

## Stage 1 — attribution diagnostics (development, not evidence)

- Script `experiments/coflo139a/diag_medium.py` (sss:0 pose A, two halves, seeds 1391000 / 1491000, Phase D scale: 32 launches × 4,194,304 packets, 64 spp camera records). Output `results/coflo139a/diag_medium/`.
- All rows are read through the same camera records at x1 (first hits on the medium boundary) and scored with the WL139 metric against the Phase D R0 of sss:0 on the Phase D medium ROI. They are development rows, and no threshold or design was frozen on them before they were seen.

| row | eps | SE | n_eff | energy | three-state |
|---|---|---|---|---|---|
| n1, Phase D production vs R0 | 0.188 | 0.017 | 24 | 1.045 | INADEQUATE |
| n1, learned q (M_scat + M_ball of the production source) vs R0 | 0.189 | 0.017 | 24 | 1.045 | INADEQUATE |
| n1, physical b_1 on the same lattice vs R0 | 0.000 | 0.000 | 24 | 1.004 | ADEQUATE |
| n1, learned q vs physical b_1 | 0.144 | 0.038 | 23 | 1.040 | INADEQUATE |
| n1, physical within-address profile × learned address totals | 0.000 | 0.000 | 24 | 1.023 | ADEQUATE |
| n1, learned profile × physical address totals | 0.181 | 0.018 | 24 | 1.023 | INADEQUATE |
| n1, learned q with the physical spatial marginal | 0.063 | 0.006 | 24 | 1.002 | PRECISION_LIMITED |
| n1, learned q with the physical angular marginal | 0.174 | 0.020 | 24 | 1.069 | INADEQUATE |
| n1, physical spatial marginal × physical angular marginal | 0.019 | 0.017 | 24 | 1.018 | PRECISION_LIMITED |
| n1, physical spatial marginal × learned angular marginal | 0.078 | 0.010 | 24 | 0.995 | INADEQUATE |
| n2, physical b_2 vs R0 | 0.066 | 0.032 | 65 | 0.987 | PRECISION_LIMITED |
| n2, Phase D production vs physical b_2 | 0.103 | 0.021 | 62 | 1.047 | INADEQUATE |
| n ≥ 3, physical b_3..b_5 vs R0 (events 3–6) | 0.087 | 0.016 | 140 | 0.918 | INADEQUATE |
| n ≥ 3, physical b_3..b_6 vs R0 | 0.029 | 0.026 | 140 | 1.005 | PRECISION_LIMITED |
| n ≥ 3, Phase D production vs physical b_3..b_5 | 0.075 | 0.031 | 131 | 1.009 | PRECISION_LIMITED |

- Address totals over the whole medium boundary agree: learned 5.569 / 3.768 / 2.526 against physical 5.572 / 3.771 / 2.527 (R, G, B; half 0).
- The sampled ballistic term reads 1.6 × 10⁻⁸ at the visible pixels of this view: transmitted light does not reach the side the camera sees.
- The flux-weighted total-variation distance between the learned and the physical per-address spatial marginals is 0.090 (both halves).

**Attribution.**
- The lattice and the readout carry b_1 at x1 without measurable error.
- The kernel's address totals are right. The n1 error is in the within-address exit profile, which in the WL139 kernel depends on the exit address only.
- Most of it is the spatial marginal, i.e. where within the exit patch the light leaves, which depends on where it entered. The angular marginal carries the rest.
- A product of the two physical marginals (no within-address correlation) reaches 0.019. The structure therefore needs entry-dependent spatial and angular marginals; it does not need their joint correlation.
- The n ≥ 3 energy deficit at medium pixels is mostly the declared order-6 truncation (0.918 → 1.005 with b_6 added).
- n2 and the remaining n ≥ 3 difference of production against the physical states pass through the same exit profile (Single-flight and Global states read at x1).

### Design decision (against the brief's goal, recorded before any learned candidate exists)

- `MediumOperator.set_conditioned_profiles(spatial, angular)` (coflo/transport/medium.py) replaces the exit-only profile by entry-conditioned profiles:
  - spatial[p, s_in, p', t]: the exit spatial node distribution (5 × 5) given the entry patch p, the entry spatial node s_in (7 × 7 of the incident lattice) and the exit patch p';
  - angular[p, a', w]: the exit angular node distribution (11 × 11) within exit address a', given the entry patch.
  - M_scat mixes them with the actual incident flux. The exit spatial (angular) marginal at a' is the K0-weighted mixture over entries, and the node values are the product of the two marginals times the unchanged address total. Address totals, K0, g and M_ball are unchanged.
  - Without conditioned profiles the operator is exactly the WL139 operator.
- Size for the sss asset (72 boundary patches, 4,608 addresses): spatial 19 M and angular 120 M floats. The application costs two einsum contractions per call.
- `profile_statistics` (coflo/training/medium_training.py) accumulates the matching walk statistics: exit flux by entry patch, entry spatial node (hat weights of the entry point), exit patch and exit spatial node, and by entry patch, exit address and exit angular node.
- Next check: the structure's ceiling with empirical tables from physical walks in place of networks (`diag_medium.py oracle`). Only if it is adequate is a learned profile network trained.

### Stage 1 continued (2026-12-22) — ceilings of conditioned structures and self-tests (development, not evidence)

All rows: n1 at x1 against the Phase D R0 of sss:0 on the Phase D medium ROI, WL139 metric, two halves (seeds as in diag_medium.py). Oracle rows use tables from physical walks in place of networks. Self-test rows use scratch scripts that sample physical walks from the production lattice source s itself (`local.draw`, 32 × 4,194,304 packets per half) or reweight uniform walks by s's within-address density. None of these rows is evidence for a learned result, and none fixes a threshold or a design.

**Oracles (`diag_medium.py oracle`, uniform walks, the WL139 kernel's K0 mixture weights and address totals).**

| structure of the exit profile | n1 eps | SE |
|---|---|---|
| spatial[entry patch, entry spatial node, exit patch] × angular[entry patch, exit address], 4 refreshes | 0.107 | — |
| same, 16 refreshes | 0.103 | — |
| same with exits by exit ring / exit bin | 0.099 / 0.114 | — |
| same, walks entering from the light direction | 0.168 | — |
| spatial[entry patch, exit address] × angular[entry patch, exit address], 16 refreshes | 0.065 | 0.009 |
| same, 64 refreshes | 0.063 | — |
| same, walks entering from the light direction | 0.093 | — |
| same + first entry-moment terms (linear in the entry coordinates' first moments) | 0.104 | 0.013 |

- The first design (spatial conditioned on the entry spatial node and the exit patch, recorded above) is superseded. Even with the exact light-specific mixture weights from walks of s it reaches 0.157: the exit spatial marginal must be conditioned on the exit address.
- First entry-moment terms make the profile worse; a linear response to the entry moments does not describe it.

**Self-tests (walks from s).**

| row | n1 eps | SE | energy |
|---|---|---|---|
| physical walks from s (joint profile, walk totals) | 0.017 | 0.005 | 1.003 |
| product of the exact per-address spatial and angular marginals × walk totals | 0.014 | 0.002 | 1.007 |
| exact joint profile × the WL139 kernel's address totals | 0.050 | 0.005 | 1.018 |
| product of exact marginals × the kernel's address totals | 0.043 | 0.003 | 1.022 |
| spatial/angular[entry patch, exit address] tables from walks of s, exact weights / K0 weights | 0.043 / 0.045 | 0.003 / 0.005 | |
| same tables from uniform walks, exact weights / K0 weights | 0.062 / 0.066 | 0.009 / 0.011 | |
| product of exact marginals × totals from uniform-walk tables: no entry moments / linear / linear with g capped at ±0.5 | 0.054 / 0.062 / 0.063 | 0.011 / 0.011 / 0.010 | |

- Per-address L1 distance to the walk totals (fraction of the total): WL139 kernel 0.052; uniform-walk tables 0.110 (no entry moments), 0.127 (linear), 0.105 (linear, capped). The kernel's coefficient g sits at |g| > 0.45 for 50 % of its K0 mass; a linear model would need |g| > 0.5 for 71 % of the uniform-table mass.
- Flux-weighted TV distance between the K0 mixture weights and the exact weights over entry patches: 0.052.

**Attribution, revised.**
- The n1 error has two independent parts:
  - the within-address exit profile (dominant: 0.188 → about 0.06 with entry-conditioned tables);
  - the kernel's per-address totals: about 5 % L1, which alone leaves a floor of about 0.04–0.05.
- Correction of the first Stage 1 reading: the row "physical within-address profile × learned address totals 0.000" does not show that the learned totals are adequate. The light-traced b_1 behind it is noisy enough that the debiased metric absorbs the totals error (SE reads 0). The deterministic rows above, with the same totals, read 0.043–0.050.
- Correlation between the spatial and angular marginals within an address costs nothing measurable (product 0.014 against joint 0.017). The first Stage 1 reading of that point stands.
- The K0 mixture weights cost little (0.043 → 0.045, 0.062 → 0.066).
- Both the profile and the totals depend on the within-address entry distribution of the actual incident state, which uniform-entry statistics with first moments do not carry (light-specific tables 0.043 against uniform 0.062; table totals 11 % L1). The response is non-linear in the entry coordinates.
- Which entry coordinates matter (spatial position against direction within the bin) is being tested by reweighting uniform walks with s's within-address density. A first run gave no entry density 0.125, angular only 0.127, spatial only 0.069 ± 0.016, full 0.085 ± 0.058. A second seed gave spatial only 0.030 ± 0.027 and spatial × angular product 0.000 ± 0.012, so that estimator's variance is too large to separate the cases. A run with 4× the walks follows.

**Which part of the incident within-address distribution the response needs (low variance).** Physical walks are drawn directly from variants of the lattice source s (32 × 4,194,304 packets per half, no reweighting). Each variant keeps part of s's within-address distribution, and the variants are read at x1 with their own joint profile and totals:

| packets drawn from | n1 eps | SE | energy |
|---|---|---|---|
| s itself (joint spatial × angular nodes) | 0.018 | 0.004 | 1.003 |
| spatial marginal × angular marginal (product per address) | 0.042 | 0.007 | 0.997 |
| spatial marginal, uniform in-bin direction | 0.058 | 0.010 | 0.989 |
| angular marginal, uniform in-patch position | 0.142 | 0.015 | 1.046 |
| address total only (uniform within the address) | 0.133 | 0.015 | 1.038 |

- The medium response at n1 depends on the incident state's joint within-address distribution:
  - the entry position within the patch matters most (0.133 → 0.058);
  - given the position, the in-bin direction adds (→ 0.042);
  - their correlation inside the address adds again (→ 0.018).
- The correlation is geometric. The carrier's frame is per point (the sphere normal at the entry point), so light from one world direction enters at in-bin coordinates that vary with position.
- Any address-level summary of the incident state therefore leaves at least about 0.04 at n1. The WL139 kernel uses the address flux and four first moments, and both its exit profile and its totals carry this loss.
- Architecture.md requires S to preserve joint spatial and directional endpoint information and forbids lossy bottlenecks. The WL139 M_scat input is such a bottleneck.

### Design decision 2 (2026-12-22, supersedes the conditioned-profile design above)

M_scat becomes a learned atom-level response, matching the current optical implementation pattern (position/direction/flux atoms, learned response):
- **Atoms.** M draws its atoms from the incident state at full lattice resolution (`FunctionalField.draw`, cell then node within the cell). M_ball and M_scat use the same atoms.
- **Network** (`AtomScatterKernel`). For each atom it takes the continuous entry point, normal and direction in the asset frame, and gives:
  - the scattered albedo per channel;
  - the exit patch distribution (a categorical over the medium's boundary patches, from pair features of the atom and each exit patch);
  - the exit bin distribution given the exit patch;
  - the exit spatial (5 × 5) and angular (11 × 11) node distributions given the exit address, as a product within the address (the self-tests show no measurable cost of the product form).
- **Sampling.** Each atom deposits at one exit node sampled from the channel-mean distribution, with per-channel weights p_c / p̄. M_scat is then sampled like M_ball, with the same packet budget.
- **Training.** Maximum likelihood on physical walks with continuous uniform entries over the boundary (entry position uniform in the patch, direction uniform in projected solid angle over the hemisphere). Each walk's exit stages are weighted by its scattered throughput per channel. The lattice-projection targets of the node stages are the bilinear hat weights of the exit coordinates. The albedo is regressed on the per-walk scattered throughput (0 for unscattered exits, which belong to M_ball).
- **Unchanged.** M_ball, the WL139 `ScatterKernel` path and its checkpoint stay as they are; `MediumOperator` keeps the WL139 behaviour bit for bit for a `ScatterKernel`. The Global generator's differentiable training path (`scattered_rows`) is not changed by this decision.
- **Rejected.**
  - Deterministic evaluation at incident-node resolution: about 11 M × 4,608 pair evaluations per application.
  - A low-rank entry basis: translating near-field exit bumps need a rank of the order of the resolvable entry positions.
- **Ceiling.** With a perfect network, this operator is the "s itself" row (0.018).

## Stage 2 — atom-level kernel development (2026-12-22, development, not evidence)

- Dev kernels were trained with `diag_medium.py train_atom` on the WL139 kernel's fixture (WL100 sss train row 0, lighting 0), seed 1391500, 4,194,304 walks per refresh, refresh 500, batch 32,768. Each was applied to the production source s of sss:0 pose A by `diag_medium.py atom`: Phase D scale, 32 launches × 4,194,304 atoms, M_ball on the same atoms.
- Hybrid rows (scratch `atomdiag*.py`) run physical walks and the kernel on the same atoms of s and cross their address totals, exit spatial marginals and exit angular marginals.
- Cost: M_scat 1.6–1.8 s per 4 M-atom launch (51–58 s per 32-launch application); M_ball 0.12 s per launch. Training: 20 k steps in 11 min (v1), 40 k in 24 min (v2, v3).
- The ceiling is the physical walks on the same atoms: n1 0.017–0.018. Address-level physical product form: 0.014.

| kernel | n1 eps vs R0 | SE | energy | address totals L1 vs walks |
|---|---|---|---|---|
| v1: hidden 128, product per atom | 0.053 (hybrid run, other seed: 0.063) | 0.006 | 1.015 | 0.017 |
| v2: bin / node heads 256 × 3, Fourier position features, product per atom | 0.062 (hybrid run: 0.054) | 0.007 | 1.007 | 0.012 |
| v3: v2 + angular head conditioned on the exit spatial position, sampled at the node coordinate | 0.074 (hybrid run: 0.072) | 0.010 | 0.972 | 0.012 |
| v3 kernel, conditioning position drawn from the node's hat (v3t) | 0.055 | 0.007 | 0.996 | — |
| v3t with 128 launches (4 ×) | 0.064 | 0.006 | 0.995 | — |

| hybrid (n1 eps) | v1 | v2 | v3 |
|---|---|---|---|
| kernel totals × walk marginals | 0.027 | 0.020 | 0.020 |
| walk totals × kernel marginals | 0.053 | 0.020 | 0.060 |
| kernel spatial, walk angular and totals | 0.044 | 0.020 | — |
| kernel angular, walk spatial and totals | 0.035 | 0.017 | 0.068 (kernel totals) |
| product of the kernel's own address-level marginals × its totals | — | 0.025 | 0.064 |

- v2: each part (totals, spatial marginal, angular marginal) is at the ceiling on its own, but the kernel's joint output reads 0.054 against 0.025 for the product of its own marginals. A per-atom product mixed over atoms builds a within-address spatial–angular correlation that the physical response does not show (physical joint 0.017 against product 0.014).
- v3 conditioned the angular head on the exit position. Sampling at the node coordinate is outside the training distribution for the end nodes, and the angular marginal broke (0.068). Drawing the conditioning position from the node's hat restores 0.055 but does not reach the ceiling.
- Four times the atoms does not lower the error (0.055 → 0.064). The residual is systematic, not Monte Carlo noise of the single-node deposits.

### Stage 2 continued — v3t diagnosis, v4 and v5 (2026-12-22, development, not evidence)

- Hybrid rows now come from `experiments/coflo139a/atomdiag.py KERNEL_DIR` (same atoms of s, physical walks against the kernel; 2 halves).
- v4 (`KCFG[4]`, `angular_given_spatial="exit"`): the angular head is conditioned on the exit patch's table row, the exit bin centre direction and the exit position uv in the patch (with sin / cos of uv·π·2^k, k < 4), and on no atom features. Training 40 k steps in 26 min; M_scat 59 s per 32-launch application.

| hybrid (n1 eps vs R0) | v3t | v4 |
|---|---|---|
| physical walks (ceiling) | 0.018 | 0.018 |
| kernel | 0.065 | 0.041 |
| kernel totals × walk marginals | 0.020 | 0.020 |
| walk totals × kernel marginals | 0.057 | 0.039 |
| product of the kernel's own address-level marginals × its totals | 0.061 | 0.045 |
| walk product of its own marginals | 0.014 | 0.014 |
| kernel spatial and totals, walk angular | 0.024 | 0.024 |
| kernel angular and totals, walk spatial | 0.062 | 0.041 |

- v4 applied by `diag_medium.py atom` and scored: n1 atom-level M_scat + M_ball against R0 0.038 (SE 0.008, n_eff 24, energy 0.986), the lowest of the dev kernels so far.
- In both kernels the totals (0.020) and the spatial marginal (0.024) are near the ceiling. The residual sits in the angular marginal (v3t 0.062, v4 0.041).
- The joint output is no worse than the product of the kernel's own marginals (v3t 0.065 / 0.061, v4 0.041 / 0.045). Conditioning the angular head on the exit position removes the spurious cross-atom correlation seen in v2.
- v2's angular marginal, conditioned per atom on the atom's pair features, was at the ceiling on its own (0.017). v4's exit-only angular head drops the entry dependence; v3t kept the atom features but had neither the exit table row nor uv Fourier features.
- v5 (`KCFG[5]`, `angular_given_spatial="exit_pair"`): v4's exit features plus the atom's encoded pair features. Chain `experiments/coflo139a/chain_v5.sh` (detached, task `wl139a_v5`), outputs `results/coflo139a/atom_v5/`.
- v5 result: n1 0.051 (SE 0.008, energy 0.983). Hybrids: kernel 0.057; kernel totals × walk marginals 0.020; kernel spatial, walk angular 0.024; kernel angular, walk spatial 0.056; product of own marginals 0.054. Adding the atom's pair features to v4's angular head makes the angular marginal worse (0.041 → 0.056).
- Reading (own, development): the v3t / v4 / v5 angular heads are conditioned at application on an exit position drawn from the sampled spatial node's hat, but in training on the walks' continuous exit positions. The hat-drawn positions are smoother than the exits a node coefficient stands for, so the angular marginal mixes the head over a different position distribution; the more the head depends on position-correlated inputs, the larger the error.
- v6 (`KCFG[6]`, `spatial_fine=16`, v4 angular head): the exit position in the patch is a categorical over 16 × 16 cells (cross-entropy on the walk's exit cell), uniform within the sampled cell. The angular head is conditioned on that continuous position, and the position deposits on the 5 × 5 spatial nodes by its bilinear hat weights (the angular node stays one sample). Chain `experiments/coflo139a/chain_v6.sh` (task `wl139a_v6`), outputs `results/coflo139a/atom_v6/`. Test class `TestAtomMediumScatterFineSpatial` (atom tests 10 OK).
- v6 result: n1 0.053 (SE 0.007, energy 0.986). Hybrids: kernel 0.056; kernel totals × walk marginals 0.021; kernel spatial, walk angular 0.035; kernel angular, walk spatial 0.043; product of own marginals 0.056. The angular marginal is unchanged from v4 (0.041 → 0.043) and the 256-cell spatial head is worse than the 25-node hat head (0.024 → 0.035). The hat-drawn conditioning position was not the cause of v4's angular residual.
- Per-address product deposit (`AtomMediumOperator(address_product=True)`, product-form kernels only): each atom samples its exit address as before and adds its weight and its expected exit spatial (25) and angular (121) distributions to that address. After all launches, each address deposits T × S/T × A/T, all mixed over the atoms. This is the per-address product form the self-tests support (physical product 0.014 against joint 0.017), where v1 / v2 sampled a per-atom product. The atomdiag row "product of the kernel's own address-level marginals" approximates it with sampled nodes: v2 0.025. Chain `experiments/coflo139a/chain_product.sh` (task `wl139a_product`) applies the v2 and v1 kernels this way (`results/coflo139a/atom_v2p`, `atom_v1p`). Test class `TestAtomMediumScatterAddressProduct` (12 atom tests OK).

| per-address product deposit (n1 vs R0) | eps | SE | energy | M_scat s per half |
|---|---|---|---|---|
| v2 kernel (`atom_v2p`) | 0.026 | 0.003 | 1.000 | 59 / 156 |
| v1 kernel (`atom_v1p`) | 0.055 | 0.006 | 1.004 | 53 / 141 |

- With the v2 kernel the per-address product reads 0.026 (ceiling 0.018), against 0.038 for the best sampled-node kernel (v4). This matches the v2 hybrid "product of the kernel's own address-level marginals" (0.025). The v1 kernel's marginals were further from the walks (spatial 0.044 in the v1 hybrids), and its product reads 0.055.
- v7: the v2 configuration trained 80 k steps (otherwise as v2), applied with the per-address product deposit. Chain `experiments/coflo139a/chain_v7.sh` (task `wl139a_v7`), outputs `results/coflo139a/atom_v7/`.
- The first local v7 run was stopped on the owner's request at 23:32 (step ~6,800 of 80,000, no checkpoint). On the owner's order (2026-12-22 ~23:50) WL139A runs move to LabServer69 (RTX 3090, Mitsuba 3.5.1 / Dr.Jit 0.4.6 / torch 2.3.1, `~/NeuralShaderDemo/external/8dna26/.venv`). The staged copy `~/rest_coflo139a/repo` holds the code and tracked data of 43c700b1 plus the uncommitted WL139A files (`COMMIT` file), and the WL139 inputs the dev apply and score need: the Phase C sss generator, scale-only generator, kernel, compilers and operators (sha256-checked), and the Phase D references and sss groups. On 69 the 12 atom tests pass. v7 restarts there from scratch (`experiments/coflo139a/chain69_v7.sh`, outputs `~/rest_coflo139a/repo/results/coflo139a/atom_v7/`).

| LabServer69 runs (per-address product deposit, n1 vs R0) | eps | SE | energy | M_scat s per half |
|---|---|---|---|---|
| v7: v2 configuration, 80 k steps (train 46 min) | 0.027 | 0.003 | 1.011 | 75 / 75 |
| v2 kernel (local training) re-applied on 69 (`atom_v2p69`) | 0.026 | 0.003 | 0.998 | 75 / 75 |

- The local v2 per-address product row (0.026) reproduces on 69 (0.026). Doubling the training to 80 k steps gives no gain (0.027). The gap to the ceiling (0.018) is not a matter of training length at this configuration.

### Stage 2 rendered results (2026-12-23, development, not evidence)

- On the owner's instruction (2026-12-23) every reported score now comes with the rendered images it was measured on.
- Package `evaluation/139A/dev_stage2/` (builder `experiments/coflo139a/package_dev.py`; `index.html`, `index.pdf`, `manifest.json` with sha256 of the figures and of every source `atom_h*.npz`). Figures:
  - the sss:0 pose A total image, cropped around the sphere: R0, WL139 Phase D production, the v2 kernel with the per-address product deposit, and the physical medium n = 1, with difference maps;
  - the full frame;
  - band n = 1 at the medium for every dev arm, with difference maps.
- The total images replace only the learned medium n = 1 part of the Phase D production (WL139 qS + qB from the diag re-run) by the arm's n = 1. n = 2 and n ≥ 3 stay the Phase D production. All difference maps share one absolute scale, M = 0.715 luminance (the 99.9th percentile of the total-image differences in the crop), sqrt display.
- Own reading (not a frozen verdict):
  - In band n = 1 the per-address product arms are visibly the closest to R0. They show neither WL139's patch-ring and bin-wedge pattern nor the swirl texture of the sampled-node arms.
  - In the total image a wedge and ring pattern inside the sphere remains, the same in the WL139, v2-product and physical-n = 1 columns. It comes from the parts those columns share: the Phase D production n = 2 and n ≥ 3.
  - The physical n = 1 image carries the packet noise of the light-traced lattice deposit (swirls). Its debiased score is clipped at 0.

## Close-out (2026-12-23, owner decision)

- After reviewing the Stage 2 rendered results, the owner closed WL139A at this point: "일단 139A는 여기에서 마무리해봐. 지금 전혀 개선점이 보이지 않아." (2026-12-23).
- Status at close:
  - Steps run: Stage 1 attribution and Stage 2 kernel development (development, not evidence).
  - Not run: no frozen requalification protocol was written and no evidence run took place. Brief items 3 (frozen requalification: medium ROI n1, n2, n ≥ 3 and total; sphere–floor contact ROI; Phase D sss regression; I5 bitwise) and the n2 / n ≥ 3 path (the Global generator's training proxy `scattered_rows`) were not started.
  - WL139's frozen verdicts and checkpoints are unchanged.
- Development facts at close (sss:0 pose A, medium ROI, n1 against R0):
  - WL139 0.188 (energy 1.045);
  - best atom-level arm, v2 kernel with the per-address product deposit, 0.026 (SE 0.003, energy 1.000), reproduced on LabServer69 (0.026);
  - ceiling, physical walks on the same atoms: 0.018.
  - In the total image the wedge and ring pattern inside the sphere is unchanged, because n = 2 and n ≥ 3 remain the Phase D production (owner's visual assessment: no improvement).
- Code left in the working tree and committed with this close-out, not adopted as current architecture: `AtomScatterKernel`, `AtomMediumOperator` (incl. `address_product`), `hat2`, `boundary_patch_table` and `atom_features` in `coflo/transport/medium.py`; `atom_walks` and `train_atom_kernel` (kind-aware `save` / `load`) in `coflo/training/medium_training.py`. The WL139 `ScatterKernel` / `MediumOperator` path is bit-identical to 43c700b1. Tests: `tests/test_coflo_transport_b2c_atoms.py` (12 OK locally and on LabServer69). Living documents are not changed: nothing was qualified.
- Raw data:
  - local `results/coflo139a/` (gitignored; the stopped local v7 run is in `atom_v7_local_stopped/`);
  - LabServer69 `~/rest_coflo139a/` (staged repo copy with the WL139 sss inputs, incl. the 2 GB operators file, and the v7 / v2p69 outputs).
- Reviewer package: `evaluation/139A/dev_stage2/`.
- No successor is authorised. WL140 starts only on the owner's order.
