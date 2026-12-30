# WL139D — SSS Transport Pass Decomposition: Where Information Is Lost or Paths Are Contaminated

## Authorization and classification

- Owner, 2026-12-23 (after WL139B and the paused WL139C):
  "SSS Sphere의 어떤 부분에서 이러한 정보 손실 / 광경로 오염이 일어났는지 인과 귀속을 단계별로 시도한다. 아예 LOW,
  Single Flight, Sender, Receiver, 그 이외에도 분리할 수 있는건 아예 다 분리해서 확인해. 게임 엔진의 Rendering Pass처럼
  할 수 있는 모든 항을 분리해서 우선 어디에서 문제가 일어나는지부터 파악하라고."
- Machine: owner, same message: "넌 3080ti에서 다음 작업을 실시한다" (vislab70 GPU 1, RTX 3080 Ti 12 GB). Owner,
  same day: checkpoints may be sent from the local PC to 70 directly.
- Number: 139D was chosen by the agent as a dependent follow-up of WL139B / WL139C (same fixture, same canonical
  production, same question family). The owner decides the classification; it is reported for confirmation.
- Relation to WL139C: WL139C (readout / representation / operator attribution of the patch-boundary residual) is
  paused by the owner. Its readout transforms (lumped L, consistent-mass K) are reused here as one pass split; WL139C
  itself is not resumed or replaced by this record.
- Carried constraints (WL139B / WL139C): no medium-kernel or generator training, no architecture or capacity sweep, no
  patch or angular resolution change, no sphere- or scene-specific path, no physical production fallback, no R0
  substitution, no promotion of any variant, no change to the central contract, no successor. Every learned component
  is used frozen. Oracle and floor arms are diagnostics, never production candidates.

## Question

At which stage of the canonical CoFLO production on the WL101 SSS Sphere room (Phase D view sss:0) does the error
enter: the source projection, a response (surface operators, medium operator), a coupling (sender sampling, transport,
receiver deposit), the Global generator (source encoding, sender latent, common Global latent, receiver latent, node
modes), the camera readout, the lattice representation, the order truncation, or the mixing of path classes?

## Code and data

- Code on 70: `~/ReST-GI` clone of origin `ecro_lr3_adapter` a9dc9faa (coflo/ identical to 70c51f37: `git diff
  70c51f37 a9dc9faa -- coflo` is empty). Experiment code `experiments/coflo139d/` (this record), sent from the local PC.
- Learned components (local → 70, sha256 checked after transfer): `results/coflo139/phase_c/sss_operators.pt`,
  `sss_generator.pt`, `sss_generator_scale_only.pt`, `sss_kernel.pt`; WL139A v2 kernel
  `results/coflo139a/atom_v2/atom_kernel.pt` (sha256 3543db4c…); Phase D R0 `results/coflo139/phase_d/reference/sss_0_R0.npz`.
- Environment on 70: host venv `~/NeuralShaderDemo/external/8dna26/.venv` (Python 3.10.21, Mitsuba 3.5.1, Dr.Jit
  0.4.6, torch 2.3.1+cu121; local runs used torch 2.8.0). pytest added from `~/coflo70_pyextra` (venv unchanged).
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`.

## Stage graph (canonical production, Phase D seeds of sss:0)

With D = 6:

```
s  = source state (physical incidence e1 on the 7x7 incident lattice)
q  = R(s)                b1          R = surface group operators + medium operator M
E1 = C q                 e2          C = coupling (draw from the outgoing lattice, trace, deposit on the incident lattice)
single = R(E1)           b2
E5 = C single            e3
explicit = R(E5)         b3
E  = G(s)                e3 + e4     G = Global generator (moments -> sender latent -> common latent -> receiver latent -> modes)
SE = R(E)                b3 + b4
E4 = C SE                e4 + e5
learned = R(E4)          b4 + b5
camera: EMIT, L1, L2 physical; H reads single + explicit + learned at x2; medium-first pixels read q, single, Global at x1
```

## Passes and arms

**Physical references (P).** Light tracing with `coflo.physical.tracing.trace_light` and the production encoders
(`encode_incidence` for incident orders, the `probe_states` encoder for outgoing orders), on the production lattices:

| pass | depth | fields |
|---|---|---|
| P1 | 2 | b1 (5x11), e2 (7x7) |
| P2 | 3 | b2, e3 |
| P3 | 4 | b3, e4 (e_g = e3 + e4 is formed from P2 and P3) |
| P4 | 6 | b45 = b4 + b5, b6 |
| P5 | 6 | surface-only paths (every hit on the medium boundary absorbs, `allow`): b1..b6 summed |

**Canonical chains (C).** The production composition step by step with the medium operator per arm: C0 = WL139
`MediumOperator` (the Phase D production), C1 = WL139A v2 kernel with the per-address product deposit, C2 = physical
medium walks on the same atoms (WL139B `PhysicalMediumOperator`). Every node is read.

**Stage-local tests.** Each stage is fed the physical input and compared with the physical output (or with the same
response applied to the physical output of the previous stage, so only the tested stage differs):

| test | canonical side | reference side | isolates |
|---|---|---|---|
| R_k^m, k = 1..3, m = 0, 1, 2 | R_m(e_k) (e1 = s) | b_k | response at order k: surface operators + medium operator m (m = 2: surface operators + incident-lattice projection) |
| C_k, k = 1, 2 | R_2(C b_k) | R_2(e_(k+1)) | coupling: sender sampling of the outgoing lattice, transport, receiver deposit |
| G_x | R_2(E_x) | R_2(e_g) | generator, with E_x in: actual E; floors below |
| ENC | R_2(s_rec) | R_2(s) | source encoding: s_rec = s projected on the 5 bin moments the generator reads (least-squares reconstruction on the incident lattice) |
| PATH | surface-only canonical chain (incident rows on the medium boundary zeroed before every response and coupling) | P5 | surface-only transport; medium-involved = total − surface-only |
| READ | every image under K (consistent-mass) and L (production lumped) | — | camera readout |
| REP | P total (base + q, b2, b3, b45, b6 read as the camera bands) | R0 | lattice representation and order truncation (R0 has every order) |

**Generator floors** (frozen factors; least squares against the physical e_g on the incident lattice, per channel; then
clamped at 0 for the image evaluation, both residuals recorded):

- F_B: node-mode coefficients free per (patch, bin): the floor of the shared 16 node modes B.
- F_a: receiver latent z_p free per patch: adds the span of the decoders a_(p, b).
- F_P: common Global latent g free (24 per channel, one for the scene): adds the receiver maps P_p.
- actual: the generator's own z from the source (adds source encoding, sender factors c, aggregation Q).
- Gaps: actual − F_P (sender side: encoding, c, Q), F_P − F_a (common latent and P_p), F_a − F_B (receiver decoders
  a), F_B − 0 (node modes).

## Measurements

Images (camera records of WL139B main for sss:0, 64 spp per half; ROIs medium / surface / contact as WL139B):

- eps: debiased relative L2 against the reference side (stats_b; two independent halves), with SE; energy ratio.
- systematic: cross-half product sqrt(mean(r0 r1)); half-to-half correlation.
- boundary-step excess per class (patch, ring, sector) with patch-clustered bootstrap SE (WL139C analyze139c).

Incident and outgoing fields (medium boundary and all patches separately):

- per-address total relative L2; spatial-marginal and angular-marginal relative L2 after removing the address total;
  within-address remainder.
- contamination: share of canonical flux on addresses whose physical flux is below the physical noise floor (address
  total < 3 x its cross-half SE).

## Reading rules (fixed before the first full run)

- A stage introduces error if its local test eps exceeds 0.05 and 2 SE; it introduces a patch artifact if its local
  boundary-step excess exceeds 2 SE in any class. Otherwise the error at that node is inherited.
- Generator: a bottleneck is named where a gap between successive floors exceeds 0.05 and 2 SE (image eps of R_2(E_x)
  vs R_2(e_g)).
- Contamination is named where the share exceeds 1 %.
- Readout: named where L − K changes eps by more than 0.02 and 2 SE on the same state.
- Representation / truncation floor: reported as measured (P total vs R0; b6 share).
- No threshold changes after results.

## Budgets and seeds

- Halves h = 0, 1: Phase D coflo seed + 100000 h; build seed bs = seed + 50 + 11 ci (ci = 0 for sss:0); camera seed
  seed + 77 + 1000 ci (identical camera records to WL139B main).
- Canonical chains and stage tests: 128 launches x 1,048,576 packets (WL139C split of the Phase D budget).
- Physical passes: 512 launches x 1,048,576 packets each (4 x the canonical budget), seeds bs + 960 + 10 pass.
- Physical fields are kept on disk (`/ssd/nd/rest_coflo139d/fields`) between stages; only two states stay on the device.

## Focused checks before the full run

- Smoke on 70 GPU 1 at 2 launches x 262,144 packets, 4 spp: every pass, test and floor finite; memory and time logged.
- Encoder check: an outgoing order filled by this script's tracer equals `probe_states` for the same seed (same
  fields bitwise or within float32 summation order).
- Floor check: F_B / F_a / F_P on a synthetic E produced by the generator itself recover it (residual ≈ 0).

## Amendment 1 (2026-12-23, before any chain or test result was read): implementation measures for the 12 GB card

Recorded before the analysis. The measures change where tensors live and how sums are chunked. Estimators, budgets and
reading rules are unchanged.

- Memory, 3080 Ti (12 GB):
  - group operators stay on the host and move to the device only inside each response;
  - camera samples stay on the host and move in for each read;
  - field statistics (relative L2, sums, negative share) and the generator moments are computed in chunks;
  - generator floors use a Hermitian pseudo-inverse (rtol 1e-13), because the normal matrices are near singular.
    On a synthetic E produced by the generator, the floors recover it to 6.7e-8.
- P5 as implemented: depth 3, not 6. Surface-only outgoing orders are b12s = b1 + b2 and b3s = b3, with every hit on the
  medium boundary absorbed. The canonical surface-only chain (PATH) is read against these two bands: PATH_b12 against
  b12s and PATH_b3 against b3s.
- First full launch (70 GPU 1, 04:51 server time):
  - P1–P5 and C0 completed;
  - C1 then ran out of memory in the v2 atom operator's `patch_logp`: chunk 65,536 atoms × 72 patches × 64 hidden is 1.1 GB.
- Fix: the atom operator chunk for M1 and M2 is now 16,384. Chunking changes the order in which the operator's sampling
  generator is consumed, so M1 / M2 draws differ from WL139B for the same seed, while the estimator is the same.
  pass139d.py sha256 88221c95…3430.
- Resumed 05:32 server time. The saved P1–P5 fields are reused (`skip_pass`); C0 is recomputed with the same seeds.

## Amendment 2 (2026-12-23, before any result was evaluated): physical reads of the resumed half 0

- Defect: in the resumed half 0, `skip_pass` skipped the camera reads and field summaries of the saved P1–P5 fields
  along with the tracing. Half 0's reads therefore lack every `P|…` key. Half 1 traces the passes itself and is
  unaffected.
- Fix (pass139d.py sha256 795244a5…2996): on resume, the saved fields are loaded and then summarised and read.
- Half 0's P reads come from a supplementary run, `only=P1,P2,P3,P4,P5`, queued on 70 after the main run:
  - same seeds and camera records, so the camera samples are identical;
  - output files carry the suffix `_P1_P2_P3_P4_P5`.
- analyze139d.py merges the `P|` keys from those files.

## Amendment 3 (2026-12-23): MSPLIT, a finer split of the medium response (added after viewing half-0 images, before any two-half statistic)

- What prompted it, from a visual check of half 0 only (one half, no verdict):
  - every state that passed through M0 shows the direction-bin ring and sector steps: R2m0, R3m0, C0 q / single /
    explicit / learned;
  - the M1 and M2 outputs and the coupling and generator tests (all responded with M2) do not.
- Why a finer split is needed: M0 builds each exit address as address total × a within-address profile. The profile is
  a learned mix of 16 shared node modes from the exit address features alone. Which factor carries the steps cannot be
  read from the arms.
- MSPLIT (order 2, input = the physical e2 of the same half; medium-operator outputs only, with no surface response),
  read under K and L. Outputs:
  - M0s / M0b: M0 scattered term / M0 sampled ballistic term;
  - M1s / M1b: M1 scattered / M1 ballistic;
  - M2: physical walks plus the same sampled ballistic draw as M1b (same seed), so M2s = M2 − M1b;
  - hybrids on the scattered term, each address total × within-address shape:
    - H_T0_J2: M0 totals × M2 joint shape;
    - H_T2_J0: M2 totals × M0 joint shape;
    - H_T2_S2_A2: M2 totals × M2 spatial marginal × M2 angular marginal (product control);
    - H_T2_S2_A0: as above with M0's angular marginal;
    - H_T2_S0_A2: as above with M0's spatial marginal;
    - H_T0_S2_A2: M0 totals × M2 marginals.
- Reading: the factor that carries the steps is the one whose substitution moves the step excess. The boundary-step
  excess rule (> 2 SE) and the two-half statistics are the same as for the other tests.
- Budget: seed bs + 900, 128 × 1,048,576, both halves. pass139d.py sha256 below; smoke at 2 × 262,144, 4 spp first.
- Queued on 70 after the half-0 P-read supplement.
- pass139d.py sha256 at Amendment 3: 90764e614e6e1531e4e7d20ca2e8f36ce8d5882884bae14459c4e85a63ef1f39

## Amendment 4 (2026-12-23, owner order to fix and verify; designed before any two-half statistic): candidate fix B

- Owner order (2026-12-23): "넌 이제부터 Glass Scene이 끝날때까지 원인을 귀속하고 그걸 해결하고나서 렌더링 결과에서 Patch 경계나 표면 왜곡같은 Artifact가 생기지 않는 것을 확인할 때까지 작업을 진행해. 필요하면 workflow를 사용해도 좋다."
- Candidate A already exists in the data: chain C1, the WL139A v2 atom operator in every medium application. It is a
  coflo component at 70c51f37 and needs no new code.
- Candidate B, `experiments/coflo139d/fix139d.py: SmoothExitMedium`, applied as medium operator 3 (chain C3):
  - keeps M0's address-level scattered totals (same kernel K0 / KG and the same 5 entry moments) and M0's sampled
    ballistic term;
  - replaces M0's learned within-address exit profile with a reconstruction from the neighbouring addresses'
    average exit radiance:
    - Gaussian partition of unity in world exit position (sigma = 0.6 × patch spacing, the 9 nearest patches) and
      world exit direction (sigma = 0.6 × sqrt(2π / NB) rad, all bins of those patches), evaluated at every lattice
      node;
    - then rescaled per address, so every address total equals M0's exactly.
  - Neighbours come from world positions and directions, not from grid indices, so the operator applies to any medium
    boundary on the carrier. The parameters (0.6, 9) are set once here and not tuned on results.
- Tests:
  - R2m3 / R3m3 against b2 / b3 (local responses);
  - MS|M3s against the physical scattered term MS|M2s (MSPLIT input and seed);
  - chain C3 with every node read, and its total against R0.
- Run: smoke at 2 × 262,144, 4 spp, then halves 0 and 1 at the main budget (`only=RFIX,C3`), queued on 70 after MSPLIT.
- pass139d.py sha256 3c7d3058f788abd9ebd1e599835a09535b636ccdc81e1c5c49fbdfb6f1ca7c20, fix139d.py sha256 e17fafa2006fe573789189118553e5b9fe21badfc8690447ad1fcf604a12b461.

## Amendment 5 (2026-12-23): half 1 rerun after an out-of-memory error at the last read

- Half 1 traced P1–P5 (saved to disk) and ran every chain and test through ENC. It then ran out of memory at 07:13:38
  (server time) in the camera read of PATH|b12, because `single` was still on the device beside b12. The 3080 Ti held
  only this job.
- Reads are written only at the end of a half, so none of half 1's reads were saved.
- Fix: PATH keeps `single` on the host during the read. pass139d.py sha256 9eb085b60068e491c77def34abca10318e0dfc6256d4446c77f1b2f395a3c940.
- Half 1 reruns with the same seeds after the fix-B run. The saved P1–P5 fields are read from disk, through the
  Amendment 2 path.

## Amendment 6 (2026-12-23): product-hybrid normalisation defect, MSPLIT rerun

- Defect: in the first MSPLIT run the spatial and angular marginals were divided by the R-channel address total for all
  three channels. The four product hybrids (T2S2A2, T2S2A0, T2S0A2, T0S2A2) were therefore wrong. The product control
  T2S2A2 showed it: energy 0.59 instead of about 1.
- Fix: each channel is divided by its own total. MSPLIT was rerun for both halves with the same seeds (pass139d.py
  sha256 5b0a52d3…). Output of the first run: `main/msplit_try1/` (70 and local).
- The non-product outputs (M0s, M0b, M1s, M1b, M2, T0J2, T2J0) are identical between the two runs to the reported
  digits.

## Results (2026-12-23)

### Run

- Machine: vislab70 GPU 1 (RTX 3080 Ti 12 GB), clean clone ~/ReST-GI (coflo = 70c51f37). Env NeuralShaderDemo
  8dna26 venv: Python 3.10.21, Mitsuba 3.5.1, Dr.Jit 0.4.6, torch 2.3.1+cu121.
- Raw data: 70 `/ssd/nd/rest_coflo139d/main` (reads, fields, maps, records; the physical fields are under `fields/`)
  and local `results/coflo139d/main` (no physical field tensors).
- Wall time per half on the 3080 Ti:
  - P1–P5: 284 / 388 / 490 / 706 / 407 s;
  - chains: C0 112 s, C1 720–731 s, C2 234 s, C3 about 120 s;
  - R2 / R3: 186 s each;
  - generator floors: 215 s;
  - one M1 application: 129 s, against 6.6 s for one M0 application.
- Package: `evaluation/139D/main/` (index.html, index.pdf, 31 files with sha256 in manifest.json). Built by
  render139d.py (sha256 5a2defbc…) followed by analyze139d.py (sha256 fd33819e…).

### Measurement — medium ROI (debiased rel-L2 ± SE; E; boundary-step excess in SE units; K / L readout)

| test | what | K | L |
|---|---|---|---|
| TOTAL_C0 | production chain, b1..b5 + physical b6 | 0.105 ± 0.006, patch +3.5, ring +3.1 (ERR, ART) | same (ERR, ART) |
| TOTAL_C1 | v2 atom medium in all five applications | 0.017 ± 0.002, patch −0.2, ring +1.8 | 0.018 ± 0.001, patch +3.6, ring +4.4 (ART) |
| TOTAL_C2 | physical medium walks | 0.000 ± 0.006 | 0.017 ± 0.002 |
| TOTAL_C3 | fix B | 0.047 ± 0.003, ring +4.2 (ART) | 0.049 ± 0.002, ring +4.1 (ART) |
| TOTAL_P | physical per-order fields on the production lattices | 0.061 ± 0.025 (ERR) | 0.018 ± 0.010 |
| MS_M0 | M0 alone at order 2 vs physical M2 | 0.102 ± 0.009 | 0.091 ± 0.006, patch +4.3, ring +2.8 (ART) |
| MS_M1 | M1 alone | 0.000 ± 0.010 | 0.000 ± 0.003 |
| MS_M0b | M0 ballistic vs M1 ballistic (same draw) | 0.000 | 0.000 |
| MS_T0J2 | M0 totals × physical joint shape | 0.019 ± 0.001 | 0.019 ± 0.001, patch +2.9 (step 0.008), ring +2.3 (step 0.021) |
| MS_T2J0 | physical totals × M0 joint shape | 0.116 ± 0.009 | 0.103 ± 0.006, patch +4.2, ring +2.7 (ART) |
| MS_T2S2A2 | product control | 0.000 ± 0.012 | 0.000 ± 0.002 |
| MS_T2S0A2 | M0 spatial marginal | 0.109 ± 0.009 | 0.097 ± 0.006, patch +4.8, ring +2.7 (ART) |
| MS_T2S2A0 | M0 angular marginal | 0.011 ± 0.017 | 0.018 ± 0.005, ring +2.3 |
| MS_T0S2A2 | M0 totals × physical marginals | 0.000 ± 0.014 | 0.014 ± 0.005 |
| MS_M3s | fix B scattered term | 0.044 ± 0.014 | 0.043 ± 0.004 |
| C1t / C2t | local couplings | 0.000 ± 0.012 / 0.000 ± 0.013 | 0.000 ± 0.005 each |
| G_actual / G_a / G_B | generator / floors | 0.058 ± 0.013 / 0.036 ± 0.017 / 0.047 ± 0.015 | 0.058 / 0.040 / 0.043 |
| G_P | floor with the common latent g free | 0.303 ± 0.016, E 1.26 | 0.308 |
| ENC | source from its 5 bin moments | 0.214 ± 0.043, E 1.16 | 0.162 ± 0.019 |
| R1m0 / R2m0 / R3m0 | local responses with M0 vs physical b_k | 0.237 / 0.111 / 0.119 | 0.188 / 0.095 / 0.072 |
| R1m1 / R2m1 / R3m1 | local responses with M1 | 0.103 / 0.067 / 0.080 | 0.000 / 0.045 / 0.022 |

- Surface ROI:
  - every chain: eps 0.002–0.006 for q / single / explicit, 0.084 for learned and 0.098 for SE;
  - TOTAL_*: surface 0.003.
- The boundary-step metric is noise-limited for the local tests against the light-traced P fields. Those fields are
  noise-dominated on the lattice (about 14 M medium nodes at 512 × 1,048,576 packets), so the local R tests flag no
  ART even for M0. The steps resolve in the totals, the arms and MSPLIT (M2 reference), and most clearly under L
  there, because the reference noise under K is larger.
- Path-class tests:
  - At the medium ROI they are empty by construction: surface-only chains have no medium-first radiance. Their rows
    there (PATH_*, MEDPATH*) are not interpretable.
  - At the surface ROI: PATH_b12 0.063, PATH_b3 0.140.
- Generator gaps: "common latent and P_p" is named by the rule (0.267 ± 0.024), but F_P scores worse than the actual
  generator. The floors are least squares in field space on a noise-dominated e_g, so the image-space ordering of the
  floors is not guaranteed. No gap is read as a bottleneck from this.
- Readout L − K: no named difference in eps for any test.

### Visual observation

- C0: rings and wedges over the sphere in every M0 output and in the total. Seen from this camera, they lie on the
  sphere's patch grid: latitude rows look like concentric rings and meridian columns like radial wedges.
- C1 (K): no visible patch, ring or sector steps at normal exposure. A ±6 % high-pass view shows 1–2 % structure:
  faint sector lines and a few blobs at the top limb.
- C1 (L): faint concentric direction-ring arcs and sector lines.
- C3 (K): two rings remain clearly visible.
- MSPLIT: substituting M0's spatial marginal reproduces the full ring and wedge pattern. M0's totals and M0's angular
  marginal do not.
- Without b6, every chain is uniformly about 4 % darker at the sphere.
- The floor arc at the sphere's shadow edge is the same in every chain and in TOTAL_P.
- A vertical φ-seam line appears in every physically deposited field (P and M2 outputs), not in C0 / C1 / C3.

### Agent's own reading (labelled; not a frozen verdict)

1. **Cause of the patch artifacts.** The scattered term of the production medium operator M0, and within it the
   learned within-address spatial exit distribution: the per-address mix of 16 shared node modes from the exit-address
   features. Evidence: T2S0A2 vs T2S2A0 / T0S2A2, and T2J0 vs T0J2. The address totals (M0's 5-moment entry encoding
   with the address kernel), the ballistic term, the couplings, the Global generator and the source encoding do not
   produce the steps.
2. **Second, smaller source.** The production lumped readout. Once the medium response is correct (C1) it leaves 2.5 %
   direction-ring and patch steps (L: +4.4σ / +3.6σ); the consistent-mass readout removes them below 2 SE.
3. **Verified fix (fix A).** Use the WL139A v2 atom medium operator (`AtomMediumOperator(address_product=True)`, already
   in coflo 70c51f37) in every medium application, and read the camera with the consistent-mass readout.
   - Result: TOTAL eps 0.105 → 0.017, with no ART class.
   - Cost: the chain takes 6.4× longer on the 3080 Ti (720 s vs 112 s).
   - Not yet tested: other medium assets, poses or scenes, and the cost.
4. **Fix B is not sufficient.** It reduces the error and removes the patch steps, but leaves direction-ring steps. It
   is not used.
5. **Not addressed here:**
   - the order-6 truncation (uniform energy, the WL139B finding);
   - the floor arc, which is in the physical-on-lattice fields and therefore at the representation level;
   - the φ-seam line in physical deposits.

### Adoption

Nothing was changed in `coflo/`. Fix A lives in experiment code: the v2 operator is used as the medium of every
application, and the readout transform is `experiments/coflo139c/attrib139c.py: consistent_values`, applied before
`TransportCamera.read`. Making it canonical is the owner's decision.

## Amendment 7 (2026-12-23, launched before any sss:2 result): secondary confirmation of fix A on sss:2

- Same scene family with the WL139B Stage E box layout (sss:2, pose A, Phase D seeds). Chains C0 (production) and C1
  (v2 atom medium in all five applications), both halves, at the main budget.
- Run: `only=C0,C1`, so there are no physical passes and no b6. Totals are CoFLO orders only, compared with the
  Phase D R0 of sss:2.
- Readouts L and K. The same boundary-step metric and 2 SE rule apply to TOTAL_C0 / TOTAL_C1.
- Output: 70 `/ssd/nd/rest_coflo139d/sss2`. Launched 08:3x (server time).

## Correction to the Results section (2026-12-23, after the sss:2 run): physical b6 noise masked residual steps

- The Results table includes the physical b6 band in every TOTAL. Its Monte Carlo texture inflates the boundary-step
  SE. Recomputed without b6 (analyze139d.py with TOTAL_B6=0; CoFLO orders only), sss:0 gives:
  - TOTAL_C1 K: eps 0.041 ± 0.002, patch +3.0σ (step 0.023), ring +3.3σ (step 0.029);
  - TOTAL_C1 L: patch +3.6σ, ring +4.0σ;
  - TOTAL_C0: patch +3.4σ (step 0.166), ring +3.1σ;
  - TOTAL_C2 L: patch −0.5σ, ring +0.3σ;
  - TOTAL_C3 K: patch +3.4σ, ring +4.3σ.
  The eps of about 0.04 for every chain is mostly the uniform order-6 deficit (E 0.96).
- The statement "K removes the residual steps below 2 SE" is withdrawn. Under K, fix A leaves 2–3 % patch and ring
  steps, flagged ART by the rule. They are about 6× smaller than C0's.
- sss:2 (Amendment 7), CoFLO orders only:
  - TOTAL_C0 K: eps 0.106, patch +3.5σ, ring +3.3σ;
  - TOTAL_C1 K: eps 0.045, patch +2.2σ (step 0.022), ring −0.1σ;
  - TOTAL_C1 L: patch +3.5σ, ring +3.4σ.
  Package: evaluation/139D/sss2.
- Chain against chain (C1 vs the physical-medium chain C2; same couplings, generator, seeds and readout):
  - every node: no ART;
  - the b1..b5 sum: eps 0.000–0.006, patch −1.1σ, ring +0.4σ (L).
  So C1 matches the physical-medium chain within noise. The residual steps of TOTAL_C1 against R0 are not shown to
  come from M1. TOTAL_C2 against R0 does not flag them, but its own Monte Carlo texture enlarges its SE, so it cannot
  exclude steps of 2–3 %.
- Visual, sss:2 at normal exposure: C1 K shows a faint vertical line at the top centre of the sphere and faint top-limb
  blobs. sss:0 shows the same, fainter.

## Amendment 8 (2026-12-23, launched before its result): REPR, the representation + readout floor with a known field

- Question: are the residual 2–3 % steps a property of the lattice representation and readout itself, independent of
  any transport operator?
- Test: a smooth analytic outgoing radiance on the medium boundary,
  L = (0.2 + exp(2 n·l)) (0.6 + 0.4 w·n + 0.2 w·l) × (1, 0.8, 0.6), with l toward the point light.
  - It is projected onto the production (5, 5, 11, 11) lattice by uniform quadrature with the production hat splat
    (128 × 1,048,576 samples, seed bs + 990, independent per half).
  - It is read by the camera under L and K.
  - Truth: the same function evaluated at the camera's own address coordinates (`REPRtruth`).
- The same boundary-step metric and two-half statistics apply. pass139d.py sha256 0cc1048d8484cf15….
- REPR at 128 launches is noise-limited (K eps 0.025 ± 0.010, sys 0.052); rerun at 4096 × 1,048,576 per half (output 70 /ssd/nd/rest_coflo139d/repr4096), launched before reading any boundary result at that budget.

### Amendment 8 result (REPR at 4096 × 1,048,576 per half, two halves, medium ROI)

- K: eps 0.000, no boundary step in any class.
- L: eps 0.011, patch step +2.9σ (step rms about 2 %).
- Reading: for a smooth field, the lattice representation with the consistent readout carries no steps. The lumped
  readout adds about 2 % patch steps. The residual steps of TOTAL_C1 under K are therefore in the transported state
  content, produced by a stage that C1 and C2 share.

### Incident-lattice entry density (analysis of saved summaries, no new run)

- Every sampled medium operator draws its entry atoms with `FunctionalField.draw`: M1 (v2 atom operator, scattered and
  ballistic), M2 (physical walks) and the M0 ballistic term. That draw samples the lumped reconstruction
  sum_i (m_i / vol_i) phi_i per address. At an address edge it is biased by the first derivative (−h f′/3 on each
  side, so a jump of about (2/3) h f′ between neighbours).
- Measured on `C|s|spatial` (sss:0, half 0; summed over bins and RGB), across shared patch edges of the 12 × 6 medium
  patch grid, the lumped edge density jump against the one-node gradient across the edge:

  | state | jump rms (u) | jump rms (v) | correlation with gradient (u / v) |
  |---|---|---|---|
  | s | 0.45 | 0.53 | +0.95 / +0.92 |
  | C1 E1 | 0.12 | 0.14 | +0.85 / +0.73 |
  | C1 E5 | 0.06 | 0.08 | +0.73 / +0.81 |
  | C1 E4 | 0.04 | 0.05 | +0.44 / +0.39 |

  Jumps are relative to the local edge density. The ratio jump/gradient of about 0.5 is close to the predicted 2/3.
- The source state s is concentrated at the top of the sphere toward the point light (steep gradients). That is where
  the residual is visible.
- Synthetic check of the draw (linear density 1 + 2u on one (7,7,7,7) address, 2 × 10^6 draws): the lumped draw has
  +11 % / −4 % at the two edges; the consistent signed draw (below) reproduces the density within noise
  (0.994 / 1.002).

## Amendment 9 (2026-12-23, launched before its result): candidate fix C, consistent entry density

- Hypothesis: the residual patch/ring steps of fix A come from the lumped entry density of the medium operator's atom
  draw.
- Fix C (`fix139d.py` `ConsistentEntryMedium`, `signed_draw`):
  - the medium-boundary rows of the incident state are transformed to the consistent coefficients
    (vol × M^-1 m in all four axes, `attrib139c.consistent_values`), the same reconstruction the K readout uses;
  - entry atoms are drawn with node probability proportional to |vol c| (RGB absolute sum) and signed flux, which is
    unbiased for that reconstruction;
  - the rows are restored after the call.
  General for any carrier and incident lattice; nothing shape-specific.
- Arm C4 = C1 (v2 product medium everywhere) with fix C; same seeds, couplings, generator and readouts as C1.
- Runs on 70 GPU 1:
  - smoke /ssd/nd/rest_coflo139d/fixC_smoke;
  - sss:0 halves 0,1 into main (suffix `_C4`);
  - sss:2 halves 0,1 into sss2.
- pass139d.py sha256 1560742b…; fix139d.py sha256 3ca307a7….
- Reading rule as frozen (ART: excess > 2 SE in any class), on CoFLO orders only (TOTAL_B6=0), plus renders at normal
  exposure and the ±6 % high-pass sheet.
- Amendment 9, implementation correction before any result was read. The first run stopped at its first chain node:
  the signed entry flux breaks the v2 address-product accumulator, which divides each exit address by its accumulated
  total. A signed sum can bring that total to zero, and C4|q summed to 7 × 10^25 in the smoke. That run was killed and
  its outputs discarded.
- Corrected fix C (`fix139d.py` sha256 ffc812ad…):
  - the consistent coefficients are split into c+ = max(c, 0) and c− = max(−c, 0) per node and channel;
  - each part is a non-negative incident state, drawn with the production `FunctionalField.draw`;
  - the exit is M(c+) − M(c−), with M(c−) at seed + 500009, applied on the medium-boundary rows, the only rows the
    medium operator writes. This doubles the medium cost.
  - Smoke property check (2 × 262,144 per call): node energies of C4 against C1 agree within 0.7 % (q 0.9995,
    single 1.0001, explicit 1.0070, learned 0.9986).
- Full chain relaunched 09:24 (70 clock): sss:0, then sss:2. `signed_draw` stays in the file, unused.

### Amendment 9 result (fix C, arm C4, sss:0, two halves, CoFLO orders only, medium ROI)

| total | eps | patch excess / SE (step rms) | ring excess / SE (step rms) | frozen flags |
|---|---|---|---|---|
| C1 K | 0.041 ± 0.002 | +3.0σ (0.023) | +3.3σ (0.029) | ART |
| C4 K | 0.045 ± 0.003 | +1.0σ (0.020) | −1.6σ (0) | none |
| C1 L | 0.039 ± 0.002 | +3.6σ (0.025) | +4.0σ (0.025) | ART |
| C4 L | 0.040 ± 0.002 | +3.2σ (0.026) | +0.6σ (0.013) | ART |

- Under L, fix C removes the direction-ring steps. The spatial patch steps stay at the same size (step rms 0.020–0.026).
  Under K the flag clears only because the SE doubles: the signed draw adds Monte Carlo noise.
- Renders: C4 K shows dark and bright speckles along the silhouette and at the floor contact, which are negative
  reconstruction values. The meridian lines stay as in C1 K.
- Reading (mine): the entry density is not the source of the spatial patch steps. The hypothesis is rejected for the
  patch class; it holds for the angular ring class. Fix C is not used. The sss:2 run of C4 was stopped
  unread.

### Patch-edge jumps in field space (saved summaries, no new run)

- Metric: the jump of the reconstructed density across every shared patch edge of the 12 × 6 medium grid, flux-weighted,
  with the half-to-half noise removed, under L (lumped) and K (consistent). Values are relative; the noise is in
  brackets.

  | state | L | K |
  |---|---|---|
  | REPR (smooth analytic) | 0.068 (0.004) | 0.000 (0.010) |
  | physical b2 / b3 / b45 | 0.038 / 0.028 / 0.021 | 0.000 / 0.009 / 0.000 (≥ 0.025) |
  | MS M2s (physical scattered term, input e2) | 0.040 (0.003) | 0.003 (0.009) |
  | MS M1s (v2 scattered term, same input) | 0.040 (0.002) | 0.022 (0.003) |
  | C1 single / explicit / learned | 0.038 / 0.028 / 0.020 | 0.021 / 0.019 / 0.018 (≤ 0.004) |
  | C4 single / explicit / learned | 0.038 / 0.028 / 0.019 | 0.022 / 0.020 / 0.018 |
  | C2 learned | 0.018 (0.004) | 0.003 (0.009) |
  | generator E (incident) | 0.182 | 0.189 |

- Reading (mine):
  - Under L, every field, the analytic one included, carries the one-sided edge-hat bias. That is the L readout's
    own step.
  - Under K, the physical medium output is continuous. The v2 scattered term carries a 2 % jump with the same input.
    Its learned within-exit-address spatial node masses are accurate to about 2 % at the edge nodes, and M^-1
    amplifies that.
  - The generator's incident E has large jumps (18 %), but the medium smooths them out (C1 SE K 0.021, like the
    other nodes).

## Amendment 10 (2026-12-23, launched before its result): candidate fix D, assembled (conforming) lumped readout

- Fix D (`fix139d.py` `assemble_values`):
  - Nodes on a shared edge (same world point and same world direction on both sides) are treated as one degree of
    freedom, as in a conforming finite-element space. Their moments are summed and spread back in proportion to the
    node measures (patch area × bin projected solid angle), so the lumped evaluator returns
    (m_a + m_b) / (V_a + V_b) on both sides.
  - Result: a full hat at every shared edge; second-order accurate; continuous by construction; flux conserved; no
    matrix inverse.
- Shared edges come from the carrier's own parameterisation:
  - spatial: neighbouring patches of one face grid (u wraps on a sphere face); never across faces, so creases stay
    discontinuous; sphere pole edges are left alone;
  - angular: neighbouring bins (sectors wrap in phi; ring edges weighted by the ring's projected solid angle); the
    normal direction and the horizon are left alone.
- Synthetic check (smooth separable density on a 12 × 6 sphere face × 4 × 16 bins):
  - edge-node error 0.114 max / 0.031 rms before, 0.012 / 0.004 after, the interior discretisation level (0.011);
  - total ratio 1.000000.
- New readout A: every camera read of an outgoing state, next to L and K.
- Runs on 70 (`server70/fixD.sh`):
  - sss:0 halves 0,1 with only=P1,P2,P3,P4,C0,C1: P fields re-read from the saved fields, chains rerun with the same
    seeds;
  - REPR at 4096 × 1,048,576 into reprA;
  - sss:2 C0,C1 into sss2A.
- pass139d.py sha256 7305120e…; fix139d.py sha256 a6d73ed9….
- Smoke: C1 A medium means within 0.3–1.8 % of L and K; all values finite.
- Reading rule as frozen (TOTAL_B6=0), plus renders and the ±6 % high-pass sheet.

### Amendment 10 result (fix D, readout A; two halves, CoFLO orders only, medium ROI)

| run | eps | patch excess / SE (step rms) | ring | sector | frozen flags |
|---|---|---|---|---|---|
| sss:0 C1 K | 0.041 ± 0.002 | +3.0σ (0.023) | +3.3σ (0.029) | +0.2σ | ART |
| sss:0 C1 L | 0.039 ± 0.002 | +3.6σ (0.025) | +4.0σ (0.025) | +0.0σ | ART |
| sss:0 C1 A | 0.040 ± 0.002 | +1.8σ (0.008) | +1.4σ (0.011) | −1.0σ | none |
| sss:0 C0 A | 0.088 ± 0.004 | +0.4σ (0.011) | +2.6σ (0.091) | −2.1σ | ART |
| sss:2 C1 K | 0.045 ± 0.002 | +3.1σ (0.023) | +1.2σ (0.021) | +0.8σ | ART |
| sss:2 C1 L | 0.043 ± 0.002 | +3.6σ (0.022) | +2.7σ (0.018) | +0.0σ | ART |
| sss:2 C1 A | 0.042 ± 0.002 | +1.5σ (0.009) | +0.9σ (0.008) | −0.7σ | none |
| sss:2 C0 A | 0.087 ± 0.004 | +0.4σ (0.009) | +2.7σ (0.082) | −2.2σ | ART |
| REPR K | 0.000 ± 0.002 | −1.5σ | −1.5σ | −1.6σ | none |
| REPR L | 0.011 ± 0.002 | +2.9σ (0.020) | +1.2σ (0.010) | −1.2σ | ART |
| REPR A | 0.010 ± 0.002 | +2.6σ (0.005) | −0.4σ | +2.5σ (0.007) | ART |

- The SE under A equals the SE under L: the step sizes fall (2.2–2.9 % → 0.8–1.1 %). It is not an SE inflation.
- TOTAL_P under A: no class flagged (eps 0.033).
- Renders (sss:0, brightness × 1.8): C1 A shows no meridian lines; C1 K and C1 L do. At 4× contrast C1 A keeps a
  very faint radial pattern converging at the centre of the disc. C0 A keeps the M0 direction-ring and wedge
  pattern, softened.
- REPR A keeps 0.5 % patch and 0.7 % sector steps for the smooth field. The edges that A leaves unassembled are the
  sphere poles and the surface-normal direction, where all sectors of an address meet. Both lie near the centre of
  the disc in this view.
- sss:2 C1 K patch reads +3.1σ here. The Amendment 7 run read +2.2σ for the same chain and seeds. The difference is
  the run-to-run nondeterminism of the multinomial draws; both are flagged ART.

## Amendment 11 (2026-12-23, launched before its result): readout A2 = A + the surface-normal pole

- At the outer edge of the last ring (z = 1), every sector and every pp node of an address is the same direction,
  the surface normal. A2 assembles those nodes into one degree of freedom (measures: the pp node volumes).
  - There is no frame issue: the normal is frame-independent.
  - The sphere's spatial poles stay unassembled: there the frames rotate with phi, and the angular nodes do not
    correspond without resampling.
- Synthetic check: total ratio 1.000000; pole density spread 0.
- Runs on 70 (`server70/fixA2.sh`): REPR 4096 × 1,048,576 into reprA2, then sss:0 C1 into mainA2.
- pass139d.py sha256 c776e481…; fix139d.py sha256 8f4cdf16….
- Check of the nondeterminism statement above: the same reads from the Amendment 7 and Amendment 10 sss:2 runs.
  - C0|q|K|x1: relative difference 8 × 10^-8.
  - C1|q: 2–3 × 10^-4.
  - C1|learned: 3 %.
  So the v2 atom chain is not run-to-run deterministic (GPU sampling and accumulation); the WL139 chain is.

### Amendment 11 result (sss:0 C1 rerun with readouts A and A2; two halves, CoFLO orders only)

| readout | eps | patch excess / SE (step rms) | ring | sector | frozen flags |
|---|---|---|---|---|---|
| K | 0.040 ± 0.002 | +2.4σ (0.026) | +2.1σ (0.032) | +0.9σ | ART |
| L | 0.039 ± 0.002 | +3.6σ (0.025) | +2.8σ (0.025) | +0.4σ | ART |
| A | 0.038 ± 0.002 | +2.1σ (0.009) | +1.7σ (0.014) | −0.9σ | ART (patch) |
| A2 | 0.038 ± 0.002 | +2.1σ (0.009) | +1.7σ (0.014) | −1.0σ | ART (patch) |

- A2 equals A, here as in REPR. The normal pole is not a measurable term.
- C1 is not run-to-run deterministic. This rerun is a third independent sample of C1 + A:
  - patch +1.8σ (sss:0, Amendment 10);
  - patch +2.1σ (sss:0, this run);
  - patch +1.5σ (sss:2).
  The step size is stable at 0.8–0.9 %, against 2.2–2.5 % under L. Under the frozen 2-SE rule, it is flagged in one of
  the three runs.
- Reading (mine): fix D cuts the step about 3× and places the remainder at the detection threshold. The remainder
  matches the REPR A floor at the sphere-grid pole (0.5 %).

## Owner decisions and review (2026-12-23)

- Numbering: 139D is confirmed by the owner. It is no longer provisional.
- Rendered review of C1 A (fix A + fix D), in the owner's words, paraphrased: a slight artifact remains where the
  patches converge to one point (the sphere-grid pole); much better than before. This matches the REPR A residual map
  (figure 12).
- Adoption of fix A + D into canonical coflo/ was not decided in this review.

## Adoption into canonical CoFLO (owner decision, 2026-12-23)

- Owner decision: leave the sphere pole for now and close the attribution at this level. Adopt the best current
  candidate into canonical CoFLO. The patch partition is the owner's next topic.
- Adopted candidate: fix A + fix D (C1 A): the v2 atom medium with address-product accumulation in every medium
  application, and the assembled lumped readout.
- Placement: the WL140 session ("Canonical CoFLO 성능 최적화") holds uncommitted edits to coflo/ and
  coflo_playground/ in the main working tree. The adoption was therefore committed on a separate branch,
  `coflo139d-adopt` (worktree C:/Projects/ReST-GI_wt139d), from b660bf4d: commit 58b46955. It is not merged into
  ecro_lr3_adapter.
  - Files the WL140 edits also touch: coflo/transport/scene_state.py, coflo_playground/backend_coflo.py,
    coflo_playground/scenes.py, coflo_playground/__main__.py.
  - Untouched by WL140: coflo/transport/medium.py, the new coflo/transport/readout.py and the tests.
- Content of 58b46955:
  - coflo/transport/readout.py: assemble_values, identical to fix139d.assemble_values (max difference 0.0 on random
    moments over sphere and rect faces).
  - SceneState.read: readout="assembled" by default.
  - coflo.transport.medium.medium_operator: AtomScatterKernel → AtomMediumOperator(address_product=True,
    chunk=16384).
  - Playground: sss medium kernel results/coflo139a/atom_v2/atom_kernel.pt; the kept state is assembled once per
    build (75 ms at draft).
  - Architecture.md: the current readout and medium contract.
- Tests on the branch, local 5080, pytest from a scratch target directory: 30 passed (test_coflo_readout new,
  scene_state updated to the assembled default, package, playground, surfaces).
- Playground sss build with the branch (local 5080, 256², 64 spp per frame):
  - draft (1 × 2^20): adopted 13.6 s build, peak 12.6 GB; WL139 kernel 6.0 s. At draft the adopted render shows
    Monte Carlo texture and a pole star at the disc centre.
  - Images in results/coflo139d/adopt_check.
  - phase_d (32 × 2^22): adopted 338 s build, peak 13.9 GB, state_assemble 0.16 s; WL139 kernel 101 s. The atom
    medium applications dominate the difference: response_q 60.6 s vs 4.5 s, response_single 58.5 s vs 4.6 s,
    response_E 56.7 s vs 12.4 s.
  - results/coflo139d/adopt_check/compare_phase_d.png, left to right: WL139 kernel + assembled readout at phase_d
    (rings and wedges visible), adopted at phase_d (smooth, faint point at the pole), adopted at draft (noise, pole
    star, limb artifacts).
- My assessment (not a frozen verdict): at phase_d the adopted build reproduces the WL139D C1 A reading in the
  Playground; the build costs about 3.3 times the WL139 kernel; the draft preset is not representative of the
  adopted transport for this scene.
- Merge (owner decision, 2026-12-23: merge now, WL140 resolves its uncommitted edits on top): ecro_lr3_adapter
  92f4b2df = merge of coflo139d-adopt. The working-tree files of other sessions were not modified; the WL140 session
  merged the adoption into its uncommitted scene_state.py. The glass Playground edits (this session's glass work)
  were merged over the adoption and committed in b17a3765.
- Memory defect found after the merge and fixed in fd0b6d7c:
  - Symptom: on the local RTX 5080 (16 GB), the adopted sss Playground draft build failed in 12 of 14 builds this
    session with a CUDA runtime out-of-memory in the Global generator. The torch peak was only 12.57 GB, while the
    WL139 kernel build at 14.0 GB passed. host state memory passed at 9.6 GB.
  - Neither a smaller atom chunk (4096) nor removing the glass edits removed the failure.
  - Cause: the atom medium walks leave their ray buffers in Dr.Jit's malloc cache, which torch cannot reuse.
  - Fix: AtomMediumOperator.__call__ calls release_device_memory() before it returns. Results: 5 of 5 sss draft builds
    pass (6.9–8.2 s, same torch peak); the image mean stays within run-to-run noise (3.807–3.809); glass draft passes;
    tests readout + scene_state pass (9).

**Raw data removed on 2026-12-30** (as in worklog 140A, last note). On vislab70: `/ssd/nd/rest_coflo139d/smoke` and `smoke64`, and the clean clone `~/ReST-GI`; three scripts that only the clone had are in `results/coflo139d/from_70_clone` on the owner's PC. Kept: `main` with the physical fields. Lists of the files: `results/cleanup_20261230/*.tsv` on the owner's PC (untracked).

**The physical fields are removed as well, on 2026-12-30, by the owner's decision as another session reports it, without a comparison with copies** (this replaces what the note above says of `main`): vislab70 `/ssd/nd/rest_coflo139d/main/fields`. Left there: the reads, maps and field summaries (`*.npz`) and logs. Lists: `results/cleanup_20261230/` on the owner's PC (untracked).
