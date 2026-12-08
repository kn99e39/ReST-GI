# Worklog — WL123 ECRO Source Information Preservation (2026-12-08)

Regular batch, owner brief of 2026-12-07 ("ReST-GI — WL123 ECRO Source Information Preservation"). Branch `ecro_dielectric` (worktree
`d01`); predecessors WL119B, WL120, WL121, WL122. Machine: the local RTX 5080 (owner placement, 2026-12-08). Code
`experiments/ecro_si123/`; raw outputs `results/si123/` (gitignored); reviewer package `evaluation/123/`.

Owner direction recorded with this batch: dielectric work returns to the existing ECRO architecture; representation-replacement research
is suspended; WL121 and WL122 stay as historical exploratory studies, not disproven classes.

Regime labels used below. **Stage A** = protocol `si123.json` (freeze 9f52636e, amendments 1–3). **Stage B** = protocol `si123b.json`
(freeze ab712240, amendments 1–2). **dev** = development workloads (training lights 0 / 1, the lens fixture LZ, development seeds); never
evidence. Every metric is the WL119B Stage D debiased block metric (relative L2 against the exact probe, two independent camera seeds,
launch-jackknife SE); "material" = 95 % CI lower bound > 0.02; tolerance 0.05.

## 1 Question and scope

Can ECRO keep useful sub-cell information about the object's incident (source) field at modest cost, while its transport, output state
and readout stay as they are? First: is the source-side loss material for the actual ECRO target — the HIGH component and the reflected
incident fields, not only the first-object table?

- Preserved: ECRO object / output contracts (level-1 object cells x 64 ECRO bins; the 25 cm room patch table; the SA / S1 readouts), ER
  geometry coupling, LOW / HIGH ownership, source linearity, the WL119B probe and chain code (imported unchanged).
- Changed (experiment-local only): the encoding of the object's incident field and, in Stage B, the EXC input resolution of its direct
  part.
- Not done: output-resolution increase, bypass fields, classifiers, per-ray states, joint input / output expansion, learned-generator
  training, adoption, main-branch change.

## 2 Implementation Fact

### 2.1 Stage A — binned-input attribution (tracer123, jobs123, analyze123)

- **Incident tables.** The object's complete incident field, binned per (object cell, ECRO bin, sub-bin):
  - G_R = cos-weighted cell x bin mean of the non-emitted incident radiance (everything after the first vertex hit from the object point);
  - G_S = the same mean of the direct emission (next-event estimation, binned by the light direction), divided by the slot measure W.
  - Sampled once at level 4 (directions uniform in the true-normal hemisphere, 65,536 per fine cell, W from 4x untraced directions) and
    aggregated to four encodings: c1 (ECRO), s1 (spatial x16), c16 (angular x16 = 4 x 4 sub-bins), s16 (both, x256).
- **Binned-input walk.** The exact R1 walk until the path first leaves the object; there it scores thr · (G_R + [ev1 >= 2] G_S) at the
  exit slot and ends. The object's own transport stays exact; NEE at object vertices is suppressed (G_S carries it). Class-1 probes are
  affine in G (contributions before the first object visit do not depend on it).
- **Factorial per probe class.** Output pt (exact) / ec (the ECRO output cell: class 2 SA level 1 m 1 on the object; class 1 S1 25 cm
  patch) x input X (exact) / c1 / s1 / c16 / s16. Reference = pt.X.
- **Estimands.** c2 (camera R1 event 2 on the object), c1 (event 2 on stationary rectangles), high = c1 + c2, img = complete image.
- **Quantities.** e_out = eps(ec.X); e_in[i] = eps(pt.i); e_comb[i] = eps(ec.i); pot = e_comb[c1] - e_out; gain[i] = e_comb[c1] -
  e_comb[i] (paired).
- **Frozen outcome.** PROCEED_B iff a gated ROI has a material pot (CI lower > 0.02, pot >= 0.25 e_comb[c1], image pot CI lower > 0) and a
  material gain of an encoding <= 16x (s1 or c16); STOP_COST / STOP_OUTPUT_DOMINANT / STOP_NO_SOURCE_LOSS otherwise; NOT_EVALUABLE if the
  exact-probe contract (pt.X vs the camera's R1 HIGH, classes 1 + 2) fails or a gated ROI is missing.
- **Workloads (plan123.json).** S: WL119A C2 glass sphere with held-out lights 128–143, views ZC (caustic zoom) and V0. O: the opaque
  sphere, lights 128–135, V0 (control). L: the WL119B fixture lens with C2 held-out light li (WL121 held-out lens set): VTLL
  (through-lens camera placed relative to the light) for the 20 lights whose through_focal ROI has >= 64 px (geometry-only selection),
  V0 for lights 128–143. 49 workloads, 152 passes (2 camera seeds each), 64 spp, K = 4 probe samples per read.
- **Gated ROIs:** S_ZC floor_caustic, S_V0 receiver_minus_caustic, L_VTLL through_focal, L_V0 receiver. Control: O_V0 floor_near /
  receiver. Descriptive: S_ZC receiver, S_V0 floor_caustic, L_VTLL object / annulus, L_V0 focal.

### 2.2 Stage A development exposure and amendments (disclosed in si123.json)

- Development changes before the freeze (dev workloads only): uniform-hemisphere direction sampling and ndir 65,536 (empty m16 rings with
  cosine sampling); a 1,509-read subset suggesting a 15 % binned deficit was noise (full per-exit diagnostic, 212k reads: G / exact 0.985
  c1 → 1.0016 s16); a 6 % G_S gap to the ECRO 16-point source recipe is that recipe's sampling error (0.998 / 1.008 with 256 / 1024
  points); test corrections (T3 affine form; T5 tolerance 1e-5 for atomic accumulation order); NPAR 4.
- Dev exposure: sphere floor caustic HIGH e_out 0.261, e_comb c1 0.287, pot 0.026; lens fixture LZ through_focal e_out 0.434, e_in c1
  0.559, e_comb c1 0.648, pot 0.214, c16 gain 0.167. LZ was then excluded from the evidence; the gated lens workloads are the held-out L.
- Amendment 1 (1351280c): chain plan path (Windows Python cannot open a /c/... path inside -c code). Amendment 2 (14bc37d5): CR stripped
  from values the chain reads back (a trailing CR in workload names). Both before any evidence.
- Amendment 3 (9759f6cf): relaunch 3 completed all 98 tables and 152 passes without failure, but the chain stopped with "STOP probe
  failures" because it grepped the whole append-only status file, which held a PROBE_FAILED line from launch 1. The analysis was run by
  hand with the chain's own command after a passing hash check. No code, rule or input changed.

### 2.3 Stage B — one compact source encoding (tracer123b, jobs123b, analyze123b)

- **Candidate cd16 ("direct sub-bin").** G_R stays at the ECRO encoding c1; only G_S is kept at 16 angular sub-bins (4 x 4) per ECRO bin,
  level-1 cells. Linear in the source. Input state 17 / 2 = 8.5x the ECRO encoding; output state unchanged.
  - Why this one (fixed after Stage A, before any Stage B evidence): Stage A put the through-lens source loss in the angular factor (c16
    gain 0.152 vs s1 0.008 at the same 16x state); WL119B Stage C had coarse_m16 as the best <= 16x first-object encoding (lens 0.169 /
    0.173 vs coarse_m1 0.549); the direct part is what the existing ECRO source recipe acquires, so its samples can be re-binned at m16
    without new rays. The reflected part (G_R) has no such acquisition in the candidate.
- **Minimal input-side adaptation.** The object transport consumes the candidate through the existing EXC mechanism with input
  resolution m16 for G_S and m1 for G_R.
- **Output chains (combined class-1 / class-2 outputs).**
  - P = exact; A = the Stage A ECRO arm (S1 / SA).
  - E = the ECRO output chain: class 1 additionally reads the object's outgoing **sender table** (SA level 1 m 1) where the room reads
    the object — at the first entry of a class-1 probe walk into the object the entry is re-drawn as a table probe (uniform point in the
    level-1 cell, direction uniform in the ECRO bin, WL119B validity rule, up to 16 tries) and the exact walk continues. Stage A's
    class-1 arm did not include this element (the binned glass sender measured at 0.49 / 0.67 in WL120).
  - F = E with the sender table **fitted**: T1 = EXC_A (G_R + G_S) read at the entry slot (class 1), T2 = EXC_A G_R at the SA slot (class
    2; class-2 HIGH excludes G_S). EXC_A = the operator of one finite chain realisation (tracer_b.chain_chunks unchanged; WL119B budget
    8,192 / 4,096 samples per output slot for sphere / lens), aggregated per (output slot, input slot) at m1 and m16. No learned
    generator is trained.
- **Inputs.** X; c1, c16 (Stage A oracle tables, replica k with camera seed k); cd16 (oracle candidate); p1 / pd16 (practical: G_S from
  the existing recipe, 16 points per level-1 cell x 64 light samples, binned at c1 and c16 from the same samples; ONE realisation shared by
  both camera seeds so its noise enters the metric; G_R = the oracle c1 table in both).
- **First-object tables.** Per held-out light, the object's direct-light outgoing table F1 = E[tau L_e(exit)] from two chain
  realisations A / B, and the predictors EXC_s x G_S (oracle replica 0 with A, 1 with B; practical shared); debiased bin metric pooled
  over lights (WL119B C.5 form).
- **Costs.** State floats, EXC entries, measured encode (one source-table construction), apply (one EXC product, torch CSR float32) and
  readout (4M table reads) times on the 5080.
- **Frozen rules (HIGH, gated ROIs).** G_ideal: gid_E = e_E_c1 − e_E_cd16 material. G_prac: gp_E = e_E_p1 − e_E_pd16 material. G_fit: gf
  = e_F_p1 − e_F_pd16 material. masked: gid_A material but not G_ideal. out_dom: e_E_X − 2 SE > 0.05 and e_E_X >= 0.5 e_E_c1.
  pot_material: pot_E = e_E_c1 − e_E_X material. harm: gid_E CI upper < −0.02 (gated and control). residual: e_F_pd16 − 2 SE > 0.05.
  cost: state and EXC entries each <= 16x.
  - Outcome, first match: NOT_EVALUABLE (test / missing ROI / contract); STOP_REGRESSION (harm); STOP_OUTPUT_DOMINANT (out_dom on every
    gated ROI with pot_material, at least one such ROI; or none with pot_material and out_dom on >= 1); STOP_OUTPUT_MASKS; STOP_NO_GAIN;
    STOP_PRACTICAL; STOP_FITTING; STOP_COST; STOP_BOTTLENECK_MOVES (every fully passing ROI has residual); else
    SOURCE_PRESERVATION_SUPPORTED. All gates are reported whatever the label.
- **Workloads.** The Stage A plan unchanged (same held-out lights and views); new camera / probe seeds (bases 62 / 63); Stage A oracle
  tables reused.
- **Tests (test123b, dev workloads).** TB1 sub-bin / operator aggregation; TB2 broadcast reduction to the ECRO walk (class 1 / 2; ec, es,
  ef); TB3 affine linearity (ec, es, ef); TB4 energy (furnace EXC row sums, es / ec furnace, practical-flux unbiasedness over 24
  realisations); TB5 output layout, exit-face check.

### 2.4 Stage B development exposure and amendment (disclosed in si123b.json)

- Development changes before the freeze: a method-name collision with tracer_b (`_walk_b`, used by its camera) was renamed `_walk_sb`;
  TB4 first required row sums >= 0.98 per slot and a 3-SE es / ec test (the lens has one slot at 0.968; the dev camera pass has one
  launch); a c16-only encode timing was added; the sender re-draw got an early exit once every entry lane is accepted (es arms 71–73 s →
  17–21 s per pass; totals unchanged to 2.4e-4).
- Dev exposure (one light per ROI, no CI): lens L1 through_focal HIGH e_A_X 0.023, e_E_X 0.067, e_E_c1 0.136, e_E_cd16 0.092, e_E_c16
  0.092, e_E_pd16 0.094, e_F_pd16 0.115 (gid_E 0.044, gp_E 0.044, gf 0.020); sphere S0 floor caustic HIGH unchanged by the candidate
  (its HIGH is the class-2 component); first-object c1 / d16 / p1 / pd16 sphere 0.483 / 0.282 / 0.489 / 0.292, lens 0.474 / 0.097 /
  0.478 / 0.112.
- Disclosed design facts: the candidate form, the out_dom share 0.5 and the outcome order were fixed after the Stage A results were known
  (with the Stage A output arm the through-lens focal ROI would already meet out_dom: 0.414 >= 0.5 x 0.611); the Stage B workloads are the
  Stage A held-out workloads.
- **Amendment 1 (377e48d9).** The first Stage B chain launch stopped at its test step: the revised TB4 per-slot rule (row sum = 1 −
  truncated fraction) had not been executed before the freeze and failed on the dev lens (max 0.0048). Attribution: 0.042 % of the lens
  chains are still inside after MAXD (tau 0) and 0.018 % end with throughput exactly eta² = 2.25 (internal-reflection / TIR flags; starts
  the mesh treats as inside, near seams) — properties of the unchanged WL119B chain rule. TB4 now requires the mean row sum within 1e-3,
  every completed-chain throughput != 1 equal to eta², and both fractions <= 1e-3. The revised tests passed on the dev root before the
  relaunch. No held-out step had run.
- **Amendment 2 (2f50f098), execution only.** Probe pass S130 V0 seed 1 (started 03:31) hung: after ~6 h its process sat at one CPU
  core with the GPU idle; a py-spy dump showed it inside the Dr.Jit evaluation forced by the entry count of a fitted (ef) class-1
  variant (tracer123b.py:147, `np.asarray` of a mask; no unbounded loop there). 151 of 152 passes had finished normally (last 07:21).
  The process was killed by PID at 09:41; the chain recorded PROBE_FAILED and stopped. Relaunched unchanged: finished outputs skipped,
  the one pass rerun with its frozen seeds (09:42–09:47, normal), then the analysis. No code, rule or input changed. Cause of the hang
  not attributed.

## 3 Measurement

### 3.1 Stage A tests and contracts

- T1 encoding 0 mismatches / 800k (sphere, lens); T2 furnace max rel 2.0e-7 / 4.2e-6; T3 scale 1.2e-6 / 6.1e-7, superposition 1.3e-7 /
  2.7e-7; T4 G_S vs recipe total 1.0016, W / pi max dev 0.0013 (c1) / 0.0072 (s16); T5 exact probes = WL119B probes to <= 8.4e-8.
- Contract (pt.X vs camera R1 HIGH, gated ROIs): energy 0.999 / 1.0003 / 1.0004 / 1.0001; all pass. Probe exhaustion <= 7.0e-5.

### 3.2 Stage A attribution (HIGH; frozen outcome PROCEED_B)

| gated ROI (lights) | e_out | e_in c1 / s1 / c16 / s16 | e_comb c1 / s1 / c16 / s16 | pot [CI] | gain s1 / c16 |
|---|---|---|---|---|---|
| S_ZC floor_caustic (16) | 0.426 | 0.263 / 0.250 / 0.123 / 0.059 | 0.474 / 0.469 / 0.442 / 0.430 | 0.049 [0.048, 0.049] | 0.006 / 0.033 |
| S_V0 receiver_minus_caustic (16) | 0.018 | 0.014 / 0.012 / 0.005 / 0.002 | 0.022 / 0.021 / 0.020 / 0.019 | 0.003 | 0.001 / 0.002 |
| L_VTLL through_focal (20) | 0.414 | 0.500 / 0.472 / 0.138 / 0.096 | 0.611 / 0.603 / 0.458 / 0.441 | 0.197 [0.196, 0.197] | 0.008 / 0.152 |
| L_V0 receiver (16) | 0.012 | 0.011 / 0.010 / 0.003 / 0.002 | 0.016 / 0.016 / 0.013 / 0.012 | 0.004 | 0.000 / 0.004 |

- Material pot: L_VTLL through_focal only (S_ZC 0.049 is 10 % of e_comb, below the 0.25 share). Material gain there: c16 (0.152), not s1.
- Components: S_ZC floor_caustic HIGH is the class-2 component (c2 e_out 0.470 / e_comb 0.523; c1 0.003); L_VTLL through_focal HIGH is
  the class-1 component (c1 = high; the c2 component there carries negligible signal and is degenerate: e_comb 0.000, pot −0.422).
- Complete image: S_ZC e_out 0.057, e_comb 0.064, pot 0.007; L_VTLL e_out 0.359, e_comb c1 0.529, c16 0.397, pot 0.170.
- Class-2 (object-surface) component elsewhere: S_V0 e_out 0.130, e_comb 0.150, pot 0.020; L_V0 e_out 0.191, e_comb 0.269, pot 0.077,
  c16 gain 0.060.
- Control O_V0: all quantities <= 0.007, pot and gains within ±0.004.
- Descriptive: L_VTLL object HIGH e_out 0.396, e_comb 0.570, pot 0.175, c16 gain 0.141; annulus 0.129 / 0.187 / 0.058 / 0.045; S_ZC
  receiver 0.276 / 0.311 / 0.035; S_V0 floor_caustic 0.387 / 0.438 / 0.051 [0.002, 0.101].
- Time: tables 7.9 min, 152 passes 78 min at 4 concurrent (single pass ≈ 110–134 s alone; camera 2.5–4.6 s of it).

### 3.3 Stage B tests, contracts and execution

- Tests (held-out chain run, dev root): all pass. TB1 sub-bin aggregation rel 1.8e-6 / 2.2e-6 (oracle), 6.4e-8 / 8.7e-8 (practical);
  operator aggregation max abs 2e-16. TB2 broadcast reduction (ec / es / ef, class 1 / 2) <= 1.3e-10. TB3 affine linearity <= 4.2e-7.
  TB4 sphere / lens: EXC mean row sum 1.0000001 / 0.99973; truncated fraction 0 / 4.1e-4; eta² fraction 0 / 1.7e-4; es vs ec furnace
  −3.8e-9 / 3.6e-5; practical-source flux 1.0058 ± 0.0066 / 1.0012 ± 0.0017 (24 realisations). TB5 layout and exit face 1.0 / 0.9996.
- Contract (pt.X vs camera R1 HIGH, gated ROIs): energy 1.0000 / 1.0003 / 1.0013 / 1.0000; signed-square bounds met; contract_ok.
- Probe exhaustion max 3.4e-5. Sender re-draw (es): 215 M entries, exhausted 4.6e-9; fitted entry (ef): 184 M entries, none exhausted.
- Missing ROI: L_V0 focal (descriptive; fewer than 64 px in every workload). No gated ROI missing.
- Execution: tests / src / exc / cost 03:19–03:21; 152 probe passes at 4 concurrent 03:21–07:21 (151) plus the amendment-2 rerun
  09:42–09:47; analysis 09:47–09:50. Pass time median 286 s (sphere 287, opaque 208, lens 321), sum 12.1 process-hours.
- Disclosure: the cost job (encode / apply / readout timings, 03:21:16–03:21:20) ran while the Stage A figure script was regenerating
  figures on the CPU. The relaunches skipped the finished cost outputs, so the timings below come from that overlapped run.

### 3.4 Stage B first-object tables (held-out lights; WL119B C.5 bin metric; light-bootstrap 95 % CI)

| object (lights) | ECRO input c1 (oracle) | candidate G_S x16 (oracle) | c1 (practical) | candidate (practical) |
|---|---|---|---|---|
| glass sphere (16) | 0.445 [0.426, 0.465] | 0.234 [0.217, 0.248] | 0.453 [0.434, 0.472] | 0.259 [0.239, 0.276] |
| lens (25) | 0.564 [0.544, 0.583] | 0.179 [0.159, 0.192] | 0.564 [0.544, 0.584] | 0.182 [0.163, 0.194] |

- Flux medians 0.99–1.02. Per-light q90: candidate practical 0.296 (sphere) / 0.212 (lens).
- Consistency with WL119B Stage C (lens, other lights): coarse_m1 0.549, coarse_m16 0.169 / 0.173.
- No arm meets the WL119B bin tolerance 0.10.

### 3.5 Stage B arms (HIGH; frozen outcome STOP_OUTPUT_DOMINANT)

Error columns are e_<output>_<input>. P = exact output; A = Stage A output arm; E = ECRO output chain with the object's sender table; F =
E with the fitted EXC sender / output tables.

| gated ROI (lights) | A·X | A·c1 | E·X | E·c1 | E·cd16 | E·c16 | E·pd16 | F·pd16 |
|---|---|---|---|---|---|---|---|---|
| S_ZC floor_caustic (16) | 0.426 | 0.474 | 0.426 | 0.474 | 0.474 | 0.442 | 0.474 | 0.474 |
| S_V0 receiver_minus_caustic (16) | 0.018 | 0.022 | 0.019 | 0.022 | 0.022 | 0.020 | 0.022 | 0.022 |
| L_VTLL through_focal (20) | 0.414 | 0.611 | 0.608 | 0.698 | 0.632 | 0.631 | 0.632 | 0.633 |
| L_V0 receiver (16) | 0.012 | 0.017 | 0.013 | 0.017 | 0.017 | 0.013 | 0.017 | 0.017 |

Paired differences (HIGH, 95 % CI):

| gated ROI | pot_E (E·c1 − E·X) | gid_E (E·c1 − E·cd16) | gp_E (practical) | gf (fitted) | snd (E·X − A·X) | prac / fitc | keep (E·cd16 − E·c16) |
|---|---|---|---|---|---|---|---|
| S_ZC floor_caustic | 0.048 [0.047, 0.049] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.000 | 0.032 [0.031, 0.033] |
| S_V0 receiver_minus_caustic | 0.003 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 / 0.000 | 0.002 |
| L_VTLL through_focal | 0.090 [0.090, 0.091] | 0.066 [0.066, 0.066] | 0.066 | 0.066 | 0.194 [0.193, 0.194] | 0.000 / 0.001 | 0.001 |
| L_V0 receiver | 0.004 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.000 | 0.003 |

- Gates: L_VTLL through_focal — G_ideal, G_prac, G_fit true; pot_material true; out_dom true (E·X 0.608 >= 0.5 x 0.698); residual
  true (F·pd16 0.633). S_ZC floor_caustic — pot_material true, G_ideal false, out_dom true (0.426 >= 0.5 x 0.474), residual true.
  S_V0, L_V0 — nothing material. masked false and harm false everywhere. Cost rule met.
- Outcome by the frozen order: no test / contract / missing-ROI failure; no harm; out_dom holds on both gated ROIs with pot_material →
  **STOP_OUTPUT_DOMINANT**. The later gates are reported, not used.
- Controls (O_V0 floor_near / receiver): every arm <= 0.005; every difference within ±0.006 with CIs spanning 0.
- Complete image (L_VTLL through_focal): A·X 0.359, E·X 0.527, E·c1 0.606, E·cd16 0.548, F·pd16 0.549; gid_E 0.058, snd 0.168. S_ZC
  floor_caustic: E·X 0.057, E·c1 0.063, E·cd16 0.063.
- Components. L_VTLL through_focal HIGH is the class-1 component (c1 = high); its class-2 component carries negligible signal and is
  degenerate (all E arms 0.000; F·c16 0.100). S_ZC floor_caustic HIGH is the class-2 component: E·X 0.469, E·c1 0.523, E·c16 0.488,
  E·cd16 0.523. Other class-2 components: S_V0 0.130 / 0.151 / 0.136 / 0.151; L_V0 0.191 / 0.269 / 0.208 / 0.269 (same columns).
- Descriptive ROIs:
  - L_VTLL object HIGH: E·X 0.568, E·c1 0.658, E·cd16 0.591, F·pd16 0.592 (gid_E 0.067, snd 0.172); its class-2 component F·c1 0.353
    vs E·c1 0.392 (fitc −0.039 [−0.108, 0.029]).
  - L_VTLL annulus HIGH: E·X 0.131, E·c1 0.189, E·cd16 0.189, E·c16 0.144 (class-2 driven).
  - S_ZC receiver HIGH: 0.276 / 0.311 / 0.311 / 0.289 (E·X / E·c1 / E·cd16 / E·c16).
  - S_V0 floor_caustic HIGH: 0.391 / 0.441 / 0.441 / 0.408, CIs about ±0.05.

### 3.6 Stage B cost (measured on the 5080, one process, median of repeated calls; overlap disclosed in 3.3)

| quantity | sphere (S128) | lens (L128) |
|---|---|---|
| level-1 cells / output slots | 32 / 2,048 | 72 / 4,608 |
| input state floats, c1 → cd16 (ratio) | 12,288 → 104,448 (8.5x) | 27,648 → 235,008 (8.5x) |
| output table floats (unchanged) | 6,144 | 13,824 |
| EXC entries, m1 → m1 R + m16 S (ratio) | 189,745 → 1,282,790 (6.76x) | 428,207 → 2,349,083 (5.49x) |
| apply, one EXC product, 3 channels | 55 → 138 µs | 62 → 206 µs |
| encode, one light (c1 only / c16 only / both from one sample set) | 2.0 / 2.5 / 3.2 ms | 2.6 / 4.2 / 5.2 ms |
| readout, 4M table reads (layout unchanged) | 116 µs | 119 µs |

## 4 Observation

- With an exact source, the ECRO output chain alone gives HIGH errors of 0.608 (through-lens focal) and 0.426 (sphere floor caustic),
  against a tolerance of 0.05. That is 87 % and 90 % of the ECRO-input chain errors (0.698 and 0.474).
- On the through-lens focal ROI, the object's sender table (level 1, m 1) adds 0.194 to the Stage A output arm (A·X 0.414 → E·X
  0.608). The source-side potential under the full output chain is 0.090, smaller than the Stage A estimate (0.197).
- The candidate recovers 0.066 of that 0.090 (73 %). It matches the full angular x16 encoding of both parts (E·c16 0.631), at about
  half its input state (8.5x vs 16x).
- The gain survives the practical source tables (prac 0.000) and fitted EXC tables (fitc 0.001). The F·pd16 result, 0.633, equals the
  ideal E·cd16 to within 0.001.
- On the sphere floor caustic, the candidate changes nothing (gid_E 0.000). There the HIGH is the class-2 component, which reads only
  G_R. Re-encoding G_R at x16 too (c16) would recover 0.032 of the 0.048 potential; the candidate leaves that part unaddressed.
- First-object tables: the candidate halves the sphere error (0.445 → 0.234 oracle, 0.259 practical) and divides the lens error by
  about 3 (0.564 → 0.179 oracle, 0.182 practical). It does not reach the WL119B bin tolerance 0.10.
- Costs: EXC entries go up 5.5–6.8x and apply time 2.5–3.3x, both in the tens-to-hundreds of µs per product. Encoding a light costs a
  few ms more. Output state and readout are unchanged.
- No harm on the gated or control ROIs. The opaque control is unaffected.

## 5 Interpretation

- The binned source loss is real and partly recoverable at modest cost, but it is not the main error in the ECRO HIGH for these
  dielectric workloads. With the existing output resolution — the object's sender table plus the room's 25 cm patch / SA readouts —
  the error stays far above tolerance even with an exact source.
- Stage A's attribution understated the output side: its class-1 output arm left out the object's sender table. That table
  (resolution fixed by the ECRO output contract) is itself the largest single increment on the through-lens path (+0.194). This agrees
  in direction with WL120, which measured the binned glass sender itself at 0.49 / 0.67 (a different metric); here its effect is
  observed inside the full chain.
- The candidate behaves as designed: linear in the source, no new rays (direct-light samples re-binned), an unchanged output contract,
  and the expected gain on the class-1 path. Its benefit is bounded by what the output chain lets through.
- Path coverage: the candidate addresses only the direct-light incident part. The reflected incident field (G_R) drives the class-2
  HIGH (the sphere caustic, the lens receivers / annulus) and keeps the ECRO encoding.
- Evidence level: oracle feasibility (cd16) and finite-chain fitted behaviour (F) are measured. No learned generator was trained,
  learned HIGH was not replaced, and how a trained ECRO generator behaves with an m16 direct input is unmeasured.

## 6 Unresolved Question

- How the 0.608 through-lens output-chain error divides between the sender table's spatial and angular resolution and the room
  readout (S1 25 cm patch). This batch measured only the increment of the whole sender table.
- Whether any practical acquisition exists for a sub-bin reflected incident field (G_R) at bounded cost. Only an oracle c16 G_R was
  measured: on the sphere caustic it gives 0.032.
- Whether a trained ECRO generator (rather than a finite-chain EXC) reproduces the m16 direct-input behaviour, and at what training
  cost.
- The cause of the one hung probe pass (Dr.Jit evaluation at a mask export; amendment 2).

## 7 Architecture Verdict

Frozen outcome **STOP_OUTPUT_DOMINANT** (Stage A PROCEED_B → Stage B STOP_OUTPUT_DOMINANT). Nothing is adopted; no main-branch change; no
successor is authorised.

- **Q1 — Is the source loss material?** Under the full ECRO output chain: yes on the through-lens focal HIGH (pot_E 0.090, CI
  [0.090, 0.091]) and the sphere floor caustic (0.048, CI [0.047, 0.049]). It is a minority share: 13 % and 10 % of the chain error.
  Not material on the receiver ROIs or the opaque control.
- **Q2 — Does a compact encoding improve it with the existing output?** Yes on the class-1 through-lens path: cd16 gives 0.698 →
  0.632 (gid_E 0.066 material, 73 % of the potential, equal to full x16). No on the class-2 sphere caustic, which the candidate does
  not touch. First-object error is halved (sphere) or divided by about 3 (lens).
- **Q3 — Does it survive practical acquisition and fitting?** Yes at the measured level. The practical source and fitted EXC tables
  lose at most 0.001 (G_prac and G_fit material), and first-object practical 0.259 / 0.182. Learned (trained-generator) dynamics are
  unverified.
- **Q4 — Cost?** Input state 8.5x the ECRO source encoding; EXC entries 5.5–6.8x; apply 138–206 µs vs 55–62 µs per product; encode
  +1–2.6 ms per light; output state and readout unchanged. Within the frozen 16x cost rule.
- **Q5 — Is it sufficient to continue dielectric development within ECRO?** Not by this evidence. With an exact source the ECRO output
  chain alone stays at 0.608 / 0.426 against the 0.05 tolerance. The candidate's fitted practical chain leaves 0.633 on the
  through-lens focal ROI. The limiting element measured here is on the output side, which the brief keeps fixed.

## 8 Reproducibility

- Commits (branch `ecro_dielectric`, not pushed): Stage A freeze 9f52636e; Stage A amendments 1351280c, 14bc37d5, 9759f6cf; Stage B
  freeze ab712240; Stage B amendments 377e48d9, 2f50f098; close-out (this worklog, figures, roadmap) in the commit that adds this file.
- Protocols: `experiments/ecro_si123/protocol/si123.json`, `si123b.json` (code SHA-256 per amendment), `si123b_dev_notes.json`,
  `plan123.json`, `planB_dev.json`.
- Chains: `chain123.sh` (Stage A), `chain123b.sh` (Stage B; resumable, every job skips finished outputs; hash check of the frozen code
  before any step).
- Seeds: Stage B bases camera 62, probe 63, practical source 64, EXC chain 65 (per workload / seed offsets in jobs123b.py); Stage A
  tables reused as the oracle inputs.
- Outputs: `results/si123/primary/A/` (Stage A), `results/si123/primary/B/` (Stage B: `stageB.json`, `exc_*.npz`, `first_*.npz`,
  `cost_*.json`, `prB_*.npz`), logs in `logsB/`, chain status `chainB.status` (local 5080, gitignored, kept).
- Environment: local RTX 5080 (driver 610.88), Windows 11; Python 3.11.9, Mitsuba 3.5.1 (cuda_ad_rgb), Dr.Jit 0.4.6, torch 2.8.0+cu128,
  NumPy 1.26.4 (`external/8dna26/.venv-cu128`). WL119B tracer code imported unchanged (`ecro_d01b/tracer_b.py`, `ecro_d01/*`).
- Reviewer package: `evaluation/123/` (index.html, index.pdf, manifest.json with SHA-256), built by `package123.py` from the figures
  that `fig123.py` / `fig123b.py` write to `results/si123/primary/figs/` (run with `WL123_RES_SCALE=2.0667`: one absolute residual scale
  for all eight render figures, the largest per-figure in-ROI 99th percentile). Presentation only; no decision reads them. The figure
  scripts were changed after the evidence for presentation only (linear exposure instead of a Reinhard curve; the shared residual scale
  with a colour bar).
