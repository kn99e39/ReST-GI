# Worklog — WL130B Historical Transport Information Loss Regression (2026-12-15)

## 2026-12-15 KST · Scope and classification

The owner pasted a brief titled "WL130B — Historical Transport Information Loss Regression" and added: "이건 별도로 진행해줘.
네가 맡고 있던 Batch들이랑은 성격이 꽤 다를거야. 130A에서 사용한 모델을 그대로 사용하면 돼. 5080에서 수행해줘."

**Classification: suffix batch of WL130 / WL130A.** It re-evaluates the historical native-ECRO information-loss benchmarks
(WL119A sphere, WL119B lens, quantified in WL123A) with the frozen WL130 / WL130A optical transport mechanisms. It adds no
learned mechanism, does no training and does not change the WL132 Integration Batch.

**Central question (brief).** Does the WL130 / WL130A optical transport composition preserve the concentrated transport
information that native ECRO lost? The answer must separate true information preservation from three other effects:
- restoring paths that were missing;
- direct emitter visibility;
- camera-side transmission.

**Historical anchor (WL123A, oracle-level output chain, debiased relative L2; from the brief).**

| ROI | native | first-order | selective | uniform fine |
|---|---|---|---|---|
| sphere floor_caustic HIGH | 0.425 | 0.226 | 0.096 | 0.033 |
| lens through_focal HIGH | 0.607 | 0.267 | 0.027 | 0.025 |

These values are not comparable with the WL130A pooled L1 bias, which is a different estimand.

**Setup.**
- Branch `ecro_lr3_adapter`. Base `24c618ba`; this is a WL132 commit, and no WL132 file is touched or committed here.
- Code: `experiments/ecro_hist130b/`.
- Raw results: `results/hist130b/` (gitignored). Reviewer material: `evaluation/130B/`.
- Placement: the owner's local RTX 5080, as the owner asked.
- The historical tracer / metric stack (`ecro_d01`, `ecro_d01b`, `ecro_si123`, `ecro_oi123a`) and the WL128–WL130A
  transport stack (`ecro_opt128`, `ecro_mch130`, `ecro_cam130a`) are imported unchanged. The protocol fixes their sha256
  (`imported_sha256`, 32 modules), and the chain checks them before the first step.
- Historical WL123A Stage B data (`.claude/worktrees/d01/results/oi123a/primary`) are read only.

**Preserved.**
- WL130 checkpoints `results/mch130/stageT/C2_SMOOTH_seed{13001,13002}.pt`. Their sha256 is checked against the stageT record
  (T5, SC5).
- The WL130A mechanisms: smooth camera chain, OPT1 / OPT2 readout, RoomStateTex, `n_half` 4,194,304, `m_per_cell` 64.
- The historical geometry, lights, cameras and ROIs.
- All historical worklogs and verdicts. WL130A stays PARTIALLY_SUPPORTED; its V5 / V6 / V8 are not reopened.

## 2026-12-15 KST · Design (fixed in protocol `hist130b_v1` before primary evidence)

**Workloads.** Per scene, the two historical WL123A Stage B workloads with the most full 8 × 8 blocks in the loss ROI were
chosen. The counts come from the preserved camera masks (geometry only); no error value was read.
- Every sphere workload has 2,668 ROI pixels in 24 full blocks, so S128 and S129 were taken in plan order (camera ZC).
- Lens: L132 has 34,299 px in 479 blocks and L155 has 32,592 px in 462 blocks (camera VTLL). The next workloads have 108 and 49
  blocks.
- Plan-order L129 has 0 full blocks, which is why the selection rule replaced plan order.

**Arms** (per workload, 256², two independent realisations each).

| arm | what |
|---|---|
| R0 | exact probe (historical `ref`: exact point / direction, exact walk) |
| R1 | historical native scalar output chain (`base`: ECRO table SA1m1 on the object, 25 cm room patch R1), exact source and exact local transport (the WL123A oracle-level chain) |
| R2 | historical uniform fine oracle (`uni`: SA16m16 / R16 sphere, SA4m256 lens); anchor, not a gate |
| R3 | WL130 composition, physical interface response B4 |
| R4a / R4b | WL130 composition, frozen learned response C2 SMOOTH seed 13001 / 13002 |
| B0 | diagnostic: WL128 oracle exits on exact atoms |

- R0–R2 share the historical camera paths: record c12, 64 spp per camera seed in two launches, 4 probes per read.
- R3 / R4 use independent map photons per half (seed `maps`, half h) and camera samples (seed `readout`, half h).

**Matched families.** These are the event-ownership audit: tagged path families of the historical estimator matched to the WL130
families. A filter on the probe contribution callback only masks contributions. The walks, random streams and historical event
counting are unchanged, so a family and its complement add up to the historical estimand exactly.
- Sphere: class-2 HIGH contributions with `ev1 == 2` (light → one room vertex → the sphere's delta chain → the floor read).
  This is the WL130 BOUNCE family. Complement NB1: two or more room vertices before the object.
- Lens: class-1 HIGH emitter hits at `ev1 == 2` directly after an object delta interaction (light → the lens's delta chain →
  the floor point seen through the lens). This is the WL130 FIX family. Complement NFIXO.
- R3 / R4 sphere: OPT1 of the BOUNCE receiver maps.
- R3 / R4 lens: the WL130A smooth camera chain → OPT1 FIX for lens-first samples, plus OPT2 FIX for room-first samples.

**Estimands.**
- `match`: the matched family on the loss-ROI class. This is the primary estimand.
- `high`: the historical class-1 + class-2 HIGH, used for V1.
- `cls`: the loss-ROI class HIGH.

**Metric.** The historical debiased relative L2 (`analyzeD_b`) over the 8 × 8 blocks of the ROI, pooled over the two workloads
of a scene, with the three-state verdict at tolerance 0.05 (ADEQUATE also needs SE ≤ 0.015).
- V1 uses the historical estimator itself (launch jackknife; arm and reference on the same camera paths).
- Every primary comparison uses the masked-pixel block bootstrap (the historical fallback) for every arm alike. This is
  because R3 / R4 do not share R0's camera paths.

**Criteria.** The verbatim text is in `protocol130b.json` → `criteria`.
- **Meaningful improvement** of Y over X: Δ = e(X) − e(Y) ≥ 0.05 and Δ − 1.96 SE_Δ > 0, with SE_Δ = hypot.
- **No meaningful improvement**: Δ + 1.96 SE_Δ < 0.05.
- **Resolution**: e(Y) ADEQUATE.
- **Partial recovery**: meaningful improvement without resolution.
- **Unresolved comparison**: neither established.
- **Loss present**: R1 matched INADEQUATE.

**Verdict items.**

| item | rule |
|---|---|
| V1 | historical estimand and estimator. Reproduced iff INADEQUATE and, per workload, \|e_new − e_WL123A\| ≤ max(3 hypot(SE), 0.1 e_WL123A) |
| V2 / V3 (sphere / lens) | SUPPORTED: loss present, meaningful improvement of R3 over R1, and resolution. CONDITIONALLY_SUPPORTED: partial recovery. NOT_SUPPORTED: no meaningful improvement. INCONCLUSIVE: otherwise or on a stop. NOT_TESTED: lens geometry stop |
| V4 | R4_s against R3 (R3 as reference) per scene and seed |
| V5 | R4 against R0 on the matched estimand, plus the matched-family coverage of the class HIGH (≥ 0.9 for SUPPORTED) |

**Stops.**
- SC1 reference precision: R0 vs the camera pass's own HIGH buckets.
- SC2 estimand alignment: the complement identity and the B0 / R0 energy ±10 %.
- SC3 path support: matched coverage < 0.05.
- SC4 geometry correspondence: p95 displacement > HB_R, or > 2 % one-sided pixels.
- SC5 frozen checkpoints.

**Realisations (disclosed in the criteria).**
- The sphere RoomStateTex is one realisation per workload, shared by both halves. Its Monte Carlo error therefore counts in
  eps, which is conservative against R3 / R4.
- B0 and B4 share the map stream by design. On the lens (no room state) B0 equals R3, so the lens SC2 B0 check is R3's own
  energy agreement.

**Minimal geometry adapter (lens).**
- `LensDomain` is a convex optical domain: two cap balls plus 384 rim planes that match the historical flat-shaded mesh rim
  exactly.
- Ports: the caps are 8 × 4 area-uniform patches and the rim has 384 facets.
- No general mesh mechanism was added.
- T3 against ray hits on the historical PLY: hit agreement 0.99999, cap normals ≤ 0.26°. The rim normal maximum (61.7°) lies at
  cap / rim seams.

## 2026-12-15 KST · Development, review and freeze

**Development.** Development passes used the training-light workloads S1 / L1 only (`results/hist130b/dev/t1`); they are not
evidence. Pre-freeze changes (listed in `protocol130b.json` → `development_record`):
- workload rule (see above);
- **SC3 threshold 0.5 → 0.05** after the development lens workload L1 showed matched coverage 0.22. The NFIXO complement holds
  the ordinary room indirect light at the floor, and the brief asks for that to be reported as a coverage gap, not a stop. The
  0.9 coverage condition of V5 SUPPORTED is unchanged;
- chunked `LensDomain` enter / leave / inside after a CUDA OOM on the 4.2 M-ray camera half (row-wise, identical results);
- T2 bounds-table tolerance 1e-12 → 1e-9 (grazing-ray rounding amplification, measured 2.9e-10; hits and exits stay exact);
- JSON booleans.

**Pre-freeze review (subagent): one blocking defect and six should-fix items, all fixed.**
- Blocking: the chain's tests gate read a POSIX path inside `python -c` and would always have stopped the chain.
- Lens R3 / R4 = M + MO2. This includes the room-first samples that R0 counts; MO2 was 0 inside the development ROI.
- The coverage denominator is the loss-ROI class HIGH for both scenes.
- SC5 is read from the run records; it had been hard-coded.
- A sphere SC4 stop gives INCONCLUSIVE.
- The guard has a maximum wait; the PDF rc is captured.
- Imported modules are hashed.
- The shared room state and B0 = R3 on the lens are disclosed.

**Development checks (S1 / L1).**
- Complement identity ≤ 5e-7 relative.
- T1–T7 pass; T7 reproduces the WL123A eps exactly (max abs diff 0).
- Learned vs physical exit ledgers agree to ~1e-5 relative. The C2 SMOOTH nets reproduce the Fresnel response; network sha256
  values match the stageT record.

**VRAM.**
- A concurrent WL132 run on the same 5080 pushed a development maps step 2.9 GB into shared memory. The step was stopped.
- The chain now starts a step only after three consecutive checks, 10 s apart, each seeing no foreign `python.exe` and a card
  at ≤ 3,000 MiB. It logs per-step dedicated / shared usage to `logs/vram.tsv`.
- Lens maps alone peak at 12.2 GB dedicated.

**Freeze:** commit `3bcd37f8` (`experiments/ecro_hist130b/` and `protocol/protocol130b.json`). The primary chain was launched
hidden and detached at 02:14 KST (`results/hist130b/primary/chain.log`).

## 2026-12-15 KST · Primary run (protocol `hist130b_v1` + Amendments 1–2)

**Execution.**
- 02:14 KST: the chain was launched from freeze `3bcd37f8`. The protocol check and T1–T7 passed (`results/hist130b/primary/tests/tests.json`).
- **Amendment 1** (`17c75823`, execution only): `qref_S128` returned rc 139 at 02:18.
  - The crash is a segfault at interpreter exit (Dr.Jit `jit_shutdown` variable leaks). It happened after the log printed
    `done qref S128` and after the atomic save.
  - `q_S128.npz` loads and is finite. The same exit crash happened unnoticed in development, where a pipe hid the rc.
  - The resume chain `chain130b_a1.sh` accepts a qref step only if both of these hold: its log holds `done qref WL`, and
    the npz loads finite.
  - `qref_S129`, `qref_L132` and `qref_L155` were accepted this way. The qref frame is a context panel only and is not
    used by any metric.
- **Amendment 2** (`05e59d72`, execution only): `readout_L132` hit a torch OutOfMemoryError at 02:55.
  - Memory at the failure: 10.17 GiB allocated plus 3.26 GiB reserved-unallocated, at the 13.53 GiB cap from `common128`
    (GPU_MEM_FRACTION 0.85).
  - L132 frames the lens larger than the development L1, which had 11.9 % lens-first samples and peaked at 4.9 GB.
  - `expandable_segments` is not supported on Windows (tested).
  - Fix: `stack130b.lens_cam_half` draws its camera samples in chunks of 4 spp per pixel instead of the default 16. The
    estimator, the per-half seed and the spp are unchanged; only the chunk partition of the random stream differs.
  - Readout peaks afterwards: L132 5.06 GB, L155 4.65 GB.
  - `check_amend130b.py` re-freezes only `stack130b.py`. Every other file keeps its frozen sha256.
- Completed outputs were reused at each resume, because every job skips an existing output.
- DONE at 03:11 KST. The PDF printed with rc 0.
- VRAM (`logs/vram.tsv`): no shared-memory overflow. Dedicated peaked at 12.0 GB (lens maps, Dr.Jit + torch), card total at
  15.1 GB, shared at ≤ 0.41 GB (probe staging).
- One maps step waited about 2 min for two foreign `python.exe` processes, from the WL132 session's disk operations.

**Stops.** None fired.
- SC1: R0 c1 + c2 against the camera pass's own HIGH buckets, historical estimator.
  - Sphere: eps 0.013 ± 0.005, energy 0.9995.
  - Lens: eps 0.000 ± 0.006, energy 0.9985.
- SC2:
  - Complement identity ≤ 6.2e-7 relative.
  - B0 / R0 energy: 1.003 (sphere), 0.999 (lens).
- SC3: matched coverage 0.908 (sphere), 0.887 (lens).
- SC4: pixel-centre displacement.
  - Sphere: p95 0.0002 mm.
  - Lens: p95 0.16 mm; one-sided 0. The maximum of 280 mm is a single pixel; the rule uses p95.
- SC5: checkpoint sha256 and `nets_unchanged` hold in every maps and readout record.

## 2026-12-15 KST · Measurement

**V1: historical loss reproduction** (historical estimand `high`, historical estimator, R1 vs R0).

| scene | pooled eps (SE) | per workload: new / WL123A Stage B | three-state |
|---|---|---|---|
| sphere floor_caustic | 0.434 (0.001) | S128 0.440 / 0.438; S129 0.426 / 0.422 | INADEQUATE |
| lens through_focal | 0.611 (0.0004) | L132 0.597 / 0.598; L155 0.632 / 0.632 | INADEQUATE |

- All four workloads agree within the rule.
- R2, the fine anchor, is ADEQUATE: 0.034 for the sphere and 0.026 for the lens. This matches the brief's values
  (sphere 0.425 / 0.033, lens 0.607 / 0.025 over the WL123A workload set).

**Matched estimand, primary estimator** (block bootstrap, every arm against R0, pooled over two workloads).

| arm | sphere eps (SE) | energy / R0 | lens eps (SE) | energy / R0 |
|---|---|---|---|---|
| R1 historical native scalar | 0.504 (0.017) INADEQUATE | 0.688 | 0.713 (0.001) INADEQUATE | 0.285 |
| R2 historical fine oracle | 0.032 (0.005) ADEQUATE | 0.988 | 0.031 (0.001) ADEQUATE | 0.981 |
| R3 current, physical response | 0.000 (0.005) ADEQUATE | 1.002 | 0.000 (0.003) ADEQUATE | 0.999 |
| R4a current, learned s13001 | 0.000 (0.005) ADEQUATE | 1.002 | 0.000 (0.003) ADEQUATE | 0.999 |
| R4b current, learned s13002 | 0.000 (0.005) ADEQUATE | 1.002 | 0.000 (0.003) ADEQUATE | 0.999 |
| B0 oracle exits (diag.) | 0.000 (0.007) ADEQUATE | 1.003 | 0.000 (0.003) ADEQUATE | 0.999 |

- eps 0.000 means the debiased squared difference was ≤ 0, and the estimator clamps it to 0.
  - Values: sphere R3 −4.1e-4, lens R3 −5.5e-7. That is, no bias is detectable at SE 0.005 / 0.003.
  - The rows are not degenerate: the reference is R0 on its own realisations, and the energy ratio 1.0016 ± 0.004 is
    estimated alongside.
- n_eff is 32 (sphere) and 1,001 (lens).
- The per-workload sphere rows (24 blocks, n_eff < 20) are NOT_EVALUABLE individually; the pooled rows are the ruled ones.
- Per-workload lens R3: 0.000 (L132) and 0.009 ± 0.004 (L155).
- The R1 matched loss is larger than its historical HIGH loss (0.50 vs 0.43; 0.71 vs 0.61). The historical loss lies in
  the matched families.

**Differences** (meaningful-improvement rule):

| difference | sphere Δ, 95 % CI | lens Δ, 95 % CI | outcome |
|---|---|---|---|
| R1 − R3 | 0.504, [0.469, 0.539] | 0.713, [0.706, 0.719] | meaningful in both scenes |
| R4 − R3 | 0.000 ± 0.007 | 0.000 ± 0.004 | no meaningful difference |
| R3 − R2 | −0.032 ± 0.007 | −0.031 ± 0.003 | no meaningful difference (R3 at least as good as the fine anchor) |

**Learned vs physical, R3 as reference.** These are the V4 rows.
- Sphere: R4a eps 1.5e-6, R4b 2.6e-6.
- Lens: R4a 5.8e-5, R4b 8.1e-5.
- The C2 SMOOTH nets reproduce the smooth Fresnel split to about 1e-5. On these smooth interfaces only the energy split is
  learned; directions and TIR come from analytic kinematics (WL130 scope).
- The B0 vs R3 sphere row (0.023 ± 0.004) is the RoomStateTex cell estimate against exact per-hit sources. It is
  diagnostic only.

**Footprint** (matched, mean of two realisations; R0 = 1).

| workload | arm | energy | peak block | r50 | centroid shift | block shape corr. |
|---|---|---|---|---|---|---|
| S128 | R1 | 0.675 | 0.426 | 1.132 | 26.1 mm | 0.933 |
| S128 | R3 / R4 | 0.999 | 1.010 | 1.010 | 0.7 mm | 0.999 |
| S129 | R1 | 0.703 | 0.437 | 1.181 | 29.2 mm | 0.949 |
| S129 | R3 / R4 | 1.006 | 1.006 | 0.999 | 0.5 mm | 0.999 |
| L132 | R1 | 0.313 | 0.331 | 1.006 | 0.5 mm | 0.339 |
| L132 | R3 / R4 | 0.998 | 0.975 | 1.000 | 0.05 mm | 0.602 |
| L155 | R1 | 0.248 | 0.250 | 0.971 | 0.7 mm | 0.607 |
| L155 | R3 / R4 | 1.000 | 0.961 | 1.001 | 0.04 mm | 0.954 |

- R2 for comparison: energy 0.96–0.99, peak 0.96–1.00, shape 0.95–0.999.
- The block shape correlation includes realisation noise. The lens R3 frames are noisier per pixel than R2 (split-half
  noise 0.144 vs 0.039 in the WL130A-style L1), which lowers the L132 correlation.

**Other measurements.**
- WL130A-style pooled L1 bias (a different estimand; labelled only):
  - R1: 0.472 (sphere), 0.701 (lens).
  - R2: 0.050, 0.023.
  - R3 / R4: 0.020, 0.020.
- R-family (exterior reflection) share of the sphere OPT1 in the ROI: 0.38 %. This bounds the possible double counting of
  N's reflection branch, noted in development, at a negligible level here. WL130A is not reopened.

**Runtime and memory** (5080, uncontended steps, descriptive).
- WL130 maps, 4 arms × 2 halves × 4.19 M atoms:
  - Sphere BOUNCE: 99–107 s (B4 16–18 s, C2 33–36 s per arm).
  - Lens FIX: 370–396 s (B4 87–92 s, C2 97–106 s).
- Readout: sphere 0.5 s; lens camera chain 33–45 s per half.
- State: 7.1 MB per arm per half.
- Peak memory: torch 1.0 / 5.8 GB (maps), 2.2 / 5.1 GB (readout); process dedicated ≤ 12.0 GB.
- Historical probes per matched variant: sphere 1.1–1.3 s; lens 8.6–22 s.
- These are different estimators. No cost comparison is claimed.

## 2026-12-15 KST · Verdicts (frozen rules)

| item | verdict | basis |
|---|---|---|
| V1 historical scalar loss reproduction | SUPPORTED | R1 INADEQUATE in both scenes; all four workloads agree with WL123A within the rule |
| V2 sphere spatial preservation | SUPPORTED | loss present; R1 − R3 0.504 meaningful; R3 ADEQUATE |
| V3 lens spatial-angular preservation | SUPPORTED | loss present; R1 − R3 0.713 meaningful; R3 ADEQUATE |
| V4 frozen learned response utility | SUPPORTED | R4 vs R3 ADEQUATE for both seeds in both scenes |
| V5 actual HIGH transport information preservation | CONDITIONALLY_SUPPORTED | R4 ADEQUATE vs R0 for both seeds in both scenes; lens matched coverage 0.887 < 0.9 |

## 2026-12-15 KST · Interpretation

- **Separating the effects the brief names.**
  - Direct emitter visibility is outside both matched families. The sphere family is read at floor pixels lit through the
    sphere from a room vertex. The lens family is the emitter reached through the lens from a floor point.
  - Camera-side transmission (lens) is exact and shared in R0–R2. R1 loses 71 % of the matched energy with an exact
    camera path, so the historical loss is not camera-side.
  - Restored missing paths do not explain the result:
    - R1 contains the family (energy 0.69 / 0.29, not 0).
    - The same historical machinery with fine tables (R2) recovers 0.98.
    - R1's loss is therefore resolution of the object-side scalar state: lost concentration (peak 0.25–0.44) and energy.
  - On these matched families R3 / R4 preserve that information at the level of the fine anchor or better.
- **What this does not show.**
  - Coverage gaps (not evaluated by the WL130 composition here):
    - Sphere NB1: two or more room vertices before the object, 9 % of the class HIGH in the ROI.
    - Lens NFIXO: other class-1 HIGH families at the through-lens floor point, including the ordinary room indirect,
      11 %.
  - Only two smooth-dielectric scenes with two workloads each were tested.
  - The learned response is a near-exact Fresnel fit, so V4 does not test a hard learned function. The rough response
    was not used.
  - The sphere RoomStateTex is shared by both halves. Its error counts in eps, conservatively.
  - The WL130A-style L1 bias of R3 (0.020) is at its own estimand's noise level and is reported only as a label.
- The fine oracle R2 is an anchor, not a gate. R3 − R2 shows no meaningful difference.

## 2026-12-15 KST · Unresolved questions

- The unmatched 9–11 % of the class HIGH (sphere NB1, lens NFIXO) is not evaluated against the WL130 composition here.
- The rough-interface learned response was not tested on these benchmarks; WL130 / WL130A measured it elsewhere.
- Why `qref` crashes at Dr.Jit exit while the probe jobs do not was not investigated (Amendment 1 only).

## 2026-12-15 KST · Close-out

- Reviewer package: `evaluation/130B/`.
  - `index.html`, `index.pdf` (10 pages, one figure per page), four workload figures, the error chart, radial profiles.
  - `manifest.json` (sha256 of every figure, error scale M = 2.93, exposure rule), `analysis130b.json`,
    `protocol130b.json`, and Amendments 1–2.
- Raw results: `results/hist130b/primary/` (local, gitignored). Development data: `results/hist130b/dev/t1/`.
- Commits:
  - freeze `3bcd37f8`;
  - Amendment 1 `17c75823`;
  - Amendment 2 `05e59d72`;
  - close-out (this worklog, evaluation, living docs).
  - Not pushed.
- Reproduce: from `experiments/ecro_hist130b/`, run `chain130b_a2.sh`. It runs `check_amend130b.py`, then tests,
  probes, qref, maps, readout, pixgeom, analysis and package.
- Living documents: `docs/RESEARCH_ROADMAP.md` (status) and `docs/plans/INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md` (§12).
  WL130A stays PARTIALLY_SUPPORTED; its V5 / V6 / V8 are not reopened.
- Nothing is adopted. No successor is authorised.
