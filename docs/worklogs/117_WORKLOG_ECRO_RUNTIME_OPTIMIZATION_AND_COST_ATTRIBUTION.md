# Worklog — ECRO Runtime Optimization and Architectural Cost Attribution (WL117) (2026-12-01)

**Batch class.** Regular numbered batch, per the owner brief "WL117 — ECRO Runtime Optimization and Architectural Cost Attribution" (2026-11-30).

**Question.** How far can the existing ECRO architecture be optimised without changing:
- its learned transport representation, or
- its physical semantics?

And which computational constraints remain after credible implementation-level optimisation?

**Scope and boundaries.**
- Execution organisation only. No weights, ranks, resolutions, ray counts, targets, estimators or thresholds changed.
- No TF32, pruning, stale reuse or approximation.
- Nothing is adopted, and no successor batch is started.

**Preserved evidence (left unchanged).**
- WL101 historical performance.
- WL114C verdict and its D2 limitation.
- WL115 representation cost.
- WL116 and WL116A evidence.
- The active WL116B research: it was paused only for the measurement window, by its own session.

## 1. Provenance

| Item | Value |
|---|---|
| Protocol | [`experiments/ecro_rt117/protocol/wl117.json`](../../experiments/ecro_rt117/protocol/wl117.json), frozen `9fdf63cd` before any optimised-candidate result or timing |
| Amendment 1 | [`wl117_amendment1.json`](../../experiments/ecro_rt117/protocol/wl117_amendment1.json): primary machine moved to the local RTX 5080 by owner decision, before any primary step (see §1.1) |
| Commits | `9fdf63cd` freeze; `b4162c63` runtime; `e442c83f` dev fixes and round 2 (compiled heads); `f52ca273` aggregator; `3f2ede3e` Amendment 1; `5b517497` deploy fix; `bb8868c5` Windows launcher fix; `5fc457f2` exit-wrapper record. The primary chain ran from snapshot `bb8868c5` (git archive). |
| Code | [`experiments/ecro_rt117/`](../../experiments/ecro_rt117/): `env117`, `gen117` (exact generator re-organisation, CUDA-graph program), `rt117_lr3` (LR3 B1 / B2 / B3), `rt117_sss` + `run_b117` (WL101 workloads), `rt117_rep` (WL115 coarse / dense 4×4 / CAR-16), `test117_*`, `bench117*`, `prof117_lr3`, `chain117.sh`, `analyze117`, `figdata117`, `fig117`, `package117` |
| Primary machine | Local PC: RTX 5080 16 GB (driver 610.88; WDDM; also drives the display), Ryzen 9 9950X3D, Windows 11. Stack: Mitsuba 3.9.1 / Dr.Jit 1.5.0, torch 2.8.0+cu128, triton-windows 3.4.0. B1-orig used Mitsuba 3.6.4 (TransGI venv); the F3 / WL101-arm-A original stack used Mitsuba 3.5.1 / Dr.Jit 0.4.6. |
| Development machine | LabServer69 RTX 3090, shared with other jobs (development evidence only): Mitsuba 3.8.0 / Dr.Jit 1.3.1, torch 2.3.1 |
| Historical B0 | WL101 LabServer69 RTX 3090 numbers ([`results/ecro_dyn101/evidence69`](../../results/ecro_dyn101/evidence69)), compared only with that label |
| Raw results | `results/ecro_rt117/` (local / dev69; gitignored; sha256 in the reviewer manifest) |
| Reviewer package | [`evaluation/117/`](../../evaluation/117/) (`index.html`, `manifest.json`, `report117.json`, 12 figures) |
| Timeline (KST) | 69 dev phase 2026-11-30. 69 primary chain waited ~20 h for an uncontended GPU and was cancelled 2026-12-01 18:58 with zero primary steps. Local dev 19:15–19:21; local primary 19:21–19:54; figure run 19:55. |

### 1.1 Amendment 1 and machine coordination (execution only)

**Why the machine changed.** LabServer69 was never uncontended: a TransGI chain was running until ~21:00 KST, plus a foreign `stageC113` job. The owner directed:
- 「69번 말고 로컬에서 돌릴 수 있게 준비해둬」;
- that sessions using the local machine be asked to free it. Scope later stated as the whole local machine, CPU included.

The protocol's `machines.primary_timing` foresees an owner-named GPU as an execution amendment.

**Machine coordination.**
- **WL116B** (5080, other session): paused at a piece boundary 19:12:40, resumed 19:58.
- **VisModeling WL121 WSL build** (24 CPU workers): paused with SIGSTOP 19:18 on the owner's instruction in that session, resumed 19:56.

**Local adaptations (declared in the amendment before primary).** None changes a workload, baseline, repetition count, tolerance or objective.
- The Windows display GPU lists desktop C+G processes, so only pure compute ("C") processes count as foreign.
- Every local primary step also waited for machine CPU < 15 %.
- Snapshot deploy.
- Per-step timeout.

**Execution fixes (before primary).**
- torch 2.8's inductor static CUDA launcher overflows a 32-bit C long on Windows. Fix: Triton's own launcher, same kernels.
- Processes with Dr.Jit 1.5 ending in `os._exit(0)` exit with fail-fast `0xC0000409` after writing all outputs.
  - Six dev steps were logged FAILED although complete (outputs present, no traceback).
  - A `sitecustomize` wrapper in the WL117 venv now ends such processes with `TerminateProcess` and preserves the exit code.
  - The primary chain ran 37 steps with zero failures.

### 1.2 Contention record

**Before each primary block.** Every check showed:
- no foreign compute process;
- GPU utilisation 0 %;
- machine CPU 0.9–6.1 % at step start, with one exception. `scale_1.5_Bfull` (19:49:39) started at 24.8 % CPU, although the gate sample just before it was below 15 %. This coincided with a restart of the Claude Code sessions in the editor. Its distribution is tight (median 8.90, p25 / p75 8.75 / 9.04, max 9.70 ms), and it is labelled in the scaling tables.

**After each block.** The after-block check (`bench117.contention`, 10 s window, max utilisation) reported 49–94 % on most blocks. That is a check artefact, measured post hoc in the figure run:
- the first nvidia-smi sample after the block reflects our own just-finished work (93 % after an 0.83 s full-recompute block);
- utilisation is 0 % from 0.3 s on;
- no foreign process appeared in any check.

The primary blocks are therefore treated as **uncontended**. This classification is post hoc and labelled as such. The protocol rule targets foreign processes appearing; none did.

## 2. Implementation Fact

**Baselines.**

| Role | Definition |
|---|---|
| B1 | The current reference execution of the same checkpoint: eager Dr.Jit, numpy host reductions, host table hand-off, original model86 code. |
| B2 | Shared runtime: `dr.freeze` programs with explicit inputs, GPU-resident relation state, GPU float64 source reduction, DLPack hand-off, image on the GPU; original model86 generator. |
| B3 | B2 + gen117. gen117 is an exact re-organisation, applied together with CUDA-graph replay of generator + apply: mask-free scatter form factors, cached gather indices, first-layer split by linearity (patch term + bin term), `torch.compile` of the head rows (fp32 cuBLAS GEMMs + Triton-fused epilogues, TF32 off). |
| B4 | Isolated ablations: no graph, no compile, no split, exact sparse Ft (CSR), row chunking, `dr.freeze` off. |

**Workloads.** As frozen.
- **F1 scene86:** WL101 SEL / V_SSS_TOUR / V_NEAR_TOUR / V_SSS_ANIM with the WL100 checkpoints; B_sel / B_full re-measured (WL101 runtime) plus B3_full / B3_sel.
- **F2 LR3, primary and current ECRO frontier checkpoint:**
  - WL114C VDEN F_10202 (sha256 `3efd1573…`) on `scene_transgi.xml` (LF sha256 `62583fb9…`).
  - V0 640 × 360, SceneLights(64), WL114A relation state.
  - F_10203 / F_10208 as controls.
- **F3:** WL113–115 sphere room F0, N = 1,270; coarse OB1, dense 4×4 B1, CAR-16 CAR1; the cost115 edit.
- **F4:** operating points.
- **G:** `seq101.refine(s)` s = 1 / 1.5 / 2 / 3 with the same WL100 checkpoint (quality not qualified at s ≠ 1), plus LR3 N = 8,051.

**Not frozen: the WL115 sphere edit path stays eager.** The sphere centre is baked into the tracer chain as a Python constant, so a frozen replay would reuse the old geometry.

## 3. Measurement

All timings are medians from the local RTX 5080 primary phase (protocol repetitions, warm-up excluded, one sync before and after each operation), unless labelled otherwise. "Valid output" means the RGB device image e1 + e2 + hl is valid on the GPU.

### 3.1 F2 Living Room 3 (primary)

Scene LR3, representation ECRO coarse (model86 architecture, full-depth VDEN), checkpoint F_10202, RTX 5080, 640 × 360.

| Operation | spp | B1-orig (3.6.4) | B1 (WL117 stack) | B2 | **B3** | Speedup B3 vs B1 | B3 p95 / p99 / max | B3 peak alloc |
|---|---|---|---|---|---|---|---|---|
| static frame (cached table) | 1 | 11.59 | 6.71 | 0.65 | **0.65** | 10.4× | 0.69 / 0.73 / 0.81 | 763 MiB |
| source update (cached factors) | 1 | 132.96 | 128.23 | 6.78 | **6.39** | 20.1× | 6.58 / 6.66 / 6.68 | 888 MiB |
| full recompute (same geometry; cost diagnostic) | 1 | 214.34 | 207.68 | 19.39 | **15.95** | 13.0× | 16.15 / – / 16.26 | 888 MiB |
| static frame | 4 | 12.05 | 7.18 | 1.21 | **1.21** | 5.9× | 1.28 / 1.31 / 1.36 | 763 MiB |
| source update | 4 | 133.47 | 128.61 | 7.30 | **6.93** | 18.6× | 7.16 / 7.26 / 7.27 | 888 MiB |
| full recompute | 4 | 215.82 | 208.13 | 19.91 | **16.51** | 12.6× | 16.59 / – / 16.84 | 888 MiB |

All values are in ms. p99 is reported only where n ≥ 100.

- **Cold start.** B3 init takes 8.6 s, of which 5.5 s is building the host patch tables (MeshGeom). B1 takes 6.6 s.
- **Resident state (B3).** Factors 259.5 MiB, generator cache 294.5 MiB, Dr.Jit tables 109.5 MiB, relation 62.9 MiB.
- **Correctness.** Same-machine checks all pass. Cross-GPU reference comparisons fail (§3.5).

**LR3 ablations** (B4; full recompute, 1 spp).

| Variant | Time (ms) |
|---|---|
| B3 with CUDA graph | 15.95 |
| no graph | 15.80 |
| no compile (with graph) | 17.37 |
| no split, no compile | 18.65 |
| exact sparse Ft | 16.54 |
| chunking | 15.67 |
| `dr.freeze` off (no graph) | 20.19 |

With `dr.freeze` off, the static frame takes 4.32 ms instead of 0.65 ms, and the source update 10.06 ms instead of 6.40 ms.

**Generator substages** (instrumented CUDA events, local; generator + apply). The "original" column is model86 code; the second column is gen117.

| Substage | Original (ms) | gen117 (ms) |
|---|---|---|
| directional heads c/a | **7.18** | **6.43** |
| form factors + gather cache | 1.93 | 1.19 |
| message passing, 3 rounds of Ft·msg | 1.50 | 1.51 |
| apply | 1.95 | 1.64 |
| global heads Q/P | 0.33 | 0.32 |
| tokens / aggregation / table | remainder | remainder |
| **total** | **14.07** | **11.99** |

- Graph-replayed generator + apply: 12.04 ms wall.
- Dr.Jit GPU time per frozen program: relation rays 0.57 ms, source 1.96 ms, frame 0.31 ms (1 spp) / 0.89 ms (4 spp).

### 3.2 F1 scene86 (WL101 workloads, WL100 checkpoints, N = 1,270)

Dynamic frame = geometry update + relation + light + source + generator + apply + hand-off + frame. Values are medians in ms at 512² × 1 / 512² × 4 / 1024² × 1.

| Workload | A_sel (WL101 arm A) | B_sel (WL101) | B_full (WL101) | B3_sel | **B3_full** | B0 3090: B_sel / B_full |
|---|---|---|---|---|---|---|
| SEL | – | 7.31 / 9.64 / 8.75 | 5.90 / 8.19 / 7.32 | 6.02 / 8.22 / 7.47 | **4.61 / 6.85 / 6.04** | 15.6 / 12.6 (512×1) |
| V_SSS_TOUR | 55.35 / 56.71 / 63.21 | 7.41 / 9.79 / 8.90 | 6.00 / 8.27 / 7.42 | 6.07 / 8.25 / 7.47 | **4.63 / 6.84 / 6.06** | 15.7 / 12.6 |
| V_NEAR_TOUR | – | 6.86 / 7.26 / 7.04 | 5.36 / 5.75 / 5.55 | 5.57 / 5.97 / 5.78 | **4.08 / 4.52 / 4.28** | 14.2 / 11.0 |
| V_SSS_ANIM | – | 7.36 / 9.70 / 8.82 | 5.94 / 8.20 / 7.35 | 6.11 / 8.29 / 7.52 | **4.63 / 6.82 / 6.04** | 15.7 / 12.5 |

**B3 contribution.** Generator + apply goes from 2.54–2.59 ms (B) to 1.23–1.24 ms (B3).

**B3 ablations** (V_SSS_TOUR, 512×1).

| Variant | Time (ms) |
|---|---|
| B3 | 4.63 |
| no graph | 5.31 |
| no compile | 4.90 |

**Other measurements.**
- **p99 at 512×1.** B3_full is 4.50–5.11 ms; B_sel is 7.35–8.24 ms.
- **Static frame (cached table).** 0.30–0.83 ms at 512×1.
- **Correctness.** B3 tables match model86 to ≤ 1.04e-7 rel L1. Revisit digests are equal in every case (20 / 20 / 26 / 35), with none unequal.
- **Memory.** Torch peak is 285 MiB for B3 and 229 MiB for B.

### 3.3 F3 representations (sphere room F0, N = 1,270; cost115 edit)

Values in ms; each cell gives B1 (original code) → B3.

| | coarse OB1 | dense 4×4 B1 | CAR-16 CAR1 |
|---|---|---|---|
| Generator | 3.17 → **2.06** | 15.80 → **11.06** (chunked 9.92) | 24.99 → **17.91** (chunked 16.09) |
| Readout-table assembly | 2.50 → **0.02** | 7.07 → **0.02** | 25.49 → **0.42** |
| Frame 512² × 1 | 15.22 → **1.07** | 16.83 → **1.11** | 18.35 → **1.11** |
| Generator + table + frame | 20.9 → 3.2 | 39.7 → 12.2 | 68.8 → 19.4 |
| Edit to table (eager tracer chain) | 84.6 → **80.9** | 150.0 → **135.3** | 296.6 → **260.5** |
| B1 frame on the original 3.5.1 stack | 36.9 | 36.6 | 36.9 |

**Edit-to-table components (B3).**
- Context build: 15 ms.
- Relation rays: 56–63 ms.
- Dense descriptors: 34 ms.
- CAR support: 35 ms.
- CAR child descriptors: 71 ms.

**Representation-specific heads after gen117.** Dense 4×4 sub-patch head 8.34 ms (was 12.34). CAR-16 child head 6.19 ms (was 8.52).

**Correctness.**
- Tables, B3 vs B1: ≤ 8.6e-8 rel L1.
- Frozen frame vs direct call: 0.
- B3 frame (3.9.1) vs original-stack B1 frame (3.5.1), same seed: ≤ 1.3e-7 mean rel.

### 3.4 G scaling (scene86 synthetic refinements; same WL100 checkpoint; quality not qualified at s ≠ 1)

| N | B_full gen+apply / frame | **B3_full gen+apply / frame** | B0 3090 B_full frame | Ft nnz (density) | Torch peak B3 |
|---|---|---|---|---|---|
| 1,270 | 2.59 / 6.00 | **1.24 / 4.63** | 12.6 | 290,529 (18.0 %) | 285 MiB |
| 2,802 | 4.85 / 8.90 (step started at 24.8 % CPU, §1.2) | **3.14 / 6.82** | 17.7 | 776,482 (9.9 %) | 526 MiB |
| 5,080 | 8.82 / 13.51 | **6.46 / 11.09** | 26.2 | 1,560,805 (6.0 %) | 982 MiB |
| 11,430 | 23.28 / 31.09 | **17.25 / 25.19** | 52.5 | 3,881,062 (3.0 %) | 2,724 MiB |
| LR3 8,051 (real scene) | – | 12.04 (graph, profile) / 15.95 full recompute | – | 897,842 (1.39 %; row nnz median 31 / p95 351 / max 402) | 888 MiB |

**Log-log exponents.**

| Quantity | N range | Exponent |
|---|---|---|
| Timed generator, B3_full | 1,270 → 11,430 | 1.20 |
| Timed generator, B_full | 1,270 → 11,430 | 1.00 (B's fixed per-launch overhead flattens its slope at small N) |
| Profile: c/a heads | 2,802 → 11,430 | 1.04 |
| Profile: everything except heads | 2,802 → 11,430 | 1.26 |
| Profile: everything except heads | 5,080 → 11,430 | 1.41 |
| Ft nonzeros | 1,270 → 11,430 | 1.18 |

**Dense Ft.** Grows as N²: 522 MB at N = 11,430, against a CSR footprint of ~45 MB.

### 3.5 Quality preservation ([Fig. 9](../../evaluation/117/wl117_09_quality_preservation_matrix.png))

Frozen tolerances apply, unchanged.

**Same-machine equivalence (LR3, all three checkpoints).** All pass:

| Test | Result |
|---|---|
| T1 geometry | ≤ 1.8e-7 m |
| T4 table B3 vs B2 | 1.3e-7 rel L1 |
| T4 factors | ≤ 8.3e-7 |
| T5 graph vs no graph | ≤ 9.8e-8 |
| T6 zero source | 0 |
| T6 superposition | ≤ 9e-8 |
| T6 non-negative | yes |
| T7 frozen frame vs eager | 0 |
| T7 B3 frame vs B2 | ≤ 9e-8 |

**Figure run.** B3 vs B1 table 1.3e-7 rel L1. At 4 spp with the same seed, e1 and e2 are bitwise equal and hl has max abs 3e-7.

**Comparisons against stored references from another GPU** (frozen tolerance kept, recorded as FAIL).

| Test | Machine | Result | Reference generated on |
|---|---|---|---|
| T2 relation | 69 | 0.029 % mismatch | 5080 (WL114A geometry). Locally T2 = 0.0 exactly, which confirms the 69 attribution. |
| T3 source vs WL114C stored | local | rel L1 1.7e-4 | 3090. On 69, T3 passes (2–6e-7). |
| T8 converged 512-spp readout vs WL114C | local | e1 1.4e-3 / e2 1.1e-4 / hl 1.1e-4 | 3090. On 69, T8 passes (6.8e-6). |

The log-scale error map shows the cross-GPU T8 difference as structured Monte Carlo divergence over the whole image. The same-machine B3 − B1 map stays at the 1e-8 level, with 0 % of pixels above 1e-6 ([Fig. 11](../../evaluation/117/wl117_11_absolute_error_maps_shared_scale.png)).

## 4. Observation

1. **LR3 latency.** The common runtime (B2) removes most of the LR3 cost. Further B3 gains:
   - B2 → B3: full recompute −18 % (19.39 → 15.95 ms), source update −6 %;
   - the static frame does not change.
2. **WL101 workloads on the 5080.** The WL101 runtime runs unchanged:
   - B_full / B_sel take 5.4–6.0 / 6.9–7.4 ms, against 11.0–12.6 / 14.2–15.7 ms on the 3090;
   - the selective / full ratio is 1.24 on both machines;
   - B3 lowers the dynamic frame by a further 1.28–1.37 ms (−22 to −24 % at 512×1).
3. **Selective vs full relation update.** At N = 1,270, selective update is slower than a full rebuild for both runtimes. The dirty re-trace relation update takes 1.85 ms, against 0.42 ms for re-tracing all rays.
4. **CUDA graphs.** Replay helps where launches dominate (scene86: −0.68 ms) but not at LR3 (0.15 ms worse, within run-to-run noise).
5. **Exact sparse Ft.** Message passing gets 2.7× cheaper at LR3 density, but building the CSR costs more than that saving.
6. **Remaining LR3 generator cost.** The directional c/a heads are the largest single substage before and after (51 % → 54 % of the instrumented generator). Their row count is N × bins, and their cost grows linearly with N.
7. **Superlinear remainder.** The rest of the generator grows faster than linearly (exponent 1.26–1.41): dense all-pairs form factors and message passing.
8. **F3.**
   - Table assembly and the frame were host / eager costs and are now negligible.
   - What remains is the representation's own heads: dense 4×4 8.3 ms, CAR child head 6.2 ms.
   - The edit-to-table path is dominated by the unfrozen eager tracer-chain preparation: relation rays, descriptors, CAR support (80–261 ms).
9. **LR3 cold start** is dominated by host patch-table construction (5.5 s).

## 5. Interpretation

**Cost attribution** (Fig. 3; classes A demonstrated avoidable implementation cost / B representation-dependent / C architecture-dependent / D unresolved).

**A — removed.**
- Eager Dr.Jit dispatch and host round trips:
  - static frame 6.7 → 0.65 ms;
  - the freeze-off ablation alone costs 3.7 ms on the static frame.
- Host numpy source reduction and host table hand-off: source update 128 → 6.8 ms.
- Masked form-factor construction and repeated gather-index construction: 1.93 → 1.19 ms.
- Un-fused head epilogues: compile, −1.4 ms.
- First-layer recomputation per bin: split, −0.7 ms.
- F3 host table assembly and eager frames.

**B — representation-dependent and kept.**
- The c/a heads evaluate an MLP for every (patch, bin) row: 6.4 ms at LR3, linear in N.
- The dense 4×4 and CAR-16 heads add rows per sub-cell / child: 8.3 / 6.2 ms on F0.
- These scale with the representation's output-row count. Removing them requires changing the representation, which is outside scope.

**C — architecture-dependent.**
- Every geometry change re-runs the full generator, because each message-passing round contains a global aggregation step. After one round every token depends on every patch's relation state, so no exact selective factor update exists.
- At LR3 this cost is 12 ms of the 16 ms full recompute (75 %). It sets the floor for an exact geometry update with this operator.
- Evidence: operator structure + profile.

**D — unresolved implementation questions.**
- A fused-MLP kernel for the c/a heads. Their GEMMs run as fp32 SIMT cutlass kernels with memory-bound activations; this was not attempted.
- A cheaper exact CSR build for large N. The dense N² remainder grows with exponent 1.26–1.41, so the sparse/dense crossover may lie above the tested range.
- LR3 host patch tables (cold start).
- The F3 eager edit path (baked sphere constant).
- WDDM vs Linux driver overhead.
- Process-level source-encoding nondeterminism (rel L1 1e-7–1e-6).

The remaining cost is **not** claimed to be unavoidable: the D items were not implemented.

## 6. Answers to the brief's questions

1. **Was WL101's optimised runtime reproduced?**
   - The code ran unchanged on the 5080 for all four workloads. Selective / full ratio: 1.24, the same as WL101.
   - Absolute latencies are 2.0–2.1× lower than B0, on different hardware (5080 vs 3090), Windows / WDDM and Mitsuba 3.9.1.
   - WL101's correctness qualification was not re-run for arm B. B3 vs model86 tables (≤ 1.04e-7) and revisit digests were checked.
   - **SUPPORTED** (execution and timing structure; hardware differs).
2. **Can the common improvements be applied to full-depth LR3?** Yes: B2 on LR3 gives 10.3× / 18.9× / 10.7× (static / source / full), exactly. **SUPPORTED.**
3. **Actual LR3 before → after (B1 → B3), 1 spp.**
   - static 6.71 → 0.65 ms;
   - source update 128.2 → 6.39 ms;
   - full recompute 207.7 → 15.95 ms.
   - 4 spp: §3.1.
4. **Static / source-update / geometry-update costs on valid workloads.**
   - LR3: static 0.65 / 1.21 ms; source update 6.39 / 6.93 ms (1 / 4 spp).
   - LR3 geometry update: **NOT_RUN** (no LR3 geometry edit exists). The 15.95 ms full recompute is a same-geometry cost diagnostic, not LR3 geometry-reuse evidence.
   - scene86 geometry update (B3_full): 4.08–4.63 ms at 512×1.
   - F3 edit to table: 81 / 135 / 261 ms (eager).
5. **Dominant generator substages before optimisation.** At LR3, directional c/a heads 7.18 of 14.07 ms, then apply 1.95, form factors + gather 1.93 and message passing 1.50. On F3, the dense 4×4 head is 12.3 of 16.0 ms; CAR adds a child head of 8.5 ms (25.1 total).
6. **Optimisations that materially reduced end-to-end cost.**
   - The shared runtime (frozen Dr.Jit programs, GPU-resident relation and source, DLPack hand-off, GPU image) carries most of the gain.
   - gen117 (split, cached gather, compiled heads) lowers LR3 full recompute by 18 % and scene86 frames by 22–24 %.
   - GPU table assembly and frozen frames on F3.
7. **Failed or rejected attempts.**
   - Exact sparse Ft is slower at LR3: CSR build +1.67 ms > SpMM saving 0.95 ms.
   - CUDA graph: no LR3 gain.
   - Row chunking: time-neutral, kept as a memory option.
   - WL115 edit freeze: impossible because of the baked constant.
   - Two Windows execution defects were fixed (§1.1).
8. **How much of the Dense 4×4 / CAR-16 cost is removable without changing the representation?**
   - Generator + table + frame: −69 % (dense, 39.7 → 12.2 ms) and −72 % (CAR, 68.8 → 19.4 ms).
   - The generator alone: −30 % / −28 % (−37 % / −36 % chunked).
   - Edit to table: only −10 % / −12 %, because the eager preparation was not optimised (D).
9. **Scaling with scene size, relation count and output rows.**
   - Timed generator exponent: 1.20 (N 1,270–11,430).
   - Heads grow linearly with output rows (1.04).
   - The remainder grows as 1.26–1.41, from the dense N² form factors and message passing.
   - Relation nonzeros grow as 1.18 while density falls from 18 % to 3 %.
   - Torch memory: 285 MiB → 2.7 GB.
   - The exponents hold only over the tested range.
10. **Does exact sparse / equivalent message passing materially help?** Not at LR3 (**NOT SUPPORTED** as implemented). Beyond 11,430 patches or with a cheaper exact build: **INCONCLUSIVE**.
11. **State that can be safely reused.**

    | Change | Reusable state | Evidence |
    |---|---|---|
    | Camera | The table (static frame) | T7; revisit digests |
    | Source | Factors c/a/Q/P and the gather cache | Source-update path; linearity / superposition ≤ 9e-8 |
    | Geometry | No factor reuse: relation and all factors are invalid | Global aggregation in each round |

    scene86 revisits reproduce their earlier tables exactly. LR3 geometry reuse: **NOT_RUN**.
12. **Is selective relation update beneficial?** **NOT SUPPORTED** at N = 1,270 on any of the four workloads, for both runtimes: selective is 1.4–1.5 ms slower than a full rebuild.
13. **Was fixed-checkpoint fidelity preserved?**
    - Numerical and rendering preservation: **SUPPORTED** on the same machine (tables ≤ 1.3e-7; frames bitwise or ≤ 1e-7).
    - Physical quality is unchanged by construction: same weights and readout. The WL114C limitations (recipe NOT ELIGIBLE, D2) and the SSS gate (NOT_RESOLVED) still apply.
14. **Operating points reaching 10 / 15 / 20 ms.**

    | Operating point | Median (ms) | 10 ms | 15 ms | 20 ms |
    |---|---|---|---|---|
    | LR3 static (1 / 4 spp) | 0.65 / 1.21 | ✓ | ✓ | ✓ |
    | LR3 source update (1 / 4 spp) | 6.39 / 6.93 | ✓ | ✓ | ✓ |
    | LR3 full recompute (1 / 4 spp) | 15.95 / 16.51 | ✗ | ✗ | ✓ |
    | scene86 B3_full / B3_sel (all three operating points) | 4.1–8.3 | ✓ | ✓ | ✓ |
    | G scaling, B3_full dynamic frame, N = 5,080 | 11.1 | ✗ | ✓ | ✓ |
    | G scaling, B3_full dynamic frame, N = 11,430 | 25.2 | ✗ | ✗ | ✗ |
    | F3 edit to table | 81–261 | ✗ | ✗ | ✗ |

    The LR3 full recompute misses 15 ms by 0.95 ms (1 spp) and 1.5 ms (4 spp).

    These are raw frames without denoising, on the RTX 5080 under WDDM.
15. **Dominant remaining cost.**
    - LR3 full recompute: generator + apply, ~12 of 16 ms; the c/a heads alone are ~6.4.
    - LR3 source update: source encoding (1.96 ms GPU), apply, hand-off, frame and host dispatch.
    - F3: representation heads, plus the eager edit preparation.
16. **Established architecture-dependent constraints (C).** Full generator re-evaluation after any geometry change, caused by the per-round global aggregation. This is the floor of an exact geometry update with the current operator. Representation-dependent (B): row-proportional head cost.
17. **Unresolved implementation questions (D).** Fused head kernels, a cheap exact sparse build at larger N, LR3 cold-start host tables, the F3 eager edit path, Windows/WDDM vs Linux overhead, source-encoding nondeterminism.
18. **Is the shared optimised path suitable for a later qualified WL116B candidate?** **CONDITIONAL.**
    - The B2/B3 mechanisms are representation-agnostic where a representation exposes the same contract: frozen programs with explicit inputs, a factor / table split, GPU table assembly.
    - They are verified exactly for coarse (LR3, scene86), dense 4×4 and CAR-16.
    - A WL116B representation is not defined yet and was not tested.

**Per-workload summary.** Hardware for all rows: local RTX 5080. The fields the brief requires that do not fit in this table — tail latency, memory, correctness, and physical-quality limitations — are given in §3.

| Workload | Scene / representation / checkpoint | Resolution × spp | Condition | Baseline → optimised | Speedup |
|---|---|---|---|---|---|
| F2 | LR3 / coarse ECRO full-depth / VDEN F_10202 | 640×360 × 1 / 4 | static, source update, full recompute | B1 → B3 (§3.1) | 5.9–20.1× |
| F1 | scene86 / coarse / WL100 sss, near | 512²×1, 512²×4, 1024²×1 | WL101 sequences (selective / full) | B_full → B3_full | 1.21–1.31× (A_sel → B3_full ~12×) |
| F3 | F0 / OB1, dense 4×4, CAR-16 / WL114 / WL115 stageC | 512² × 1 | cached geometry; cost115 edit | B1 → B3 (§3.3) | 3.3–6.5× gen + table + frame; 1.05–1.14× edit |
| G | scene86 s = 1.5 / 2 / 3 / WL100 | 512² × 1 | full rebuild | B_full → B3_full | 1.22–1.30× |

## 7. Unresolved Question

- Is the c/a head cost bound by memory traffic of the intermediate activations? A fused per-row MLP kernel would answer this. It is not attempted here.
- Where is the exact sparse/dense crossover for message passing, given a construction cost amortised over source updates or a cheaper exact build?
- What would LR3 geometry-edit costs be under a valid LR3 dynamic workload? None exists, and adding one was outside scope.
- How much of the absolute latency is WDDM / display-GPU specific? The B0 comparison mixes hardware, OS, driver and Mitsuba version.
- What causes the process-level source-encoding nondeterminism (1e-7–1e-6, below tolerance)?

## 8. Architecture Verdict

| Conclusion | Classification |
|---|---|
| Runtime optimisation of the existing ECRO family, exact and representation-preserving | **SUPPORTED** (LR3 B1 → B3: 5.9–20×; scene86 B → B3: −22…−24 % at 512×1; F3 dense / CAR −69 / −72 % on generator + table + frame) |
| WL101 runtime reproduced | **SUPPORTED** (execution / timing structure; other hardware) |
| Numerical / rendering preservation | **SUPPORTED** (same machine). Cross-GPU reference comparisons outside tolerance (T2 on 69; T3 / T8 locally) are recorded as FAIL and attributed to the generating GPU. |
| The current representation reaches the real-time budgets | **CONDITIONAL**: LR3 static and source update ≤ 10 ms; LR3 same-geometry full recompute meets only 20 ms; scene86 dynamic ≤ 10 ms; F3 edit path none |
| The current representation is physically adequate | **NOT EVALUATED** by WL117. WL114C NOT ELIGIBLE (D2) and the SSS gate NOT_RESOLVED stand. |
| The overall ReST-GI architecture is viable | **NOT EVALUATED** by WL117 (runtime evidence only) |
| Selective relation update beneficial (N = 1,270) | **NOT SUPPORTED** |
| Exact sparse message passing beneficial | **NOT SUPPORTED** at LR3; **INCONCLUSIVE** beyond the tested range |
| LR3 geometry update | **NOT_RUN** (no LR3 edit by protocol) |
| R3 equal-time external comparison | **NOT_RUN** |
| Shared path for WL116B | **CONDITIONAL** (contract-compatible representations only; untested) |

**Remaining-cost attribution.**
- **B:** row-proportional heads.
- **C:** full generator per geometry change, from the global aggregation.
- **D:** the items in §5.

No architecture is adopted, no successor batch is started, and no fidelity or milestone gate changes because execution became faster. Whether the C constraint (an exact geometry update costs one full generator evaluation) is acceptable is an owner decision.

## 9. Reproducibility

**Primary timing (local; Git Bash).**

```bash
bash experiments/ecro_rt117/deploy117_local.sh <commit>
RT117_HOST=local bash C:/Users/dna10/rest_rt117/repo/experiments/ecro_rt117/chain117.sh dev
RT117_HOST=local bash C:/Users/dna10/rest_rt117/repo/experiments/ecro_rt117/chain117.sh prim
```

**Setup prerequisites.**
- The chain runs detached with `Start-Process`.
- Venv `C:/Users/dna10/rest_rt117_venv`: a copy of `external/8dna26/.venv-cu128`, plus `triton-windows<3.5`, `psutil`, and `venv_sitecustomize.py` installed as `sitecustomize.py`.
- Mitsuba 3.9.1 from `external/mi39_dyn101`.
- An uncontended machine. The prim gate waits for: no foreign compute process, GPU < 5 %, CPU < 15 %.

**Figure data, aggregation, figures and package.**

```bash
python experiments/ecro_rt117/figdata117.py <out>/figdata                   # GPU, ~1 min
python experiments/ecro_rt117/analyze117.py results/ecro_rt117/local results/ecro_dyn101/evidence69
<venv>/python experiments/ecro_rt117/fig117.py results/ecro_rt117 evaluation/117
python experiments/ecro_rt117/package117.py results/ecro_rt117 evaluation/117
```

**LabServer69.** `deploy117.sh` + `chain117.sh dev|prim` (`RT117_HOST` unset). The dev evidence is in `results/ecro_rt117/dev69/`.

**Input hashes.** `evaluation/117/wl117_local_deployed_input_hashes.txt`: checkpoints, geometry.npz and LR3 XML. They match the protocol's prospectively fixed hashes.
