# Worklog — WL118: Generator Dependency and Incremental Transport Evaluation (2026-12-04)

**Batch class.** Regular numbered batch (owner brief "ReST-GI — WL118 Generator Dependency and Incremental Transport Evaluation", 2026-12-04). Question: can the existing ECRO generator reuse geometry-conditioned state after actual geometry edits, without unacceptable additional transport error, and with a measured end-to-end advantage over the WL117 optimised full recompute?

**Answer in one line.** No, under the measured conditions.
- Every edit changes 54–98 % of the relation rows structurally. Through the global mean of every message-passing round, it also changes every token.
- The only exact reuse for a new geometry is the geometry-invariant token input (E1), which gives no measurable gain.
- An exact geometry-state memo (E2) halves the median only on exact revisits, and its misses raise p90 by 2–8 %. The frozen criterion is not met.
- Token-gated head reuse (A) is not admitted: no threshold keeps the additional error within 5 % of the edit's table response on the development edits.
- The bound on any generator reuse (generator + apply) is 1.5 ms of 9.2 ms at N = 1,270 and 17 ms of 32 ms at N = 11,430 (RTX 3090).

**Locations.**
- **Code:** `experiments/ecro_gr118/`.
- **Protocols:**
  - `protocol/wl118.json`: Stage A, workload split, F; commit `6c54f7a8`.
  - `protocol/wl118_bcd.json`: Stage B / C / D rules, budget, criterion; commit `210ec4f4`.
  - `protocol/wl118_frozen.json`: Stage C selection; commit `e063a464`.
- **Raw results:** LabServer69 `~/rest_wl118/repo/results/ecro_gr118/` (git-ignored, 5.8 MB, 373 files, sha256 list in the package). Local copies are in `results/ecro_gr118/`.
- **Reviewer package:** [`evaluation/118/`](../../evaluation/118/):
  - `index.html` and `index.pdf`;
  - `manifest.json`;
  - 11 figures (one absolute residual scale, max 0.0064);
  - summary JSONs.

## 1. Preserved state and inputs

**Preserved and unchanged.**
- ECRO architectures model86 / model113 / model115 and every checkpoint and weight.
- ER / SDM, LOW / HIGH ownership, the operator's source semantics, the representations, references and thresholds.
- The WL117 runtime (`experiments/ecro_rt117`).
- Historical verdicts: WL116B STOP_COMPRESSION_INADEQUATE and the WL117 verdicts. The Mandatory SSS Gate stays NOT_RESOLVED.

**Checkpoints.** sha256 values were verified on LabServer69 against the inventories:
- WL100 sss `2d9cb580…`, near `b3550787…`;
- OB1 `52683ca8…`, B1 `82d6ea8d…`, B2 `b0c0ca31…`;
- CAR1 `816f5c5d…`, CAR2 `9f5d35da…`;
- LR3 F_10202 `3efd1573…`.

**Correction to WL116B (recorded here; the WL116B worklog is not edited).** WL116B §4 / §17 state that the LabServer69 staged copy's `COMMIT` file holds `0712686d`. That was the value at the handover. The file was rewritten to `25db1114` at the Amendment 2 relaunch (2026-12-02 16:53:51). `COMMIT_AM3` holds `7559e3e9`.

## 2. Design

**Machine.** LabServer69 RTX 3090, with the owner's OK of 2026-12-04; the RTX 5080 was not used.
- Stack: torch 2.3.1+cu121, Mitsuba 3.8.0 / Dr.Jit 1.3.1. WL117's RTX 5080 stack (Mitsuba 3.9.1) cannot run on this driver.
- F was therefore re-measured here, and every comparison is same machine, same stack.

**F.** The WL117 optimised full recompute:
- full relation re-trace;
- source;
- gen117 with mask-free form factors, cached gather, split first layer, compiled fp32 head rows and CUDA-graph replay;
- apply, hand-off, frame.

Full relation re-trace is the common control in every arm.

**Workload split, fixed before any WL118 evidence.**
- **Development:** scene86 SEL and V_SSS_ANIM (scale 1 and 3); SSS SEQ_A_lift, SEQ_B_slide, SEQ_C_independent.
- **Independent:** scene86 V_SSS_TOUR and V_NEAR_TOUR (scale 1); V_SSS_TOUR at scales 1.5 / 2 / 3; SSS SEQ_D_independent and SEQ_E_fresh.

**Arms** (`wl118_bcd.json`).
- **F:** baseline.
- **E1 (exact):** caches the geometry-invariant token inputs `mat_mlp(mat_states[mat])` and `log(area) + 3`.
- **E2 (exact):** E1 plus a geometry-state memo with LRU 8. The key is the workload geometry, and a hit is verified by bitwise equality of the re-traced relation.
- **A (approximate):** token-gated head reuse.
  - The relation, prepare and the complete token pass are recomputed exactly.
  - Heads are re-evaluated on patches whose final token moved by more than τ relative to t_ref, the token at which that patch's resident heads were evaluated. They are also re-evaluated on structurally required rows.
  - A full refresh runs above φ·N selected rows.
  - Apply is exact.
- **S:** diagnostic only (previous factors, no generator).

**Frozen budget for A, per edit and no reset.**
- Additional table error ≤ 5 % of the per-edit stale error. This is half of the R7 tracking band (slope 1 ± 0.1) of the whole learned model.
- Additional table error ≤ 1e-3 relative L1.
- scene86 paired frame ≤ 5e-4.

**Selection and criterion.**
- τ* is the largest grid value (5e-4 … 1e-2) that meets the budget at every development edit; none qualifying means A is not admitted.
- φ* comes from the graph-captured bucket costs.
- Performance criterion: median ≤ 0.95 × F and p90 ≤ 1.02 × F, with exact equivalence ≤ 1e-6 for E1 / E2.

## 3. Actual generator dependency graph (from code)

These are traced from `experiments/ecro86/model86.py`, `ecro_sss113/model113.py`, `ecro_sr115/model115.py` and `ecro_rt117/gen117.py`.

**Geometry state** (`gs`): patch centre, normal and tangent in world space; area; material; and the relation `hit[N,K]` / `dbin[N,K]`. The relation holds K = 512 jittered rays per patch, 8 per bin over 64 bins, ray-traced on the current geometry with Mitsuba / Dr.Jit. Dense / CAR kinds add sub-cell descriptors (64 bin-centre rays per 4 × 4 cell) and the CAR-16 activation and child descriptors.

**Generator** (d = 128, R = 16, ρ = 24, 3 rounds).
- `prepare`: `Ft[i, j] = Σ_k [hit_ik = j] rw_k / π`, the row sums `opn`, and the gather index / weight. These depend on the relation only.
- Token input: `x = [cen, nrm, tan, log area, mat_mlp(mat), opn]` → `t0 = inp(x)`, a per-patch MLP.
- Each round l: `t ← t + upd_l([t, Ft @ msg_l(t), mean_all(glb_l(t))])`. Here `upd_l` is Linear(384 → 128) → **SiLU** → Linear. The global mean is one vector, broadcast to every patch and followed by a nonlinearity.
- Heads:
  - c, a: per patch × bin, 3-layer SiLU MLPs with softplus (the dominant cost);
  - Q, P: per patch;
  - `a_sub` (dense 4 × 4): per patch × sub-cell, using the descriptors;
  - `a_ch` (CAR-16): per active cell × child.
  - Every head row is a function of its patch's final token (and its own descriptors) only.
- Apply, source-dependent and linear: `u = c·s`; `E1` gathers `a·u` through the relation (one hop); `wq = Σ_n area·Q·u` is a global sum; `y = c·E1 + P·wq`; `B = a·y` (plus `B_sub`, `B_ch`).

**Structural dependency of a rigid edit.**
- Locality survives only in `x`, `t0`, round-0 `Ft @ msg` and the geometry caches.
- From round 1 on, every token is a nonlinear function of every patch's `t0`, through the global mean.
- Every head and table row therefore depends on the edit.
- No incremental token, factor or table code existed anywhere in the repository. WL101's selective path re-traces relation rays only.

**Established vs observed** (Stage A, development).
- The relation graph is dense at N = 1,270: each patch's rays reach ~18 % of all patches.
- Moved + relation-changed patches are 54–98 % of N per edit; the median is 0.98 on SEL, 0.85 on the animation, 0.95 at N = 11,430, 0.54–0.78 on the SSS sequences.
- The 1-hop closure covers almost everything, so relation-hop locality does not exist on these workloads.
- Global-mean change per round: 9–35 % for the SEL configuration swaps, 0.4–1.8 % for animation steps, 0.06–0.09 % at N = 11,430, 0.5–3.6 % on the SSS sequences.

## 4. Stage A: change and cost attribution

**Changes** (`stageA_dependency_attribution_summary_development_workloads.json`; figures `stageA_*`).
- **Per class** (per-edit medians, range over workloads). Final-token change: 0.4–18 % on moved patches, 0.4–12 % on relation-changed patches, 0.07–8.7 % one relation hop away, 0.06–0.35 % farther (SSS only; on scene86 no patch is farther than one hop). It is never zero.
- **Global path.** Freezing the global mean at its previous value (diagnostic) leaves a table error of 1.4e-4–5e-3. That is 10–30 % of the per-edit stale error, so the global path carries a material part of the edit response.
- **Counterfactual head reuse.** Heads were re-evaluated only where the final token moved by more than τ (`stageA_counterfactual_token_gated_head_reuse_…png`).
  - At N = 1,270, an additional error ≤ 5 % of the edit response needs 75–100 % of the rows re-evaluated.
  - At τ = 1e-2, 20–65 % of the rows are re-evaluated, but 10–25 % of the response is lost.
  - At N = 11,430 the same thresholds lose more: τ = 3e-3 re-evaluates 58 % with a 2e-3 table error (10 % of the response).
- **Revisits.** Revisiting a configuration gives F tables that are equal only to about 1e-7, not bitwise. The form-factor `scatter_add` and the source `index_add` are GPU atomic accumulations whose order is nondeterministic. WL117 also recorded source nondeterminism.

**Costs on the RTX 3090** (512² × 1 spp; figure `stageA_F_dynamic_frame_breakdown…png`).

| Workload | N | F dynamic frame median | Geometry update | Relation | Source | Generator + apply | Frame |
|---|---|---|---|---|---|---|---|
| scene86 SSS tour | 1,270 | 9.41 ms | 2.73 | 0.96 | 0.95 | 2.02 | 2.53 |
| scene86 near tour | 1,270 | 7.70 ms | 2.74 | 0.98 | 0.96 | 2.06 | 0.72 |
| scale 1.5 | 2,802 | 12.61 ms | 3.29 | 1.25 | 0.98 | 4.32 | 2.55 |
| scale 2 | 5,080 | 16.80 ms | 3.58 | 1.54 | 0.97 | 7.90 | 2.58 |
| scale 3 | 11,430 | 32.08 ms | 4.54 | 2.85 | 0.98 | 20.89 | 2.60 |

- **Compiled generator substages.**
  - N = 1,270: 3.3 ms, of which heads c/a 1.09 + Q/P 0.13 ms.
  - N = 11,430: 21.5 ms, of which heads c/a 8.24 + Q/P 0.79, the token pass 9.3 ms (dense message passing 6.5 ms) and apply 3.1 ms.
- **LR3, same geometry.** Full recompute 21.6 ms, source update 8.5 ms, static frame 1.58 ms; generator substages 13.8 ms, of which heads 5.8 ms. On the RTX 5080 WL117 recorded 15.95 ms full recompute.
- **WL117 figures.** WL117's "12.04 ms generator / 6.43 ms heads" were uncompiled RTX 5080 numbers: `prof117_lr3.py` runs gen117 without compile.

## 5. Stage B: exact incremental evaluation

- **E1** (invariant inputs cached): tables vs F ≤ 5.6e-7 relative L1 at every event.
  - mat_mlp and the log are a negligible part of the token pass.
  - The per-edit validity check (two equality tests) costs about as much as it saves: median 0.998–1.014 × F.
- **E2** (memo): tables vs F ≤ 5.2e-7 (the memoised factors come from a previous fresh evaluation of the same relation).
  - On a hit only apply runs: generator + apply 0.76 ms vs 2.0 ms at N = 1,270, and 5.1 vs 21.0 ms at N = 11,430.
  - On a miss, the split factors + apply graphs and the memo store cost about +0.4 ms at N = 1,270 over F's single graph.
  - Memory: 46 MiB per state at N = 1,270 and 413 MiB at N = 11,430 (LRU 8: 367 MiB / 3.3 GB).
- **No other exact reuse exists for a new geometry state.** Round-0 rows are local, but the structural seed covers 54–98 % of the rows. Every later quantity depends on the global mean.

## 6. Stage C: bounded approximate reuse (token-gated heads)

- **Design.** Arm A is implemented as graph-captured programs: tokens + change; a host decision with one sync; a full-head graph or one of the row-subset bucket graphs (√2-spaced static shapes, rows padded by repeating an index); and apply (`rt118.py`, `gen118.py`). The eager simulator `simA118.py` has the same semantics and was used for quality.
- **Bucket costs** (graph replay, development V_SSS_ANIM; figure `stageC_row_subset_head…png`).
  - N = 1,270: all-row heads 1.21 ms; 64 rows 0.15 ms; 1,024 rows 1.02 ms.
  - Token graph 0.61 ms; apply graph 0.49 ms.
  - φ*(N) = 0.81 / 0.73 / 0.81 / 0.72 at N = 1,270 / 2,802 / 5,080 / 11,430.
  - At full refresh, A is 0.33 ms slower than F at N = 1,270 (split graphs + sync). Its break-even is about 57 % of the rows.
- **Frozen τ selection** (development, 72 / 72 runs; figure `stageC_development_tau_grid…png`): **τ* = none, A NOT ADMITTED.**
  - At τ = 5e-4, SSS SEQ_A_lift with OB1 breaches the relative budget at the 0 → 2 mm lift. Δ_A = 1.48e-5 against an allowance of 6.4e-6, with 234 of 1,270 rows re-evaluated. The lift's response (1.3e-4) is small and spread thinly over many patches whose tokens change by less than 5e-4.
  - Every larger τ breaches more often: 3 / 4 / 104 / 113 / 174 breaching edits from τ = 1e-3 to 1e-2.
  - Where the budget is nearly met, 90–100 % of the head rows are re-evaluated, which is above the break-even.
- **Execution note.** 7 of the 72 runs ran out of GPU memory at 6 concurrent processes. They were repeated unchanged at 3 (commit `ccf3f8bd`).

## 7. Stage D: independent workloads (F, E1, E2, S; A not admitted)

Same machine, same relation re-trace, and the GPU was uncontended at the start of each step. Per-edit latency is in figures `stageD_*`.

| Workload | N | F median / p90 | E1 median × F (p90 × F) | E2 median × F (p90 × F), hits / misses | S median × F |
|---|---|---|---|---|---|
| V_SSS_TOUR | 1,270 | 9.15 / 9.36 ms | 0.998 (0.993) | 0.864 (1.020), 20 / 8 | 0.833 |
| V_NEAR_TOUR | 1,270 | 7.37 / 7.44 ms | 1.014 (1.017) | 0.823 (1.048), 20 / 8 | 0.794 |
| V_SSS_TOUR scale 1.5 | 2,802 | 11.83 / 12.02 ms | 1.007 (1.009) | 0.753 (1.057) | 0.713 |
| V_SSS_TOUR scale 2 | 5,080 | 15.97 / 16.09 ms | 1.007 (1.006) | 0.662 (1.077) | 0.620 |
| V_SSS_TOUR scale 3 | 11,430 | 31.62 / 31.76 ms | 0.999 (0.997) | 0.497 (1.082) | 0.452 |

- **Criterion.** No arm meets it. E2 misses p90 by 0.04 % (1.0204) on V_SSS_TOUR and by 4.8–8.2 % elsewhere.
- **E2's gain comes only from exact revisits.** The tours visit 8 configurations three times: 20 of 28 events are revisits of a stored state.
- **Dynamic checks.** These cover consecutive edits without reset, occlusion / disocclusion, revisits and three tour passes.
  - E1 / E2 tables are equivalent to a fresh full recompute at every event (≤ 5.6e-7).
  - Paired frames differ by ≤ 2.8e-8.
  - Tables stay non-negative (min ≥ 4.3e-7).
- **Source semantics.** Apply is gen117's on the resident factors. On resident factors, superposition holds to 3.7e-8, a zero source gives 0 and the minimum is ≥ 0 (measured on the A simulator, development).
- **Controls.**
  - Source-only update (light + source + apply on the resident factors): 1.42 ms at N = 1,270 and 4.81 ms at N = 11,430.
  - Camera-only (the frame program with the table reused): 0.58 ms (near) / 2.39 ms (sss) at 512² × 1 spp.
- **Refined path (SSS room, RTX 3090).**
  - Compiled generator + apply: OB1 3.3 ms; B1 (dense 4 × 4) 13.3 ms, of which the sub-patch head is 9.0 ms; CAR1 20.7 ms, adding a child head of 6.7 ms.
  - The eager edit preparation (context, relation, descriptors, CAR support) is 47 / 47 / 241 ms warm. It dominates any refined edit and was not changed (sphere centre baked into traced code; WL117).
- **LR3.** No geometry-edit workload exists: LR3 patches are a world-aligned 25 cm partition, so moving an object re-partitions its patches. LR3 dynamic reuse is NOT_RUN; LR3 served only as the same-geometry timing control.

## 8. Execution record

**Timeline** (LabServer69 clock, 2026-12-04).

| Time | Event |
|---|---|
| 14:16 | Smoke test |
| 14:18–14:36 | Stage A chain |
| 15:03 | Stage B / C smoke |
| 15:04–15:10 | Stage C development chain |
| 15:10–15:22 | Stage D chain |
| 15:23 | Figures |

The GPU was otherwise idle; no other user's job ran.

**Execution incidents.**
- **Idle gate.** The uncontended-GPU gate backed off 60 s whenever one sample failed, and the teardown sample of the previous step always failed it, so the GPU idled ~70–80 s between short steps. The owner noticed. The gate now re-checks every 5 s (`d00221f2`).
- **Orphaned step.** The step that was starting at the relaunch (`cost_lr3`) was killed and repeated.
- **Out of memory.** 6 concurrent quality processes ran out of GPU memory; they were rerun at 3 (`ccf3f8bd`).
- **Figure title.** A render-panel title named the wrong previous state; this was fixed and the figures re-rendered (`afbf9448`).

**Resources.** About 50 min of chain wall time on the RTX 3090. GPU-active time was well below that, because the timing steps were short and gated.

**Commits.** `6c54f7a8`, `95b715ee`, `d00221f2`, `68307f1f`, `210ec4f4`, `7ffc256e`, `f7e29e0e`, `ccf3f8bd`, `e063a464`, `7a34746b`, `afbf9448`, and this close-out.

## 9. Answers to the brief's questions

1. **Cause of full-generator invalidation.**
   - The per-round global mean `mean_all(glb_l(t))` enters `upd_l` before a SiLU, so every token depends on every patch after one round.
   - The relation is dense (each patch's 512 rays reach ~18 % of the patches), so 54–98 % of the relation rows change per edit.
   - The dominant heads are per-row functions of these tokens.
2. **Structural vs material change.**
   - Structurally, every token, head and table row changes.
   - Materially, changes are largest on moved and relation-changed patches but never confined: global-mean change 0.06–35 %, final-token change of the farthest patches 0.06–0.35 % (per-edit medians).
   - Freezing the global path alone leaves 10–30 % of the edit response missing.
3. **Exactly reusable computations.** For a new geometry state, only the geometry-invariant token inputs (material features, log area). On an exact revisit, all factors (memo; relation verified bitwise).
4. **Exact incremental evaluation and end-to-end cost.**
   - E1: no (0.998–1.014 × F).
   - E2: median 0.50–0.86 × F only through exact revisits, with p90 1.02–1.08 × F from misses. The frozen criterion is not met.
5. **Approximate reuse.** Not admitted. No τ keeps the additional error ≤ 5 % of the edit response on every development edit. Source semantics are preserved by construction (exact apply), but the transport-response budget is not.
6. **Consecutive edits, reversals, visibility changes.** Exact arms: yes, equivalent at every event of the independent tours (≤ 5.6e-7), including occlusion changes and revisits. The development tours with A showed that the error is bounded by the t_ref rule (no growth), but A was not admitted.
7. **Dominant remaining costs.**
   - At N = 1,270: host-side geometry update 2.7 ms, frame 2.5 ms (sss), generator + apply 2.0 ms, relation 1.0 ms, source 1.0 ms.
   - At N = 11,430: generator + apply 21 ms, of which the token pass 9.3 (dense message passing), heads 9.0 and apply 3.1 ms.
   - Refined paths: the eager edit preparation, 47–241 ms.
8. **Added memory, initialisation and maintenance.**
   - E2: 46–413 MiB per memo state; LRU 8 holds 0.37–3.3 GB.
   - A: one compiled graph per bucket. Capture took 14 s at N = 1,270 (cold), plus factor buffers and t_ref (41 + 0.6 MiB at N = 1,270).
   - E1: 0.1 MiB.
   - Initialisation incl. capture: 3.3–3.9 s for every arm at warm caches.
9. **When full recompute stays preferable.** For every new geometry state on these workloads: E1 is not cheaper, A is not admissible and above its break-even, and E2 misses are slower than F. Only exact revisits are cheaper.
10. **Refined representations.**
    - The dependency structure is the same: dense / CAR add per-row heads on the same tokens.
    - The A negative holds on the development SSS sequences for B1 and CAR1 (the same budget breaches), as well as OB1.
    - The exact memo applies mechanically, but end-to-end refined edits are dominated by the eager preparation (47–241 ms vs 13–21 ms generator); no refined end-to-end reuse advantage was measured.
11. **Established headroom for subsequent representation development.**
    - The generator + apply share bounds any generator-state reuse: 1.5 ms of 9.2 ms (N = 1,270), 3.4 of 11.8 (2,802), 6.1 of 16.0 (5,080), 17.3 of 31.6 (11,430) on the RTX 3090.
    - No admissible mechanism of this batch captures any of it for a new geometry state.
    - Exact revisits capture most of it in the median, at a p90 cost.
12. **Is a change to generator architecture necessary for further savings?**
    - Within this architecture the measured options are exhausted. Invariant inputs are negligible, approximate token-gated reuse fails the response budget, and memoisation helps only exact repeats.
    - Further savings on the geometry-edit path would need either a different generator dependency structure (the per-round global mean followed by a nonlinearity, and the dense relation aggregation) or a cheaper evaluation of the same operator (execution work).
    - Either is an architecture / owner decision and is not authorised by this batch.

## 10. Classifications

| Item | Classification | Scope |
|---|---|---|
| Dependency attribution | **SUPPORTED** | Code-traced graph plus measured changes on the development workloads (scene86 N = 1,270 / 11,430, SSS OB1 / B1 / CAR1) |
| Exact incremental feasibility | **SUPPORTED** | E1 / E2 equivalent at every independent event (≤ 5.6e-7). Scope: invariant inputs; exact revisits |
| Exact incremental economics | **NOT SUPPORTED** | Frozen criterion. E1 no gain; E2 median gain only on exact revisits, p90 1.02–1.08 × F |
| Approximate incremental feasibility | **NOT SUPPORTED** | A not admitted (τ* none) |
| Approximate quality preservation | **NOT SUPPORTED** | Development budget breached at every τ; ≥ 90 % re-evaluation where nearly met |
| Dynamic sequence correctness | **SUPPORTED** for E1 / E2; NOT_RUN for A | Independent tours, occlusion changes, revisits, scales |
| Source-response preservation | **SUPPORTED** | Exact apply; superposition / zero / non-negativity on resident factors |
| Runtime viability | **CONDITIONAL** | F meets the 10 ms objective at N = 1,270 (7.4–9.2 ms) and 15 ms at N = 2,802 (11.8 ms), misses 15 / 20 ms at 5,080 (16.0 ms) and 11,430 (31.6 ms), 512² × 1 spp, RTX 3090. No reuse arm changes this for new geometry states |
| Refined-representation applicability | **CONDITIONAL** | Dependency structure and the A negative transfer (development B1 / CAR1). Refined end-to-end reuse not measured; eager preparation dominates |

**Completion condition.** The answer is negative. The limiting factors are:
- global architectural dependency (per-round global mean + SiLU; dense relation);
- the edit response being spread over many slightly changed rows, so approximation error is large relative to that response;
- dependency-management overhead (split graphs + sync for A; miss cost for E2);
- lack of reusable computation for new geometry states.

Physical correctness is not claimed from equivalence with F. The Mandatory SSS Gate stays NOT_RESOLVED.

## 11. Unresolved questions

- The geometry-update cost of a refined (dense / CAR) runtime with a non-eager preparation path (not built).
- LR3 geometry-edit workloads: these require patch re-partitioning (adapter work), so LR3 dynamic reuse remains NOT_RUN.
- Whether a generator whose global context enters linearly or through a low-dimensional state could support exact or bounded incremental updates. This is an architecture question, not evaluated.
- The host-side geometry update (2.7–4.5 ms, numpy) is the largest single part at N = 1,270. It is outside the generator and was not addressed.

## 12. Reproducibility

- **Code:** `experiments/ecro_gr118/`:
  - `common118.py`, `stageA118.py`, `cost118.py`, `analyzeA118.py`;
  - `gen118.py`, `rt118.py`, `simA118.py`, `selectC118.py`;
  - `refcmp118.py` (not run: A not admitted);
  - `analyzeD118.py`, `figures118.py`, `package118.py`;
  - `deploy118.sh`, `chain118A.sh`, `chain118C.sh`, `chain118D.sh`.
- **Unchanged WL117 / WL101 modules:** `gen117`, `rt117_sss`, `rt117_rep`, `rt117_lr3`, `run_b117`, `bench117_lr3`, `rt101`, `seq101`.
- **Commands.**
  - Deploy with `bash experiments/ecro_gr118/deploy118.sh`.
  - On LabServer69: `setsid nohup bash ~/rest_wl118/repo/experiments/ecro_gr118/chain118{A,C,D}.sh`.
  - Locally: `python experiments/ecro_gr118/analyzeA118.py`, `selectC118.py`, `analyzeD118.py`, `package118.py`.
- **Environment:** LabServer69 RTX 3090, driver 550.54.15, `~/NeuralShaderDemo/external/8dna26/.venv` (torch 2.3.1+cu121), Mitsuba 3.8.0 / Dr.Jit 1.3.1 from `~/rest_dyn101/external/mi_3.8.0`.
- **Seeds:** the WL101 frame seeds (9000 + i); paired quality frames 7100 / 7300 / 7400 + i; figure renders 11800 + k; bucket index permutation 11800.
