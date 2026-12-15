# Worklog — H2 Transport Economics: Baseline Profiling (WL133) (2026-12-15)

**Batch class.** Regular numbered batch. Source: the owner brief "ReST-GI — WL133 (provisional) H2 Transport Economics — Baseline Profiling" (2026-12-15).
- The number was checked before allocation: the highest worklog was 132.
- The batch measures and attributes execution cost only. It does not optimise, train, change a representation, adopt anything or start a successor.

**Question.** Where does the current ECRO / H2 / optical transport pipeline spend its computation time and memory? Which parts of that cost look reducible without losing the qualified transport information?

**Placement.** Owner decision 2026-12-15: the local RTX 5080.
- The WL132 session also uses the 5080: Amendment 4 Phase B now, and phase-2 evaluation from about 12-17 evening.
- Measurement windows are agreed with that session. Neither session runs GPU work inside the other's window.

## 1. Design and protocol (before any measurement)

### 1.1 Workloads and provenance

| Id | Workload | Implementation | Checkpoint | Stack |
|---|---|---|---|---|
| W_N | Living Room 3, V0 640 × 360, SceneLights(64) | WL117 runtime: B3 (current) and B1 (reference execution) | WL114C VDEN F_10202, sha256 `3efd1573…` (re-hashed 2026-12-15) | rest_rt117_venv + Mitsuba 3.9.1 |
| W_N edit | scene86 V_SSS_TOUR and SEL (WL101 geometry sequences, N = 1,270) | WL117 `run_b117.py` B3_full | WL100 | same |
| W_R | XRI reconstruction (WL118A) on W_N: RAW / U / G / T | `recon_xri.ReconPipeline` | XRI store; bound to VDEN F_10202 | same |
| W_F | WL126D Stage D E2 cohort, view E2_T0_fix | `render126d.py` Chain / Coupling / NativeE2 / `er_render` | C1 `results/dft126d/stageC1/checkpoints` (44 files, digests checked by the Chain) | legacy .venv-cu128 + Mitsuba 3.5.1 |
| W_O | WL130A B_SPH: smooth glass sphere, checker room, one light | `camopt130a` camera side, `eval130.run_config` receiver maps | WL130 C2_SMOOTH seed 13001, sha256 `a738031d…` | legacy |

**Coverage limits.**
- **W_F is component level.** The learned chain exists only for one cohort: its sender patches and 16 Lambert receivers. The rest of the E2 frame is the native ECRO of the WL125B glossy checkpoint. No scene-level H2 checkpoint exists, because the WL132 LR3 H2 runs are still training on LabServer69.
- **W_O, one deployed candidate.** The candidate is arm B3_s13001: the learned camera excursion reading its own C2_s13001 receiver maps.
  - The physical response (PhysK) is profiled as a separate comparator on the same machinery.
  - The WL130A reviewer-package runtime covers several comparison arms, so it is not used as the runtime of one candidate.
- **Native geometry edits run on scene86 only.** LR3 has no validated geometry edit: WL117 and WL118A record LR3 as static. The native geometry-edit workloads are therefore the scene86 WL101 sequences. The LR3 "full recompute" is a cost diagnostic of the geometry-dependent chain, not an edit.

### 1.2 Measurement rules

The full rules are in `experiments/ecro_prof133/protocol/prof133.json` (`prof133_v1`).

- **Synchronised timing.** Every timed interval begins and ends with `torch.cuda.synchronize()`, plus `dr.sync_thread()` where Dr.Jit runs.
  - Warm-up runs are excluded.
  - Statistics: median, p05–p95, IQR / median and CV.
  - Cold numbers come from fresh processes, three per workload.
- **Uninstrumented baselines come first.** Each one runs in its own process before any instrumented run of the same workload. Instrumentation overhead = instrumented stage sum vs the uninstrumented end-to-end median.
- **Critical path vs aggregate GPU work.** Stage times are synchronised sequential intervals, so their end-to-end median is the critical path. Summed kernel time (torch.profiler, Dr.Jit kernel history, Nsight Systems) is aggregate GPU work and is never reported as elapsed time.
- **Contention gate before every primary step.** No foreign compute process and GPU utilisation < 5 % over 10 s, plus CPU < 15 % (the WL117 Amendment 1 local rule). The bench tools also check after each block.
- **Memory.** Torch allocated, reserved and peak per stage, plus logical bytes from shapes. Dr.Jit memory lies outside the torch allocator and is labelled separately.
- **Profilers.**
  - CUDA events, torch.profiler and Dr.Jit kernel history.
  - Nsight Systems 2026.1.3 (cuda, nvtx; osrt is not available in the Windows build) on short NVTX-annotated loops.
  - Nsight Compute 2026.2.0 only if counters are permitted without a system change. Otherwise analytical bounds are used, labelled ESTIMATED.
- **Kernel classes.** Predeclared thresholds: compute ≥ 60 % SM, bandwidth ≥ 60 % DRAM, launch / latency < 10 µs or both < 30 %. Without counters only bounds labelled ESTIMATED are given; a large tensor alone never makes a kernel "bandwidth-bound".
- **Parity checks** (a failure stops the affected measurement):
  - W_F: the Sender re-statement must equal `Sender.forward` bitwise, and the instrumented chain must equal the plain chain bitwise.
  - W_O: the learned-arm maps must reproduce the WL130A stored maps within relative max abs 1e-5. The counted composition and the timed / counted camera side must equal the plain run (max abs 0).
  - W_N: WL117's own tools run unchanged.
- **Attribution classes** A–G as in the brief. Headroom is S_max = 1 / (1 − f) on the measured sequential critical path: theoretical only.

### 1.3 Instrumentation

- `experiments/ecro_prof133/`:
  - `common133.py`: timing, statistics, events, profiler, memory, sampler and gate helpers.
  - `native133.py`: XRI, camera-only poses, LR3 lifecycle memory, nsys loop, cold start.
  - `h2_133.py`: W_F.
  - `opt133.py`: W_O.
  - `chain133.sh`: the dev / prim chain.
- **The historical modules are imported unchanged.** The only re-stated code is:
  - the two einsums of `Sender.forward` after `kernels()`, to split input-independent kernel evaluation from the contractions;
  - a counting copy of `compose130.compose_atoms` with per-order counters.

  Both are parity-checked against the originals.
- **Timers on optical modules (W_O detail only).** Timing wrappers are installed on module attributes of `camopt130a`: `first_hit_ml`, `smooth_chain`, `continuation`, `room_opt` and `walk_pt86`. Their effect is parity-checked.

### 1.4 Observations made while reading the code (to be measured, not yet evidence)

- **WL126D `Sender.forward`.** It re-evaluates `kernels()` on every call: the spatial MLP over all (output node, source node) pairs and the angular MLP over all (input angle, output angle) pairs. Neither depends on the light input. `Receiver.weights()` likewise re-evaluates its node MLP on every call.
- **WL130 `compose_atoms`.** It keeps every atom row through every interior order and masks inactive rows instead of compacting them. `smooth_chain` (the camera side) does compact its rows.
- **WL130A `smooth_chain` with a single arm.** It evaluates the response twice on identical inputs: `k0` and the arm are the same object.
- **WL130A continuation.** Each exit batch makes a device → host → Dr.Jit round trip: a numpy copy of the rays, the native `walk_pt86`, and a copy back.
- **WL117 already attributed part of the LR3 native cost:**
  - generator 12 ms, of which the directional heads take 6.4 ms;
  - source update 6.4 ms;
  - static frame 0.65 ms.

  WL133 re-measures these on the current host state and adds memory, timeline, kernel and reconstruction accounting.

### 1.5 Development runs and changes before the freeze (2026-12-15, 17:15–17:30)

**Window.** The 5080 was handed over by the WL132 session at 16:53, after WL132's Amendment 4 Phase B. Dev outputs are in `results/prof133/dev/`. They are quick-mode checks of the instrumentation, not evidence.

**Steps exercised (all completed).**
- native: bench B3 / B1, cold, memory, prof117, XRI, nsys;
- W_F: base / detail / dynamic / cold / nsys;
- W_O: base / detail / dynamic / cold / nsys;
- W_O detail at full map size.

**Native consistency.** B3 reproduces WL117's 5080 numbers: static 0.65 ms, source update 6.37 ms, full recompute 16.0 ms (1 spp). B1 gives 6.8 / 128 / 206 ms.

**Changes made before the freeze** (protocol field `dev_amendments_before_freeze`):

1. **Warm-up rule.** A timed block now warms up for at least 3 calls and at least 1 s. The SM clock is recorded after every block.
   - Reason: one 15 ms W_F block measured after three warm calls ran at exactly twice the time of the same sender measured right after it, with a tight distribution. This is consistent with GPU clock ramp-up.
2. **Parity rule.** "Instrumented vs plain" is now judged against the plain run-to-run floor, or 1e-6 × max |value|, whichever is larger.
   - The dense sparse-CSR coupling is not bitwise deterministic: 9.3e-10 observed. The native-bank arms are bitwise equal.
   - The optical camera side shows 4.4e-16 between two plain runs.
3. **Nsight Systems.** Traces now use cuda and nvtx only, because osrt does not exist in the Windows build.
4. **Nsight Compute is unsupported on this host.** `ncu.exe` exits with 0xC0000409 and no output on every command except `--version`. No system change was made. Kernel classification is limited to the predeclared analytical bounds (ESTIMATED).
5. **Native nsys has no kernel trace.** Under nsys, the WL117 LR3 runtime process records NVTX ranges but no CUDA kernel activity.
   - The same venv records kernels in a minimal torch + Mitsuba 3.9 test, and after `import rt117_lr3`.
   - Two fixes did not change this: creating the torch context first, and calling `cudaProfilerStop` before `os._exit`. The cause is unattributed.
   - Native kernel accounting therefore uses torch.profiler and the Dr.Jit kernel history. The native nsys report is used for NVTX range timing only.
6. **Optical map parity holds.** The learned arm's receiver maps, recomputed at full size with the WL130A seeds, equal `results/cam130a/scenes/B_SPH/maps.pt` exactly (relative max abs 0.0 for FIX and BOUNCE). The counted composition equals the plain one exactly.
7. **WL126D throttle check.** The throttle is inactive in this harness (module default duty 1, no memory fraction). `h2_133.py` asserts this. Its per-launch synchronisations remain part of the historical readout.

## 2. Freeze and primary run

- **Freeze.** Commit `9b587204` (2026-12-15 17:28 KST): protocol `prof133_v1` with the seven pre-freeze changes of §1.5, the instrumentation and this worklog's §1. Not pushed.
- **Primary chain.** `chain133.sh prim`, 17:28:39–17:59:49 KST, head `9b587204`, tracked tree clean (`dirty=0`). 29 steps done, 0 failed. Raw output: `results/prof133/primary/` (gitignored).
- **Contention.** Every step started only after the pre-step gate passed. The gate held a step back four times, for 60 s each, after one transient sample in its 10-s window (`wait.log`). Three after-block records read `ok: false` with no foreign process (`h2/base`, `native/xri`, `opt/base`; peak utilisation 7–36 %). Under the frozen `gate_after` rule only a foreign process counts after a block, so these are our own residual load, not contention.
- **SM clock.** 94 blocks recorded 1050–2917 MHz. Every block below 2500 MHz is a W_F readout block or the D1_SS sender. The readout keeps the GPU 94 % idle (§3.3), so the clock falls inside it. The readout wall time is host-dominated, so the reduced clock affects only its ~1.2 ms of GPU work. All other blocks ran at ≥ 2500 MHz.
- **Nsight Systems exports.** The primary CSV and sqlite exports were generated in this run (17:59, after the last profiled step); `nsys stats` runs with `--force-overwrite=true` (in the freeze).
- **Analysis.** `experiments/ecro_prof133/ana133.py` (after the run). It reads the primary JSONs, nsys CSVs and sqlite files, builds the attribution table and writes the reviewer package to `evaluation/133/`.

## 3. Results

All times are synchronised wall-clock medians on the local RTX 5080 (driver 610.88), uncontended, unless labelled otherwise.

### 3.1 Parity and provenance (all pass)

| Check | Result |
|---|---|
| W_O learned-arm receiver maps vs `results/cam130a/scenes/B_SPH/maps.pt` | relative max abs 0.0 (FIX, BOUNCE) |
| W_O counted `compose_atoms` vs plain | 0.0 |
| W_O timed camera side vs plain | 0.0 (plain run-to-run 0.0) |
| W_O checkpoints | s13001 sha256 `a738031d…`, s13002 `d01fa73d…` |
| W_F Sender re-statement vs `Sender.forward` | 0.0, all six arms |
| W_F instrumented vs plain chain | ≤ run-to-run floor in all six arms (dense arms 4.7e-10–1.9e-9 vs floor 1.4e-9–1.9e-9; native-bank arms 0.0) |
| W_F throttle | inactive (asserted) |
| W_N | WL117 tools unchanged; B3 numbers match WL117's 5080 numbers |

Instrumentation overhead, where an uninstrumented counterpart exists:
- W_F D3_FF: CUDA-event stage total 9.95 ms vs the plain chain 9.95 ms;
- W_O camera side: timed 1288 ms vs plain 1274 ms (+1.1 %);
- W_N full recompute: XRI-adapter stage sum 16.77 ms vs the WL117 bench 16.00 ms (+4.8 %; different harness, same runtime).

### 3.2 W_N — native LR3 ECRO (WL117 runtime)

**Lifecycle** (B3 current runtime / B1 eager reference; median, 1 spp unless stated):

| Operation | B3 ms (p05–p95) | B1 ms | B1 / B3 |
|---|---|---|---|
| static frame | 0.674 (0.62–0.72) | 6.72 | 10.0 |
| static frame 4 spp | 1.22 | 7.17 | 5.9 |
| source update | 6.43 (6.33–6.68) | 128.3 | 20.0 |
| full recompute | 16.00 (15.91–16.29) | 207.1 | 12.9 |

**Stages** (XRI adapter, synchronised):
- full recompute 16.77 ms = relation 0.98 + source 3.70 + generator / table 12.02 + handoff 0.04 ms;
- source update 5.80 ms = source 3.71 + apply_table 2.03 + handoff 0.03 ms.

**Generator substages** (WL117 `prof117_lr3`, CUDA events, separate process), total 11.97 ms:

| Substage | ms | Class |
|---|---|---|
| directional heads c / a | 6.44 (54 %) | B |
| message passing, 3 rounds | 1.91 | B |
| form factors + gather cache | 1.16 | C |
| apply single-flight gather / global response / sender activations / high table | 0.66 / 0.60 / 0.38 / 0.39 | E |
| global heads Q / P | 0.32 | B |
| token construction | 0.10 | B |

Under torch.profiler the generator issues 116 kernel launches, with 11.76 ms of kernel time and 12.2 ms of CPU time.

**Static frame.** Dr.Jit kernel history gives 0.33 ms of kernel time per 1 spp frame (3 kernels) against 0.674 ms wall. The non-kernel 0.35 ms is launch, synchronisation and host time. It is ESTIMATED, because nsys could not trace kernels in this process (§1.5 item 5) and OptiX launches inside the Dr.Jit history are not separately verified.

**Relation structure.** N = 8,051 patches; 4.12 M relation rays, 2.53 M valid. The gather matrix Ft has 897,842 non-zeros, density 1.39 % (row nnz median 31, p95 351). It is stored dense (`gen_cache.Ft`, 259 MB). A CSR form of the same entries is estimated at 10.8 MB (ESTIMATED from nnz).

**Geometry edits (scene86, B3_full, 28 events each):**

| Part | V_SSS_TOUR ms | SEL ms | Class |
|---|---|---|---|
| geometry update | 1.65 | 1.57 | C |
| relation update | 0.47 | 0.43 | C |
| lights | 0.10 | 0.10 | A |
| source | 0.38 | 0.38 | A |
| generator apply | 1.28 | 1.24 | B |
| table handoff | 0.03 | 0.03 | E |
| frame | 0.95 | 0.92 | A |
| **event total** | **5.39** | **4.89** | |

- Median dirty rays per event: 650,240.
- Dynamic frame 512 × 512 × 1 spp: 4.99 / 4.66 ms.
- Resident state 20.8 MB; torch peak 286 MiB.

**Cold start** (3 fresh processes, medians):
- process start to main 1.10 s; construction 7.06 s; first static frame 354 ms, then 0.82 / 0.73 ms;
- construction is dominated by the host-side patch-table build (5.65 s), then the generator / table build (1.26 s) and the model load (1.01 s);
- the first frame's cost is the Dr.Jit / OptiX backend compile: `frame_1spp_frozen` backend 350 ms.

**Memory** (B3 after the lifecycle): torch allocated 750 MiB, reserved 1,792 MiB, peak allocated 888 MiB. The largest logical buffers are:
- `gen_cache.Ft` 247 MiB;
- factors c and a, 94 MiB each;
- `relation_hit_dbin` 63 MiB;
- Dr.Jit `US` table 63 MiB.

Dr.Jit tables total 115 MB and lie outside the torch allocator.

### 3.3 W_F — WL126D E2 functional cohort (component level)

**Chain per arm** (one light evaluation; synchronised stages; end-to-end median):

| Arm | Sender kernels() | Sender contractions | Couple | Project | Receiver (weights) | Chain end-to-end |
|---|---|---|---|---|---|---|
| D1_SS | 0.27 | 0.08 | 0.019 | 0.042 | 0.105 (0.026) | 0.58 |
| D4_SS_native | 0.26 | 0.08 | 0.017 | 0.044 | 0.103 (0.025) | 0.58 |
| D3_FF (dense) | **7.43** | 0.34 | 0.27 | 1.55 | 0.29 (0.20) | **9.95** |
| D4_FF_native | **7.42** | 0.35 | 0.044 | 1.37 | 0.29 (0.20) | **9.53** |
| D2_FF_r16 | 0.44 | 0.24 | 0.26 | 1.54 | 0.29 (0.20) | 2.93 |
| D2_FF_r256 | 0.74 | 0.25 | 0.26 | 1.55 | 0.29 (0.20) | 3.24 |

- **The full functional sender spends 75–78 % of its chain in `kernels()`, which does not depend on the light input.** It evaluates the angular MLP over 1,806,336 (input angle, output angle) pairs and the spatial MLP over 44,100 node pairs at every call. The output is a 43 MB angular kernel and a 0.35 MB spatial kernel.
- The low-rank variants evaluate 3,712 angular pairs; their `kernels()` takes 0.44 / 0.74 ms.
- The contractions are about 1.13 GMAC per call for every functional arm, in 0.34 ms.
- `Receiver.weights()` is likewise input independent: 0.20 ms (FF), 0.026 ms (SS).
- Encoding the light input adds 2.9 ms per evaluation.

**Coefficient utilisation** (one light evaluation, MEASURED by index counting):

| | Dense coupling | Native-bank coupling |
|---|---|---|
| functional coefficients generated | 282,240 | 282,240 |
| distinct coefficients read | 29,160 (10.3 %) | 2,644 (0.9 %) |
| reads per distinct coefficient | 100.2 | 1.19 |
| scalar bins read / generated | 159 / 640 (24.8 %) | 75 / 640 (11.7 %) |
| coupling hits (endpoint evaluations) | 182,665 | 196 |
| coupling operator bytes (Qh + Pm + P1) | 77.4 MB | 3.70 MB |

Neither coupling restricts sender generation to the read entries. The time spent on unread entries is not separately measured.

**Camera readout** (`er_render`, 16 spp, 256 × 256):

| Representation set | ms per launch |
|---|---|
| low order only | 15.94 |
| + 3 native representations | 18.55 |
| + 1 learned representation | 19.64 |
| + 2 learned representations | 20.63 |

- Learned representations add about 1.0 ms each.
- Dr.Jit kernel history shows 2 kernels and 0.74–1.13 ms of kernel time per launch.
- **Under Nsight Systems** (set: 3 native + D3_FF patch), the synchronised `readout_launch` range is 20.75 ms wall with 1.19 ms of GPU busy time: 5 kernels including OptiX, mean 213.5 µs, **GPU idle 94 %**.

**Native E2 table.** 0.32 ms per frame (nsys: 0.53 ms wall, 26 kernels, mean 10.1 µs, GPU busy 50 %).

**Dynamic updates** (historical implementation; parameters reused unchanged):
- *Illumination change* (fixture ↔ C0 light 119): 83.5 ms. Of this, the native setup and table takes 37.0 ms, because the historical NativeE2 class has no source-only update: it reloads the checkpoint, re-anchors and re-prepares gen117. Its source-dependent parts take 2.7 + 0.5 ms. The rest is the D3_FF chain 12.7 ms, the readout 25.4 ms and encoding 4.1 ms.
- *Geometry edit E2_T0 → E2_T1:* 5.81 s, of which:
  - `EditCohort` 4.71 s: scene load, capture, both bank halves with their training targets, sender geometry and flattening;
  - frozen-checkpoint reload 0.40 s;
  - dense coupling build 0.25 s;
  - first readout 0.36 s;
  - native setup 0.09 s;
  - native relation bank / native coupling / chain encode 0.014 / 0.020 / 0.018 s.

  A one-shot detail run times one bank half at 1.46 s (64 banks). The dense coupling consumes only half A (`co.halves[0]`). Half B and the training targets are built by the same constructor but are not read by the inference chain (implementation fact). Their time is not separately measured.

**Cold start:** 5.16 s to the first frame. The cohort build is 4.65 s. The first chain takes 65.9 ms (then 10.0 ms) and the first readout 336 ms (then 20.5 ms).

**Memory:** peak allocated 1.78 GiB. Per D3_FF call the input-independent angular kernel is 43.4 MB, the input 3.4 MB and the incident field 5.4 MB.

### 3.4 W_O — WL130A B_SPH optical (learned C2_s13001 arm)

**Camera side** (512 × 512, 32 spp, view V0; timers installed on module attributes):

| Part | ms | Class |
|---|---|---|
| `first_hit_ml` (8 calls) | 82.8 | C |
| `smooth_chain` — interface-response excursion (2 calls) | 890.0 | B |
| continuation: native room walk `walk_pt86` | 259.8 | A |
| continuation: room-first receiver lookup `room_opt` | 22.3 | A |
| continuation: transfers torch ↔ numpy ↔ Dr.Jit (rest of `continuation`) | 29.3 | F |
| **camera-side total** | **1288.3** | |

- Under torch.profiler the camera side issues 32,252 kernel launches with a mean of 2.1 µs: 67.5 ms of summed kernel time against 415 ms of CPU self time.
- Under Nsight Systems, the synchronised 8-spp range holds 31,793 kernels with a mean of 2.6 µs, and the GPU is busy 17 % of the range.
- The learned response evaluates 9.01 M rows in 390 calls. A third of them (130 calls, 3.00 M rows) are a second evaluation on identical inputs: with a single arm, `k0` and the arm are the same network.
- **Response cost.** Per 1,048,576 rows the learned response takes 38.7 ms and the physical response 1.13 ms. The learned network is a 9,858-parameter MLP: 21 → 64 → 64 → 64 → 2.
- The physical-response camera side takes 859 ms, against 1274 ms for the learned one.

**Receiver maps** (one shot, learned arm):
- FIX 21.3 s, BOUNCE 27.7 s; the physical-response comparator takes 14.4 / 14.6 s.
- `compose_atoms` processes all 9,898,726 rows (3.31 M FIX + 6.59 M BOUNCE atoms) at each of the 64 interior orders, because inside a dielectric sphere every interior event emits both an exit and a continuation.
- **The remaining exit energy falls below 1e-3 of the total after order 5, below 1e-4 after order 11, and to 2e-8 at order 63.** The fixed 64-order limit is a WL130 contract.
- Memory: 32 MiB retained per map set; a transient peak of 0.53 GB.

**Dynamic updates** (historical implementation; learned weights reused unchanged):

| Case | Receiver maps | Learned camera side | Native split | Room-first frame | Total |
|---|---|---|---|---|---|
| camera move only (maps cached) | — | 1231 | 683 | 1246 | 3,191 ms |
| E1 light colour change | 48,832 | 1233 | 687 | 1253 | 52,036 ms |
| E2 sphere moved (rigid) | 49,118 | 1300 | 688 | 1251 | 52,388 ms |

The colour-only change recomputes every receiver map, as the rigid move does.

**Cold start:** 1.63 s to the first frame. The first camera side at 4 spp takes 669 ms, the second 468 ms.

**Memory:** peak allocated 2.40 GiB, reserved 2.72 GiB.

### 3.5 W_R — XRI reconstruction on LR3 (640 × 360)

| Mode | Steady 1 spp | Steady 4 spp | New camera every frame, 4 spp | First frame after a source update | Network parameters |
|---|---|---|---|---|---|
| RAW | 0.69 | 1.24 | 2.11 | — | — |
| U | 1.93 | 2.48 | 4.83 | 2.63 | 216,214 |
| G | 2.51 | 3.07 | 7.17 | 7.94 | 216,988 |
| T | 2.68 | 3.23 | 7.72 | 8.42 | 217,762 |

- At steady 4 spp, reconstruction adds 1.23 / 1.83 / 1.99 ms over RAW (U / G / T).
- When the camera changes every frame, the guide cache misses. The added cost over steady is 2.36 / 4.10 / 4.48 ms.
- torch.profiler per 4-spp frame: 115–131 kernel launches, 1.19–1.88 ms of kernel time, 2.3–2.5 ms of CPU self time.

### 3.6 Nsight Systems aggregate kernel time

| Process | Kernel types | Launches | Summed kernel time | Launches with mean < 10 µs |
|---|---|---|---|---|
| W_F (`h2_e2`) | 151 | 20,964 | 377 ms | 48 % |
| W_O (`opt_sph`) | 125 | 380,419 | 1,173 ms | 98 % |
| W_N LR3 | — | no kernel trace (§1.5 item 5) | — | — |

- W_F: optixLaunch is 32 % of the summed kernel time.
- W_O: a cutlass sgemm kernel (37,374 launches × 5 µs) is the largest item at 15 %; optixLaunch is 10 %.

### 3.7 Kernel / stage classes (predeclared rules without counters; all ESTIMATED)

- **Synchronisation-bound** (wall exceeds GPU busy or kernel time by > 50 %, with host work or transfers in between):
  - W_F readout launch: 20.75 vs 1.19 ms;
  - W_O camera side: 610 vs 104 ms in the nsys range; 1288 ms wall vs 67 ms of torch kernel time;
  - W_O native split: 155 vs 38 ms;
  - W_O map composition (nsys small-map loop): 4020 vs 796 ms;
  - W_N static frame: 0.674 vs 0.33 ms of Dr.Jit kernel time.
- **Launch-bound:** W_O camera side and map composition. Both are dominated by kernels < 10 µs (98 % of launches), and CPU submission (415 ms) exceeds GPU kernel time (67 ms).
- **Insufficiently characterised:**
  - the D3_FF sender `kernels()`: GPU time ≈ wall, but the FLOPs of the angular MLP were not counted;
  - the LR3 generator: CUDA graph, kernel ≈ wall;
  - every other GPU-dense stage.

  Nsight Compute was unsupported (§1.5 item 4), so no compute / bandwidth class is assigned.

## 4. Cost attribution and theoretical headroom

The full table (89 items) is in `evaluation/133/analysis133.json` (`attribution`) and in the reviewer package. Every item is a fraction f of the critical path named with it; S_max = 1 / (1 − f). Items on different paths are not additive.

Largest items per workload:

| Workload / critical path | Item | ms / path ms | f | S_max | Class | Label |
|---|---|---|---|---|---|---|
| W_F readout launch (nsys) | GPU idle inside the launch | 19.6 / 20.8 | 0.94 | 17.5× | F | MEASURED |
| W_O E1 colour edit | receiver maps recomputed although geometry is unchanged | 48,832 / 52,036 | 0.94 | 16.2× | D | ESTIMATED (class) |
| W_O E2 rigid move | receiver maps | 49,118 / 52,388 | 0.94 | 16.0× | C | MEASURED |
| W_O receiver maps (one shot) | composition at orders > 5 (< 1e-3 of exit energy) | 45,222 / 49,054 | 0.92 | 12.8× | B | ESTIMATED (time ∝ rows) |
| W_O camera side (nsys) | GPU idle in range | 507 / 611 | 0.83 | 5.9× | F | MEASURED |
| W_F geometry edit | `EditCohort` | 4,714 / 5,805 | 0.81 | 5.3× | C | MEASURED |
| W_F D4_FF_native / D3_FF chain | sender `kernels()` (input independent) | 7.42 / 9.53; 7.43 / 9.95 | 0.78; 0.75 | 4.5×; 3.9× | D | MEASURED |
| W_N full recompute | generator / table | 12.0 / 16.8 | 0.72 | 3.5× | B | MEASURED |
| W_O camera side | `smooth_chain` | 890 / 1288 | 0.69 | 3.2× | B | MEASURED |
| W_N source update | source | 3.71 / 5.80 | 0.64 | 2.8× | A | MEASURED |
| W_R T, 4 spp | reconstruction network + guides | 1.99 / 3.23 | 0.62 | 2.6× | B | MEASURED |
| W_R T, new camera every frame | guide-cache miss | 4.48 / 7.72 | 0.58 | 2.4× | C | MEASURED |
| W_N generator | directional heads c / a | 6.44 / 11.97 | 0.54 | 2.2× | B | MEASURED |
| W_N static frame | non-kernel time | 0.35 / 0.67 | 0.52 | 2.1× | F | ESTIMATED |
| W_O camera side | repeated identical response evaluations | 297 / 1288 | 0.23 | 1.3× | D | ESTIMATED (time ∝ rows) |
| W_F geometry edit | frozen-checkpoint reload | 396 / 5,805 | 0.07 | 1.07× | D | MEASURED |

**What the labels mean.** MEASURED means the time was measured as listed; the class letter remains an interpretation of the implementation fact. ESTIMATED means the time itself is derived:
- rows × measured time;
- wall minus Dr.Jit kernel time;
- or the class rests on a semantic judgement (E1: geometry unchanged, maps recomputed).

S_max is the bound if that item alone vanished. It is not a demonstrated speedup, and no item was removed or optimised.

## 5. Unresolved

- **Native LR3 kernel trace under nsys:** absent, cause unattributed. The native GPU-idle fraction is therefore only an estimate (wall − Dr.Jit kernel time).
- **Nsight Compute:** unsupported on this host. No compute / bandwidth classification of any kernel.
- **W_F per-stage nsys ranges:** they synchronise only per arm, so they hold CPU submission time and are excluded. The synchronised per-stage times come from CUDA events and synchronised wall timing instead.
- **`EditCohort` interior:** the 4.71 s is not decomposed beyond the one-shot half-A bank time (1.46 s). The share spent on half B and on the training targets, which the inference chain does not read, is unmeasured.
- **W_O, time proportional to rows:** both ESTIMATED W_O items assume time ∝ processed rows. Per-order time was not measured.
- **Quality-matched comparisons:** none was made. Arms with different fidelity (dense vs native-bank coupling, FF vs low rank, learned vs physical response) are listed side by side for cost only.
- **Scale:** W_F is component level (one cohort, 10 sender patches, 16 receivers). No scene-level H2 workload exists to profile.

## 6. Architecture verdicts V1–V8 (scoped findings; no viability verdict, no pass / fail gate)

**V1 — native execution-cost attribution: MEASURED.**
- On LR3 at 640 × 360, B3 spends 0.67 ms per static frame, 6.4 ms per source update and 16.0 ms per full recompute.
- The generator (12.0 ms) dominates the full recompute. Its directional heads take 54 % of the generator, which places them in class B.
- The source update is 64 % source (A) and 35 % table application (E).
- The non-kernel half of the static frame is ESTIMATED, because no native kernel trace exists.
- Geometry edits on scene86 cost 4.9–5.4 ms per event. They are spread over geometry update (C, 31 %), generator apply (B, 24 %) and the frame (A, 18 %).

**V2 — functional representation-cost attribution: MEASURED (component level).**
- The functional sender's cost is the input-independent kernel evaluation: 7.4 ms of a 9.5–10.0 ms chain, re-evaluated at every call, 43 MB per call.
- Generating functional coefficients is 13–17× the cost of the scalar arms (0.58 ms), and 3–3.4× the low-rank arms (2.9–3.2 ms).
- Classing the re-evaluation as D (duplicate across calls) is an interpretation of the implementation fact.
- The cost of generating unread coefficients is UNRESOLVED (not separately timed).

**V3 — functional coupling-cost attribution: MEASURED.**
- Coupling application is small: 0.27 ms dense, 0.04 ms native bank.
- Projection is larger, at 1.4–1.6 ms (E).
- Dense coupling reads 10.3 % of the generated functional coefficients, about 100 times each, and holds 77 MB of operators. Native-bank coupling reads 0.9 % with 3.7 MB of operators.
- Coupling construction at a geometry edit is 0.25 s dense and 0.034 s native (bank + coupling). It sits inside a 5.8 s edit dominated by the cohort geometry build (C, 4.7 s).

**V4 — optical transport-cost attribution: MEASURED, with two ESTIMATED shares.**
- B_SPH camera side, 1.29 s: the learned interface-response excursion takes 69 % (B), the native room walk 20 % (A), first hits 6 % (C) and transfers 2 % (F).
- The process is launch / synchronisation-bound: kernels average 2–3 µs, the GPU is busy 17 %, and CPU submission is 6× GPU kernel time.
- The learned response costs 34× the physical response per row.
- ESTIMATED: a third of the camera-side response rows are identical re-evaluations (D).
- ESTIMATED: receiver-map composition processes every row at all 64 orders, while < 1e-3 of the exit energy remains after order 5 (B, about 92 % of the map time if time ∝ rows).

**V5 — memory and state-utilisation attribution: MEASURED, with one ESTIMATED item.**
- LR3 B3: 750 MiB allocated, 1.79 GiB reserved. The largest single state is the dense gather matrix Ft (247 MiB) at 1.39 % density.
- ESTIMATED: CSR storage of the same entries would be about 11 MB.
- W_F: the functional sender's per-call angular kernel is 43 MB; the dense coupling operators 77 MB vs native-bank 3.7 MB.
- W_O: 2.40 GiB peak allocated. A map set keeps 32 MiB, with a 0.53 GB transient.

**V6 — dynamic execution and reuse attribution: MEASURED.**
- Native: illumination (source update, 6.4 ms) and geometry edits (4.9–5.4 ms) reuse every learned parameter. The resident state is 20.8 MB.
- W_F, historical implementation:
  - an illumination change re-runs the full native setup (37 ms of 83.5 ms), because no source-only path exists;
  - a geometry edit reloads the frozen checkpoints (0.40 s) and builds both bank halves and training targets, of which the inference chain reads one half.
- W_O, historical implementation: a light-colour change recomputes every receiver map, as a rigid move does (48.8 vs 49.1 s, 94 % of the update). A camera move reuses them (3.2 s).
- The class D labels in this item are interpretations (ESTIMATED where marked).

**V7 — reconstruction-cost attribution: MEASURED.**
- XRI adds 1.2 / 1.8 / 2.0 ms per steady 4-spp frame (U / G / T) to the 1.24 ms raw frame.
- A camera change on every frame adds 2.4 / 4.1 / 4.5 ms of guide-cache misses (C).
- The first frame after a source update costs 2.6 / 7.9 / 8.4 ms.

**V8 — evidence sufficiency for economics research: PARTIAL.**

Sufficient:
- critical-path stage times, parity and memory for all four workloads;
- coefficient and row utilisation counts;
- GPU busy vs wall in synchronised ranges for W_F and W_O.

UNRESOLVED (insufficient):
- any compute / bandwidth classification: Nsight Compute is unsupported;
- the native LR3 GPU timeline: no kernel trace;
- per-order composition time;
- the `EditCohort` interior;
- every quality-matched comparison: none was made, and none follows from these data;
- scene-level H2 cost: no scene-level H2 checkpoint exists. W_F is one cohort.

## 7. Reproducibility

- **Code:**
  - `experiments/ecro_prof133/` at freeze `9b587204`: `common133.py`, `native133.py`, `h2_133.py`, `opt133.py`, `chain133.sh`, `ncu133.sh`, `protocol/prof133.json`;
  - after the run: `ana133.py` (analysis and reviewer package only).
- **Run:** `bash experiments/ecro_prof133/chain133.sh prim`, on an idle RTX 5080. Its gate waits until the GPU is idle.
- **Analysis:** `external/8dna26/.venv-cu128/Scripts/python.exe experiments/ecro_prof133/ana133.py prim`. It writes `evaluation/133/` and `results/prof133/primary/analysis/analysis133.json`.
- **Environments:**
  - `C:/Users/dna10/rest_rt117_venv` with `RT117_MI_DIR=external/mi39_dyn101` (Mitsuba 3.9.1, Dr.Jit 1.5.0) for W_N / W_R;
  - `external/8dna26/.venv-cu128` (torch 2.8 cu128, Mitsuba 3.5.1) for W_F / W_O;
  - Nsight Systems 2026.1.3.
- **Inputs:**
  - VDEN F_10202 (`3efd1573…`);
  - WL126D C1 checkpoints (`results/dft126d/stageC1/checkpoints`, digests checked by the Chain);
  - WL130 C2_SMOOTH s13001 / s13002 (`a738031d…` / `d01fa73d…`);
  - WL130A maps (`results/cam130a/scenes/B_SPH/maps.pt`) for parity.
- **Reviewer package:** `evaluation/133/index.html` and `index.pdf` (one figure per page), 14 figures, `analysis133.json`, and `manifest.json` with sha256 for every file.

## 8. Status

Closed as a measurement batch on 2026-12-15. Nothing was optimised, trained or changed in any representation. No historical verdict was changed. No successor is authorised.
