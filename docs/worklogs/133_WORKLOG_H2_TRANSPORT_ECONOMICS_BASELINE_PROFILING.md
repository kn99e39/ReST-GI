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
