# Worklog 133A — Fidelity-preserving execution optimization

## 2026-12-16 — Scope and Stage 0

The owner authorized a suffix batch following WL133 on `ecro_lr3_adapter`. The checkout starts at `dedec2dc`; WL133's profiling freeze is `9b587204`. The working tree has five unrelated, untracked WL132 execution files. This batch uses an experiment-local implementation and leaves those files alone. The checkout's origin is named `kn99e39/NeuralShaderDemo`; the experiment sources and history match the requested branch and freeze.

The functional workload is the WL126D E2P cohort, with ten sender patches and 16 Lambert receivers. D3_FF uses the dense half-A bank. D4_FF_native reads the historical relation rays at their existing support. The frame combines native LOW and native remainder with the learned cohort HIGH. WL126D's held-light and moved-receiver views are part of the comparison.

The optical workload is the WL130A smooth sphere in the checker room with the frozen WL130 C2_SMOOTH response. Camera paths read the FIX and BOUNCE receiver maps. The colour edit and sphere move carry different dependencies. A sphere translation keeps the material and local domain shape while changing exterior correspondence.

Original matched profiling runs use the unchanged WL133 entry points, the local RTX 5080 and the historical CUDA 12.8 environment. The protocol fixes tensor comparisons and timing boundaries before candidate qualification. Native LR3 provides contextual WL133 measurements.

The sender consumes model parameters and spatial/angular feature buffers. The spatial feature buffer comes from current patch coordinates. The angular grid comes from the arm's basis contract. Receiver weights consume model parameters, node features and the receiver's mass buffer. The receiver applies current albedo after contraction. Incident light, native/dense coupling and camera state enter downstream of operator construction. The historical E2 receiver initializes its mass from the original C1 Group even on the edit, whereas coupling projection uses the current geometry.

- Protocol `experiments/ecro_exec133a/protocol.json`.
- Historical raw evidence `results/prof133/primary/` and reviewer output `evaluation/133/`.
- Current run output `results/exec133a/`.

### Matched baseline replay

The unchanged `h2_133.py base` and `opt133.py base` completed successfully, in that order, using the original legacy virtual environment (Python 3.11.9, Torch 2.8.0+cu128, Mitsuba 3.5.1, RTX 5080 driver 610.88). Source inspection found no change to the historical transport or profiling entry points between the freeze and the start of WL133A. The close-out added the analysis script. The current raw JSON lives under `results/exec133a/baseline/`.

| Workload and interval | WL133 ms | Current replay ms |
|---|---:|---:|
| E2 D3_FF chain | 9.95 | 9.925 |
| E2 D4_FF_native chain | 9.53 | 9.519 |
| E2 256 × 256, 16 spp, three native tables + D3_FF readout | 19.64 | 19.71 |
| B_SPH V0, learned camera side, 512 × 512, 32 spp | 1,274 | 1,226 |
| B_SPH learned FIX/BOUNCE map and room-state construction | about 49,000 | 47,499 |

The WL133 analysis JSON hashes to `05552f8f02650b275d873defee16114ed6a0f598b54a95a07ca2b27bca3af20b`, matching the reviewer manifest. The B_SPH map artifact hashes to `a4c17fd607700ec48ab1e2de7a5d0a37485b2cb5fe63222ef6b6e5a51c0d2424`. The optical replay authenticated C2_SMOOTH seed 13001 file SHA-256 `a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c` and parameter digest `f8b7c31bc38f6db8c12adf6aa85e0b1058a1b9d6721b1875c54cce522853207f`.

The first Stage A launch request was rejected while the baseline still owned the GPU. The baseline exited successfully before a fresh process check reported zero compute processes and no running WL132 scheduler tasks. The Stage A invocation then passed the original idle gate. WL132 files and processes were left alone.

## Stage A — Frozen operator reuse

The candidate keeps the WL126D spatial and angular kernels and receiver contraction intact. A runtime owns one cached value per sender checkpoint slot and receiver basis. Dense and native arms share the FF sender and functional receiver within that runtime. The cache checks parameter and buffer identity, mutation counter, device and dtype, the sender's discrete basis configuration, matmul policy and deterministic mode. It operates with gradients and autocast disabled. A cache miss uses the original `kernels()` or `weights()`. Current light encoding, coupling, projection and receiver albedo remain evaluated on each input.

Protocol freeze `2fc2460a`; Stage A code freeze `bd8455b3`; lifecycle and device controls freeze `7527667b`. The confirmation command uses the original GPU gate followed by `external/8dna26/.venv-cu128/Scripts/python.exe -u experiments/ecro_exec133a/run_functional.py a results/exec133a/primary_a --full-spp`.
