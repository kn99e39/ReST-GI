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
