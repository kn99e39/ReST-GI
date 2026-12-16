# Worklog 134 — Internal optical transport economics

## 2026-12-16 · Scope and Stage 0 freeze

WL134 is a regular batch because the brief authorizes alternative intrinsic optical mechanisms. The latest existing worklog was WL133A. The checkout was 6631830b on ecro_lr3_adapter. The local remote is named kn99e39/NeuralShaderDemo. The checked-out worklog history, retained implementation and provenance match the requested source. WL132 work and pre-existing files belong to the concurrent session.

The baseline uses the original WL130 64-order forward map composition, the WL130A camera excursion with its separate original importance policy, the WL133A deterministic smooth-camera response reuse and the WL133A full RGB basis at eligible fixed-support edits. The retained response file is the WL130 seed-13001 smooth checkpoint. Stage 0 times the original map loop per order on the first historical-sized batch of each source family, separately from matched full-map and complete-frame measurements. The complete rigid update rebuilds the exterior receiver maps. The WL133A rigid audit established that local entries change even when the sphere and material remain fixed.

The baseline replay and mechanism selection are recorded in experiments/ecro_opt134/protocol.json. S128 and L132 are the prospective historical witnesses. Held entry samples, the rigid edit, absorption and stochastic/TIR controls are independent of development. Fidelity is measured throughout without gating progression to independent mechanisms.

Stage 0 at af26d008 passed. The E1_COL and E2_MOV maps reproduced their historical arrays bitwise. The retained B_SPH V1 learned camera excursion took 1.045 s and the complete frame 3.000 s. The E1_COL unit-RGB basis took 47.445 s to build and the warm complete update took 3.219 s. The rigid E2_MOV complete update took 51.363 s. In the first historical FIX and BOUNCE production batches, all 103,793 and 205,985 rows respectively remained active through 64 orders. Separate CUDA order markers measured 670.4 and 878.3 ms over the loops. The detailed order arrays, original ledger, allocator data and source identity are in results/opt134/primary/zero/baseline.json.

### Stage D execution correction

The first launch at 32b966e9 exited before constructing the mapping. The WL133A helper import had added its own functional.py earlier on the import path. The WL134 module was renamed functional_sphere.py. The candidate, knots, source seeds, acceptance policy and intended measurements are unchanged. The corrected launch uses a fresh output directory.
