# WL117 (Denoise_Reconstructor) — information, cache and resource-lifetime contracts

These contracts are for the current Main runtime (`ecro_rt117` @ `d00221f2`; Mitsuba 3.9.1 / Dr.Jit 1.5.0). Measured agreement with the historical runtime is in the compatibility matrix ([tables.md](tables.md)). Measured costs are in the frame breakdown ([frame_breakdown.png](frame_breakdown.png)).

## 1. Information fields

Common to all rows:
- "Lattice" is the fixed 4 × 4 sub-pixel lattice at pixel centres + (i + 0.5) / 4. It never uses the native random camera samples.
- Every field is acquired by one frozen guide program per descriptor set. The camera, scene, lights and native table are its inputs.
- Each sub-pixel of a field corresponds to the same sub-pixel of every other field.

| field | meaning | owner | type / layout | acquisition point | coordinates | state dependencies | lifetime / invalidation | WL117 class (SSS / LR3) |
|---|---|---|---|---|---|---|---|---|
| native LOW / HIGH / TOTAL | the native estimator's per-pixel means. SSS: E1 + E2 = camera events 1–2, HIGH = events 3–24 read out from the CAR table. LR3: E1 + E2, HIGH = the VDEN table readout at depth 'MI' kmax 2 | renderer | 9 × H × W float32 (E1, E2, HIGH RGB) | native frozen frame (camera = input) | image | geometry, lights, table, camera, seed | per frame | see matrix |
| SCF-9 | scene-independent surface correspondence of the lattice keys. Nine fractions of sub-pixel key equality; relabel-invariant | reconstruction (computed from renderer ids) | 9 × H × W float32 | guide program (keys) + torch post (fused kernel) | image | geometry, camera | until a camera or geometry change | ADAPTER (LR3: equal under the 3.6.4 → 3.9.1 shape-id relabeling) |
| material | evaluated diffuse reflectance at the primary hit. SSS: per-state λ0 of the hit patch's material. LR3: Mitsuba `eval_diffuse_reflectance`. Mean and luminance std over the lattice | renderer (material) / reconstruction (statistics) | alb 3 × H × W, alb_std H × W | guide program | image | geometry, camera | until a camera or geometry change | SSS ADAPTER; LR3 distribution-shifted (texture evaluation 3.6.4 → 3.9.1) |
| geometry guides | mean front-facing normal, hit distance, valid fraction | renderer | 3 + 1 + 1 planes | guide program | world normal, image | geometry, camera | until a camera or geometry change | ADAPTER |
| edir | BSDF-free direct irradiance at the primary hit. SSS: the fixture's spot lights, with visibility and cos at the front-facing normal. LR3: 4 emitter samples per sub-pixel (stageB_lr3_r116.KLIGHT), cos-weighted. Field statistics: log-luminance mean / std, mean RGB | renderer (lights) / reconstruction (statistics) | lanes 16 × 3 × H × W → feat 4 × H × W, mu / sig / valid H × W | guide program + fused field kernel | image | geometry, lights, camera | until a camera, geometry or transport-revision change (conservative for LR3 transport updates, which do not change the lights) | see matrix |
| R1 | primary-vertex lookup of the native transport table, read in the outgoing direction −d at the primary hit. SSS: patch / bin / CAR sub-cell 'pc' addressing of the HIGH (events 3–24) response. LR3: patch / direction-bin rows of the coarse VDEN table. Same field statistics as edir | renderer (table) / reconstruction (statistics) | as edir | guide program + fused field kernel | image | geometry, lights (table), camera, transport revision | until a camera, geometry or transport-revision change | see matrix |
| R1D | R1 read through WL116's within-object derangement of the current table rows (support, weights and value statistics kept; correspondence destroyed) | reconstruction (control) | as R1 | guide program on the deranged table | image | as R1; the deranged table is rebuilt lazily after every update | as R1 | by construction as R1 (D guides = eager, tested) |

**Not used, and not substituted:**
- native random camera samples for the lattice;
- E1 radiance for edir (E1 contains the BSDF and the camera event);
- event-2 HIGH for R1 (another transport event).

**No reference leakage.** No guide or descriptor statement reads a reference, an evaluation target or ROI data.

## 2. Cache contract (pipe_r117.Pipeline)

| object | key | invalidated by | validated by |
|---|---|---|---|
| geometry guides (U slot: keys, SCF-9, normal, depth, valid, material) | (camera record, geometry_rev) | camera change; geometry edit (state rebuild) | test: same camera hit; camera change miss; cached camera-B guides = eager guides (bitwise); a light / transport update keeps the U hit; geometry change miss |
| G slot (geometry guides + edir) | (camera record, geometry_rev, transport_rev) | + light update (SSS), source update or full recompute (LR3) | test: light / transport update makes G / T miss |
| T slot (+ R1) | same | same | same; after an LR3 transport update, the cached T guides equal eager guides on the updated table |
| D slot (+ R1D) | same | same, plus a rebuild of the deranged table | test: after a full recompute, the D guides equal eager guides |
| reconstruction graph | (arm, realization, H, W) | never (weights fixed); released by `release()` | test: graph = eager direct (bitwise) for every mode; resolution change builds one graph and the return builds none |
| frozen frame / guide programs | runtime-internal (spp; descriptor set). SSS: per state, because the tracer bakes the sphere centre | SSS geometry edit (new state ⇒ re-recording) | test: camera cycling bitwise; frozen = eager |

- One entry is kept per slot (the latest). A stale camera or state can therefore never be returned.
- A key is the exact camera record (every value) plus the revision. It is never a buffer address.

## 3. Resource lifetime

- **RAW.** Allocates nothing for reconstruction. The pipeline holds no checkpoint, graph or cache entry (tested).
- **First use of a mode** loads its checkpoint and captures its CUDA graph at the current resolution. Pool sizes are in tables.md.
- **Mode switch** keeps native state and the other modes' graphs. Switching back to RAW performs no reconstruction work.
- **`release()`** drops every checkpoint, graph and cache entry, then empties the torch cache. Native state is untouched.
- **Renderer switch** (another resolution) drops the guide cache. Graphs stay keyed by resolution.
