# Worklog — BMW27 with the WL114C ECRO and Denoiser U: Training Collapse (2026-12-07)

Suffix batch of WL118 (owner's choice of number). The owner asked for the Blender BMW27 scene to be rendered with the WL117/WL118-era ECRO and the integrated denoiser (WL118A), and for the training time.

- **Outcome.** No ECRO render of BMW27 exists, and the denoiser stage was not reached. The unchanged WL114C ECRO training collapses on BMW27 to a dead zero-output model. Ten training variants were tried; all collapse.
- **Closure.** The owner closed the batch at that point ("여기서 정리·보고").
- **Scope.** This is a demonstration request, not a frozen scientific protocol. Every change from the WL114C pipeline is listed in §2. No architecture decision follows from this record.

| Item | Value |
|---|---|
| Branch | `ecro_lr3_adapter` (local; not pushed) |
| Code | [`experiments/ecro_bmw118b/`](../../experiments/ecro_bmw118b/) |
| Machine | Local RTX 5080 16 GB (owner authorisation: 「그럼 그냥 5080에서 해」). Stack: `rest_rt117_venv`, Mitsuba 3.9.1 / Dr.Jit 1.5.0 (`env117`) |
| Raw results | `results/ecro_bmw118b/` (gitignored, about 40 GB; full training dataset included) |
| Reviewer package | [`evaluation/118B/`](../../evaluation/118B/): `index.html` and its `index.pdf` (10 pages, checked page by page), figures, review JSONs, manifest. References, the collapsed checkpoint's render and error maps were added after the close-out (§7) |

## 1. Owner decisions in this task

The owner's instructions, as given in chat:

| Topic | Instruction |
|---|---|
| Environment | "그럼 그냥 5080에서 해" (5080 instead of LabServer69) |
| Glass | "빼지 말고 해봐" (keep the glass) |
| Lighting | "변경해도 돼" (may be changed) |
| Denoiser | "U만 써봐" (use U only) |
| Number | 118B |
| After the first collapses | "안정화 시도 허용" (stabilisation attempts allowed) |
| Cause | "붕괴 원인도 파악해서 나한테 전달해줘" (find the cause of the collapse) |
| GPU use | "gpu 좀 제대로 써주라" (use the GPU properly) |
| Final | "여기서 정리·보고" (stop and report) |

## 2. Scene and pipeline

**Scene export** ([`export_bmw118b.py`](../../experiments/ecro_bmw118b/export_bmw118b.py)).
- Source: `bmw27_gpu.blend`, exported to Mitsuba XML.
- Size: 142 shapes, 699,780 triangles; both cars, including the instanced rear car.
- Materials: Cycles node trees are mapped by hand to diffuse, roughplastic, roughconductor, thindielectric and roughdielectric. The map is in `scene_export_shapes_cameras_material_map.json`.

**Changes made for ECRO, with their reasons:**

| Change | Reason |
|---|---|
| The 52 m floor is replaced by an 18 x 16 m quad | The int16 patch-id limit, N < 32,768. The crop edge is visible in some views |
| Floor, interior, tyres and car shell are one-sided | Patch budget: N = 28,474 needed 17.5 GB in training (spill) and 2.45 s per step. One-sided, N = 20,911 |
| World background light and headlight emission removed | Lighting change allowed by the owner. The 11.7 x 7 m emitter quad faces down and is kept |
| Glass kept | The pt114a estimator treats a transmission as the end of a path: glass occludes and does not refract. Its thin-dielectric reflection still gives glass patches nonzero targets |

**Training data** ([`gen118b.py`](../../experiments/ecro_bmw118b/gen118b.py)).
- Generator: the unchanged WL114A `gen114a`, with the WL114A light rule and seeds.
- Items: 128 train (4 point lights each, 64 spp), 16 val (2 x 128 spp) and 1 test.
- The scene is loaded with `optimize=False`, as in the WL117 runtime.

**Generator speed-up** ([`fast118b.py`](../../experiments/ecro_bmw118b/fast118b.py)).
- Problem: the original `pt114a.Ctx.trace_deep` re-traces the Python event loop for every event (up to K* = 96). It was host-bound, with the GPU at 2-10 %.
- Change: the loop now runs as one Dr.Jit symbolic `while_loop`, with the same per-lane random draws and bucket assignment. `pt114a.py` itself is not modified.
- Verification on one BMW light (4 spp): every output bucket has rel L1 0.0, and the counts are equal.
- Effect: val items 171 s → 26-30 s per item (about 6x), GPU 88-100 %, VRAM 10 → 2 GB.
- Coverage: all 128 train items and val g000 used the original loop; the rest used the symbolic loop.
- Running a 12 GB training probe beside the generator overcommitted VRAM, and Windows spilled it to shared memory. Those items took 700-935 s; their values are unaffected.

**Training** ([`train118b.py`](../../experiments/ecro_bmw118b/train118b.py)).
- `train114c.main(..., 'F', 10202, 'VDEN')` is used unchanged.
- Target unit k: targets are multiplied by a constant k fixed with the seeded initial model before training, and the output is divided by k at inference. ECRO is linear in the source, so k is an exact reparametrisation.
  - Without k, the initial prediction is 157x the target on BMW27.
- Items are loaded lazily, with identical values.
- Diagnostic arms are environment switches. They are listed in §3.

**Mitsuba references** ([`ref118b.py`](../../experiments/ecro_bmw118b/ref118b.py)).
- Native `path` integrator at the six Blender cameras, 16,384 spp, 640 x 360; 16-47 s per camera.
- These show the scene as exported, glass refraction included. They are not ECRO's transport semantics.

## 3. Training collapse

The probes ran on the first 12 full-spp train items. The full table is in `training_variants_collapse_summary.json`.

**Collapse criterion (descriptive).** Prediction / target falls below 0.05 after step 25 and never rises above 0.2 again.

| Variant (change vs WL114C VDEN F) | Collapse step |
|---|---|
| none except target unit k | 76 |
| VLR recipe (lr 3e-4, floor 0.05) | 125 |
| ORIG recipe (floor 0.05) | 73 |
| 1,440 always-zero emitter-quad patches out of the loss | 76 |
| warmup 5,000 instead of 500 | 216 |
| generator position input mapped to LR3's mean / RMS radius | 76 |
| global-term area weights x 0.553 (LR3 / BMW total area) | 76 |
| single OWN term only for steps 1-1000 | 1025, right after the global term is switched on |
| global heads fed by a detached trunk | 77 |
| per-path initial gain calibration (k = 22.4, global area x 0.039) | 73 |

- **After collapse.** Validation whole rel L1 is 1.00-1.02 (a zero output) in every variant.
- **LR3 comparison.** The historical LR3 run of the same recipe dips to 0.055 at step 75 and recovers (0.996 at step 24,000).
- **4-spp dev data.** The two dev-data probes (3 items) collapse the same way. They are not used for the cause, because 4-spp noise inflates the zero-target cells (24 % vs 11 % at full spp).

## 4. Cause (attribution as measured)

**1. Mechanism** ([`diag2_118b.py`](../../experiments/ecro_bmw118b/diag2_118b.py)). The instrumented training step is identical to the trainer's (checked at 0.0 difference).
- Around steps 55-90 of the warmup, both scenes go through the same runaway of the residual message rounds:
  - each round's increment is 2.5-3x the previous one;
  - LR3: trunk RMS after the last round stops near 3 and the parameters keep moving, so the model recovers;
  - BMW27: the trunk RMS reaches 9-9.6 and the head pre-activations fall below -20.
- Once the softplus heads saturate, the gradients vanish. Every module's parameter change is frozen from step 100 on, and the model does not recover.

**2. Initial loss / gradient.** Source: `initial_loss_and_gradient_attribution_bmw27_vs_lr3.json`.
- The bias-lowering gradient is 5-10x LR3's in every patch group.
- Concentration is not the cause: the top 1 % of rows carry 11 % of the loss on BMW27 and 21 % on LR3.

**3. Path roles.** These are diagnostic arms, not fixes.
- Optimising only the global term collapses exactly like the full loss; optimising only the single term does not die.
- Keeping the global gradient out of the trunk still collapses. The whole term ((a + b - t) / den)^2 pushes the single output a down through the shared trunk when the global output b is too large.

**4. Initial gain split** ([`gains118b.py`](../../experiments/ecro_bmw118b/gains118b.py)).

| | single prediction / target | global prediction / target | global share of target | global share of initial prediction |
|---|---|---|---|---|
| BMW27 | 0.18 | 4.66 | 0.18 | 0.85 |
| LR3 | 1.18 | 0.47 | 0.75 | 0.54 |

Balancing both paths at initialisation (last variant) still collapses. The gain imbalance therefore explains the strong early push, but it is not sufficient on its own.

**Ruled out as the single cause:**
- lr size and warmup speed;
- the loss floor;
- the always-zero patches;
- the target unit;
- the scale of the position input;
- the scene's total area;
- the initial gain imbalance between the two paths.

**Not isolated.**
- What makes the BMW27 runaway about 3x LR3's.
- Candidate (not tested): the per-patch target distribution. The scene mixes very dark materials (tyres 0.007, interior 0.02) with glossy conductors and an open, mostly unlit environment, so the per-cell relative loss looks different from LR3 even after both calibrations: the initial single-term loss is 3.95 there.

## 5. Cost (RTX 5080)

| Item | Value |
|---|---|
| Training data | train items 43 s each (original loop; about 82 min for 128); val 26-30 s each (symbolic loop, alone on the GPU) |
| Training step | 0.35 s per step at N = 20,911 (peak 12.3 GB). A 24,000-step run would take about 2.3 h. This is an estimate: no full run was made |
| Mitsuba references | 16-47 s per camera at 16,384 spp |

## 6. Not done and open

- **ECRO render and denoiser U.** No trained model exists, so the denoiser was not run. The collapsed checkpoint was rendered for the reviewer package only (§7). The BMW view and data scripts for U were drafted and then removed unused.
- **Open owner decisions** (stated as facts, no recommendation). Further progress needs one of:
  - a change to the ECRO generator or optimiser (for example trunk normalisation or saturation-safe heads);
  - a different optimiser recipe;
  - a scene closer to LR3.
- **Kept on disk.** The full BMW27 training dataset (`results/ecro_bmw118b/primary/data`, 35 GB) is kept locally for reuse.

## 7. Package addition after the close-out: references and error maps (owner feedback)

The owner noted that the package should have contained references and error maps ("검토 자료에 reference랑 에러맵도 넣어줬으면 좋았을텐데"). Both were added with existing assets. No training was run and no verdict changes.

**What was rendered** ([`frames118b.py`](../../experiments/ecro_bmw118b/frames118b.py), [`chain_frames118b.sh`](../../experiments/ecro_bmw118b/chain_frames118b.sh)). Six Blender cameras, 640 x 360:
- **Reference in ECRO semantics.** The pt114a transport the training data comes from: a dielectric ends the path, and nothing is emitted at hits or misses. Camera events 1-96 with NEE on the emitter quad, 65,536 spp, bucketed by camera event.
  - It ran on the `fast118b` symbolic loop in `cam` mode.
  - Before the render, that loop was checked against the original Python loop on camera 0 at 8 spp: max rel L1 over all buckets 5e-20.
- **ECRO frame.** The WL115 `LR3.frame9` runtime: events 1-2 by explicit NEE, plus the learned table read at the event-2 vertex.
  - The table comes from the collapsed baseline probe checkpoint `dev/probe_full/train`, divided by its target unit k = 122.9.
  - 65,536 spp.
- **Cost.** 96-150 s per camera for the reference and 40-43 s for ECRO. Each launch carries 64 spp. The first launch setting, 8 spp, left the GPU at about 20 % load, so the run was restarted.

**Measured** (`reference_vs_ecro_render_per_camera_statistics.json`):

| Quantity | Range over the six cameras |
|---|---|
| Events 3-96 share of the reference light | 0.5-4.0 % |
| Collapsed checkpoint's learned part / reference events 3-96 | 0.8-3.6 % |
| Explicit part (events 1-2), ECRO / reference sum | 0.9995-1.0007 |
| Explicit part per-pixel rel L1 (1x1 / 4x4 / 16x16 block average) | 0.020-0.090 / 0.009-0.026 / 0.003-0.009 (Monte-Carlo noise) |
| Whole-frame rel L1, ECRO vs reference | 0.023-0.114 |
| Learned-part error share of the whole-frame summed absolute error | 5-51 % |
| Reference / Mitsuba path-traced image sum | 0.46-1.00 (black glass and lamp covers, emitter quad not visible in ECRO semantics) |

**Reading.**
- On these cameras the emitter quad's direct and one-bounce light dominates. The missing learned part therefore changes the image sum by 0.4-4 %.
- The full-frame error maps are mostly Monte-Carlo noise of the two renders.
- The collapse's own error (learned part vs reference events 3-96) is shown separately.

**Error scales.** There are two, both recorded in the manifest. Each is the largest value over all pixels of all six cameras, shown with a square-root display.
- Full-frame |ECRO - reference|: M = 4.07. Isolated fireflies set it; the 99.9th percentile is 0.54.
- Learned part: M2 = 4.07. A reference firefly sets it; the 99.9th percentile is 0.11.

**Package changes.** `evaluation/118B` was rebuilt with three new figures: two reference / ECRO / error grids and one event split. The PDF now has 10 pages; each figure page holds one image and its whole caption (pymupdf check plus a visual check).
