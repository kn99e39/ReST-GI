# WL132 integration candidate inventory: full Stage A audit (generated)

Generated 2026-12-14 from `results/int132/stageA/stageA_audit_raw.json`, the read-only Stage A audit of `ecro_lr3_adapter` at e6ede631.
It ran as 8 subsystem readers plus a cross-checking critic.
The audit's **proposed** dispositions are reproduced verbatim.
The binding dispositions are those in `docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md` §2, which applies the owner decisions of 2026-12-14 and the critic corrections.
The critic's corrections are appended at the end. Where they conflict with an audit entry, they take precedence.


## Native ECRO execution and training foundation (ECRO v0 'BASE' generator model86, WL92A OWN / WL114C VDEN objective, NEE probe target estimator, native geometry relation, native LOW+HIGH renderer frame, LR3 dataset/training/eval chain, WL101 dynamic runtime, WL117 optimised runtime, WL118B fast generator, known-valid checkpoints for Stage B parity). Audited read-only at ecro_lr3_adapter HEAD e6ede631.


### ECRO_BASE_GENERATOR (model86.ECRO v0, 735,664 params)

- **worklog**: WL86 (architecture, frozen protocol ecro86.json); reused unchanged by WL92A, WL100, WL101, WL102, WL114A/C, WL117, WL118B-D, WL127/127A (called 'ECRO BASE' in WL127A worklog line 377 and train118c --arm base)
- **paths_entry_points**: experiments/ecro86/model86.py: mlp():30, ray_weights():40, GeoState:49, ECRO.__init__:62, ECRO.form_factors:83, ECRO.factors:91, ECRO.apply:109, ECRO.forward:126, loss_fn:130 (SUM-era loss), rel_l1:136. Depends on experiments/ecro86/scene86.py (NB/K/KAPPA/bin_dirs; reads protocol/ecro86.json at import) and experiments/ecro86/data/mats86.npz (loaded in __init__ even when mat_states is later replaced). Exact re-organised execution: experiments/ecro_rt117/gen117.py Gen117(model,kind='coarse'):39, prepare:107, factors:228, apply:254, GraphProgram:358.
- **revision**: model86.py/scene86.py/protocol 7786d09b (2026-11-11, only commit); gen117.py bb8868c5 (2026-12-01)
- **responsibility**: Geometry-conditioned, source-independent, linear, non-negative operator producing per-patch response factors from geometry state only (no radiance input): c[N,NB,3,R] incident-bin->R channel activations, a[N,NB,3,R] activations->outgoing-bin radiance, Q[N,3,RHO,R]/P[N,3,R,RHO] low-rank global encoder/decoder. apply(): u=c.s; Single Flight: Bq=a.u (learned once-scattered radiance), gathered over the 512 state rays with current visibility E1[i,bin]=sum_k Bq[hit,dbin]*rw_k, u1=c.E1, B_single=a.u1 (= exactly 2 events at the patch = camera event 3); Global: yg=P.(sum_j area_j Q_j u_j), B_global=a.yg (patch events 3..D-1, or 3..K*-1 with full-depth targets = camera events 4+). Output B=B_single+B_global [L,N,NB,3] is the HIGH table.
- **state_io**: Inputs: GeoState{N, cen[N,3], nrm[N,3], tan[N,3], area[N], mat[N] long, hit[N,512] long (-1 = miss/back face), dbin[N,512] long}; source s[L,N,64,3] float32. Token input x[N,27]=[cen*0.5, nrm, tan, log(area)+3, mat_mlp(mat_states[mat]) (16), openness=1-sum_j Ft[i,j]]. 3 message rounds t+=upd([t, Ft@msg(t), mean_n glb(t)]). Output factors dict {'c','a','Q','P'}; apply(f,gs,s,use_single,use_global)->B[L,N,64,3].
- **conventions**: 64 equal-solid-angle bins of the patch-local hemisphere: bin = iz*16+iphi, z=cos(theta) ring floor(z*4), phi=atan2(y,x)+pi sector (scene86.bin_of / bin_dirs:130), patch frame (t,b,n). s = incident-bin IRRADIANCE (cosine included, RGB). B = bin-averaged outgoing RADIANCE per outgoing bin (uniform area x solid-angle average, RGB). rw_k = cos(theta_k)*dOmega/kappa, dOmega=2pi/64, kappa=8. Ft[i,j]=sum_k rw_k/pi over rays i->j (rows <=1). Global term area-weighted with TRUE patch area. All heads softplus (>=0), per colour channel; no TF32 (gen117 asserts). Absolute world coordinates (cen*0.5) are a generator input.
- **training**: Targets f2 (Single) and fh/fhF (Global) from the NEE estimator; objective OWN. Learnable: mat_mlp, inp, msg, glb, upd, bin_emb, head_c/a/Q/P (735,664 asserted in train102.py:75 / train114c.py:122). Buffers saved in state_dict: mat_states [n_mat,69] (scene86 6x69 ER states; LR3 [8051,69] encoder rows), bin_dirs[64,3], rw[512].
- **params**: token_dim 128, channels_R 16, global_rank 24, message_rounds 3 (ecro86.json 'architecture'); head bias init c/a -2, Q/P -6.
- **geometry_needs**: Per-patch centroid, normal, tangent, area, material/row id; relation rays hit/dbin; N < 32768 (int16 hit ids, mesh102.py:166).
- **runtime_deps**: torch only (no Mitsuba). Trained on torch 2.3.1+cu121 (LabServer69 3090) and 2.8.0+cu128 (local 5080). gen117 optionally torch.compile/Triton (triton-windows 3.4 locally) and CUDA graphs. Requires experiments/ecro86 on sys.path.
- **checkpoints**: Weights live in the checkpoint candidates below. Loading requires model.mat_states = rows BEFORE load_state_dict when rows shape differs from mats86 (LR3: geometry.npz['rows'] 8051x69) (rt117_lr3.py:76-78, eval114c.py:44-45). Checkpoint sizes: scene86 ~2.96 MB, LR3 5.18 MB (row buffer).
- **qualification_scope**: WL86 scene86 (failed sharp/held-out gates, not accepted); WL100 near-mirror/SSS scene86; LR3 static, glass removed, scene area light (WL114C H1-LR3 SUPPORTED, learned vs oracle 0.0028-0.0033 LDR RMSE). Not qualified: BMW27, dielectrics, LR3 edits.
- **known_failures**: No exact selective factor update (per-round global mean => every token depends on every patch; WL117, WL118); geometry edit = full generator (LR3 ~12 of 16 ms full recompute on 5080). BMW27 training collapse under OWN/VDEN (WL118B/C/D, WL127/127A) and representation-limited oracle on BMW27 (WL118D). WL86 sharp/held-out fidelity failures and learned-flight under-transfer (Architecture.md:13). Coarse 64-bin / 25 cm table spatial averaging residual (LR3 sofa crease, WL114D); SSS near-contact HIGH gate NOT_RESOLVED (WL112-116B).
- **conflicts**: Many later batches import model86.py unchanged and verify its sha256 (train102/114c record model86_sha256; WL101 common101 FROZEN_SOURCES; WL127A FREEZE_6e0ad0be.sha256; WL131 env131 imports rt101/env117). In-place edits would break historical hash checks; recorded server hashes are of CRLF copies (training.json model86_sha256 9cb89be6... = CRLF form of git blob 72a728b8...). Dense-4x4 (model113.ECROL4) and CAR-16 (model115.ECROCAR) subclass it.
- **effort_risk**: Low effort (pure torch); low risk if imported unchanged/wrapped; medium if refactored (must re-prove <=1.3e-7 equivalence, cf. WL117 T4/T5).
- **disposition**: INTEGRATE
- **disposition_reason**: Single generator behind every trained native checkpoint and every later ECRO batch; importing it unchanged preserves checkpoint compatibility and historical hash checks. gen117 can serve as the exact optimised execution behind the same interface.

### NATIVE_GEOMETRY_RELATION (64-bin x 8-ray state rays; scene86 Geom / LR3 MeshGeom patch layouts)

- **worklog**: WL86 (scene86 layout, 1,270 patches); WL102 + Amendment 1 (mesh102 25 cm cell patches); WL114A port; WL117 frozen GPU version; WL101 selective update
- **paths_entry_points**: experiments/ecro86/scene86.py bin_dirs:130, Geom:59 (patch_table:107, rect_table:103, obb:120); experiments/ecro86/pt86.py Ctx.state_rays:353, bin_of:153, dir_in_bin:195, patch_bin:158, patch_point:183. LR3: experiments/ecro_lr3_102/mesh102.py MeshGeom:87 (CELL 0.25:15, PMAT=arange(N):144, int16 assert:166), mesh_arrays:18; experiments/ecro_lr3_114a/pt114a.py Ctx.__init__:91, set_tables:103, patch_of:147, patch_bin:165, patch_point:171, surface:185, state_rays:430. GPU frozen: experiments/ecro_rt117/rt117_lr3.py LR3._state_prog:97, relation_full:151. Selective update (scene86 only): experiments/ecro86/ecro86.py dirty_rays:57, update_state:70; experiments/ecro_dyn101/rt101.py dirty_mask:288, update_state:303.
- **revision**: scene86/pt86 7786d09b; mesh102 d7ee5995; pt114a fc6db07a; rt117_lr3 b4162c63; rt101 de48c52a
- **responsibility**: Native spatial carrier (patches), angular carrier (64 bins) and the geometry relation consumed by the generator: per patch K=512 stratified hemisphere rays (8 per incident bin), each recording hit patch id and the outgoing bin at the hit patch for direction -w.
- **state_io**: Outputs hit int16 [N*512] (-1 miss / back face / unmapped), dbin uint8 [N*512], seg float32 [N*512,6] (origin, end; dirty test). Ray r = patch*512 + k; incident bin = k // 8. LR3 stored in geometry.npz (hit (4,122,112,), dbin, pc, pn, pt, parea, pmat, pobj, pside, rows, lights, evaluation_light_centroid).
- **conventions**: Ray offsets u_state_np = default_rng(86001).random((4,1,512)) shared by ALL patches; origin p + n*1e-4; valid if dot(w,n_geom)>1e-3. scene86 fixed layout (25 cm walls/floor/ceiling, 20 cm panel, 3x3 per box face, 8x4 sphere) N=1270; LR3 MeshGeom: per object, 6-way dominant-normal class x world-aligned 0.25 m cell, faces clipped at cell planes, area-weighted frame, two-sided open meshes get a back-side patch set (pside=-1), N=8051 (2,469 exterior-face patches structurally dark). Patch ids follow scene.shapes() order: Mitsuba >= 3.7 must load with optimize=False (rt117_lr3.py:53-55, gen118b).
- **geometry_needs**: Triangle meshes (or analytic rects/sphere for scene86), per-face normal class, two-sidedness, closedness; Mitsuba BVH.
- **runtime_deps**: Mitsuba/Dr.Jit (pt86: 3.5.1/0.4.6; pt114a: 3.6.4/1.0.5; rt117/rt101: 3.8.0/1.3.1 on 69, 3.9.1/1.5.0 local via external/mi39_dyn101). Mitsuba 3.5.1 cannot load LR3 on the local RTX 5080 (Mesh::build_pmf stall, WL114A).
- **checkpoints**: LR3 relation: results/ecro_lr3_114a/primary/data/geometry.npz (3,375,015 B, sha256 03090930061ec7756ec192c6c7017dacced3bd21aea8cb944930fac19353f8a0, verified, equal to results/ecro_lr3_114c/prep/data_manifest.json); generated on the local 5080.
- **qualification_scope**: Deterministic per GPU: recompute on 3090 differs from the 5080 npz by 0.029 % of rays, 0.0 locally (WL117 T2).
- **known_failures**: LR3 patches re-partition when an object moves (no LR3 edit workload; WL118 not run). Dirty rule implemented only for scene86 OBB boxes. Coarse cells average sub-patch structure (WL114D). Back faces of closed/one-sided objects map to -1 (paths terminate).
- **conflicts**: WL129/129A/131 replace/extend this carrier (adaptive patches, B1-Q canonical address, geometry-driven relations) and import pt114a/env117 unchanged; native layout must stay reproducible as their reference.
- **effort_risk**: Medium: two layout implementations with different table formats (pt86 PTB 21 floats/patch vs pt114a PTB 9 floats + triangle CDF tables); cross-GPU nondeterminism must be tolerated or the relation loaded from npz.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Required input of every checkpoint; wrap both layouts behind one relation interface (hit, dbin, seg, patch tables) with the option to load the stored LR3 relation for exact checkpoint reproduction.

### NATIVE_SOURCE_ENCODER (s[N,64,3] direct irradiance by incident bin)

- **worklog**: WL86 (point/spot lights); WL102 (scene emitters, SceneLights m=64); WL117 GPU reduction
- **paths_entry_points**: experiments/ecro86/pt86.py Ctx.source:378; experiments/ecro_lr3_114a/pt114a.py Ctx.source:452 (SceneLights) and _source_points:474 (point/spot), SceneLights:78, Lights:66; experiments/ecro_rt117/rt117_lr3.py LR3._source_prog:115 + source():162; experiments/ecro_dyn101/rt101.py _source_prog:322
- **revision**: pt86 7786d09b; pt114a fc6db07a; rt117_lr3 b4162c63
- **responsibility**: Encodes current external illumination as the operator input: patch-averaged direct irradiance per incident-direction bin with shadow-ray visibility (event 1 at the patch).
- **state_io**: In: lights (point/spot dict list, or the scene's area emitters), patch tables. Out: s float32 [N,64,3] (stack per light -> [L,N,64,3]).
- **conventions**: PSRC=16 fixed seeded points per patch (u_src_np from rng 86001, same offsets per patch); point light e = I*cos/d^2 if unoccluded, binned by direction to light in patch frame; scene emitter m=64 sample_emitter_direction samples per point (PCG32 initstate 7), e = ew*cos; reduced sum/(PSRC*m). Irradiance, RGB, opaque shadow rays.
- **training**: Deterministic given seeds.
- **geometry_needs**: Patch sampling tables and frames.
- **runtime_deps**: Mitsuba as above; numpy bincount (pt86/pt114a) vs GPU float64 index_add (rt117) equal within 2-6e-7 same machine.
- **checkpoints**: Stored LR3 scene-light source inside results/ecro_lr3_114c/eval/table_VDEN_F_10202.npz key 's' (sum 5857.44, produced on 3090).
- **qualification_scope**: Cross-GPU local 5080 vs stored 3090 rel L1 1.7e-4 (WL117 T3); 2-6e-7 on 69.
- **known_failures**: Training sources are white point lights (intensity 30) while LR3 evaluation uses the scene area light (source-class shift; worked on LR3). Source-encoding nondeterminism unresolved (WL117).
- **conflicts**: WL121/122: binned s[N,64] loses concentrated-source information vs per-ray source lists (Architecture.md:152); H2 lineage changes source encoding.
- **effort_risk**: Low.
- **disposition**: INTEGRATE
- **disposition_reason**: Mandatory linear operator input; keep both point-light and scene-emitter paths and the native seeding for checkpoint parity.

### NEE_TARGET_ESTIMATOR (probe field estimator f2 / fh / fhF; deep buckets; fast118b)

- **worklog**: WL86 (pt86.field, events 2..5), WL92A (exactly-2 split), WL102 (pt102.field_components), WL114 (deep full-depth buckets), WL114A port (pt114a.field_deep), WL118B fast118b symbolic loop
- **paths_entry_points**: experiments/ecro86/pt86.py Ctx.trace:202 (mode 'probe'), field:327; experiments/ecro_lr3_114a/pt114a.py Ctx.nee:197, trace:219 (probe: f2 if k==2 else fh at :245), trace_deep:258, field_components:382, field_deep:406, bucket_probe:53, deep_through:61, EDGES/CAM_NAMES:37-38; experiments/ecro_lr3_114a/gen114a.py deep_targets:31; experiments/ecro_bmw118b/fast118b.py trace_deep_sym:33, install:96 (monkeypatches pt114a.Ctx.trace_deep), verify:104
- **revision**: pt114a fc6db07a; gen114a f7eca994; fast118b f08d5709
- **responsibility**: Physical supervision targets: bin-averaged outgoing radiance leaving patch point y in a direction inside bin d, split by event count (probe event j = camera event j+1): f2 = exactly 2 events (Single Flight target, camera event 3), fh = probe 3..5 (D6 Global, camera 4..6), fhF = fh + deep buckets c7_12, c13_24, c25_48, c49_96 up to K*=96 (full-depth Global).
- **state_io**: In: lights, spp, seed, kmax. Out: dict of float32 [N,64,3] per bucket + count [N,64]. Per slot: random area-weighted point on the patch and random direction in the bin; probe ray from p+w*2e-3 toward -w must hit within 1 mm of p.
- **conventions**: NEE-only at each vertex after the probe vertex (scene emitters via scene.sample_emitter_direction, weight 1, no MIS), BSDF sampling continuation, NO emission at hits, no Russian roulette, front-face only (si.wi.z>1e-6 after two-sided flip), opaque shadow rays. Uniform measure within bin. Seeds seed*1000003+launch, PCG32 initseq 0. R0 event counting.
- **training**: Train split 128 items x 4 lights, 64 spp, one half; val 16x4, 2 x 128 spp (f2b/fhb/fhFb); test 1 item x 2 control lights, 2 x 256 spp.
- **geometry_needs**: Patch sampling tables, patch_of lookup.
- **runtime_deps**: pt114a on Mitsuba 3.6.4/Dr.Jit 1.0.5 (C:/Projects/TransGI_Reproduction/.venv) or >=3.7 with optimize=False via env117 (gen118b). fast118b requires Dr.Jit 1.x dr.while_loop symbolic.
- **checkpoints**: LR3 targets results/ecro_lr3_114a/primary/data/{train,val,test}/g###.npz (15 GB local; 150 files hashed in results/ecro_lr3_114c/prep/data_manifest.json, e.g. train/g000 6d3eee47..., val/g000 fcf3f1d9...).
- **qualification_scope**: fast118b bit-identical to the original on BMW data (all buckets rel L1 0.0, equal counts); not re-verified on LR3. LR3 full depth K*=96.
- **known_failures**: NEE-only cannot produce light-side-delta (caustic) families; dielectrics occlude (WL119/119A). BMW27 64-spp targets heavy-tailed -> OWN collapse (WL118C/D). D6 truncation on LR3 (D6 oracle 0.0999 vs full 0.0152 GI LDR RMSE).
- **conflicts**: MIS estimator (WL118J/K, WL127) is an experimental alternative in the same bucket layout; tracer_d01 Q uses R0/R1 counting with emitter hits.
- **effort_risk**: Medium (long GPU jobs; fast118b monkeypatch should become an explicit option).
- **disposition**: INTEGRATE
- **disposition_reason**: Defines the native target and LOW/HIGH ownership for every trained checkpoint; integrate with fast118b as an explicit, verified execution option rather than a runtime monkeypatch.

### OWN_OBJECTIVE (WL92A) with VDEN floor (WL114C)

- **worklog**: WL92A (OWN, weights 1/1/1), WL100 (maintained), WL102 (train102), WL114B (VDEN diagnosis), WL114C (VDEN g=0.5 stable 6/6)
- **paths_entry_points**: experiments/ecro_lr3_114c/loss114c.py own_den:20, own_losses(a,b,t2,th,gfloor):24; original inline in experiments/ecro_lr3_102/train102.py:89-90; experiments/ecro_own92a/own92a.py (scene86 OWN training); recipes train114c.py:28 RECIPES={'ORIG':g 0.05 lr 1e-3,'VDEN':g 0.5 lr 1e-3,'VLR':g 0.05 lr 3e-4}
- **revision**: loss114c a307d5c2 (server-recorded sha256 0f908ce3... = CRLF form of git blob 57485585...); own92a 7247d30b
- **responsibility**: Physically exclusive component supervision: B_single vs exactly-2-event target t2, B_global vs >=3 target th, plus whole-table term.
- **state_io**: a = apply(use_global=False), b = apply(use_single=False), t2 = f2, th = fh (D6) or fhF (F), all [L=4,N,64,3]. den[l,n,c] = mean_d t[l,n,d,c] + g*mean_{n,d,c} t[l]; loss = mean(((a+b-t)/den)^2)+mean(((a-t2)/den)^2)+mean(((b-th)/den)^2).
- **conventions**: Relative squared error with a per-LIGHT table-mean floor (WL114C correction of WL114B wording); zero-target cells stay supervised.
- **training**: Adam(eps 1e-8) lr 1e-3, warm-up 500 linear, cosine to 1e-5 over 24,000 steps, clip 10, one item (4 lights) per step, final-step checkpoint.
- **checkpoints**: Produced by the training entry; VDEN checkpoints results/ecro_lr3_114c/server/VDEN/*/model.pt; original-recipe WL114A results/ecro_lr3_114a/primary/model_*/model.pt.
- **known_failures**: g=0.05 collapses on LR3 (WL114A D6 arm both seeds; WL102 seed 10201); VDEN raises low-positive per-cell error (0.187-0.206 vs 0.147) and the D2 dark-region acceptance failed for F 10203 -> recipe NOT ELIGIBLE (WL114C §6); OWN scale suppression gamma* 0.12-0.18 and collapse on BMW27 under NEE and MIS (WL127A); denominator from the same noisy sample identified as BMW27 collapse cause (WL118C); PRD candidate removes collapse but does not learn BMW27.
- **conflicts**: SUM objective (WL86) historical alternative; PRD (stab118c.prd_losses) experimental.
- **effort_risk**: Low effort; scientific status: not adopted/canonical (Architecture.md:225, roadmap:91).
- **disposition**: INTEGRATE
- **disposition_reason**: Native training objective with g as an explicit parameter (ORIG 0.05 / VDEN 0.5) so historical checkpoints are reproducible; label it a native recipe, not an adopted canonical recipe.

### SUM_OBJECTIVE (WL86 original training contract)

- **worklog**: WL86
- **paths_entry_points**: experiments/ecro86/model86.py loss_fn:130; experiments/ecro86/train86.py Item:18, load:39, evaluate:47, main:61
- **revision**: 7786d09b
- **responsibility**: Single whole-table relative L2 vs target f (events 2..5), den = patch bin-mean + 0.05 x global mean.
- **state_io**: pred B [L,N,64,3] vs f (stored float16 in WL86 data).
- **training**: Same schedule as OWN; WL86 data on LabServer63 ~/rest_ecro86 (not local).
- **checkpoints**: results/ecro86/results/models/ecro_s8601.pt / ecro_s8602.pt (local).
- **known_failures**: Component compensation (single -0.09..-0.10, global +0.11..+0.13 on E4; WL92A).
- **conflicts**: Superseded in practice by OWN from WL92A/WL100 on.
- **effort_risk**: Trivial.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: Only needed to reproduce/interpret WL86 checkpoints; not a current training path.

### LR3_DATASET_GENERATOR (gen114a; gen114a_par; gen118b wrapper)

- **worklog**: WL102 (gen102), WL114A (port + deep targets), WL118B (BMW27 wrapper, env117 + fast118b)
- **paths_entry_points**: experiments/ecro_lr3_114a/gen114a.py main():123 (python gen114a.py <scene.xml> <out_root> [split...]), SPLITS:20, deep_targets:31, free_space:45, sample_lights:64, emitter_centroid:78, encoder_rows:85; env WL114A_KSTAR (default 96), WL114A_DEV=1; experiments/ecro_lr3_114a/gen114a_par.py; experiments/ecro_bmw118b/gen118b.py (env117 + optimize=False + fast118b.install()); experiments/ecro_mis127/dataset127.py (area-light panel datasets, process pool)
- **revision**: gen114a f7eca994; gen114a_par fdc7a563; gen118b f08d5709; dataset127 6e0ad0be
- **responsibility**: Builds geometry.npz (patch tables, relation rays, 69-float encoder rows, light lists) and per-item targets for the fixed LR3 geometry.
- **state_io**: geometry.npz keys pc,pn,pt,parea,pmat,pobj,pside,hit,dbin,rows,lights(json),evaluation_light_centroid,state_seconds; item g###.npz keys lights, s[4,N,64,3], f2, fh, fhF [4,N,64,3] float32, K_star (+f2b,fhb,fhFb val/test).
- **conventions**: White point lights intensity 30 uniform in scene bbox, >=0.15 m clearance along 26 directions, not inside closed meshes, >=0.3 m from the emitter centroid and the 2 control lights (seed 102900); split seeds train 102100 / val 102200 / test 102300; per-light seed split_seed*1000 + i*10 + j (+500000 second half). Encoder rows: diffuse reflectance mean (32 pts/patch), Fresnel spec weight, alpha (feature only; physics = Mitsuba BSDFs).
- **geometry_needs**: Scene XML (LR3 scene_transgi.xml: GlassBSDF defined but unreferenced = glass removed; one sphere area emitter radiance 112.799).
- **runtime_deps**: Mitsuba 3.6.4 (TransGI venv) or env117 stack; GPU.
- **checkpoints**: results/ecro_lr3_114a/primary/data (local, 15 GB): 128 train / 16 val / 1 test; geometry.json N 8051.
- **qualification_scope**: LR3 static; BMW27 export (export_bmw118b, back-side patches dropped, N 28,474 -> ~21k) produced untrainable data.
- **known_failures**: Point-light-only training distribution; no edits; evaluation light never seen.
- **conflicts**: WL127 dataset127 uses area-light panels and MIS/NEE banks in the same train118c layout.
- **effort_risk**: Medium (scene-specific light rules, hard-coded paths, long jobs).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Producer of the only trained native dataset; needs a scene/light-rule adapter and explicit options (K*, estimator, fast loop) instead of env vars and monkeypatching.

### NATIVE_TRAINING_ENTRY (train102 -> train114c VDEN; instrumented train118c / train_resume127)

- **worklog**: WL102 (train102), WL114A (train114a), WL114C (train114c, de-facto reproduction recipe for LR3 VDEN F), WL118C (train118c superset), WL127 (train_resume127)
- **paths_entry_points**: experiments/ecro_lr3_102/train102.py geostate(root):27, input_state:34 (WL102_AREA_FLOOR, popped by successors), Item:44, evaluate(model,gs,items):56, main(root,out,steps):67; experiments/ecro_lr3_114c/train114c.py main(root,auxp,out,depth,seed,recipe,steps):110 (python train114c.py DATA_ROOT AUX_NPZ OUT_DIR {D6|F} SEED {ORIG|VDEN|VLR} [STEPS]), Item(path,depth):35, phys_metrics:69, resume.pt every 2000 steps; experiments/ecro_stab118c/train118c.py main():182 (--scene --data --out --seed --items --kunit --arm base|... --loss-arm own|scale_free|prd), factors():82 (op-by-op rewrite of model86.factors); experiments/ecro_mis127/train_resume127.py
- **revision**: train102 fc3b2b1e; train114c a307d5c2; train118c 0180ce10; train_resume127 6e0ad0be
- **responsibility**: Optimises model86 on a fixed-geometry dataset with the OWN objective.
- **state_io**: Reads DATA_ROOT/geometry.npz + train/val g*.npz and AUX_NPZ (results/ecro_lr3_114c/prep/aux114c.npz: sd, group, gnames); writes OUT/model.pt (state_dict incl. mat_states), training.json (validation, hashes, peak_mib), steps.jsonl.
- **conventions**: Seeding order torch/np seed -> geometry -> items -> ECRO init -> Adam -> item-order rng default_rng(seed); matched init across arms (init_sha256 695d1c74... for seed 10202).
- **training**: VDEN F seed 10202: 24,000 steps, 7,883 s per concurrent pair on 3090, peak 4.36 GB; final val whole/single/global rel L1 0.1090/0.1763/0.1236.
- **runtime_deps**: torch + numpy, CUDA required (DEV=cuda hard-coded), torch.set_num_threads(4).
- **checkpoints**: results/ecro_lr3_114c/server/VDEN/{D6,F}_{10202,10203,10208}/model.pt (local, 5,182,326 B each).
- **qualification_scope**: LR3 only; BMW27 collapses.
- **known_failures**: See OWN; WL102 needed post hoc area-input floor + seed substitution (Amendments 2/3).
- **conflicts**: train118c rewrites factors op by op (identity checked at step 1): a second generator-forward implementation.
- **effort_risk**: Low-medium.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: train114c is the minimal reproducible entry for the known-valid LR3 checkpoints; expose one training API (depth, gfloor, seed, kunit, resume) that reproduces train114c exactly, with train118c instrumentation optional.

### NATIVE_RENDERER_FRAME (EMIT/LOW/HIGH composition; pt86/pt114a 'ecro' mode; frame9)

- **worklog**: WL86 (pt86), WL102 (pt102), WL114A (pt114a), WL117 (frozen frame), WL115 adapter (lr3_r115.frame9)
- **paths_entry_points**: experiments/ecro86/pt86.py Ctx.trace:202 (ecro read at :228), render:300, pack:441; experiments/ecro_lr3_114a/pt114a.py Ctx.trace:219 (ecro read at :237), render:342, gen_rays:318, accum:330, pack:501; experiments/ecro_rt117/rt117_lr3.py LR3._frame_prog:134, frame:225 (img = e1+e2+hl), readout:240; experiments/ecro_rep115/lr3_r115.py frame9:113; experiments/ecro_lr3_114a/eval114a.py readout:25
- **revision**: pt86 7786d09b; pt114a fc6db07a; rt117_lr3 b4162c63; lr3_r115 39e71ef9
- **responsibility**: Camera estimator: LOW = explicit NEE at camera vertices 1 and 2 (e1 direct, e2), HIGH = hl = throughput(x1) * B[patch(x2), bin(x2 -> x1)] read once at camera vertex 2 (estimates camera events 3..D, D=6, or 3..K* with full-depth tables). kmax=2.
- **state_io**: In: table B (Dr.Jit Float flat index (pid*64+bin)*3+c), lights, spp, seed. Out: per-pixel e1, e2, hl RGB (9 channels; frame9 order E1,E2,HIGH).
- **conventions**: R0 counting: LOW = events 1-2, HIGH >= 3. Native frame = e1 + e2 + hl; NO EMIT term (emission at hit points never added; directly visible emitters and BSDF-sampled emitter hits are absent; pt114a.py:11). WL114C 'GI' = e2 + HIGH. Nearest patch / nearest bin readout using the e2 path sample. Seeds seed*1000003+launch.
- **geometry_needs**: Patch lookup at x2 and patch frames.
- **runtime_deps**: Mitsuba 3.5.1 (pt86), 3.6.4 (pt114a), >=3.7 with dr.freeze (rt117/rt101). Dr.Jit 0.4.6 lazy-scatter workaround in pt86.accum.
- **checkpoints**: Stored LR3 readouts results/ecro_lr3_114c/eval/VDEN_F_10202_spp512_h{0,1}.npz (seeds 5001/5002, 3090; h0 means e1 0.08026, e2 0.08643, hl 0.29726) and VDEN_F_10202_spp4.npz.
- **qualification_scope**: Same-machine exact across B1/B2/B3 (frames bitwise or <=1e-7, WL117); cross-GPU converged readout differs (local vs 3090 e1 1.4e-3 / e2 1.1e-4 / hl 1.1e-4, WL117 T8).
- **known_failures**: No dielectric support (LR3 glass removed). EMIT gap: complete-frame comparisons need a separate emitter-visibility term. One-sided/back-face hits terminate.
- **conflicts**: WL126D/130/130A H2 frames add EMIT, optical HIGH and camera-side excursions; tracer_d01 Q uses MIS + emitter hits.
- **effort_risk**: Low unchanged; medium for an EMIT add-on that keeps native LOW/HIGH ownership.
- **disposition**: INTEGRATE
- **disposition_reason**: Defines the ownership split every checkpoint was trained for; integrate unchanged and expose EMIT as an explicit, separately reported add-on, never folded into LOW.

### WL117_RUNTIME (rt117_lr3 B1/B2/B3 + gen117 + env117)

- **worklog**: WL117 (exact execution contract, nothing adopted)
- **paths_entry_points**: experiments/ecro_rt117/env117.py (Mitsuba selection via RT117_MI_DIR / defaults ~/rest_dyn101/external/mi_3.8.0 or external/mi39_dyn101; RT117_MI_SYSTEM=1; RT117_FREEZE; maybe_freeze:41; t2d:80); rt117_lr3.py LR3(ckpt, mode='B3', graph=True, res=(640,360), xml, data):47, init_state(use_npz_relation=True):259, op_static:282, op_source_update:285, op_full_recompute:294, handoff:218; gen117.py Gen117:39; test117_lr3.py (T1-T8 harness, tolerances in protocol/wl117.json)
- **revision**: rt117_lr3 b4162c63; gen117 bb8868c5; env117 9fdf63cd; test117_lr3 e442c83f
- **responsibility**: Exact, representation-preserving execution of the native LR3 lifecycle: GPU-resident relation, GPU source reduction, DLPack hand-off, frozen Dr.Jit programs, optional CUDA-graph generator.
- **state_io**: Holds gs, f, B (torch), Bd (Dr.Jit), s; lifecycle ops return frame img [H,W,3] + comp [9,W*H].
- **conventions**: Same statements as pt114a; XML default ~/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml (WL117_LR3_XML), data default results/ecro_lr3_114a/primary/data (WL117_LR3_DATA); stored relation by default.
- **runtime_deps**: Mitsuba >=3.7 / Dr.Jit >=1.1 (dr.freeze); local external/mi39_dyn101 (3.9.1/1.5.0) + torch 2.8 + triton-windows 3.4; 69: mi_3.8.0 / 1.3.1 + torch 2.3.1. TF32 off.
- **checkpoints**: Default use of results/ecro_lr3_114c/server/VDEN/F_10202/model.pt (also cost118).
- **qualification_scope**: Tables <=1.3e-7 rel L1, frames bitwise/<=1e-7 same machine; LR3 640x360 1 spp on 5080: static 0.65 ms, source update 6.4 ms, full recompute 16.0 ms (generator ~12 ms).
- **known_failures**: No LR3 edits; selective relation update slower than full rebuild at N=1,270; exact sparse Ft slower at LR3 density.
- **conflicts**: WL129/131 env modules import env117/rt101; integration must keep env117 selection semantics.
- **effort_risk**: Medium (multiple Mitsuba stacks, freeze availability).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Best verified execution path for the native LR3 runtime with an existing parity harness (test117_lr3); keep B1 (pt114a eager) as reference arm.

### WL101_DYNAMIC_RUNTIME (rt101 RT, incremental geometry + dirty-ray relation update, scene86)

- **worklog**: WL101 (+ Amendment 1, LabServer69 Mitsuba 3.8.0); reused by WL110, WL117 rt117_sss, WL131 env131
- **paths_entry_points**: experiments/ecro_dyn101/rt101.py RT(geom, case, model, light):139, IncGeom:78, set_geom:225, rebuild_state:282, dirty_mask(g_old, moved):288, update_state:303, source:349, respond(s,use_single,use_global):361, frame(Bd,cam,res,spp,seed):390, render_hq:401, load_model(case):416; experiments/ecro_dyn101/common101.py (arm A, FROZEN_SOURCES:26); experiments/ecro86/ecro86.py update_state:70, respond:82
- **revision**: rt101 de48c52a; common101 bf9c6b46
- **responsibility**: Rigid-edit lifecycle: set_geom -> selective re-trace of dirty rays (origin on a moved box, or segment through old/new 1 mm-padded OBB) -> source -> full generator -> apply -> DLPack -> LOW + lookup frame; same checkpoint across edits (native reuse).
- **state_io**: Resident hit/dbin/seg torch tensors; moved box list; table B.
- **conventions**: Asserts mi.__version__ == DYN101_MI_VERSION (default '3.9.1') and dr.freeze; shims dr.eq/neq and load_dict(optimize=False); pt100 SSS walk re-expressed in dr.while_loop.
- **runtime_deps**: Mitsuba 3.9.1/Dr.Jit 1.5.0 (local) or 3.8.0/1.3.1 (LabServer69); torch.
- **checkpoints**: results/ecro_material100/near/model.pt (b3550787..., 2,962,879 B) and sss/model.pt (2d9cb580..., 2,962,879 B), verified locally, equal to WL101/WL110 records; results/ecro_material100/configs.json.
- **qualification_scope**: scene86 WL100 near-mirror and SSS; selective = full rebuild exactly; learned higher order retained across rigid edits SUPPORTED as exact equivalence; real-time not supported for SSS.
- **known_failures**: Dirty rule box/OBB specific; generator always fully recomputed.
- **conflicts**: LR3 has no edit workload; no mesh-object dirty rule.
- **effort_risk**: Medium (scene86-specific geometry).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Only verified geometry-edit lifecycle of native ECRO; integrate its lifecycle interface and exact-equivalence tests, keeping the OBB dirty rule as a scene86 adapter.

### ER_MATERIAL_CONDITIONING (mat_states rows; frozen DrClosure83 physics in scene86; LR3 encoder rows + Mitsuba BSDF dispatch)

- **worklog**: WL83/84 (ER closure), WL86 (mats86 states), WL100 (typed fixed-medium rows), WL102 (69-float row = feature only; physics = scene BSDFs)
- **paths_entry_points**: experiments/ecro86/data/mats86.npz (states[6,69], desc[6,10], lambert, albedo; mats86.json er_states_sha256 a239ead0...); experiments/ecro86/pt86.py Mats:43 and DrClosure83('ER', mats.states, mid) in trace (experiments/fnto_compiled83/closure83_dr.py); experiments/ecro_lr3_114a/gen114a.py encoder_rows:85; experiments/ecro_material100/common100.py materials(case)
- **revision**: mats86 7786d09b; closure83_dr 9e273ca6; gen114a f7eca994
- **responsibility**: Material descriptor input to the generator (mat_mlp 69->16) and, in scene86, the physical local BSDF for LOW/targets.
- **state_io**: rows [N_mat or N_patch, 69] float32 assigned to model.mat_states; GeoState.mat indexes it (LR3 mat = patch id).
- **conventions**: scene86: 6 materials; LR3: one row per patch, saved in geometry.npz and in the checkpoint buffer.
- **runtime_deps**: closure83_dr via layered81.init on Mitsuba 3.5.1.
- **checkpoints**: Rows embedded in each checkpoint's mat_states buffer; LR3 rows in results/ecro_lr3_114a/primary/data/geometry.npz; scene86 states in experiments/ecro86/data/mats86.npz (git).
- **qualification_scope**: ER qualified on one coated-conductor family (WL82-84); LR3 rows are features only.
- **known_failures**: ER lobe-profile residual (WL104B); not used for LR3 physics.
- **conflicts**: Unadopted ER refits (ER-v1-GF, SDM) must not be swapped in silently.
- **effort_risk**: Low plumbing; preserve per-scene row semantics.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Checkpoints embed the row buffer; needs a per-scene material-row provider while physical material evaluation stays scene-native (DrClosure83 vs Mitsuba BSDFs).

### LR3_VDEN_F_10202 (known-valid native checkpoint + scene + dataset for Stage B parity)

- **worklog**: WL114C (trained), WL117 (runtime verification), WL118A/XRI (recon qualified on this snapshot), WL118 cost118, WL125B lr3_assets125b
- **paths_entry_points**: Checkpoint results/ecro_lr3_114c/server/VDEN/F_10202/{model.pt,training.json,steps.jsonl}. Scene C:/Users/dna10/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml (/home/nd/... on 69). Data results/ecro_lr3_114a/primary/data. Eval experiments/ecro_lr3_114c/eval114c.py main(data,out,specs) (python eval114c.py DATA_ROOT OUT_DIR F_10202=<model_dir>; WL114C_XML override; eval114a.XML hard-codes C:\Users\dna10\...); parity harness experiments/ecro_rt117/test117_lr3.py --ckpt.
- **revision**: training code a307d5c2; eval114c 91158dc9
- **responsibility**: Reference native artifact: full-depth (K*=96) VDEN OWN model, seed 10202, LR3 static glass-removed, evaluated under the scene area light.
- **state_io**: M.ECRO(); model.mat_states = geometry.npz['rows']; load_state_dict; gs = train102.geostate(DATA_ROOT) (stored relation); s = ctx.source(SceneLights(64)); B = apply(factors(gs), gs, s[None])[0] -> [8051,64,3]; frame via pt114a render mode 'ecro'.
- **checkpoints**: model.pt 5,182,326 B, sha256 3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4 (verified; equals training.json, evaluation/114C/manifest.json, eval_meta). Stored table results/ecro_lr3_114c/eval/table_VDEN_F_10202.npz (file sha256 e7db8e56..., B sum 257471.73 [eval_meta 257471.71875], s sum 5857.44, min 3.74e-15; 3090, Mitsuba 3.6.4). Scene LF sha256 62583fb9faa68c87109ab4bcfbe84e67b2ed48cb9dc898c1cfadc1f4a4c0969d verified (raw CRLF bd062579...). geometry.npz 03090930... verified. Siblings: F_10203 (cb785924...), F_10208 (aaad4ba6...), D6_10202/10203/10208, WL114A HIST_B results/ecro_lr3_114a/primary/model_B/model.pt (14d61016..., verified). Oracle tables results/ecro_lr3_114a/primary/eval/oracle_tables.npz (40bb492d..., verified).
- **qualification_scope**: GI LDR RMSE vs Ref-65 0.01570, HDR bias -1.9 %, learned vs full-depth oracle 0.0028 (WL114C §4); dark-region accepted for this seed; WL117 T1-T8 pass on 69, cross-GPU tolerances documented locally.
- **known_failures**: Recipe NOT ELIGIBLE (F 10203 D2 miss); static only; one light configuration; sofa-crease averaging (WL114D); glass removed.
- **conflicts**: None as an artifact; must not be retrained or overwritten.
- **effort_risk**: Low: all files local. Parity must be same-machine (B1 vs integrated, <=1.3e-7 tables / <=1e-7 frames); vs stored 3090 artifacts only within WL117 T3/T8 tolerances (source 1.7e-4; readout e1 1.4e-3).
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: Primary Stage B parity anchor: the only fully provenanced, hash-verified, locally available native checkpoint + scene + dataset + stored table/readouts.

### WL100_SCENE86_CHECKPOINTS (near / sss) + pt100 physical adapters

- **worklog**: WL100 (training), WL101/WL110/WL117 (runtime parity)
- **paths_entry_points**: results/ecro_material100/{near,sss}/{model.pt,training.json,data}; experiments/ecro_material100/pt100.py, common100.py, train100.py; experiments/ecro_dyn101/common101.py arm A
- **revision**: 41c1c7c5
- **responsibility**: Native scene86 checkpoints with OWN covering a near-mirror GGX panel and an index-matched homogeneous SSS sphere (adjoint entry->exit walk counted as ONE optical-domain event).
- **state_io**: Same model86 interface, N=1270, mat_states from common100.materials(case); scene86 Ctx tables; WL100 data near 1.2 GB / sss 1.1 GB local.
- **runtime_deps**: Arm A Mitsuba 3.5.1/Dr.Jit 0.4.6 (external/8dna26/.venv-cu128, local); arm B rt101 3.9.1 / 3.8.0.
- **checkpoints**: near sha256 b3550787e08c8a4d41c975eb485be459591d84cf14a7c010a36984d10ac62e5a; sss 2d9cb5805ecff8a6aae6639ddca7a3bcd0c84b0eaa9b2a3282fe127df9284f42 (2,962,879 B each, verified, equal to WL101/WL110 records).
- **qualification_scope**: scene86, 1,270 patches, rigid box edits; arm A vs arm B exact.
- **known_failures**: SSS event counting (one excursion = one event) differs from R0 per-collision counting in tracer_d01.
- **conflicts**: Event-count convention vs R0/R1 (WL119).
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: Secondary parity anchor for the dynamic (edit) lifecycle, where LR3 has no workload.

### WL86_SUM_CHECKPOINTS and WL92A_OWN_CHECKPOINTS

- **worklog**: WL86 (s8601/s8602 SUM), WL92A (sum_/own_s8601/s8602)
- **paths_entry_points**: results/ecro86/results/models/ecro_s860{1,2}.pt; experiments/ecro86/ecro86.py load_model(root,tag):26, render_cfg:90; WL92A models expected at <R>/results/models/{sum,own}_s{8601,8602}.pt (own92a.py:32-43)
- **revision**: ecro86 7786d09b; own92a 7247d30b
- **responsibility**: Historical scene86/ER checkpoints for the SUM and OWN contracts (2..5-event table).
- **state_io**: model86 interface, N=1270, mats86 states; render via ecro86.render_cfg (LOW + lookup).
- **runtime_deps**: Mitsuba 3.5.1 + DrClosure83.
- **checkpoints**: Local: ecro_s8601.pt sha256 9d332cd6... and ecro_s8602.pt 4d993121... (2,965,730 B each). WL92A OWN/SUM checkpoints NOT local (LabServer63 ~/rest_x92a; locally only results/ecro_own92a/results/*.json and data/*_f2 check files).
- **qualification_scope**: WL86 gates (sharp/held-out failed); WL92A OWNERSHIP_IMPROVED pass, HELDOUT_SHARP not admitted.
- **known_failures**: WL86 sharp/held-out failures; WL92A E1 LSPOT regression for own_s8602.
- **effort_risk**: Low for WL86; WL92A needs retrieval from LabServer63.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: Historical references, not needed for Stage B parity; WL92A local availability unresolved.

### TRACER_D01 render_b / camera Q decomposition (R0/R1/R1x, EMITVIS)

- **worklog**: WL119 (filed XDT) / WL119A (branch ecro_dielectric, merged)
- **paths_entry_points**: experiments/ecro_d01/tracer_d01.py Ctx.camera:235, _walk_with_thr:308, render_b(spp,seed,chunk,depth):359, source:397, state_rays:424, build_table:446; bucket constants NBUCK/B_*:47-49
- **revision**: 42ffdff9
- **responsibility**: render_b emulates the original ECRO (pt86) estimator on dielectric fixtures (NEE weight 1, opaque shadows, paths end at back faces/transmissions, no emission at hits) -> events 1, 2, 3+ (R0) and total; camera() is a complete Mitsuba-path-equivalent estimator (NEE+BSDF MIS, emitter hits, depth 64) tagged by family/event rule/EMITVIS/address class.
- **state_io**: render_b -> [res,res,4,3] (events 1, 2, 3+, total); camera -> [res,res,35,3] buckets (+ table readouts [res,res,n_tables,2,3] when tables given).
- **conventions**: R0 = every interaction one event (ECRO counting); R1 = run of delta interactions on the dielectric = one event; EMITVIS = emitter seen directly or through delta vertices only.
- **runtime_deps**: Mitsuba 3.5.1 cuda_ad_rgb; D01_LOOP_RECORD=0 REQUIRED on the local RTX 5080 (recorded-loop film defect), default on 69.
- **checkpoints**: None (physical estimator); D01 outputs in worktree d01 results per memory, not audited here.
- **qualification_scope**: D01 fixtures (smooth dielectric sphere/lens); totals vs Mitsuba path references.
- **known_failures**: NEE-only (B) cannot produce light-side-delta families.
- **conflicts**: Different estimator contract from native NEE targets.
- **effort_risk**: Low as a control.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Provides the R0 event decomposition and emitter-visibility reference for checking the native LOW/HIGH/EMIT split; not a production path.

### PHYSICAL_ORACLE_TABLES and deep camera reference (eval114a oracle step; pt114a.render_deep)

- **worklog**: WL114A / WL114C
- **paths_entry_points**: experiments/ecro_lr3_114a/eval114a.py main step 'oracle':40-54 (field_deep under SceneLights(64), 2 replicas x 256 spp, seeds 114601/114602 -> B_D6 = f2+fh, B_F = +deep buckets <= K*); pt114a.Ctx.render_deep:366
- **revision**: f7eca994 / fc6db07a
- **responsibility**: Same-representation physical ceiling (oracle table) and physical deep camera reference separating representation vs learning error.
- **state_io**: oracle_tables.npz {B_D6, B_F: [8051,64,3]}; oracle_field_r{0,1}.npz bucket fields + cnt; readouts {e1,e2,hl} [360,640,3].
- **checkpoints**: results/ecro_lr3_114a/primary/eval/oracle_tables.npz (sha256 40bb492d..., B_F sum 259639.39); oracle_F_spp512_h{0,1}.npz; server re-renders results/ecro_lr3_114c/eval/oracle_*.
- **qualification_scope**: LR3 full-depth oracle GI LDR RMSE 0.01515 vs Ref-65.
- **known_failures**: Inherits coarse-table spatial averaging (sofa crease, WL114D) and NEE-only limits.
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Required control to attribute integrated-path differences to representation vs generator.

### ECRO refined-HIGH variants (ECROL4 dense 4x4, ECROCAR CAR-16)

- **worklog**: WL113 (dense 4x4), WL114 (full depth, SSS fixture), WL115 (CAR-16)
- **paths_entry_points**: experiments/ecro_sss113/model113.py ECROL4:26; experiments/ecro_sr115/model115.py ECROCAR:29; gen117 kinds 'dense'/'car'; experiments/ecro_rt117/rt117_rep.py
- **responsibility**: Sub-patch HIGH output resolution on the SSS sphere-room fixture.
- **state_io**: Subclass of model86 with additional sub-cell / child heads; table shape larger than [N,64,3] (sub-cells).
- **checkpoints**: Not audited in this subsystem (WL113/114/115 results under results/ecro_sss113, ecro_fd114, ecro_sr115).
- **known_failures**: SSS gate NOT_RESOLVED; H1/H2 INCONCLUSIVE; generator +59 %, table +69 %.
- **conflicts**: Change native table shape; not on LR3.
- **effort_risk**: Medium.
- **disposition**: DEFER
- **disposition_reason**: Unadopted representation extensions outside the native coarse contract.

### MIS experimental target estimator (WL118J/K, WL127/127A)

- **worklog**: WL118J, WL118K, WL127, WL127A
- **paths_entry_points**: experiments/ecro_mis118j/mis118j.py; experiments/ecro_mis118k; experiments/ecro_mis127/{area127,pilot127,dataset127,render127}.py
- **responsibility**: Balance-MIS probe targets in the native bucket layout.
- **state_io**: Same bucket outputs (Single Flight / Global) as NEE targets per (patch, bin); WL127 banks per emitter/arm/budget/seed.
- **checkpoints**: No eligible learned checkpoints (FULL_TRAINING_INELIGIBLE); raw on LabServer69/vislab70 per memory.
- **known_failures**: Does not stabilise BMW27 training (WL127A).
- **conflicts**: Alternative to NEE targets; not canonical (roadmap:91,100).
- **effort_risk**: Medium.
- **disposition**: DEFER
- **disposition_reason**: Physically qualified estimator but not adopted for training.

### WL102 area-input floor and VLR fallback recipe knobs

- **worklog**: WL102 Amendments 2/3, WL114C fallback (not triggered)
- **paths_entry_points**: experiments/ecro_lr3_102/train102.py AREA_FLOOR:22 (env WL102_AREA_FLOOR), input_state:34; train114c.py RECIPES['VLR']:28
- **responsibility**: Post hoc generator area-input floor; lower-peak-lr fallback.
- **state_io**: Floors GeoState.area seen by factors only; apply keeps true area.
- **checkpoints**: WL102 checkpoints on LabServer69 ~/rest_wl102 (not audited); F_10202 training.json area_input_floor 0.
- **known_failures**: Area floor was a post hoc rescue; successors pop the env var.
- **effort_risk**: Trivial.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Not used by the known-valid checkpoints; historical record only.

### BMW27 native path (export_bmw118b, gen118b data, train118b)

- **worklog**: WL118B/C/D, WL127/127A
- **paths_entry_points**: experiments/ecro_bmw118b/{export_bmw118b,gen118b,train118b,frames118b}.py
- **responsibility**: Cross-scene application of the unchanged generator/recipe.
- **state_io**: Same data layout as LR3 (geometry.npz + items), N ~20,911 after dropping back-side patches.
- **checkpoints**: No trained BMW27 model exists (all collapsed); dataset kept locally per memory (35 GB).
- **known_failures**: Training collapse; representation-limited oracle.
- **effort_risk**: High.
- **disposition**: DEFER
- **disposition_reason**: No valid checkpoint; only the fast118b execution piece is integrated (via the NEE estimator).

#### Interface facts

1. Generator API (experiments/ecro86/model86.py): ECRO() [no args; reads ecro86.json architecture and data/mats86.npz]; ECRO.factors(gs) -> {'c':[N,64,3,16], 'a':[N,64,3,16], 'Q':[N,3,24,16], 'P':[N,3,16,24]}; ECRO.apply(f, gs, s, use_single=True, use_global=True) -> B [L,N,64,3]; s [L,N,64,3] float32 on the model device. Single = apply(use_global=False), Global = apply(use_single=False); training calls apply twice. GeoState(geom_or_obj, hit, dbin, dev) needs N, PC, PN, PT, PAREA, PMAT; hit/dbin viewed [N,512]. rt117 builds GeoState via __new__ setting cen/nrm/tan/area/mat/hit/dbin (rt117_lr3.py:69-74, 174-175).
2. Native relation: K = 64*8 = 512 rays/patch; ray id r = patch*512+k, incident bin k//8; hit int16 (-1 miss/back face), dbin uint8 = bin of -w in the HIT patch frame. Jitter shared by every patch: default_rng(86001).random((4,1,512)); rw_k = z_k*(2pi/64)/8, z_k = ((k//8)//16 + u2_k)/4 (exact cosine of each ray). Bins: iz = floor(cos*4), iphi = floor((atan2(y,x)+pi)*16/2pi), bin = iz*16+iphi in patch frame (t,b,n).
3. Measures/units: s = incident-bin irradiance (cosine included) RGB; f2/fh/fhF and B = outgoing radiance averaged uniformly over patch area and outgoing-bin solid angle; E1 = sum over rays of Bq*rw; global term weighted by true patch area. Frame components e1,e2,hl are per-pixel radiance (mean over spp).
4. Event convention (R0): camera vertex k contributes NEE with k scattering events. LOW = e1 (k=1) + e2 (k=2), explicit physical. HIGH = hl = throughput(x1)*B[patch(x2), bin(x2->x1)], read at camera vertex 2 with the e2 path sample. Table events: f2 = probe event 2 = camera 3 (Single Flight target, learned by c/a + state-ray flight); fh = probe 3..5 = camera 4..6 (D6 Global); fhF = probe 3..K*-1 = camera 4..K* (K*=96; buckets c7_12, c13_24, c25_48, c49_96). Single Flight and Global/Q/P are BOTH parts of HIGH; LOW is never learned. Native frame = e1+e2+hl; no EMIT channel (no emission at any hit). WL114C GI metric = e2 + hl.
5. Native estimator rules (pt86/pt102/pt114a; emulated by tracer_d01.render_b): NEE-only at every non-probe vertex (point/spot analytic; scene emitters via scene.sample_emitter_direction, weight 1), BSDF continuation, no MIS, no emission at hits, no Russian roulette, front-face only (si.wi.z > 1e-6 after two-sided flip; one-sided back faces terminate), opaque shadow rays. Launch seed = seed*1000003 + launch, PCG32(initstate=sd, initseq=0).
6. LR3 data layout (results/ecro_lr3_114a/primary/data): geometry.npz {pc,pn,pt [8051,3] f64, parea, pmat=arange, pobj, pside, hit [4122112] i16, dbin u8, rows [8051,69] f32, lights json, evaluation_light_centroid [-4.509,1.814,-3.771]}; items g###.npz {s,f2,fh,fhF: [4,8051,64,3] f32; K_star; val/test add f2b,fhb,fhFb}; train 128, val 16, test 1. Aux results/ecro_lr3_114c/prep/aux114c.npz {sd,group,gnames}. Authenticated by results/ecro_lr3_114c/prep/data_manifest.json (150 sha256) and evaluation/114C/wl114c_data_authentication_manifest.json.
7. Checkpoint loading (LR3): model = M.ECRO().to(dev); model.mat_states = torch.as_tensor(geometry.npz['rows']); model.load_state_dict(torch.load(model.pt)). state_dict includes buffers mat_states [8051,69], bin_dirs [64,3], rw [512] and param bin_emb [64,13]. head_c/head_a input 144 = 128 token + 3 bin dir + 13 bin_emb; head_Q/P output 1152 = 3*24*16; inp input 27.
8. Training contract (train114c.main): python train114c.py DATA_ROOT AUX_NPZ OUT_DIR {D6|F} SEED {ORIG|VDEN|VLR} [STEPS]; Adam lr 1e-3 (VLR 3e-4), eps 1e-8, warm-up 500, cosine to 1e-5, clip 10, 24,000 steps, item = 4 lights, order default_rng(seed).permutation, init sha recorded, resume.pt every 2,000 steps. OWN den = mean_d t + g*mean_{n,d,c} t[l] (g 0.05 ORIG / 0.5 VDEN).
9. Runtime lifecycle (rt117_lr3.LR3): __init__(ckpt, mode B1/B2/B3, graph, res=(640,360), xml, data) -> init_state(use_npz_relation=True) [npz relation, SceneLights(64) source, factors+apply, DLPack] -> op_static(spp,seed) / op_source_update / op_full_recompute; frame returns (img [H,W,3] torch, comp [9,W*H] sorted e1x,e2x,hlx). Table flat index (pid*64+bin)*3+c.
10. Dynamic lifecycle (rt101.RT, scene86 only): set_geom -> update_state(g_old, moved) with dirty rule origin-on-moved-box OR segment intersects old/new OBB padded 1 mm -> source -> respond -> frame; generator always fully re-evaluated (each message round adds the global token mean, so no exact selective factor update).
11. Machine/stack: Mitsuba 3.5.1/Dr.Jit 0.4.6 (pt86, pt100, closure83_dr; local venv external/8dna26/.venv-cu128) cannot load LR3 on the local RTX 5080; LR3 runs on Mitsuba 3.6.4/Dr.Jit 1.0.5 (C:/Projects/TransGI_Reproduction/.venv, torch 2.8; ~/venvs/transgi on 69) or >=3.7 with optimize=False (external/mi39_dyn101 3.9.1/1.5.0 local; ~/rest_dyn101/external/mi_3.8.0 on 69). rt101 asserts the Mitsuba version string (DYN101_MI_VERSION default 3.9.1). tracer_d01 needs D01_LOOP_RECORD=0 on the 5080. No native-path code asserts a GPU name such as '5080'; device dependence appears as nondeterminism (relation 0.029 % mismatch 3090 vs 5080-generated npz; source 1.7e-4; converged readout e1 1.4e-3). Hard-coded paths: eval114a.XML = C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml (override WL114C_XML); rt117 XML default ~/TransGI-Reproduction-data/...; scene127.PATHS uses Path.home().
12. Hash caveat: server-recorded source hashes (training.json model86_sha256 9cb89be6..., loss114c 0f908ce3...) are of CRLF copies; git LF blobs hash to 72a728b8... / 57485585...; core.autocrlf=true locally. Freeze/parity checks must normalise line endings.
13. Stage B parity paths available now: (a) same machine: eval114c / rt117 B1 (pt114a eager, Mitsuba 3.6.4) vs integrated path on F_10202 with stored relation, tolerances from experiments/ecro_rt117/protocol/wl117.json (tables <=1.3e-7 rel L1, frames bitwise/<=1e-7), harness test117_lr3.py T1-T8; (b) cross machine to stored 3090 artifacts results/ecro_lr3_114c/eval/table_VDEN_F_10202.npz and VDEN_F_10202_spp512_h{0,1}.npz within T3/T8 tolerances; (c) dynamic lifecycle: WL100 near/sss checkpoints, rt101 arm A vs arm B exact equivalence.


#### Open questions (audit)

- Is a 'canonical' native training recipe intended for WL132? None is adopted: WL114C VDEN is NOT ELIGIBLE (F 10203 D2 miss), and Architecture.md:225 / roadmap:91 leave adoption to the owner. Should the protocol freeze train114c VDEN F as the reproduction recipe while labelling it non-adopted?
- The native frame has no EMIT term (no emission at hits). How should the unified framework add direct emitter visibility without changing the trained LOW/HIGH ownership, and should WL130A's EMIT definition be reused?
- The brief's phrase 'Single Flight (LOW)' does not match the code: Single Flight (f2, camera event 3) and Global (camera events 4+) are both inside the HIGH table; LOW (events 1-2) is explicit path tracing. Which terminology should the frozen protocol use?
- Stage B parity machine: same-machine exactness is demonstrated, cross-GPU is not (relation 0.029 %, source 1.7e-4, readout up to 1.4e-3). Which machine and which reference (fresh same-machine B1 vs stored 3090 artifacts) defines a parity pass?
- Should the integrated path load the stored 5080-generated relation (geometry.npz) or recompute it? Recomputing on LabServer69 changes 0.029 % of rays and therefore the table.
- WL92A OWN checkpoints (sum_/own_s8601/s8602) are not local (expected on LabServer63 ~/rest_x92a/results/models). Are they required, or is WL100 near/sss enough as the scene86 OWN reference?
- LR3 has no geometry-edit workload, MeshGeom re-partitions patches when an object moves, and the WL101 dirty rule only handles boxes/OBBs. Does WL132 need a mesh-object dirty rule, or is dynamic parity limited to scene86?
- Training lights are point lights while LR3 is evaluated under the scene area light (SceneLights m=64). Is this source-class shift an accepted part of the native contract?
- model86 takes absolute world coordinates (cen*0.5) as generator input. Is translation/scale dependence acceptable for a unified multi-scene framework?
- Historical manifests record CRLF-copy hashes for code. Should the WL132 freeze record LF-normalised hashes with a mapping to the historical CRLF values?
- Should fast118b (a monkeypatch of pt114a.Ctx.trace_deep) be integrated as an explicit estimator option, given it was verified bit-identical only on BMW data and not on LR3?
- Should the framework keep two physical material paths (DrClosure83 ER for scene86, Mitsuba BSDF dispatch for LR3), with the 69-float row only an encoder feature on LR3?


## BMW27 NoGlass learnability and training-estimator lineage (WL118B, WL118C, WL118D, WL118J, WL118K, WL118K-S, WL127, WL127A; no later BMW27 training exists)


### C1 Authenticated Smooth NoGlass BMW27 benchmark scene and the WL127 area-panel fixture

- **worklog**: WL118K (NoGlass derivation), WL118K-S (smooth shading), WL127 (20-panel fixture); owner decision 2026-12-12 (docs/BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md:58, docs/RESEARCH_ROADMAP.md:87)
- **paths_entry_points**: Scene on LabServer69: ~/bmw27_scenes/scene_v2_noglass_smooth/scene_bmw27_noglass_smooth.xml. The fixture builder is experiments/ecro_mis127/scene127.py: PATHS/HASHES at lines 13-20, panels(lr, scene) at :47, prepare(root, scene) at :75 (asserts the base sha at :80), lights(lr), activate_scene_light(lr, index, scale) at :130. Derived fixture XML is on LabServer69 at ~/rest_mis127/results/bmw/scene.xml. Local copies: evaluation/118KS/scene_bmw27_noglass_smooth.xml and results/ecro_mis118ks/raw69/scene_bmw27_noglass_smooth.xml (sha verified locally, dc28384d...). Flat opaque: evaluation/118K/scene_bmw27_noglass.xml (02ed7cfc..., verified). Original-with-glass: results/ecro_bmw118b/scene_v2/scene_bmw118b.xml (6b8a253f..., verified, equal to the source_xml_sha256 in evaluation/118K/noglass_manifest.json). Meshes: results/ecro_bmw118b/scene_v2/meshes (140 PLY). Fixture provenance: results/mis127/results/bmw/scene.json.
- **revision**: scene127.py c17262c6; ecro_mis118ks dir 4515a0d6; ecro_mis118k dir aa949640
- **responsibility**: Static native-fidelity development benchmark (owner decision; development scene, not independent cross-scene evidence). 134 shapes, 668,904 triangles, 19,882 native B0 patches x 64 bins. The 8 dielectric shapes are removed (Window x2, lightsGlass x2, lightsInterior2 x2, lightsLid x2). Smooth means face_normals=false, so Mitsuba interpolates vertex normals. The WL127 fixture appends 20 black two-triangle 0.20 m area panels: radiance 750 RGB (= 30/0.2^2), one active per illumination, white scale U[0.85,1.15]. Split: panels 0-11 train, 12-15 val, 16-19 held out. 19,951 patches (the original 19,882 patch tables are unchanged, asserted in prepare).
- **state_io**: Input: XML plus PLY meshes and camera export ~/bmw27_scenes/scene_v2_original/export_bmw118b.json (sha b9bb8334...; render127.CAM_PATH). Output: derived scene.xml and scene.json (base_xml dc28384d..., derived_xml b4009211..., 154 shapes, 19,951 patches, panel centres/normals/corners). LR3 counterpart: base 62583fb9..., derived ce169caf..., 8,131 patches.
- **conventions**: Linear RGB radiance. Panel normal points toward the scene AABB centre. The historic 11.7 x 7 m emitter quad is present but emits 0 in the WL127 configurations. BMW27 cameras 0/2/3 at 640x360 are used for all WL118K/127 readouts.
- **geometry_needs**: Patch partition from lr3_r115.LR3 (B0 grid). geometry.npz stores hit as int16, so the patch-id limit is N < 32,768 (the reason WL118B cropped the floor and made surfaces one-sided). Scene loaded with optimize=False (gen118b) so that patch ids follow XML shape order.
- **runtime_deps**: Mitsuba 3.8.0 / Dr.Jit 1.3.1 cuda_ad_rgb (RT117_MI_DIR=~/rest_dyn101/external/mi_3.8.0). scene127 hard-codes HOME paths (~/bmw27_scenes, ~/TransGI-Reproduction-data). The LR3 loader comes from ecro_rep115/lr3_r115.py. The Windows export collapsed the LowerIntake/lowerIntake mesh names (symlinks were added on LabServer69, WL118C section 2).
- **checkpoints**: None (scene asset). Hashes: smooth dc28384d33aaaf467cb130343f636a37a37457688a202f9bd866323ee237b994; flat 02ed7cfce75b6611b84d9ca7f3dfee712aacd0d2d194f38cda973e1fb52c1ccb; original 6b8a253fca8886c12fb874e9792f7d2794b028319aca4f09a99ab032959b965e; camera export b9bb83343d2df203f3871943d333c0f8c901481587bb1236238490d1a9b40a5e; WL127 derived b400921173ac49a8a4cd0abcad753c5a7a3c73a40374aca83af5733c977427c5.
- **qualification_scope**: Native oracle HIGH residual is qualified at 4x4/16x16 on cams 00/02/03 (WL118K-S smooth, 16x16 rel L1 0.241 / 0.307 / 0.191; signed bias -16.97 / -7.90 / -13.90%). Per-pixel precision qualified only on Cam00. The owner closed BMW27 static native-fidelity optimisation at this quality.
- **known_failures**: Native HIGH residual (spatial/angular/projection share unattributed). Cam02 fender footprint unresolved. WL129 C1: 18 round-trip disagreements in 3.5M points. WL129/129A: invalidation boundary ties (3 records) and barycentric excess on the wheel-group edit.
- **conflicts**: Not interchangeable with the original-with-glass BMW27 (20,911 patches after the WL118B one-sided edits) or with the flat opaque variant. Patch indices are not comparable across variants (WL118K section G).
- **effort_risk**: Low effort if the unified framework keeps the B0 partition and table layout. Medium if the carrier changes: datasets, validation and oracle tables are all slot-indexed (patch x 64 + bin).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: This is the owner-accepted benchmark, and every qualified BMW27 training and validation artifact (WL127/127A) is tied to this exact XML plus the 20-panel fixture. Integration needs only a loader/partition adapter if the unified carrier differs from B0.

### C2 Native ECRO v0 generator (model86) trained by the frozen train118c BASE recipe

- **worklog**: WL86 generator; WL102/WL114C recipe; WL118C trainer (instrumented); used unchanged in WL118D, WL127, WL127A
- **paths_entry_points**: experiments/ecro86/model86.py: class ECRO with factors(gs) at :91, apply(f, gs, s, use_single, use_global) at :109, form_factors at :83, class GeoState at :49. experiments/ecro_lr3_102/train102.py: geostate(root) at :27, input_state(gs) at :34. experiments/ecro_stab118c/train118c.py: main() at :182, factors(model, gs, arm, rec) at :82 (op-by-op copy; identity checked at step 1, lines 259-262), lr_at at :169, scale_stats at :136, calibrate at :152, dead stop at :363-373. experiments/ecro_mis127/train_resume127.py main() runs train118c's text with persistence-only replacements. Orchestration: experiments/ecro_mis127/experiment127.py train() at :86 with the argument list at :97-100.
- **revision**: model86.py 7786d09b; train102.py fc3b2b1e; train118c.py 0180ce10 (LF blob sha256 3dcbbaddd1357d01eb7ddb04ff72c18217540e79d88c81af9ddbd5b737e093a0, as recorded in every run meta.json; the local CRLF working copy hashes differently because core.autocrlf=true); train_resume127.py 6e0ad0be (9860d11f...)
- **responsibility**: Geometry-conditioned, source-independent, linear, non-negative operator. It produces the patch x outgoing-bin table of higher-order outgoing radiance from the patch x incident-bin direct irradiance s. Single = learned one flight through the state rays (current visibility); Global = low-rank (RHO=24) multi-flight term.
- **state_io**: Input: GeoState (cen, nrm, tan, area, mat [N]; hit, dbin [N,512]) plus per-patch encoder rows [N,69] assigned to model.mat_states. factors -> c [N,64,3,16], a [N,64,3,16], Q [N,3,24,16], P [N,3,16,24], all softplus. apply(f, gs, s[L,N,64,3]) -> [L,N,64,3]; use_global=False gives the single part a, use_single=False gives the global part b.
- **conventions**: NB=64 equal-solid-angle bins of the patch-local hemisphere (4 cos rings x 16 azimuth). KAPPA=8 state rays per bin, K=512 per patch. Per-channel RGB. Training target t = t2 (f2, probe event 2 = Single Flight) + th (fhF, probe events 3-96 = Global). In the camera frame9 readout, camera events 1-2 are explicit NEE (LOW) and the table is read at the event-2 vertex (HIGH = camera events 3-96).
- **training**: VDEN OWN loss (loss114c.own_losses, g=0.5), three unit-weight terms (whole, single, global). Adam lr 1e-3, eps 1e-8; warm-up 500 linear from 2e-6, then cosine to 1e-5 over a 24,000-step horizon (also in short probes); clip 10. One item (4 lights) per step; item order is rng.permutation with default_rng(seed). Seeds 10202 / 10203 (WL118C also 10208). k=1 for WL127/127A.
- **params**: 735,664 learnable parameters (token_dim 128, R 16, RHO 24, 3 message rounds; asserted in experiment127.train). Buffers mat_states (replaced by rows), bin_dirs and rw are frozen. Initial head biases: c/a -2, Q/P -6.
- **geometry_needs**: geometry.npz (pc, pn, pt, parea, pmat, pobj, pside, hit int16 [N*512], dbin uint8 [N*512], rows [N,69]) from dataset127.geometry(lr, path) = lr.ctx.state_rays() + gen114a.encoder_rows. The dense N x N form-factor matrix is built every forward (20,911^2 floats = 1.7 GB on BMW27).
- **runtime_deps**: torch 2.3.1+cu121 in ~/NeuralShaderDemo/external/8dna26/.venv on LabServer69. WL118B used torch 2.8 on the local RTX 5080, and the step-100 values reproduced cross-stack. CUDA only (DEV = cuda). experiment127 uses fcntl, so it is Linux-only. BMW27 peak 12.8 GB allocated (13.5 GB held). chain70a.sh refuses phases B/C on a GPU with < 20,000 MiB, which excludes the 16 GB RTX 5080 under that chain, although WL118B ran at N=20,911 there with a 12.3 GB peak. Not bitwise across machines on BMW27.
- **checkpoints**: Format: ckpt_XXXXX.pt = {model, opt, rng, order, step, k, arm, seed, plus dead_run and vhist with train_resume127}; model.pt = state_dict (8.7 MB incl. rows buffer); result.json carries checkpoint_sha256. WL127A probe checkpoints are on LabServer69 only (~/rest_mis127a/results/{bmw,lr3}/probe/runs/{nee,mis}_{10202,10203}/); locally results/mis127a/phaseB holds only meta/result/steps/independent JSONs. model.pt sha (WL127A): BMW nee_10202 151aeabbb20f38c3..., nee_10203 ae332cb3ddadee91..., mis_10202 ca576e465b1da76e..., mis_10203 28b7b663eb0387f7...; LR3 nee_10202 eb639471be8c316b..., nee_10203 b3a5d02ea60a3e4b..., mis_10202 04c95df89b900abf..., mis_10203 d88ee42e0d315402.... init_sha256: BMW 187e1dd9 (10202) / 30a8ec2a (10203); LR3 7233f28f / f424ba85; equal across arms.
- **qualification_scope**: LR3: learns in every tested condition (independent whole rel L1 0.078-0.095 at 3,000 steps, WL127A). BMW27: never learned.
- **known_failures**: BMW27 collapses to zero output under every tested condition: 3/3 + 2/2 + 2/2 + 4/4 seeds; 12 and 128 items; k rule or k=1; 64 or 1,024 spp; point lights (original with glass) or area panels (Smooth NoGlass); NEE or MIS targets. WL127A: crossing p/t=1 at steps 74-77, p/t 6.6-9.2e-7 by step 100, head c 81-98% of outputs < 1e-6, STOP_DEAD_1000 at steps 1,077-1,079, independent rel L1 1.000. The initial output is 80-87x the target at k=1 (global path 245-372x at step 1 versus single 14x; results/mis127a/phaseB/bmw/probe/runs/mis_10202/steps.jsonl).
- **conflicts**: model86-specific table layout (N x 64 x 3) and head names (c, a, Q, P). Not the WL126D H2 functional generator; no other later family (WL128-WL131) imports model86 or own_losses.
- **effort_risk**: Low effort to run as a control (code frozen and tested). High risk of misinterpretation if run on a different machine, or with different items/validation from WL127A, and then compared with the existing evidence.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: This is the exact native generator and recipe whose BMW27 collapse is the reference failure. It serves only as the matched native control. Its BMW27 learnability is NOT_SUPPORTED (WL127A verdict 4).

### C3 VDEN OWN objective (target-sample-referenced denominator)

- **worklog**: WL92A/WL102 (g=0.05), WL114B/C VDEN (g=0.5); collapse attribution WL118C; diagnostics WL118D, WL127, WL127A
- **paths_entry_points**: experiments/ecro_lr3_114c/loss114c.py: own_den(t, gfloor) at :20, own_losses(a, b, t2, th, gfloor) at :24. Called from train118c.py:265.
- **revision**: a307d5c2
- **responsibility**: Relative L2 loss with den[l,n,c] = mean_d t[l,n,d,c] + g * mean_{n,d,c} t[l], taken from the same target sample. losses = mean(((a+b-t)/den)^2), mean(((a-t2)/den)^2), mean(((b-th)/den)^2); loss = their sum.
- **state_io**: a, b, t2, th: [L=4, N, 64, 3] float32 -> 3 scalars plus den [L,N,1,3].
- **conventions**: g=0.5. Zero-target (l,n,c) cells keep den = g * mean t[l] and stay supervised toward zero.
- **training**: This is the native objective (frozen).
- **checkpoints**: None of its own; it is a loss function. Every native checkpoint listed in C2, C13 and C14 was trained with it.
- **known_failures**: On BMW27 the loss-optimal common scale gamma* is far below 1. WL118C: 0.021 at init and 0.0007 for an unbiased half-as-predictor. WL118D: 0.011 / 0.047 at 64 / 1,024 spp. WL127: 0.059-0.079, unresolved. WL127A with the qualified predictor: 0.12-0.18 in both arms, loss(1)/loss(0) 3.3-6.5, with 62-82% of loss(1) in 0.6-0.8% of slots (persistent high-energy class). LR3: gamma* about 0.995.
- **conflicts**: Any unified objective that changes the denominator is a different recipe (see C4). It cannot be called native.
- **effort_risk**: n/a
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: It is part of the native control recipe. Scale suppression on BMW27 is SUPPORTED as a measured property (WL127A verdict 2). It is not a candidate objective for a BMW27-trainable integration without new evidence.

### C4 PRD prediction-referenced denominator (WL118C Stage B candidate)

- **worklog**: WL118C (Stage C GATE_C = FAIL), WL118D A3 arms
- **paths_entry_points**: experiments/ecro_stab118c/stab118c.py: prd_den(a, b, g) at :42, prd_losses(a, b, t2, th, g) at :47. Trainer flag train118c.py --loss-arm prd (:186, :266-268). Unit tests in experiments/ecro_stab118c/test118c.py.
- **revision**: 0180ce10 (sha256 fce9f987ed981a5531454cb01d441fe9f7ff2ad1728e25c1a7d04a7f4b75ba9f)
- **responsibility**: Training-only. Same three OWN terms, with den_p = stopgrad(mean_d p + 0.5 * mean p[l]) and p = a + b.
- **state_io**: Same tensors as C3.
- **training**: Detached denominator; no new constants.
- **checkpoints**: WL118C CAND_bmw_s{10202,10203,10208} model sha d4d80435..., e72bbe90..., f33f7019...; WL118D bmw_prd_{hp,ord}_s{10202,10203}. All on LabServer69 (~/rest_stab118c/results/stageCD, ~/rest_learn118d/results/stageA/runs). Locally only the result JSONs (results/ecro_stab118c/stageCD, results/ecro_learn118d/stageA/runs).
- **qualification_scope**: Removes the collapse (C2/C3 pass). LR3 passes 3/3.
- **known_failures**: BMW27 dev rel L1 1.23-1.38 at 3,000 steps, worse than zero output. Single over-predicted 1.32-1.63x, global under-predicted 0.31-0.62x. With 1,024-spp targets EVAL rel L1 0.992 / 1.072 (WL118D L1 not met). Learned part versus oracle 0.87-0.95.
- **conflicts**: Mutually exclusive with C3 as the training objective.
- **effort_risk**: Low effort; it has already failed its gate.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Frozen GATE_C = FAIL (0/3 BMW27 seeds) and WL118D M_c stop. It is not adopted, and no evidence supports learning BMW27 with it.

### C5 Diagnostic training arms (scale_free, no_gm, no_msg, trunk_frozen, head_rmsnorm, Adam reset, target-unit k rule)

- **worklog**: WL118B (variants, k rule), WL118C Stage A diagnostic arms
- **paths_entry_points**: train118c.py --arm {no_gm,no_msg,trunk_frozen,head_rmsnorm} (:13-17, :95-116), --loss-arm scale_free (:269-274), --resume --adam-reset (:221-227), --kunit rule via calibrate() (:152-166, :215-219). WL118B variants are environment switches in experiments/ecro_bmw118b/train118b.py.
- **revision**: train118c 0180ce10; train118b f08d5709
- **responsibility**: Attribution instruments only. scale_free evaluates OWN at gamma* per step. k rule = sum(initial prediction) / sum(target), an exact reparametrisation (k = 122.9 / 113.3 on original BMW27).
- **state_io**: Same as C2.
- **checkpoints**: WL118C Stage A arm checkpoints on LabServer69 ~/rest_stab118c/results/stageA (kept; local copy without checkpoints at results/ecro_stab118c/stageA). WL118B variant models are local at results/ecro_bmw118b/dev/probe_full/{train,train_ORIG,train_VLR,train_mask,train_warm5000,train_garea,train_paths,train_Sa,train_Sb,train_terms_single,train_terms_global}/model.pt (8.7 MB each, collapsed).
- **known_failures**: Every arm except scale_free still collapses to p/t of about 0.02. scale_free does not collapse but its fit does not improve (rel L1 about 1.0). With k rule, BMW27 sits at the OWN optimum (p/t about 0.02); with k=1 it saturates (dead state).
- **effort_risk**: Low.
- **disposition**: DEFER
- **disposition_reason**: These are diagnostics with one seed per arm. They are useful for attributing a Stage F collapse if one occurs, but they are not framework components.

### C6 train118c per-step instrumentation plus train_resume127 durable checkpointing

- **worklog**: WL118C (instrumentation), WL127 (persistence wrapper), used in WL118D and WL127A
- **paths_entry_points**: train118c.py main(): log records at :256-349 (every step <= --log-full 1000, then every 25), per-term trunk gradients at :278-290, validation at :350-362, checkpoints at :365-368. train_resume127.py main() replacements: trimmed steps.jsonl on resume, atomic ckpt/model/result, dead_run and vhist kept in the checkpoint.
- **revision**: 0180ce10; 6e0ad0be
- **responsibility**: Records per step: pred_over_target, single_over_t2, global_over_th, losses[3], gnorm_pre, gamma_star/alpha_star/beta_star, dL_dlog_single/global, zero_share, trunk RMS per round (t0..t3_rms, d/m/gm/gt), tok_rms quantiles, head pre-activation stats pre_{c,a,Q,P} (mean, std, min, max, frac < -10, frac < -20, mean sigmoid), dead_{c,a,Q,P} (fraction of softplus outputs < 1e-6), gmod/upd/adam per module, and monitor_rel_l1 every 100 steps on the first 4 training items.
- **state_io**: Writes steps.jsonl, meta.json, result.json (status, last_step, peak_mib, val_history, checkpoint_sha256), ckpt_XXXXX.pt and model.pt.
- **conventions**: pred_over_target is computed on the current training item (4 lights), not on validation.
- **runtime_deps**: --no-term-grads is used in WL127/127A for speed (BMW27 0.53 s/step uncontended on the LabServer69 3090 with uncompressed items).
- **checkpoints**: Code only. Reference traces for comparison are local at results/mis127a/phaseB/{bmw,lr3}/probe/runs/*/steps.jsonl and results/ecro_stab118c/stageA, stageCD.
- **known_failures**: Field names are model86-specific. pred_over_target uses one training item, so the dead counter reacts to item brightness. The objective trace stays flat for a dead model.
- **effort_risk**: Medium. Field names are tied to model86 heads; a different generator needs an adapter to emit equivalent fields.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: These are the monitored quantities a Stage F collapse probe needs (output scale, pred/target per path, head saturation, gamma*). They are directly comparable with the WL118C/127A traces if the field definitions are kept.

### C7 Collapse / dead-output / stop rules and frozen probe gates

- **worklog**: WL118B (collapse criterion), WL118C (dead state, C1-C6), WL118D (L1-L4, A3x), WL127 (continuation gate, viable-A0)
- **paths_entry_points**: Dead stop: train118c.py:363-373 (dead = p/t < 0.05; STOP_DEAD_{n} after n consecutive steps; WL127/127A n=1000). Non-finite stops at :276-277 and :299-300. WL127 gate: experiment127.py gate(root) at :158, clauses at :174-178; average(dataset, arm) at :126; window_means at :147; full_runs at :205. WL118C C1-C6: experiments/ecro_stab118c/protocol/stageCD_118c.json stage_C.criteria_per_candidate_run, coded in gate118c.py. WL118D rules: experiments/ecro_learn118d/decide118d.py and protocol/stageA_118d.json A3_learnability.
- **revision**: experiment127.py 6e0ad0be; gate118c.py 0180ce10; ecro_learn118d dir 7a352139
- **responsibility**: Historical collapse (WL118B/C): p/t < 0.05 at a step > 25 and never > 0.2 afterwards. Dead output state (WL118C): historical collapse plus, over the last 200 logged steps, median c-head softplus' < 1e-3 or median fraction of Q pre-activations < -20 above 0.5. STOP_DEAD_1000. WL118C C3: over steps 2501-3000, median p/t in [0.5, 2], single/t2 and global/th medians in [1/3, 3], median dead fraction of every head < 0.5. WL118C C4: validation rel L1 per component <= (1 + F_c)/2 and p/t per component in [0.5, 2]. WL118C C5: p/t >= 0.05 at every logged step 2001-3000 and val(3000) <= val(2000) + 0.05. WL127 gate per seed: completed 3,000; independent whole rel L1 < 0.95 and below the arithmetic per-slot average training field; p/t in [0.1, 2]; drop >= 0.02 from 2,000 to 3,000; last 500-step mean loss <= 1.25 x best; LR3 A1 within 0.05 of a viable A0.
- **state_io**: Reads steps.jsonl, result.json and independent.json; writes training_gate.json and decision.json.
- **checkpoints**: Code and rules only. Applied gate outputs are local at results/mis127a/phaseB/training_gate.json and decision.json, plus the WL118C gate JSONs in evaluation/118C.
- **known_failures**: The WL127 objective_progress clause passes trivially for a dead model (flat loss). The WL118D A3x rule ranks a dead arm (1.000) above a live arm slightly worse than zero. The LR3 progress clause failed one seed per arm in WL127A (plateau vs noise unresolved).
- **effort_risk**: Low to medium. The thresholds are generator-agnostic, but the head-saturation clauses need adapter fields.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: These stop rules and gates have already been applied to native BMW27 and LR3 runs, so a Stage F probe that reuses them verbatim is directly comparable with WL118C/127A. Their known loopholes are listed so they can be closed prospectively.

### C8 Point-light NEE probe target estimator (pt114a / fast118b) and the original-with-glass BMW27 datasets

- **worklog**: WL114A generator; WL118B export and datasets; WL118C relay and authentication; WL118D HP/EVAL targets
- **paths_entry_points**: experiments/ecro_lr3_114a/pt114a.py (Ctx.trace_deep, field_deep), gen114a.py (deep_targets, encoder_rows, free_space). experiments/ecro_bmw118b/fast118b.py: trace_deep_sym at :33, install() at :96, verify() at :104. gen118b.py (env117 plus the optimize=False shim). export_bmw118b.py (Blender to Mitsuba export). experiments/ecro_learn118d/rep118d.py (modes auth / reps / items hp / items eval).
- **revision**: pt114a fc6db07a; gen114a f7eca994; fast118b f08d5709; gen118b / export_bmw118b f08d5709; rep118d 5e5147ef
- **responsibility**: Probe-mode transport targets per slot (patch, bin): event 1 = table patch (owns nothing), event 2 = Single (f2), events 3-96 = Global (fhF). NEE only, with point lights (4 per item).
- **state_io**: Items g###.npz: lights (str), s / f2 / fh / fhF [4, 20911, 64, 3] float32, K_star=96; val items add f2b / fhb / fhFb (2 x 128 spp). Train items are 64 spp. geometry.npz as in C2 with N=20,911 (hit int16 [10,706,432]).
- **conventions**: Point-light intensity 30. pt114a flips the frame so wi.z > 0 and continues on Null / GlossyTransmission samples with non-physical exit refraction (x0.4759 per crossing, no TIR; WL128 inventory). The WL118B claim that 'glass occludes' holds only partly.
- **checkpoints**: Dataset (not a model): local results/ecro_bmw118b/primary/data (38 GB on disk, 128 train / 16 val / 1 test, plus geometry), manifest experiments/ecro_stab118c/protocol/bmw_data_sha256.txt (150 files). Spot-checked locally: geometry.npz 1756b86d..., train/g000.npz 508d6cd6..., gen_train.json 7d507552... all match. LabServer69 copy at ~/rest_stab118c/bmw/primary/data. WL118D HP (1,024 spp) and EVAL (2 x 512) targets at ~/rest_learn118d/results/stageA/gen/{hp,eval}_bmw on LabServer69. WL118B collapsed probe checkpoints are local: results/ecro_bmw118b/dev/probe_full/*/model.pt (8.7 MB each).
- **qualification_scope**: Regeneration authentication rel L1 1.2e-6 (f2) / 2.5e-6 (fhF) on LabServer69 Mitsuba 3.8.0 versus WL118B 3.9.1.
- **known_failures**: Heavy-tailed targets: split rel L1 0.838 at 64 spp and 0.442 at 1,024 spp; top-0.1% slots carry 28% of the energy. A single NEE sample held 99.993% of a replica's energy (slot 1067650, WL118J). The dielectric contract is non-physical, and BSDF-hit MIS = NEE for delta lights.
- **conflicts**: Different scene variant (with glass, 20,911 patches, point lights) from C1. Not matched to WL127/127A.
- **effort_risk**: n/a for integration
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: The owner fixed the original asset and its historical datasets for authentication and collapse-mechanism continuity only. Their dielectric transport semantics are not physical.

### C9 Conditional area-light target estimator (NEE A0 / Balance MIS A1 / BSDF-only) and source encoder

- **worklog**: WL127 (introduced and qualified), WL127A (used for datasets and predictor), estimator contract from WL118J
- **paths_entry_points**: experiments/ecro_mis127/area127.py: probe(lr, emitter, ray, rng, origin, initial, arm) at :28 (Dr.Jit symbolic while_loop, DEPTH 95), targets(lr, emitter, spp, seed, arm, slots=None, batch=4) at :97 (closure assert < 2e-6 at :120), source(lr, emitter, samples, seed, points, batch=16) at :124, direct() at :21. It imports ecro_high118e/trace118e (configure('bmw')) and ecro_mis118j/mis118j (mis_w, initial_multi). Banks come from pilot127.bank(path, lr, emitter, spp, seed, arm) at :132 and dataset127.materialize(root, kind, full, arms, workers).
- **revision**: area127.py c17262c6 (be4634d3...); pilot127 6e0ad0be; dataset127 6e0ad0be
- **responsibility**: Per-slot conditional mean over accepted probe samples of Single (event 2) and Global (events 3-96) outgoing radiance under one active area panel. A0 = light sampling only. A1 = balance-heuristic NEE plus BSDF-hit with the complementary weight. Delta / null lobes and back-facing directions are excluded.
- **state_io**: targets() returns f2 / fhF [N*64, 3] float32 (conditional means), counts [N*64] int64, maximum [N*64] float32, strategy_rgb [2] (NEE, hit) and closure. source() returns s [N, 64, 3] float32 = per-bin cos-weighted direct irradiance averaged over 16 source points x samples.
- **conventions**: Solid-angle area PDF. Source bins use the native cosine / solid-angle measure. A0 and A1 share seeds, rays and accepted counts. PCG32 initstate = seed * 1000003 + launch index. Lane seeding is correlated (WL112 note): uncertainty comes from replicas.
- **geometry_needs**: lr.ctx (patch_point, dir_in_bin, patch_of, state_rays) of lr3_r115.LR3 on the derived fixture.
- **runtime_deps**: Mitsuba 3.8.0 / Dr.Jit 1.3.1 cuda_ad_rgb. Host-bound: 6 process-pool workers. A 64-proposal BMW27 bank takes 16 s, a 512 bank 128 s on LabServer69 and 648 s per chunk on contended vislab70. BMW27 banks are not bitwise across GPUs (Global rel L1 up to 6.8e-4 between the 3090 and the 3080 Ti).
- **checkpoints**: Not a model. Banks: WL127 pilot banks on LabServer69 ~/rest_mis127/results/{bmw,lr3}/pilot_panel{00,05}/{nee,mis}_{0-3}.npz and reference_{0,1}.npz (about 440 MB). WL127A probe training banks at ~/rest_mis127a/results/{bmw,lr3}/banks. Locally only pilot.json / physical_integral.json at results/mis127/results/{bmw,lr3}.
- **qualification_scope**: Physical integral check passes on both scenes (WL127 panel 0, 2,048 slots, 8 x 1,024). BMW27 NEE / native mixture Global mean is 0.79 x the MIS mean, inside a wide allowance (z 1.8 / 2.4).
- **known_failures**: At 64 proposals, MIS lowers the variance norm by 3-11x but not the L1 noise, zero support (0.551) or top-0.1% share (0.41-0.43). It does not change BMW27 training: A0 and A1 collapse identically.
- **conflicts**: Point lights reduce MIS to NEE (P1 = P0 bitwise).
- **effort_risk**: Medium if regenerated (hours of host-bound banks); none if the WL127A datasets are reused.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: It is a qualified physical estimator, but MIS is not adopted for training (WL127A verdict 8). Keep it as the target generator of record for the existing matched datasets and as a physical control.

### C10 WL118J probe MIS PoC and WL118K/118K-S camera Balance MIS reference with native MIS oracle tables

- **worklog**: WL118J, WL118K, WL118K-S
- **paths_entry_points**: experiments/ecro_mis118j/mis118j.py: trace() at :53, launch() at :152, mis_w() at :47, initial_multi() at :141. Module-level HOME paths are ~/rest_high118e/repo, ~/rest_stab118c/bmw/scene_v2/scene_bmw118b.xml and ~/rest_high118e/stageC/bmw/table_1.npz (used by setup() and main(), not on import). experiments/ecro_mis118k/camera118k.py: trace(ctx, ray, rng, depth=96, strategy='balance') at :23, sums() at :110, NativeDomain; it inserts ~/rest_high118e/repo/experiments/ecro_high118e into sys.path at import time. evidence118k.py (build_table, reference, readout, comparison); evidence118ks.py (build_tables, run_camera). render127.physical(lr, sensor, seed, spp) and frame(lr, table, sensor, stamp) reuse them.
- **revision**: mis118j a9dcb5d0; camera118k 1d6bc23a; ecro_mis118ks 4515a0d6
- **responsibility**: Camera estimator for the inherited visible-continuous scatter integral: E0, LOW = E1+E2, HIGH = camera events 3-96, balance MIS with solid-angle PDFs, with no roulette or clipping. Native oracle tables: 4 independent Balance MIS tables of 512 proposals per slot (651,493,376 probes each).
- **state_io**: Camera buckets e0, e1, e2, h, c7_12, c13_24, c25_48, c49_96, direct_nee, direct_bsdf at 640x360. Tables are slot arrays. Raw banks are on LabServer69: WL118K original about 866 MB, opaque 979 MB; WL118K-S smooth 961 MB. Locally there are summaries only (results/ecro_mis118k/raw69, results/ecro_mis118ks/raw69) and the reviewer packages evaluation/118J, 118K, 118KS.
- **checkpoints**: Not models. Oracle table banks and reference banks are on LabServer69 (WL118K/118K-S run folders; exact paths and hashes in evaluation/118K/resource_and_provenance.json, evaluation/118K/manifest.json, evaluation/118KS/resource_and_provenance.json). WL118J per-replica arrays: LabServer69 ~/rest_mis118j/results and local results/ecro_mis118j (865 MB).
- **qualification_scope**: Diffuse and alpha=.015 glossy fixtures agree within 5 SE. NEE-only mode equals the historical tracer (8.3e-21). Smooth NoGlass references reach 1,024 spp per stream x 4.
- **known_failures**: Pixel-scale precision is unresolved on Cam02 / Cam03. The WL127 2 x 512-spp physical camera reference is imprecise on BMW27 (half-vs-half 0.57-1.56 at 4x4).
- **conflicts**: Hard-coded LabServer69 home layout.
- **effort_risk**: Low as a reference. Medium to relocate off LabServer69.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: This is the qualified physical reference and native fidelity bound for Smooth NoGlass. It is needed to separate native approximation from generator error in any rendered Stage F check. It is not a training component.

### C11 Qualified independent evaluation predictor ladder (2 x 4,096 Balance MIS) and dataset127a validation items

- **worklog**: WL127A phase A
- **paths_entry_points**: experiments/ecro_mis127a/ladder127a.py: chunk_seed(kind, panel, half, chunk) at :29, chunk_path() at :38, pool_chunks(records) at :51 (accepted-count-weighted), half_records(root, prior, kind, panel, half, tier) at :74, stats() at :83, run(root, prior, kind, workers) at :154. dataset127a.materialize(root, prior, kind, full, arms, workers) at :25. Decision file: results/mis127a/qualification127a.json (local).
- **revision**: 3cd682c5 (protocol127a.json frozen; phase-A result 70db7d43)
- **responsibility**: Validation targets with two independent halves (f2 / fhF and f2b / fhFb) at the qualified tier, times the frozen brightness scale. Validation panels 12-15 are the only independent directions; probe validation items are brightness-scaled copies.
- **state_io**: Chunks are on vislab70 and LabServer69 at ~/rest_mis127a/results/{bmw,lr3}/ladder/panel{PP}_h{H}_c{C}.npz; chunk 0 is ~/rest_mis127/results/{kind}/pilot_panel{PP}/reference_{h}.npz or {kind}/banks/validation_{PP}_{h}.npz. Validation items: ~/rest_mis127a/results/{bmw,lr3}/probe/validation/val/g000-g003.npz (s, f2, fhF, f2b, fhFb [4, N, 64, 3], emitters, K_star).
- **conventions**: Statistic is split-half Sigma|A-B| / Sigma|B|, cap 0.35. Chunks from different GPUs are pooled as they are.
- **checkpoints**: Not a model. Chunk and validation files are on servers only (paths above). Ladder statistics are local at results/mis127a/{bmw,lr3}/ladder.json; the authentication record is results/mis127a/authentication.json.
- **qualification_scope**: BMW27 whole at 4,096: 0.303 / 0.210 on pilot panels and 0.208-0.293 on validation panels (PREDICTOR_ and VALIDATION_QUALIFIED). Single qualified on all panels. LR3 qualified at 512 (0.059-0.074). Half-difference level of the validation target: BMW27 0.119, LR3 0.033.
- **known_failures**: BMW27 Global is above the cap on panels 0, 5, 12, 13 (0.35-0.45, unresolved). It scales as x0.48-0.54 from 512 to 4,096 against x0.354 for N^-1/2. A 4,096 half costs about 2,000 s of summed chunk time.
- **conflicts**: Slot-indexed on the WL127 fixture partition (19,951 x 64).
- **effort_risk**: Low if the layout is kept; regeneration costs about 6 h host-bound.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the only qualified BMW27 validation target. Stage F can reuse it unchanged if the readout produces the same slot table. Otherwise it needs a projection adapter.

### C12 OWN-scale diagnostics (pilot127.gamma, own127a strata) and independent evaluator eval118d

- **worklog**: WL118D (eval118d), WL127 (gamma), WL127A (strata)
- **paths_entry_points**: experiments/ecro_mis127/pilot127.py gamma(predictor, target) at :83: common and component gamma*, unit_vs_zero = loss(1)/loss(0), independent-denominator variant. experiments/ecro_mis127a/own127a.py: weights() at :24, strata(p, t, p0, p1, nb) at :31, run(root, prior, kind) at :84. experiments/ecro_learn118d/eval118d.py: load_model(ck, rows) at :34 (needs meta.json beside the checkpoint), evaluate(model, meta, gs, gin, set_dir) at :55, CLI 'python eval118d.py <set_dir> <out_json> TAG=CKPT'.
- **revision**: pilot127 6e0ad0be; own127a 3cd682c5; eval118d 5e5147ef
- **responsibility**: eval118d reports, per component (whole, single, global): rel_l1, floor = sum|h0-h1|/2/sum t, progress_thr = (1+floor)/2, pred_over_target, nc_rel_rmse (noise-corrected numerator and denominator), noise and raw rel RMSE. Classes are selected on half 0 and scored on half 1: concentrated top 1%, low_positive, plus zero_cells_pred_energy_share. Predictions are divided by meta k.
- **state_io**: Input: a validation set directory (geometry.npz plus val/g*.npz with two halves) and a checkpoint. Output: independent.json.
- **checkpoints**: Code only. Outputs are local at results/mis127a/{bmw,lr3}/own.json and results/mis127a/phaseB/*/probe/runs/*/independent.json.
- **known_failures**: eval118d depends on train118c / model86 (TR.factors, M.ECRO).
- **effort_risk**: Low for gamma and strata (pure numpy on tables). Medium for eval118d with a non-model86 generator.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: These are generator-agnostic metrics, except the loader. They provide the reference levels against which a Stage F probe would be read: zero output 1.000, BMW27 average field 1.446 / 1.474, LR3 0.230.

### C13 WL127A phase-B matched native control (datasets, runs, checkpoints, gate)

- **worklog**: WL127A (FULL_TRAINING_INELIGIBLE, close-out deaffcfc)
- **paths_entry_points**: LabServer69 ~/rest_mis127a/results/{bmw,lr3}/probe/{nee,mis}/{train,val,geometry.npz}, runs at .../probe/runs/{nee,mis}_{10202,10203}, banks at ~/rest_mis127a/results/{kind}/banks, training_gate.json, decision.json. Local copy without checkpoints or data: results/mis127a/phaseB (steps.jsonl, result.json, meta.json, independent.json, logs, training_gate.json). Phase A is also on vislab70 ~/rest_mis127a/results. Reviewer package: evaluation/127A.
- **revision**: WL127 freeze 6e0ad0be (FREEZE_6e0ad0be.sha256, local copy results/mis127/FREEZE_6e0ad0be.sha256); WL127A freeze 3cd682c5; Amendment 1 b442dbeb; close-out deaffcfc
- **responsibility**: Matched A0 (NEE) / A1 (MIS) native training probes on Smooth NoGlass BMW27 plus panels and on LR3. 12 train items x 4 lights x 64 proposals; 4 validation items from the qualified predictor; 3,000-step cap; validation and checkpoints every 500 steps; dead stop 1,000.
- **state_io**: Dataset hashes (sha256 of the sorted per-file sha256 list, train+val): BMW27 NEE c6096554..., MIS 0a7fe98d...; LR3 NEE b556ba56..., MIS fb6f4b1d...; geometry BMW27 95e9b74e..., LR3 f96c0106.... Probe dataset 2.6 GB per arm (BMW27), 1.1 GB (LR3). Results directory 14 GB.
- **checkpoints**: On LabServer69 only (see C2 for the model.pt hashes). The local results/mis127a contains 0 .pt files.
- **qualification_scope**: Matched within arms: equal init_sha256, item order, items, scales and validation. Phase B all ran on the LabServer69 host 3090 (torch 2.3.1, driver 550.54), contended with TransGI and the other scene's trainer.
- **known_failures**: BMW27: all 4 runs dead (STOP_DEAD_1000 at 1,077-1,079), validation 1.000. LR3: learns, 1 of 2 seeds per arm fails the progress clause. Timings are contended (BMW27 558 s for about 1,077 steps when alone).
- **conflicts**: Valid as a control only for an identical data / validation / seed / horizon / dead-stop configuration on the same machine class. BMW27 training is not bitwise across machines.
- **effort_risk**: Zero re-run cost if Stage F matches the configuration. Risk: any change of fixture, partition, items, horizon, validation or machine breaks the match.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: This is existing, frozen, matched native-control evidence on the accepted benchmark. A Stage F probe can cite it instead of re-running the native arm when it uses the same datasets, validation halves, seeds 10202/10203, 3,000-step / 24k-horizon schedule, dead stop and LabServer69 3090.

### C14 WL118C / WL118D training evidence on original-with-glass BMW27 (point lights)

- **worklog**: WL118C (Stage A attribution, Stage C gate), WL118D (A1 target reliability, A2 oracle fidelity, A3 learnability)
- **paths_entry_points**: experiments/ecro_stab118c/ (chain_a118c.sh, chain_cd118c.sh, gate118c.py, verdict118c.py), experiments/ecro_learn118d/ (chain_a118d.sh, a1stat118d.py, a2stat118d.py, decide118d.py). LabServer69 ~/rest_stab118c/results/{stageA,stageCD} and ~/rest_learn118d/results/stageA, with checkpoints, kept. Local copies without checkpoints: results/ecro_stab118c (872 MB), results/ecro_learn118d (903 MB).
- **revision**: ecro_stab118c 461d0b01; ecro_learn118d 7a352139
- **responsibility**: Attribution of the OWN collapse. The scale_free arm is the only one that avoids it. Target-noise measurement: variance proportional to 1/s, persistent concentrated transport N3. Representation-limited oracle (R2): 16x16 systematic 0.62, bias -17.1% +/- 2.5%.
- **state_io**: Inputs: the original BMW27 dataset (C8, N=20,911; ~/rest_stab118c/bmw/primary/data) and WL118D HP/EVAL targets (~/rest_learn118d/results/stageA/gen/{hp,eval}_bmw), plus the LR3 data at ~/rest_wl114b/data_lr3/data. Outputs: train118c run directories, eval JSONs, rule files (a12_rules.json, a3_rules.json, GATE_C).
- **checkpoints**: WL118C BASE_bmw_s{10202,10203,10208} model sha dada68ff..., 9e6efce2..., a34b770d...; CAND (PRD) d4d80435..., e72bbe90..., f33f7019...; LR3 BASE f1e4a38f..., e4662c24..., f3403e15.... WL118D runs: 16 checkpoints (sha in results/ecro_learn118d/stageA/runs/*/result.json), e.g. bmw_own_hp_s10202 73717a0a....
- **qualification_scope**: Original BMW27 with glass, N=20,911, point lights, pt114a semantics.
- **known_failures**: Every BMW27 OWN run collapses; PRD stays on scale but does not learn. A3x was not triggered, so the full 24,000-step horizon is untested.
- **conflicts**: Different scene variant and emitter type from C1/C13. Comparisons are descriptive only.
- **effort_risk**: n/a
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: This is historical mechanism evidence. It is not a matched control for Smooth NoGlass.

#### Interface facts

STATE FLOW (native ECRO on BMW27, as used in WL118C through WL127A)
- Scene and fixture: scene127.prepare(root, 'bmw') builds root/bmw/scene.xml and scene.json.
- Geometry: dataset127.geometry(lr, path) writes geometry.npz with pc, pn, pt [N,3] f64; parea [N]; pmat, pobj, pside [N] i64; hit int16 [N*512] (-1 = miss or back face); dbin uint8 [N*512]; rows [N,69] f32.
- Training loader: train102.geostate(root) returns (M.GeoState, rows tensor). input_state(gs) returns gs unchanged when WL102_AREA_FLOOR is unset; train118c pops that variable at :48.
- Generator: model = M.ECRO(); model.mat_states = rows.
- Per step:
  - f = factors(model, gin, 'base') gives c [N,64,3,16], a [N,64,3,16], Q [N,3,24,16], P [N,3,16,24].
  - s, t2, th = LazyItem(path).tensors(), each [4, N, 64, 3] float32. If f2b exists, t2 = mean(f2, f2b) and th = mean(fhF, fhFb) (train118c.py:62-75).
  - a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False).
  - losses, den = own_losses(a, b, t2, th, 0.5); loss = sum(losses).
  - Adam step, then clip_grad_norm_ at 10.
  - pt = sum(a+b) / sum(t2+th) on the training item; dead = pt < 0.05.

apply() math (model86.py:109-127)
- u = einsum('nmcr,lnmc->lncr', c, s).
- Single: Bq = a·u, gathered at (hit*64 + dbin) over the K = 512 state rays, weighted by rw = cos dOmega / kappa; E1 [L,N,64,3]; y += c·E1.
- Global: wq = einsum('ncpr,lncr,n->lcp', Q, u, area); y += P·wq.
- Output: a·y gives [L,N,64,3] outgoing radiance per outgoing bin.
- form_factors builds a dense N×N matrix (BMW27 N = 19,951 or 20,911, so 1.6–1.7 GB fp32).

Target semantics (probe contract, WL118J / area127)
- Slot = patch*64 + bin.
- Probe ray from patch_point and dir_in_bin, offset 2e-3; accepted only if the hit is within 1e-3 of the origin and wi.z > 1e-6.
- Event 1 owns nothing.
- f2 = direct light at vertex 2 (Single Flight); fhF = vertices 3..96 (Global).
- Values are conditional means over accepted samples, with counts stored.
- Camera mapping:
  - frame9 renders camera events 1–2 by explicit NEE (LOW) and reads the table at the event-2 vertex for HIGH (camera events 3–96).
  - Probe events 2..95 map to camera events 3..96.

Source s
- s[l,n,m,c] = average over 16 source points and S draws of the cos-weighted emitter radiance falling in incident bin m.
- Area lights: area127.source with S = 128. Point lights: gen114a.
- Item s is multiplied by the white scale. ECRO is linear in s, so brightness-scaled items are exact.

Item formats
- dataset127 / dataset127a, uncompressed npz:
  - train: s, f2, fhF [4,N,64,3] f32; counts [4,N,64] i64; emitters (JSON str); K_star = 96.
  - val: adds f2b, fhFb.
  - Validation directory layout: <set>/geometry.npz plus <set>/val/g###.npz.
- gen114a / WL118B items also carry fh (a shallower depth) and lights (str); train118c reads fhF.

Checkpoints
- train118c: ckpt_XXXXX.pt is a dict {model (state_dict), opt, rng (numpy bit_generator.state), order (remaining permutation list), step, k, arm, seed}.
- train_resume127 adds dead_run and vhist.
- model.pt is a bare state_dict.
- meta.json holds: scene, data, seed, items, item_files, k, kunit, arm, loss_arm, steps, horizon = 24000, gfloor = 0.5, params = 735664, init_sha256, N, torch, gpu, stab118c_sha256, train118c_sha256.
- eval118d.load_model requires meta.json next to the checkpoint or run directory.

Exact signatures
- loss114c.own_losses(a, b, t2, th, gfloor) -> ([L_whole, L_single, L_global], den[L,N,1,3]).
- stab118c.prd_losses(a, b, t2, th, g=0.5).
- train118c.scale_stats(a, b, t2, th, den) -> {gamma_star, alpha_star, beta_star, dL_dlog_single, dL_dlog_global}.
- train118c.lr_at(step): step < 500 gives 1e-3*(step+1)/500; otherwise 1e-5 + 0.5*(1e-3 - 1e-5)*(1 + cos(pi*(step - 500)/23500)).
- area127.targets(lr, emitter, spp, seed, arm in {'nee','mis','bsdf'}, slots=None, batch=4) -> {f2, fhF [S,3] f32, counts [S] i64, maximum [S] f32, strategy_rgb [2], closure}.
- area127.source(lr, emitter, samples, seed, points=None, batch=16) -> [N,64,3] f32.
- pilot127.gamma(predictor=(f2,fhF), target=(f2,fhF)) -> {own: {common_gamma, component_gamma[3], unit_vs_zero, energy_share}, independent_denominator: {...}}.
- ladder127a.pool_chunks(list of bank dicts) -> {counts, maximum, f2, fhF} (float64; accepted-count weighted).
- experiment127.gate(root) -> {passed, lr3_nonreg, lr3_nonreg_per_seed, results[scene][arm][seed]{passed, checks{completed, independent_error, scale, progress, objective_progress}, metrics, run, average_field_l1, training_block_losses}}.
- eval118d CLI: `python eval118d.py SET_DIR OUT_JSON TAG=CKPT ...`.

Seed namespaces (all frozen; avoid them in Stage F)
- Training: 10202 / 10203 (WL118C also 10208).
- WL127 physical check: 1277100000 + 100·estimator + replica + 10000·lr3.
- Pilot banks: 1278000000 + 100000·lr3 + 1000·panel + r; references at +100 + r.
- Dataset banks: 1280000000 + 1000000·lr3 + item·10 + j. Validation banks: +800000 + 10·panel + half.
- Sources: 1279250000 + panel.
- Ladder chunks: 1274000000 + 100000·lr3 + 1000·panel + 100·half + chunk.
- Visualisation: 1297700000 + ...
- Development: frozen + 700,000,000.
- WL118K-S: tables 1973000000 + replica; references 1971000000 + 10000·view + 100·replica + tier; readout 1974000000 + 10000·view + replica.
- Split configurations: default_rng(12790200 + start + 1000·lr3).
- PCG32: initstate = seed*1000003 + launch, initseq = 0. Lanes are correlated (WL112), so uncertainty must come from replicas.

Runtime and environment
- LabServer69: python ~/NeuralShaderDemo/external/8dna26/.venv/bin/python (torch 2.3.1+cu121); Mitsuba 3.8.0 / Dr.Jit 1.3.1 via RT117_MI_DIR=~/rest_dyn101/external/mi_3.8.0; LD_LIBRARY_PATH ~/toolchains/xb69_gcc11/lib; OMP_NUM_THREADS = 4.
- vislab70: needs the run70a.sh container (glibc ≥ 2.27).
- Local PC: env117 defaults to external/mi39_dyn101 (Mitsuba 3.9.1 / Dr.Jit 1.5.0).
- No code asserts on a '5080' device name. train118c records torch.cuda.get_device_name(0) in meta.
- chain70a.sh exits 4 for phases B/C when GPU memory is below 20,000 MiB.
- experiment127 uses fcntl, so it runs on POSIX only.
- Scripts are deployed by LF git archive. Hash checks are against LF blobs; the local Windows checkout is CRLF (core.autocrlf = true), so local sha256 of some .py files differ, e.g. train118c local b98eb961 vs blob 3dcbbadd.

Probe quantities and reference levels a Stage F probe can reuse
- Initial scale at k = 1:
  - BMW27 Smooth NoGlass + panels: p/t 80–87× at step 1; single 14×, global 245–372×; gamma* 3–4e-4; grad norm 1.7–3.3e4.
  - Original BMW27 with point lights: 60–157×.
  - LR3: 0.65–0.81×.
- Collapse window: warm-up steps 60–110 (WL118B/C); WL127A crossing at steps 74–77.
- LR3 transient dip below 0.05 at steps 70–81, minimum 0.027–0.054, then recovery.
- Validation reference levels:
  - Zero output: 1.000 per component.
  - BMW27 average-field baseline: 1.446 (A0) / 1.474 (A1). LR3: 0.230.
  - Validation half-difference: BMW27 0.119, LR3 0.033.
- Cost on the LabServer69 3090, uncontended:
  - BMW27: 0.53 s/step, 12,826 MiB peak allocated.
  - LR3: 0.22 s/step, 4,501 MiB.
  - Probe dataset build (both arms): BMW27 12.6 min, LR3 5.2 min.
  - Contended BMW27 is 0.65–1.10 s/step.

Matched native-control evidence that exists
- WL127A phase B (C13): Smooth NoGlass BMW27 + 20 panels and LR3; A0 / A1; seeds 10202 / 10203; 3,000-step probe with the 24k-horizon cosine; STOP_DEAD_1000; validation from the qualified predictor; LabServer69 3090.
- Not matched to Smooth NoGlass: WL118C Stage A/C and WL118D A3, which use original BMW27 with glass and point lights.
- No native BMW27 run has ever passed step about 1,081, and no 24,000-step run exists.
- After 2026-12-13 no further BMW27 training was run. WL129, WL129A and WL131 use BMW27 smooth NoGlass geometry only for carrier and relation tests. WL130 / WL130A keep BMW27 Glass downstream and not authorised.


#### Open questions (audit)

- What generator, objective, carrier and table layout does the WL132 unified framework use in Stage F? WL127A's datasets, qualified validation halves and native control (C11, C13) are reusable only if the readout produces the same slot table: B0 partition, 19,951 patches x 64 bins, f2 / fhF split. No WL132 protocol or plan exists in the repo at HEAD e6ede631 to settle this.
- Will Stage F run on the LabServer69 RTX 3090 with torch 2.3.1? BMW27 training and banks are not bitwise across machines, so reusing WL127A as the native control without re-running requires the same machine class. All WL127A timings are contended and are not cost evidence.
- The collapse mechanism is not reconciled. WL118C attributes it to OWN weighting times heavy-tailed target noise (conditional; one decisive scale_free seed). WL127A describes it as the initial scale mismatch (80-87x) times OWN / optimizer dynamics, with initialisation, scale unit and warm-up untested. Which reading a Stage F probe should control for is open.
- BMW27 Global component: the qualified predictor is above the 0.35 cap on 4 of 6 panels (0, 5, 12, 13). Is any Stage F Global-specific claim on BMW27 therefore unsupported by a qualified validation target?
- The full 24,000-step horizon on BMW27 has never been run: WL118D A3x was not triggered, and every native OWN run stopped dead at about 1,080. PRD's failure to learn within 3,000 steps (noise vs capacity vs horizon) is unseparated.
- Do the WL127A checkpoints and datasets on LabServer69 (~/rest_mis127a/results, 14 GB) and the vislab70 phase-A copy remain retained and hash-intact? The worklog and memory say 'kept', but the files were not re-verified in this read-only audit. Locally only JSON summaries exist.
- Does the WL127 objective_progress clause need closing? It passes trivially for a dead model. WL118D's A3x ranking also lets a dead arm outrank a live one. Both are known gate loopholes for any reused probe protocol.
- The native oracle HIGH residual on Smooth NoGlass (16x16 rel L1 0.19-0.31, bias -5 to -17%) bounds any rendered learned-fidelity claim through the native frame9 readout. How should Stage F separate it from generator error? WL127's render127 split (oracle vs physical vs learned) exists, but the 2 x 512-spp physical camera reference is unqualified on BMW27 HIGH (half-vs-half 0.57-1.56 at 4x4).
- Should the original-with-glass datasets (local results/ecro_bmw118b/primary/data, 38 GB) be excluded from any physical claim? The WL128 inventory found that pt114a continues through Null / GlossyTransmission samples with non-physical exit refraction, contradicting WL118B's 'glass occludes' description.


## H2 functional transport (WL125 / WL125A / WL125B source representation, WL126, WL126B, WL126C, WL126D; experiments/ecro_ibft125, ecro_fc125a, ecro_fs125b, ecro_dft126, ecro_dft126b, ecro_dft126c, ecro_dft126d; docs/plans/H2_FUNCTIONAL_TRANSPORT_CONTRACT.md). Audit is read-only at HEAD e6ede631 on ecro_lr3_adapter. codex/wl125-ibft was merged into LR3 as 6b208c1c; WL126B/C code was committed in 3c95f881.


### C1. WL125 IBFT: implicit-boundary 16-domain functional communication (IBFT2 / IBFT4, plane-split hats)

- **worklog**: WL125 (docs/worklogs/125_WORKLOG_IMPLICIT_BOUNDARY_FUNCTIONAL_TRANSPORT.md); freeze 54d55752; closed 90d71b1b; merged into LR3 6b208c1c
- **paths_entry_points**: experiments/ecro_ibft125/{state125.py (boundary/plane fit), optics125.py (Snell/Fresnel CSR oracle; optics(), room_bank() L264-265), learn125.py (matched CAR1/CAR2 arms native/fixed/ibft2/ibft4), ecro125.py (capture() L47, reference_sender() L113), render125.py, run125.py}
- **revision**: experiments/ecro_ibft125 53a06cf3 (backend125.py / ecro125.py 54d55752)
- **responsibility**: Groups each 2x2 block of native angular bins into 16 coarse domains per patch. One fitted plane per domain splits it, using positive region/linear-hat flux moments b_j = ∫ L φ_j dμ, mass-lumped reconstruction Σ φ_j b_j / m_j. Learned c_j(G), a_j(G) rank-16 factors on top of the native CAR head.
- **state_io**: In: physical incident samples on native relation rays. State: per-domain plane (uint8 normal code into a fixed 16-vector dictionary + fp16 offset) and 2 or 4 positive coefficients per side. Out: sender coefficients, then receiver moments through original relation rays with both endpoint stencils, then y_single + native Q/P y_global, then the CAR HIGH readout.
- **conventions**: Flux moments under the cosine-weighted measure; mass-lumped (approximate Gram inverse); 16 domains instead of 64 bins, which violates the owner's 64-address contract (stated in H2 contract §3).
- **training**: Learned rank-16 c and a (19,552 parameters per arm), 4,096 steps. Joint loss on physical Bq at relation hits + projected receiver moments + inherited Event-3 targets. Frozen CAR1/CAR2 anchors.
- **params**: Learnable: residual generator for a and c. Frozen: native CAR checkpoints and the Q/P global branch.
- **geometry_needs**: WL86/WL115 patch lattice, registered relation rays, free-space endpoints; plane fit from geometry features only.
- **runtime_deps**: backend125.configure (asserts '5080'); Torch 2.8.0+cu128; Mitsuba 3.5.1 / Dr.Jit 0.4.6; asset root defaults to C:\Projects\ReST-GI (IBFT125_ASSETS).
- **checkpoints**: results/ibft125/primary/learn/{1,2}/{native,fixed,ibft2,ibft4}.pt (81,213–81,225 B each) plus optimization_sensitivity/learn/2/*.pt. All 8 primary hashes match evaluation/125/provenance.json (verified locally). results/ibft125 is 4.6 GB.
- **qualification_scope**: Synthetic affine/occluder fields; sphere/lens optics S/LZ/O (component); WL86 sharp panel E2; SSS N5-family renders (10 views x 2 seeds).
- **known_failures**: Replacement NOT SUPPORTED. 0/20 complete SSS gates. IBFT2 exceeds the R1L margin in 18/20 view-seed pairs, IBFT4 in 14/20. Optical component errors are far above the 0.05 screen. IBFT4 expands adjacency/state; the 5.2% state saving is versus matched CSR only. Selective edit locality was not shown.
- **conflicts**: 16-domain addressing conflicts with the preserved 64-bin / 8-ray address contract and with every local441 candidate.
- **effort_risk**: High effort, high risk, and no supported benefit.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Its address contract is not supported. The negative evidence is preserved in the worklog.

### C2. WL125A B4/B7 resolution-preserving block response (sender kernel over the logical 64x64 matrix)

- **worklog**: WL125A (docs/worklogs/125A_...md); freeze c6899e1f / 8202dcb9; close 91140ee3
- **paths_entry_points**: experiments/ecro_fc125a/block125a.py (Parameters L30, dictionary L40, basis L59, apply_training L110, native_matrix L134); gpu125a.cu/gpu125a.py (CUDA kernel); train125a.py (Head, native(a,c,s)); render125a.py (Senders L39, communicate L34)
- **revision**: experiments/ecro_fc125a 91140ee3; block125a.py c6899e1f
- **responsibility**: Positive 4x4-block functions over the native 64x64 local response (B7 = quadratic(out) x linear(in) Bernstein basis + one localized cap/indicator from a 23-template bank, selector shared across RGB). Replaces Bq = a(cᵀs).
- **state_io**: In: native scalar s[patch,64,RGB]. Out: Bq[patch,64,RGB] at the original addresses. Then native C_G (8 rays), E1, the original receiver cᵀ, and CAR.
- **conventions**: Native 64 equal-solid-angle bins (4 cosine rings x 16 azimuth), permuted into 2x2 neighbour groups. Local coordinates in {0, 1/4, 3/4, 1}. FP32 coefficients and 1-byte selectors. B7 is 21,760 B/patch; native rank-16 is 24,576 B.
- **training**: Geometry-conditioned generator from frozen ECRO geometry tokens (Gen117), softplus coefficients, argmax selector with straight-through softmax. Targets: ER tangent-space physical scattering; SSS sampled first-event actions on native rays.
- **params**: Learnable: block-coefficient generator. Frozen: CAR/ER checkpoints, receiver c, global branch.
- **geometry_needs**: Native WL86 patch frames, bin directions, frozen geometry tokens.
- **runtime_deps**: backend125 '5080' assert via block125a import chain; custom CUDA extension gpu125a.cu; cu128.
- **checkpoints**: results/fc125a/primary/training/{er,sss}/{1,2}/{B4,B7,rank16,smooth7}.pt (B7 39,525 B; rank16 835,179 B). All 16 hashes match evaluation/125A/verified_provenance.json (verified locally).
- **qualification_scope**: Planar ER materials 0–5, SSS N5/N7 actions, SSS cameras (10 views x 2 seeds), E2 T0/T1 at 256²/1,024 spp.
- **known_failures**: Compression criterion fails (one-hot 10–14% vs rank-14 1.2–1.5%). Near HIGH is worse than historical CAR; 20/20 WL115 gate failures. Any 64-scalar input carries an information floor (same-bin witness 33.5% / 25.7%). Gains vanish in the complete frame lifecycle.
- **conflicts**: Consumes scalar s, so it cannot carry the within-bin information that the WL126D FF chain needs. It overlaps the native rank-16 M = A Cᵀ ownership.
- **effort_risk**: Medium effort (CUDA extension, token generator); low expected benefit outside the E2 reflection ROI.
- **disposition**: DEFER
- **disposition_reason**: Only a scoped E2 sender-only reflection benefit was shown, and it sits within a 13–15% reference split. The source information it consumes is scalar. It is not an H2 functional state.

### C3. WL125B functional source encoding alpha (positive 7x7x3x3 hat moments of visible point-light atoms)

- **worklog**: WL125B (docs/worklogs/125B_...md); freeze d7531aa7 (source), dad43015 (fused contraction); reused unchanged by WL126D C0/C1/D/E and WL128/WL130
- **paths_entry_points**: experiments/ecro_fs125b/source125b.py: Source dataclass L20; acquire(ctx,cfg) L37; native_scalar(src,n) L68; features(uv,ablation) L73; encode(src,n) L89; SHAPE=(7,7,3,3), K=441 L13-14. experiments/ecro_dft126d/workload126d.py: encode_local(slot,uv,power,patches) L311; beam_atoms L281; light_atoms L305. Fused per-atom contraction: experiments/ecro_fs125b/model125b.py apply_atoms L44.
- **revision**: source125b.py d7531aa7; workload126d.py 966c4023
- **responsibility**: Source state s(z_i) = Σ_k alpha_k φ_k(z_i). Each visible emitter atom is integrated against tensor-product piecewise-linear hats over (patch u, patch v, within-bin cosine fraction, within-bin azimuth fraction). The hats form a partition of unity, so Σ_k alpha = native scalar s.
- **state_io**: In: ctx (WL86 / Ctx115), light cfg (PT.Lights: analytic point/spot lights only). Atoms: slot = pid*64+bin; uv = (a, b, cz−ring, ph−sector) clamped to [0,1]; power = vis·cosθ/d²/PSRC·rgb. Out: alpha [n,64,441,3] FP32 (hat index stride (63,9,3,1)) and s [n,64,3].
- **conventions**: Incident irradiance moments (positive, additive, linear RGB). Within-bin cosine is linear in cos (clamped z∈[0,1], so no below-horizon support). Spatial support is the 16 fixed native source points per patch, shared offsets ctx.u_src_np (ecro86 protocol source_points_per_patch=16), so 7x7 spatial hats are sampled by 16 points. The 441 split is 7x7 spatial x 3x3 angular. This is NOT the same split as the local441 outgoing/incident state (3x3 spatial x 7x7 angular). WL126D C1 input layout: alpha.reshape(P,64,49,9,3).permute(0,2,1,3,4).reshape(P*49, 64*9, 3).
- **training**: None (deterministic encoder).
- **params**: None.
- **geometry_needs**: ctx.patch_point, patch frame (t,b,n), bin_of, scene.ray_test for shadow visibility, u_src_np/UP source offsets.
- **runtime_deps**: Dr.Jit CUDA tensor interop (x.torch()); backend125 '5080' assert reached through block125a; Mitsuba 3.5.1 / Dr.Jit 0.4.6 (Mitsuba 3.8 needs env117 shims, as WL131 env131 does).
- **checkpoints**: None. 1,270-patch beta materialized = 430,133,760 B; the fused path stores 751,840 B of atoms (WL125B). WL126D cohort alpha: 3.39 MB (E2) / 10.8 MB (N5).
- **qualification_scope**: Equal-bin witness (bin 35) on ER materials 0–2; six controlled transfer probes; scalar projection exact to 3.4e-8; SSS / E2 cohorts in WL126D C0/C1.
- **known_failures**: Sharp dielectric footprint is not representable (projected operator 94–158% L1). WL128 V6: the 7x3 H2 source state is inadequate on every G_C fixture (bias_3.125 0.15–0.87). WL130 replaced it with atoms on dielectric ports. A smooth density reconstructed from alpha leaks across shadows (runtime never reconstructs it). Real-scene families give no linear-witness gain over scalar (WL126D C0).
- **conflicts**: WL130 medium-aware state: dielectric ports need atoms, not moments. Only point/spot-light acquisition exists, so area/environment emitters and multi-bounce incident fields (the global tail) are not encoded.
- **effort_risk**: Low–medium for opaque point lights (needs a ctx adapter for B1-Q/B1-QP addressing). High risk if it must serve dielectric or non-point emitters.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the source input of the only conditionally supported learned chain (WL126D). It is linear, exact-scalar-consistent and cheap. It must be restricted to opaque ports with point lights, and it needs an addressing adapter off the WL86 grid.

### C4. WL125B learned ring-shared SourceGain + B7 sender/receiver consuming scalar E1 (+ FSR9 combination)

- **worklog**: WL125B primary A–H and modular ablation (1ecd9956 / 5ffbc685 / e449d061)
- **paths_entry_points**: experiments/ecro_fs125b/model125b.py (SourceGain L23, contract_head L67, learned_receiver L79, load_trained L83); learn125b.py; modules125b.py; refit125b.py; camera_ablation125b.py
- **revision**: experiments/ecro_fs125b e449d061
- **responsibility**: Positive rank-one gains over the four source-hat axes, per (bin, outgoing ring). A B7 sender produces scalar Bq. A learned B7 receiver consumes native scalar E1.
- **state_io**: alpha (C3) → 4 ring-weighted scalar sources → Bq[patch,64,RGB] → native C_G → scalar E1 → learned receiver → CAR or FSR9 Event-3 + native global → HIGH.
- **conventions**: Scalar Bq/E1 at native addresses. A ring-shared fixed azimuth profile per input bin.
- **training**: 240–800 steps on physical Bq / E1 / Event-3 targets; 12 train / 4 held configurations; two seeds.
- **params**: Learnable: SourceGain, B7 receiver, direction calibration. Frozen: WL125A heads, CAR/FSR9, global.
- **geometry_needs**: Native WL86/WL115 lattice; Gen117 tokens.
- **runtime_deps**: Same stack as C2/C3. LR3 transfer used Mitsuba 3.9.1 / Dr.Jit 1.5.0.
- **checkpoints**: results/fs125b/primary/training/{er,sss}/{1,2}/model.pt (113,537 B); hashes match evaluation/125B/provenance.json (verified). Ablation tx_*/rx_*.pt (38 files) under results/fs125b/ablation/training.
- **qualification_scope**: SSS 10 views x 2 seeds, E2 T0/T1, no-refit LR3 room proxy.
- **known_failures**: The learned receiver worsens near/opaque HIGH (N5 Event-3 2.95→4.88%). The ring-shared rank-one restriction cannot express the ER change (change cosine −0.069 to 0.034; rank-one floors 16–33%). No FSR9 near-contact benefit. Extra 13–15 ms on source update.
- **conflicts**: Collapses within-bin structure at scalar Bq/E1 (58.59% / 28.18% stress-ray scalar-mean mismatch). Conflicts with the H2 contract §4.1, which disfavours ring-shared modulation.
- **effort_risk**: No benefit.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: The mechanism-level limit is measured. Only the source encoder (C3) and the fused atom contraction idea are retained.

### C5. WL126 Stage A outgoing port A4_local441 (bin-local 3x3 spatial x 7x7 angular positive hats per native bin)

- **worklog**: WL126 Stage A (freeze 0acdf099, admitted A4_local441); used as frozen physical outgoing in WL126D B'' and as the learned-sender output space in WL126D C1/D/E; WL128 compatibility test
- **paths_entry_points**: experiments/ecro_dft126/ports126.py: Basis L19, BASES L40 ('A4_local441' = Basis('local',xy=3,angle=7)), local_stencil(q,bn,basis) L94, stencil L81, dense L109, evaluate(q,bn,co,basis) L125, positive_fit L154, fit L180. measure126.py / physical126.py (acquisition: rows L56, sampling L71, pinned L128, collect L152).
- **revision**: ports126.py 0acdf099; physical126.py 0acdf099
- **responsibility**: Outgoing radiance field Bq(z_o) on the native patch support at the original 64 addresses: L_out(u,v,ω) = Σ multilinear hat(u,v,zz,pp) · coef.
- **state_io**: Coefficients [64, 441, 3] per patch (FP32: 112,896 B per patch per channel, 338,688 B per RGB patch = 441x native 768 B). evaluate() reads radiance at the exact sender endpoint q = (u, v, z = cos in the sender patch frame, p = azimuth fraction) and sender bin bn.
- **conventions**: z is the TRUE patch-frame cosine, unclamped. Ring-0 mapping: z<0 → (z+1)/2, z≥0 → 0.5+2z (true-front rays below the parent horizon on spheres get separate support). Other rings: zz = 4z−r, pp = 16p−sector. Hat index = (u_i*3+v_i)*49 + zz_i*7 + pp_i. Linear RGB radiance at nodes. WL126 Stage A fitted it with the nonlinear projected-gradient positive oracle (positive_fit, 48 steps, anchored to the bin mean).
- **training**: Stage A: physical positive fit (oracle, not learned). WL126D: produced by the learned sender (C10).
- **params**: None in itself.
- **geometry_needs**: Native parent patch (u,v) chart, patch frame, patch_bin; spheres need the ring-0 extension.
- **runtime_deps**: ports126 asserts (NB,KA)==(64,8) (L15). Imports configure from source125b → block125a → backend125 (5080 assert).
- **checkpoints**: Physical fits: results/dft126/primary/fits/{E2_T0,E2_T1,N5,N7}/A4_local441.npz (~5.08 MB each, local), plus A0..A3 npz. Physical banks: results/dft126/primary/physical/*.npz (45–57 MB). No reviewer hash was found for fits (evaluation/126/provenance.json lists no .pt; it hashes raw artifacts).
- **qualification_scope**: N5/N7 SSS pinned/held sender queries and E2 T0/T1 panel; 15–19 selected patches per fixture.
- **known_failures**: SSS fidelity is worse than the smaller A4_local81 arm (10.05 vs 6.35% N5 pinned). Synthetic shifted sharp 25.5% and discontinuous shadow 80.4%. Dielectric footprint quotient 91–155%. 10.7% of hats are never observed (ring-0 z range). Uniform 1,270-patch allocation ≈ 410 MiB.
- **conflicts**: Bound to WL86 / Ctx115 patch charts (patch_point / subcoord / patch_bin). B1-Q / B1-QP piece addressing (WL129A / WL131 A1) needs an equivalent (u,v) chart and frame. WL130 dielectric ports use atoms instead.
- **effort_risk**: Medium (chart adapter, memory). Risk: state explosion at scene scale.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the only admitted outgoing port and the output state of the WL126D chain. It needs a chart/frame adapter and a memory plan. Adopt as a state format only, conditional on the coupling track.

### C6. Patch-wide SH / spatial x SH ports and compact incident bases (A1_SH7, A2_spatial8, A3_xy2_SH3, A3_xy3_SH5; incident16 = 2x2 x SH1; WL126B incident256 = 4x4 x SH3; 324 = 3x3 x SH5)

- **worklog**: WL126 Stage A/B; WL126B (owner-authorized 256 candidate); WL126C P3 (actually 324); WL126D B'' re-measurement
- **paths_entry_points**: ports126.harmonic L56 (orthonormal real full-sphere Y_lm), solve L140 (normalized Gram + ridge 5e-5); couple126.R = Basis('sh',degree=1,xy=2) L19, receiver_quadrature L134; physical126d R16/R256/R324 L33-35; incident126b.py, h2_126b.py
- **revision**: ports126.py 0acdf099; couple126.py 885fe417; ecro_dft126b 3c95f881
- **responsibility**: Patch-wide angular/spatial-angular expansions of outgoing/incident radiance (the H2 §4.1 SH candidate).
- **state_io**: Signed coefficients; expansion via a sampled cosine-weighted Gram.
- **conventions**: Full-sphere SH evaluated on true-front / cosine-weighted domains. The Gram is explicitly sampled (not assumed orthogonal).
- **training**: None (physical projections).
- **params**: None.
- **geometry_needs**: Patch chart and frame.
- **runtime_deps**: Same stack as C5.
- **checkpoints**: None.
- **qualification_scope**: N5/N7/E2 T0/T1 stress and opaque cohorts; synthetic fields.
- **known_failures**: Fail sharp ER (182–251% panel L1). 44–68% negative radiance mass. WL126D B'' directional actions 0.3–419 with negative fractions 0.07–0.27. incident16 loses pointwise structure (153–230%). incident256 regresses E2 and fails the directional gate. The SH arms are the best diffuse probes only (0.007–0.053).
- **conflicts**: They compete with P4L as the incident state; their negative reconstruction conflicts with the non-negativity contract.
- **effort_risk**: Not applicable.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Directional/positivity failures are qualified. They may be kept only as a diffuse-probe diagnostic.

### C7. P4L: linear bin-local local441 incident projection (receiver state e)

- **worklog**: Representation from WL126C (A4_local441 incident). Linearized and requalified in WL126D Stage B'' (freeze 6dafc442, A1 2ebee250: 53/53 PASS).
- **paths_entry_points**: experiments/ecro_dft126d/physical126d.py linear_local(q,b,y,w) L56. Runtime sparse form: learn126d.Group._coupling L316 (Pm, P1, seen, node_mass), Group.project(y,functional) L370; render126d.Coupling.__init__ L139, Coupling.project.
- **revision**: physical126d.py 2ebee250; learn126d.py 7a837d2d; render126d.py 735c6a2e
- **responsibility**: Incident state e_k = Σ w φ_k y / Σ w φ_k per receiver (bin, hat), with w = cosθ dω (mass-lumped normalized hat moments = hat-weighted mean incident radiance). Unseen hats (mass ≤ 1e-6·max) fall back to the cosine-weighted bin mean P1.
- **state_io**: In: incident radiance y at receiver bank hits [H,3]. Out: e [B, n_recv, 64*441, 3] (functional) or [B, n_recv, 64, 3] (P1 scalar). The node measure m_n (mean over receivers of the cosine-weighted hat mass, normalized by the total bin mass) travels with it as Group.node_mass.
- **conventions**: Radiance-valued dual coefficients (not expansion coefficients; no Gram solve). Measure: cos dω; w = q_z·2π/(64·per) per sample, divided by the number of banks. Linear in the source for fixed geometry; non-negative.
- **training**: None.
- **params**: None.
- **geometry_needs**: Receiver bank sample coordinates q, bins, and weights.
- **runtime_deps**: torch sparse CSR. CUDA spmm is not run-to-run deterministic (measured in WL130 opaque130.py docstring).
- **checkpoints**: None.
- **qualification_scope**: N5 (64 banks/half after A1), N7, E2_T0, E2_T1 stress and opaque cohorts; independent halves.
- **known_failures**: Pointwise field L1 0.66–1.20 (not reconstructed). Diffuse probes 0.044–0.069 are worse than SH. 10.7% of hats are unobserved.
- **conflicts**: Requires many samples per receiver bin. Native 8 rays per bin leave most hats unseen (D4 loss).
- **effort_risk**: Low code effort. Risk: needs dense or adequate relation quadrature.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the qualified linear incident interface for receiver actions. It depends on the coupling quadrature (open, WL131).

### C8. P4n: historical nonlinear positive local441 fit (WL126 / WL126C oracle)

- **worklog**: WL126 Stage A fits; WL126C Stage B' (audited in WL126D Stage 0)
- **paths_entry_points**: ports126.positive_fit L154, ports126.fit L180 (local branch); physical126d.nonlinear_local L76 (wraps incident126c.fit_local)
- **revision**: ports126.py 0acdf099; incident126c.py 3c95f881 (sha 55fb511f…)
- **responsibility**: Oracle capacity probe: per-bin positive projected-gradient fit (48 steps, Nesterov, clamp ≥ 0, anchored to the bin mean).
- **state_io**: Same shape as C5/C7.
- **conventions**: Nonlinear in the source because of the clamp. That violates H2 source linearity for a runtime state.
- **training**: None.
- **params**: None.
- **geometry_needs**: As C5.
- **runtime_deps**: As C5.
- **checkpoints**: None.
- **qualification_scope**: As C7.
- **known_failures**: Worse than P4L on receiver actions in 15/16 B'' cells. Underdetermined (441 coefficients from 128 samples per bin; 11.5% unobserved).
- **conflicts**: Must not be used as a runtime state.
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: A valid oracle capacity and pointwise diagnostic (best pointwise field L1). Not a linear runtime state.

### C9. Native-relation functional composition (evaluate outgoing at sender endpoint on the native 8 rays; WL126 B3 and WL126D D4) plus coverage attribution

- **worklog**: WL126 Stage B (STOP_NATIVE_COMPOSITION, 885fe417); coverage diagnostic coverage126.py (9f767a36); WL126B dev replay; WL126D D4 arms
- **paths_entry_points**: couple126.native(ctx,hit,patches,receiver,stageA) L50 (asserts ray weights == model86.ray_weights()); couple126.cohort L197, band_moments L156, pair_cover L169, rank_report L179; coverage126.py; render126d.native_banks L221 (u_state offsets, ww = q_z·2π/512) + Coupling(co,[nb],KA,lut)
- **revision**: couple126.py 885fe417; coverage126.py 9f767a36; render126d.py 735c6a2e
- **responsibility**: Free-space C_F on the unmodified native relation rays: sender evaluated at the actual hit endpoint and direction, then receiver moments.
- **state_io**: Hits: 196 (E2), 899 (N5), 1,085 (N7) per 16-receiver cohort, versus 182,665 / 435,571 / 531,483 dense.
- **conventions**: The native weight is cos dω with 2π/(64·8) per ray. Coverage keys are (receiver patch, receiver bin, sender patch).
- **training**: None. D4 reuses frozen C1 senders and receivers.
- **params**: None.
- **geometry_needs**: ctx.u_state_np offsets, state_rays.
- **runtime_deps**: As C5.
- **checkpoints**: None.
- **qualification_scope**: N5/N7/E2 T0/T1 (WL126); 7 rendered views (WL126D).
- **known_failures**: With exact physical outgoing (B1): N5 39.06%, E2 T1 77.03% (fail); N7 13.67% (pass); E2 T0 reference-limited. Coverage: omitted dense action 23.65% / 8.55% / 29.51% and within-key quadrature error 40.85% / 13.42% / 65.44% (N5/N7/E2 T1). WL126D D4: FF native 0.067–0.41 vs FF dense 0.007–0.10. N7 keeps a partial advantage (0.067 vs SS-native 0.16).
- **conflicts**: This is the binding limiter of H2. WL131 (in progress) substitutes candidate relation banks R0–R4 into the frozen WL126D consumer (experiments/ecro_gr131/h2sub131.py).
- **effort_risk**: Not applicable (measurement).
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: It is the native-coupling comparison arm that any production H2 must beat. Its loss is the central evidence of coupling dependence.

### C10. WL126D learned functional sender FF (separable S_r(x_o,x_i)·A_r(ω_i,ω_o), R=2, linear and non-negative in alpha)

- **worklog**: WL126D Stage C1 (freeze 7a837d2d; result 714ff9b7: PASS_LEARNED_H2_RECOVERY 23/23); Stage D/E (735c6a2e → 12c24f8c)
- **paths_entry_points**: experiments/ecro_dft126d/learn126d.py: ARMS L142; Sender(geo,arm,R=2) L154, Sender.kernels L184, Sender.forward L195; spatial_nodes L76; spatial_features L96; angular_features L106; source_angles L49; output_angles L62; train_sender L505; mlp L123; chunked L132 (activation checkpointing)
- **revision**: learn126d.py 7a837d2d
- **responsibility**: Functional source to outgoing response: b = Σ_r S_r ⊗ A_r applied to alpha. Includes cross-patch transport inside the cohort (needed for SSS: the source is all 32 sphere patches and the output is 8 stress patches).
- **state_io**: forward(x): x [B, n_is, n_ia, 3] → b [B, n_os, n_oa, 3]. Functional in: n_is = P_src·49 (7x7 spatial nodes), n_ia = 64·9. Functional out: n_os = P_out·9 (3x3), n_oa = 64·49. Then to_local441(b,P) L436 gives [B,P,64,441,3]. Scalar arm: n_is = P_src, n_ia = 64; n_os = P_out, n_oa = 64.
- **conventions**: S = softplus(MLP(7 features: local offset·10 in the output frame, dist·10, normal cosine, same-patch flag, log node mass)), shared across RGB. A = exp(MLP(11 features: ω_i, ω_o in the patch frame, mirror cosine, half-vector z, log in-bin mass, log(1−mirror cos+1e-3), log(1−h_z+1e-3))) per RGB. No material features, so one network per material cohort. Dense over all (output node, input node) pairs of the cohort.
- **training**: Modular: per-configuration relative squared error to physical sender-query values (E2: one-event ER via pt86 trace / er_beam; SSS: ecro125 reference_sender one-event, 2x128 draws) + family-balanced action loss of the coupled output read by the exact half-A test functionals of the SAME 16 receivers. Adam lr 2e-3, OneCycle, batch 8, 8,000 steps; seeds 1268101/1268102; groups E2P (BEAM+LIGHT), SYN, SYNL, FLOOR (BEAMD), N5, N7.
- **params**: Learnable: 18,440 per sender (rank 16: 38,658; rank 256: 225,858). Buffers (Fs, Fa) are regenerated from cohort geometry and not saved.
- **geometry_needs**: Cohort sender patches and source patches with world positions, normals and frames of node grids (ctx.patch_point). The cohort identity is fixed (E2 panel 10 patches [1088…1129]; SSS sender 8 sphere patches [1238…1266], source 32 sphere patches SBASE..N).
- **runtime_deps**: Torch 2.8.0+cu128. Dr.Jit for geometry. backend125 '5080' assert via ports126 import. Peak ≤ 3.43 GB per run.
- **checkpoints**: See C12.
- **qualification_scope**: C0-qualified BEAM/LIGHT/SSS_N5/SSS_N7 held configurations; 5 Stage D views + 2 edit views; dense coupling only.
- **known_failures**: It is the binding rendered residual (FF sender read by exact functionals ≈ composed error within 0.0005). SYNTH training collapsed to zero output in both arms (cause not isolated). Transfer to receivers outside the action loss is unmeasured. Cost ≈ 9–10 ms per cohort (contended), versus 0.6–0.9 ms SS and 1.1–1.5 ms rank. Quadratic in cohort size, so whole-scene application is not designed.
- **conflicts**: Overlaps the native rank-16 local response (it replaces only the cohort single flight). There is no dielectric/medium port (WL130 OpaqueK wraps it as an exterior-only response). It needs C3 input and the C7 / dense coupling.
- **effort_risk**: High: cohort-bound and dense, with per-material networks, no scene-scale decomposition, and an unmeasured transfer.
- **disposition**: DEFER
- **disposition_reason**: CONDITIONALLY SUPPORTED at component level under dense coupling only. Scene-scale form, coupling and transfer are unresolved.

### C11. WL126D learned functional receiver (terminal-only measure-weighted density readout)

- **worklog**: WL126D Stage C1/D/E
- **paths_entry_points**: learn126d.Receiver(functional, mass) L202, Receiver.weights L248, Receiver.forward(e, albedo) L252; train_receiver L545; render126d.rows_from_T L452 (only the diffuse probes enter rendering), BIL subcell matrix L434
- **revision**: learn126d.py 7a837d2d
- **responsibility**: T[r,j,c] = albedo[r,c] · Σ_n m_n g_j(node_n) e[r,n,c], j = 7 test functionals (4 bilinear diffuse probes albedo/π ∫ φ_s L cos dω + 3 synthetic Gaussian lobes shifted / narrow / correlated).
- **state_io**: In: P4L state e [B,n,28224,3] + albedo [n,3]. Out: T [B, n, 21] (84 B per receiver). No outgoing functional state is produced, so the receiver is TERMINAL ONLY (it cannot chain into a further flight). Rendering uses patch row = Σ of the 4 diffuse probes, or a 4x4 subcell via BIL.
- **conventions**: g = exp(MLP) over node features (3x3 spatial, 7x7 in-bin, ring, direction, Fourier features). g is SHARED by all receivers of a cohort: no receiver position or material input except albedo. The scalar receiver is a free per-bin log density [64,7]. The lobes are synthetic test kernels, not scene BRDFs.
- **training**: Full batch on projected physical half-A states of 256 configurations; family-balanced relative L1; lr 3e-3 (functional) / 1e-2 (scalar); 8,000 steps; seed 1268111.
- **params**: Learnable: 39,943 (functional), 448 (scalar).
- **geometry_needs**: node_mass from the cohort's dense bank (geometry only).
- **runtime_deps**: As C10.
- **checkpoints**: results/dft126d/stageC1/checkpoints/receiver_{E2_T0_stress,E2_T0_opaque,N5_stress,N7_stress}_{F,S}.pt (F ≈ 170–173 KB, S ≈ 10–13 KB). They store params plus info.digest; hashes are in results/dft126d/stageD/run_identity.json (verified, 0 mismatches).
- **qualification_scope**: Lambertian cohort receivers only.
- **known_failures**: Non-Lambertian readout is untested. For Lambert receivers the target diffuse probes are analytic in e (albedo/π ∫ φ_s e cos dω), so the learned part adds nothing over an exact readout. Physical incident → FF receiver 0.003–0.024, at oracle precision.
- **conflicts**: Terminal-only conflicts with multi-bounce H2 composition and with the native Q/P tail ownership (the tail stays native).
- **effort_risk**: Low to replace with an exact analytic readout. High to generalize to glossy and chainable receivers.
- **disposition**: DEFER
- **disposition_reason**: Supported only as a terminal Lambert readout, which an analytic P4L functional reproduces. A chainable, non-Lambertian receiver is unmeasured.

### C12. WL126D Stage C1 checkpoints as frozen cohort-scoped regression assets

- **worklog**: WL126D C1 (results/dft126d/stageC1, decision sha 383bf994…)
- **paths_entry_points**: results/dft126d/stageC1/checkpoints/{GROUP}__{ARM}__{modular|e2e}__{seed}.pt. Loaded by render126d.Chain L334 (checkpoint_paths L324; asserts arm, seed, supervision and digest against runs/*.json) and learn126d.load_params L669. Reused by experiments/ecro_mch130/opaque130.py (OpaqueK) and experiments/ecro_gr131/{auth126d_131.py, h2sub131.py}.
- **revision**: Produced at freeze 7a837d2d / result 714ff9b7; files dated 2026-12-12 20:24–23:27
- **responsibility**: Frozen learned weights for the E2P / N5 / N7 / FLOOR / SYN / SYNL cohorts.
- **state_io**: Sender ckpt dict: {sender: named_parameters (S.0..S.6, A.0..A.6 or Ui/Vo), receiver: None, arm, seed, supervision, run}. Receiver ckpt dict: {params, info{digest,parameters,history}, configs, run}.
- **conventions**: Buffers excluded. Rebuilding needs the cohort Group, which loads results/dft126d/stageC0/c0_{FAMILY}.npz (1.8 GB total; asserts geometry_digest).
- **training**: See C10/C11.
- **params**: Frozen.
- **geometry_needs**: Exact WL86 E2_T0/E2_T1 and N5/N7 fixtures and cohort patch/receiver ids.
- **runtime_deps**: WL126D stack. WL131 shows a LabServer69 Mitsuba 3.8 / Dr.Jit 1.3.1 run needs env131: configure replacement, env117 shims, and a recorded (not asserted) geometry digest, because dense-bank sq differs in float bits. Values are reproductions, not bitwise.
- **checkpoints**: 46 files listed in run_identity.inputs_sha256, all present and hash-identical locally. Examples: E2P__FF__modular__1268101.pt 85,185 B sha 9ba7da80…; E2P__FF__modular__1268102.pt 260cd4e6…; N5__FF__modular__1268101.pt cb23ad1c…; N7__FF__modular__1268101.pt 2430262b…; E2P__FF_r256 917,479 B c853e756…; receiver_E2_T0_stress_F.pt 254d93be…. No N7 rank checkpoints exist; rank arms have one seed.
- **qualification_scope**: Only the trained cohorts and fixtures.
- **known_failures**: SYN checkpoints are collapsed (zero output). The E2P e2e checkpoints are worse.
- **conflicts**: WL131 (in progress, another session) actively reads them. Do not modify.
- **effort_risk**: Low as a regression harness (WL130 opaque130 already wraps them bitwise).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: As fixture-only regression or comparison assets inside a unified framework (bitwise / authenticated reproduction), not as general operators.

### C13. WL126D learned controls: scalar chain SS (+SS_r16), SF / FS ablations, rank-constrained FF_r16 / FF_r256, e2e arms

- **worklog**: WL126D C1 / D
- **paths_entry_points**: learn126d.ARMS L142 and GROUPS L701; train_e2e L575; render126d.D_ARMS L318
- **revision**: learn126d.py 7a837d2d
- **responsibility**: Learned scalar comparator on the same sender family (patch-centre / bin-centre nodes, P1 incident, free per-bin receiver) and attribution arms.
- **state_io**: SS: s [B,P,64,3] → per-address b → P1 → T.
- **conventions**: Rank arms: A = einsum(U(ω_i), V(ω_o))/rank with softplus factors.
- **training**: As C10.
- **params**: 18,440 (SS sender) plus 448 (receiver); rank 38,658 / 225,858.
- **geometry_needs**: As C10.
- **runtime_deps**: As C10.
- **checkpoints**: In C12 (SS both seeds for all groups; SF / FS / FF_r16 / FF_r256 / SS_r16 seed 1268101 for E2P and N5 only).
- **qualification_scope**: As C10.
- **known_failures**: SS stays above the scalar ambiguity floor on BEAM (0.77–0.84). Rendering: FF_r256 (one seed) beats FF on E2 views (0.024–0.050 vs 0.038–0.100), so full-vs-rank is INCONCLUSIVE.
- **conflicts**: None.
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: These are the matched learned scalar and rank comparators required for any H2 claim. Rank operators stay a candidate (cost 1.1–1.5 ms vs FF 9–10 ms).

### C14. WL126D qualified dense geometry coupling apparatus (dense banks + Qh / Pm / P1 sparse operators)

- **worklog**: WL126B (owner-authorized dense control), WL126D C0/C1/D/E
- **paths_entry_points**: workload126d.bank_geometry(ctx,recv,patches,seed) L83 (128 Sobol rays/bin/receiver per bank; 64 banks/half E2, 32 SSS); workload126d.Cohort L388 (halves, sender_geometry L129, Flat L149); learn126d.Group._coupling L316, couple L364, evaluation_matrix L421, apply_rows L429; render126d.Coupling L139, trace_bank L236, same_coupling L211; EditCohort L277
- **revision**: workload126d.py 966c4023; render126d.py 735c6a2e
- **responsibility**: Experimental C_F(G): sender local441 is evaluated at every dense hit (Qh), then projected into receiver P4L / P1 (Pm / P1).
- **state_io**: Per cohort: H dense hits (182,665 E2; 435,571 N5; 531,483 N7). Qh [H, P·64·441], Pm [n·64·441, H], P1 [n·64, H] as CSR. 77.4 MB (E2) / 179.6 MB (N5).
- **conventions**: Rays are cast from the receiver point (patch_point + 1e-4 n) in the receiver frame. Sender query (u, v, z = dot(−ray.d, sender normal), azimuth) is taken in the sender patch frame. ww = q_z·2π/(64·128)/m.
- **training**: None.
- **params**: None.
- **geometry_needs**: Full scene ray tracing; receiver and sender patch ids; ctx.subcoord / patch_bin. Rebuilt on edit (Stage E keeps T0 sample coordinates and seeds).
- **runtime_deps**: Mitsuba 3.5.1 / Dr.Jit 0.4.6 OptiX. A Stage C0 OptiX compile failure occurred under GPU memory contention.
- **checkpoints**: None.
- **qualification_scope**: E2 panel/floor and N5/N7 sphere cohorts.
- **known_failures**: Not a production relation. Cost 3.9–5.1 s per cohort to trace plus 137–146 ms to build.
- **conflicts**: The geometry-coupling track (WL129 / WL129A B1-Q, WL131 relation-local quadrature) owns any production replacement.
- **effort_risk**: Not intended for integration.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: It is the oracle coupling under which the only H2 advantage was measured.

### C15. WL126D rendering integration harness: B = REST + COH + TAIL cohort decomposition inside native ECRO HIGH

- **worklog**: WL126D Stage D/E (PASS_RENDERED_H2_ADVANTAGE, PASS_FROZEN_EDIT_REUSE)
- **paths_entry_points**: render126d.py: NativeE2 L621, NativeSSS L661 (rest = base(y − yc), coh = base(yc), tail = native_global), pc_rep L462, full_rep L477, expand_rows L485, pc_lookup L496, er_trace2 L506, er_render L557, sss_render L584, build L755, run_view L899, decide L1219
- **revision**: render126d.py 735c6a2e
- **responsibility**: Replaces only the single-flight component of a chosen (sender set, receiver set) inside HIGH = thr(x1)·B[patch(x2), bin(x2→x1)]. LOW, camera paths, REST and the native Q/P TAIL are shared. Closure is exact by linearity of the native table.
- **state_io**: Per-arm 'pc' table: 16 subcells x 64 bins per cohort receiver, zero elsewhere, read at x2. Native y = cᵀ communicate(b); table = a·(y + y_global).
- **conventions**: E2 uses the WL86 ER checkpoints ecro_s860{1,2}.pt (load_glossy). SSS uses CAR{1,2} (D115 stageC). Closure ≤ 3.2e-8. D0 reproduces WL125B arm A ≤ 1.4e-8.
- **training**: None.
- **params**: None.
- **geometry_needs**: Native ECRO state (Gen117 cache, gs.hit / dbin).
- **runtime_deps**: results/ecro86/results/models/ecro_s860{1,2}.pt (2,965,730 B; sha 9d332cd6… / 4d993121…, verified). results/ecro_sr115/primary/stageC/CAR{1,2}/model.pt (3,315,641 B; 816f5c5d… / 9f5d35da…, verified). WL125B render references under results/fs125b/primary/render. The package step uses a hard-coded Edge path (package126d.py L31).
- **checkpoints**: Stage D outputs: results/dft126d/stageD (1.2 GB: tables, images, views, decision_stageDE.json sha 465fe979…).
- **qualification_scope**: E2_T0 / E2_T1 (fixture and light 119), N5_W0, N5_W2, N7_W0.
- **known_failures**: The cohort is 0.02–0.13% of frame HIGH, so G_D_frame is NOT_RESOLVED everywhere. Only Lambert diffuse probes enter.
- **conflicts**: Event ownership stays native. Conflicts with candidates that change Event-3 ownership (e.g. FSR9 / CAR spatial readout) unless they are composed in the same table.
- **effort_risk**: Medium; useful pattern for component-swap evaluation in a unified framework.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: An exact, closure-verified method to insert any component replacement into native HIGH while sharing LOW, REST and TAIL.

### C16. Physical estimators and qualified workload (C0 families, 21 test functionals, independent halves)

- **worklog**: WL126 (physical126), WL126D B'' / C0 (QUALIFIED)
- **paths_entry_points**: physical126.make L21, rows L56, sampling L71, response L93 (E2 returns np.stack((a,a)): identical halves); ecro125.reference_sender L113; workload126d.reference_sender_batched L234, er_beam L180, synth_beam L213, synthl_beam L198, er_light L225, sss_light L271, Targets L326, FAMILIES L745, subgroup_stats L654, qualify L694; physical126d.actions L109
- **revision**: workload126d.py 966c4023; physical126d.py 2ebee250; physical126.py 0acdf099
- **responsibility**: One-event physical outgoing (ER closure f·E/cos(wo) for known collimated beams; pt86 ER trace for point lights; WL125 pinned one-event SSS with 2x128 draws). BEAM gives an exact-scalar-equality workload.
- **state_io**: Targets T [n,21]: diffuse = albedo/π Σ w φ_s y; lobes = albedo · Σ (w·lobe) y / Σ (w·lobe).
- **conventions**: Precision = half-A vs half-B relative L1. Seeds: C0 base 1267301; physical seed base 21268801 + index·104729; HALF_STRIDE 2500027.
- **training**: None.
- **params**: None.
- **geometry_needs**: WL86 room (E2) and WL115 SSS fixtures.
- **runtime_deps**: WL115 tracer112/115, pt86, ecro125.
- **checkpoints**: results/dft126d/stageC0/c0_*.npz (BEAM 94 MB … SSS_N7 825 MB; 1.8 GB), decision_stageC0.json sha c33f3123….
- **qualification_scope**: BEAM (direction-distinguishable, floor 8–12x precision), LIGHT, SSS_N5, SSS_N7 (precision-qualified). BEAMD lobes unqualified.
- **known_failures**: E2 one-event halves are identical by construction. Real families carry no linear-witness functional gain.
- **conflicts**: None.
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: These are the oracle and qualification apparatus for any future H2 gate.

### C17. WL126C Stage C learned 'functional' sender/receiver (stageC_126301/126302.pt)

- **worklog**: WL126C (protocol written after the evidence; audited invalid in WL126D Stage 0)
- **paths_entry_points**: experiments/ecro_dft126c/learn126c.py (FunctionalSender receives train['scalar']); incident126c.py
- **revision**: 3c95f881 (learn126c.py was modified after its results, per the WL126D audit)
- **responsibility**: Intended to be a learned H2 chain; the audit found it was not.
- **state_io**: Scalar 64 bin means in; a SiLU MLP produces 4 action scalars; no coupling.
- **conventions**: The diffuse measure is cos² (bug). The synthetic action gate is a copy of the field gate.
- **training**: 7.27M + 14.52M parameters, 96 samples, 200 steps, unseeded.
- **params**: Not applicable.
- **geometry_needs**: Not applicable.
- **runtime_deps**: Not applicable.
- **checkpoints**: results/dft126c/primary/stageC_126301.pt, stageC_126302.pt (local; no hash manifest).
- **qualification_scope**: None (WORKLOAD_UNQUALIFIED).
- **known_failures**: Invalid experiment for the learned-H2 question.
- **conflicts**: Not applicable.
- **effort_risk**: Not applicable.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: WL126D replaces it. It is kept as a historical record only.

### C18. Runtime bootstrap: backend125.configure ('5080' assert) and the asset-root / import-chain conventions

- **worklog**: WL125 (backend125.py frozen 54d55752); propagated to every WL125A–WL126D script
- **paths_entry_points**: experiments/ecro_ibft125/backend125.py configure() L46-49: assert torch.cuda.is_available() and '5080' in torch.cuda.get_device_name(0); set_float32_matmul_precision('highest'); allow_tf32=False. Chain: ports126 L12 → source125b L10 → block125a L14 → backend125. backend124.py LEGACY root. WL131 replacement: experiments/ecro_gr131/env131.py L45-51.
- **revision**: backend125.py 54d55752
- **responsibility**: Device and precision configuration plus asset roots (IBFT125_ASSETS, FSR124_ASSETS default C:\Projects\ReST-GI). sys.path stitching across ~50 experiment modules (WL81–WL126; see the run_identity module list).
- **state_io**: Not applicable.
- **conventions**: FP32 'highest' and no TF32. FP64 for Gram and moment accumulation.
- **training**: Not applicable.
- **params**: Not applicable.
- **geometry_needs**: Not applicable.
- **runtime_deps**: WL126D env: Python 3.11.9, PyTorch 2.8.0+cu128, CUDA 12.8, Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, NumPy 1.26.4, RTX 5080 driver 610.88 (venv external/8dna26/.venv-cu128). LabServer69 needs Mitsuba 3.8.0 / Dr.Jit 1.3.1 + env117 shims (dr.eq/neq, load_dict optimize=False, mi.Loop → rt101 sss_walk). Dr.Jit 1.x PCG32 seeding differs, so MC values are not bitwise.
- **checkpoints**: Not applicable.
- **qualification_scope**: Not applicable.
- **known_failures**: Any non-5080 GPU fails at configure(). Dev runs set per-process memory fractions (learn126d L921, render126d L98).
- **conflicts**: Every unified-framework import of H2 code hits the assert unless configure is replaced before import (WL131 pattern).
- **effort_risk**: Low effort; moderate reproducibility risk (Mitsuba version changes the bank sq bits and geometry digest).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Replace configure via a bootstrap shim (env131 precedent) without editing frozen files, and record the device name instead.

#### Interface facts

DATA FLOW OF THE ONLY CONDITIONALLY SUPPORTED CHAIN (WL126D C1 → D/E; render126d.Chain.run at about L395)
1. Source atoms: source125b.acquire(ctx,cfg) (L37).
   - Fields: slot = pid*64 + bin; uv = (a, b, cz−ring, ph−sector); power = vis·cos/d²/PSRC·rgb; visible.
   - Point/spot lights only (PT.Lights). C0 beam families use workload126d.beam_atoms (L281).
2. Source encoding: workload126d.encode_local(slot, uv, power, source_patches) (L311).
   - Returns alpha [P_src, 64, 441, 3] (7x7 spatial x 3x3 angular; hat strides (63,9,3,1)) and s [P_src, 64, 3].
   - Exact partition of unity: Σ alpha = s.
3. Sender input layout:
   - Functional x = alpha.reshape(P,64,49,9,3).permute(0,2,1,3,4).reshape(1, P*49, 64*9, 3).
   - Scalar x = s.reshape(1, P, 64, 3).
4. Sender: Sender(geo, arm, R=2).forward(x) → b.
   - Shape [B, P_out*9, 64*49, 3]; to_local441(b, P_out) gives [B, P_out, 64, 441, 3].
   - The local441 hat index is (iu*3+iv)*49 + zz*7 + pp (ports126.local_stencil, sizes (3,3,7,7)).
   - geo = {src_f: spatial_nodes(ctx, source_patches, 7), src_s: (…,1), out_f: spatial_nodes(ctx, patches, 3), out_s: (…,1)}.
5. Coupling: y = Coupling.couple(b, functional), which is apply_rows(Qh, to_local441(b)).
   - y is the incident radiance at each bank hit, [B, H, 3].
   - Scalar: b[:, h_src, h_sb].
6. Receiver state: e = Coupling.project(y, functional).
   - Pm @ Y gives normalized hat moments [B, n, 64*441, 3]; unseen hats fall back to the P1 bin mean [B, n, 64, 3].
7. Receiver: T = Receiver(functional, node_mass).forward(e, albedo) → [B, n, 21].
   - Columns per COLS (workload126d L582): diffuse 0:12 (4 probes x RGB), shifted 12:15, narrow 15:18, correlated 18:21.
8. Rendering: rows_from_T(T) (L452).
   - Patch row = Σ_s diffuse_s [n,3]; subcell rows = BIL @ probes [n,16,3].
   - pc_rep(N, recv, expand_rows(row)) builds the 'pc' table, which replaces native COH. HIGH = REST + COH + TAIL.

MEASURES AND UNITS
- The native bin is ring r = floor(4z), z = cos θ (equal solid angle because dω = dz dφ), and sector floor(16p) with φ = 2πp − π. bin = 16r + sector. NB = 64, KA = 8.
- Native ray weight rw = z·2π/(64·8) = cos θ·dω (asserted against model86.ray_weights in couple126.native L57).
- Dense bank weight: ww = z·2π/(64·128), divided by the number of banks m.
- Native ECRO:
  - Bq = a(cᵀs) (train125a.native).
  - E1[n,bin] = Σ_k rw_k·Bq[hit_k, dbin_k] (render125a.communicate L34: bq[gidx]*gw summed over KA).
  - y = cᵀE1 (rank-16 latent per channel).
  - table = a·(y + y_global).
- alpha / s are incident irradiance moments. b and e are radiance (nodal / hat-mean). T diffuse is Lambert outgoing radiance contributions; lobes are albedo-weighted normalized incident-radiance means.
- Linear RGB throughout. No clamping in the runtime chain (exp/softplus kernels guarantee non-negativity).

DIRECTIONS
- Sender query: direction = −ray.d (from the sender hit back toward the receiver), expressed in the SENDER patch frame (t, b, n); z = dot(gw, n_sender) (bank_geometry L83 and following).
- Receiver sample: ω generated in the RECEIVER patch frame from (z, az = (2p−1)π); valid if dot(ω, n_geom) > 1e-3.
- Ring 0 includes true-front rays with z < 0 on sphere patches (local_stencil maps z<0 → (z+1)/2). The source encoder clamps z to [0,1].

GEOMETRY ADDRESSING THE H2 CODE NEEDS FROM ctx (pt86.Ctx / tracer115.Ctx115; WL86 world grid)
- ctx.N = 1,270 parent patches for E2_T0, E2_T1, N5 and N7 alike: 650,240 relation slots = 1,270 x 64 x 8. Native valid hits 522,764–524,899.
- Patch and bin functions: patch_point(pid, u, v) → (p, nn, (t, b, n)); patch_frame; patch_bin(si, sid, w); subcoord(si, pid); bin_of; dir_in_bin; state_rays(); first_si / buried / singular_point (SSS).
- Sampling state: u_state_np (native ray offsets), u_src_np / UP (16 source points per patch), PTB (per-patch 21-float table: frames at 9:18).
- Materials and patch tables: mats.states (Lambert test uses columns 0:24 and 53:68; albedo columns [0, 8, 16]); G.PSID / PMAT / PC / SBASE.
- Tracers: scene.ray_intersect / ray_test, trace (ER), trace112 (SSS).
- B1-Q (WL129A b1q129a.py / coincide129a.py) and B1-QP (WL131 A1) carriers:
  - They keep 64 bins x κ8 bitwise from B1.
  - They are mesh-piece-owned on LR3 / BMW27 / R1 with coincident-surface canonical receiver addressing.
  - The H2 code has no adapter to them. WL131 experiments/ecro_gr131/adapt131.py (in progress) contains proxiesB1 and relation_q, plus trace86 for the WL86 grid.

CHECKPOINT AND LOAD CONTRACTS
- The C1 sender ckpt stores named_parameters only.
  - load_params asserts that the missing keys equal the buffers.
  - The digest is sha256 over the parameter bytes, compared to runs/{group}__{arm}__modular__{seed}.json result.sender_digest.
- The receiver ckpt carries info.digest.
- Rebuilding a sender needs the cohort geometry: Group(co, families, c0_root, seed_base) loads c0_{FAMILY}.npz and asserts geometry_digest. WL131 env131 relaxes this to recorded-only.

REPRODUCIBILITY
- The CUDA sparse CSR @ dense in project() is not run-to-run deterministic (WL130 opaque130 docstring).
- The C1 global torch seed is set per run (torch.manual_seed(seed) in train_*).
- Module hashes for every imported experiment module are recorded in results/dft126d/stageD/run_identity.json. Locally re-verified: ports126, couple126, physical126/126d, workload126d, learn126d, source125b, backend125, incident126c, render125a, train125a and data125a all match.

KEY QUANTITATIVE EVIDENCE: DENSE VS NATIVE
- WL126 Stage B, diffuse next-response:
  - B2 functional dense: 0.80 / 1.01 / 1.05 / 1.31%.
  - B3 functional native: 38.87 / 14.50 / 89.97 / 79.17%.
  - Scalar native: 39.94 / 34.22 / 96.21 / 87.86% (N5 / N7 / E2 T0 / E2 T1).
  - The exact physical outgoing on native rays (B1) already fails N5 and E2 T1.
  - Coverage: omitted action 23.65 / 8.55 / 29.51%; within-key error 40.85 / 13.42 / 65.44%.
- WL126D Stage D component (patch readout vs physical half B):
  - FF dense: 0.007–0.100. SS dense: 0.029–0.410. Native ECRO cohort: 0.436–0.838.
  - D4 FF on native rays: 0.067–0.412. D4 SS on native rays: 0.136–0.514.
  - Native hits are 196 / 899 / 1,085 against 182,665 / 435,571 / 531,483 dense.
- WL126D Stage E (FF, moved receivers):
  - Rebuilt: 0.059–0.067. Stale: 0.66–0.77.
- Frame-level effect: G_D_frame is NOT_RESOLVED; the cohort is 0.02–0.13% of HIGH.
- Cost (contended, cohort scope):
  - Intrinsic FF chain about 17 ms: encode 5–6 ms, sender 9–10 ms, projection 1.5–1.8 ms, receiver 0.4 ms.
  - Native whole-scene evaluation: 0.95–1.13 ms.


#### Open questions (audit)

- Can any production or relation-local quadrature (B1-Q / B1-QP or WL131 R3/R4 banks) deliver enough per-receiver-bin samples for P4L hats? WL131 (in progress, another session) measures exactly this substitution into the frozen WL126D consumer (h2sub131.py), so integration of C7/C10 should wait for its frozen verdict.
- The learned FF sender is a dense pairwise kernel over a fixed cohort, with no material features and one network per material/cohort. No scene-scale decomposition (locality cutoff, per-material tiling, sparse pairs) is designed or measured. Is a whole-scene form in scope for WL132?
- Transfer of C1 senders to receivers or senders outside the trained cohort is unmeasured: the action loss used the evaluated 16 receivers.
- The learned receiver is terminal-only and shared across a cohort. Should integration use an exact analytic P4L diffuse readout for Lambert receivers? Glossy and chainable receivers are untested.
- How should alpha (7x7 spatial x 3x3 angular) and the local441 state (3x3 spatial x 7x7 angular) map onto B1-Q piece-owned (u,v) charts and frames? There is no adapter. WL86 ring-0 below-horizon handling is sphere-specific.
- Source encoding covers analytic point/spot lights only, and spatial sampling is the 16 shared fixed source points per patch. Area/environment emitters and multi-bounce incident fields (the native Q/P tail) are not functional. Is that acceptable for the unified framework's scope?
- WL128 V6 found the H2 7x3 source state inadequate for internal optical transport. WL130 uses atoms on dielectric ports and the scalar H2 room-cell state in optical scenes. The WL126D FF chain has never been composed with optical domains; WL130 reproduced only the opaque regression group separately.
- Memory: local441 is 441x the scalar state (about 410 MiB for 1,270 patches of outgoing coefficients alone), plus dense coupling of 77–180 MB per cohort. Is a compression or rank arm required? FF_r256 was not worse in E2 rendering, but with one seed only.
- Why did SYNTH training collapse to zero output in both arms? Would a stabilized recipe learn it?
- Mitsuba 3.5.1 vs 3.8 reproducibility: WL131 records geometry-digest mismatches (sq float bits) and non-bitwise MC on Dr.Jit 1.x. Which runtime is the WL132 reference for frozen H2 regression?
- Is the reported 'learned H2 advantage' preserved when the native Event-3 / CAR / FSR9 spatial readout is also being changed by another integration candidate? Stage D held REST and TAIL native and bit-paired.


## Medium-aware optical transport: WL128 (experiments/ecro_opt128, protocol opt128_v1, central NOT_SUPPORTED) and WL130 (experiments/ecro_mch130, protocol mch130_v1 + Amendment 1, central SUPPORTED, V13 CONDITIONALLY_SUPPORTED); design doc docs/plans/INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md (rev e6ede631). Audited read-only at HEAD e6ede631 on branch ecro_lr3_adapter. The working tree is clean for both directories. The sha256 of every WL130 module on disk equals the modules_sha256 recorded in results/mch130/verdict130.json (run head 3abed71b). WL130A (experiments/ecro_cam130a) imports these modules for camera-side use; it is noted below where it matters, but it is outside this subsystem.


### Convex homogeneous optical-domain backend (Domain / Rigid / fixtures / Ports addressing)

- **worklog**: WL128 (reused unchanged by WL130 and WL130A)
- **paths_entry_points**: experiments/ecro_opt128/optics128.py: Rigid L53 (to_world_p/to_world_d/to_local_p/to_local_d/ident), Domain L76 (bounds L99, enter L115, leave L121, normal L128, inside L136, ident L95), fixtures sphere_domain L151 / slab_domain L155 / prism_domain L169 / domain_by_name L180, constants R_SPH, SLAB_HALF, PRISM_A, PRISM_SIGMA, RSPH_ALPHA L144-148. experiments/ecro_opt128/ports128.py: Face L28, faces_of L93, Ports L117 (locate L130, frame L147, dir_coords L159, coords L170, rays L178, sample_boundary L199). experiments/ecro_opt128/scene128.py: Placement L98, placement() L114, prism_rigid L79, prism_moved L135, domain_in_room L141. experiments/ecro_mch130/stage130.py placement() L25 adds SLAB_moved from protocol stageE.slab_moved.
- **revision**: optics128.py 51c2f049; ports128.py de2c46ad (WL128 Amendment 1: Lattice.density gathers only the stencil nodes); scene128.py 51c2f049; geom121.py (imported) 8ae2b7e5
- **responsibility**: Object-local convex dielectric domain: the intersection of half-spaces ('plane', n, d: inside where n.x<=d) and balls. Face index = constraint index. The local outward normal is evaluated at the hit point. Media: air outside; inside, glass with ior and Beer sigma_a [1/m] per RGB channel; GGX alpha (0 = smooth). Placement is a rigid map x_w = R x_l + t, and the domain identity hash excludes the placement. Ports give each boundary face a (patch, bin) address: a per-face patch grid; 64 bins = 4 rings uniform in cos(theta) x 16 azimuth sectors (pt86/D01 convention); within-cell q=(u_p, v_p, zz, pp) in [0,1]^4. Exterior ports use the outward hemisphere and interior ports the inward one; the interior frame is (t, -b, -n).
- **state_io**: Inputs: rays (o, d) [n,3] float64 in object-local coordinates. leave(P,D) -> (t [n], face [n]) for a ray already inside: the first constraint exit with t > 1e-7, else inf. enter(o,d) -> (hit mask, t, face) with EPS 1e-9. normal(P,f) -> unit outward normal [n,3]. Ports.coords(P,f,w,side) -> (patch id, bin, q[n,4], cos). Ports.rays(pid,bn,q,side) -> (P, face, w), the inverse map. sample_boundary(n,gen) -> area-uniform (P, face); pdf = 1/Ports.area.
- **conventions**: Units: metres, float64 torch on cuda (geom121.DEV; WL121_CPU=1 forces CPU). w in port coordinates always points away from the surface into the port's medium. Sphere patches: 8 (phi) x 4 (y = cos) equal-area, id = iphi + 8*iz. Patch counts NP: SPH/RSPH 32, SLAB 38 (+x/-x 3x1, top/bottom 4x3, +z/-z 4x1), PRISM 14 (legs and hypotenuse 2x2, caps 1x1). Fixtures: SLAB half-extent (0.40, 0.02, 0.30) at rot_y(0.35), t=(0, 0.55, 0); PRISM legs 0.30, length 0.40, sigma_a (0.4, 1.2, 3.0), placed by prism_rigid(PRISM_C=(-0.30, 0.45, 0.20), FIX light); SPH/RSPH radius 0.30 at D01 FIX_SPHERE_C; all ior 1.5; RSPH alpha 0.10.
- **training**: none
- **params**: none learnable; geometry is frozen per fixture
- **geometry_needs**: Analytic convex primitives only (planes, balls). No mesh, non-convex, nested or multi-medium support. Ports are defined only for the four named fixtures (faces_of raises KeyError otherwise, ports128.py L114).
- **runtime_deps**: torch only (2.8.0+cu128 in external/8dna26/.venv-cu128). Import side effects: geom121 imports ecro_d01/common_d01 and ecro_d01b/lens_b (numpy), sets CUBLAS_WORKSPACE_CONFIG and torch.use_deterministic_algorithms(True) (geom121.py L33-34); optics128 then resets it to False (optics128.py L28). The global state therefore depends on import order. No machine-name asserts.
- **checkpoints**: n/a. Stage D prism meshes are written to results/opt128/meshes/prism_<hash>.obj (render128.cfg_of).
- **qualification_scope**: WL128 G_A: the oracle on this backend agrees with an independent Mitsuba 3.5.1 light tracer (flux within 0.06 %, families within 0.21 %; 85/85 tests). WL130 tests: 192/192. Scope: four fixtures, one room (D01).
- **known_failures**: Edge/degenerate nodes on face edges needed a clamp in CorrTable (WL128 development bug, -8 % flux). The triangle-cap uv uses lstsq per point (slow). leave() returns inf where no exit exists; compose130 books this as 'lost'.
- **conflicts**: Duplicates the address semantics of WL126D ports126 (local441 stencil, 64 bins) on a separate, object-local port partition. The equivalence of ports128.Lattice and ports126 has not been tested. The world room geometry is hard-wired to the geom121 D01 box (see the external flight candidate).
- **effort_risk**: Medium effort: wrap Domain behind a geometry interface {normal, leave, enter, sigma_a, alpha, ior, ident}. Low risk for convex analytic fixtures. High risk if mesh or BMW27 domains are expected: there is no implementation, and C_int relies on analytic leave().
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: This is the geometry substrate of every WL130 arm, including the SUPPORTED learned composition, and it is physically validated against Mitsuba. It must sit behind an explicit geometry interface, because the scope is convex analytic fixtures only and the global torch-determinism side effects come from the geom121 import.

### Common boundary-response interface interact() (medium-aware side/medium addressing)

- **worklog**: WL130
- **paths_entry_points**: experiments/ecro_mch130/response130.py: module contract docstring L1-27; prior() L40 (incident-side normal, cos_i, eta=n_t/n_i, mirror w_m, Snell w_s, cos_t, TIR flag); make(kind, dom, net) L248. Implementations: PhysK L99, PriorK L115, LearnK L193; opaque130.OpaqueK L43 declares the opaque semantics only.
- **revision**: a5b2e9dd (freeze; unchanged since)
- **responsibility**: One interface interaction for a batch of incident atoms. It returns the reflected continuation (same side) and the transmitted continuation (opposite side and medium) as the 2x2 block operator [[K_ee, K_ei],[K_ie, K_ii]]. The parameters depend only on (cos_i, side, material). The response is linear in incident flux, and 1 - wt_r - wt_t is masked (rough).
- **state_io**: interact(d [n,3] float64 incident direction travelling TOWARDS the surface, n_out [n,3] outward normal, inside: bool scalar (True = incident from the medium; the batch must be single-sided), gen: torch.Generator) -> (w_r [n,3], wt_r [n] float64, w_t [n,3], wt_t [n], tir [n] bool). The weights are flux throughputs; RGB is not carried (colourless). w_t is meaningless where tir is set.
- **conventions**: Importance (flux) transport with no eta^2 radiance factor; the factor cancels only for air -> medium -> air closed excursions (WL130A contract §11). side feature: +1 exterior, -1 interior. eta = ior if exterior else 1/ior. RGB enters only through the atom flux, the per-channel Beer attenuation in C_int and the receiver albedo.
- **training**: n/a (interface)
- **params**: n/a
- **geometry_needs**: Local outward normal at the hit point, the domain ior, and alpha (from Domain).
- **runtime_deps**: torch; optics128 (geom121.fresnel / interact).
- **checkpoints**: n/a
- **qualification_scope**: Used by every WL130 arm (B3, B4, B4d, B4m, C2, C4) and by WL130A camera chains (camopt130a smooth_chain / rough_excursion).
- **known_failures**: No pdf/eval method: the learned rough response exposes no density, so camera-side NEE and MIS are impossible (WL130A V5 conditional 0.82-0.86, V15 3.95x cost). 'inside' is a scalar per call, so mixed-side batches must be split by the caller. The opaque wrapper (OpaqueK) has a different method (respond_moments on H2 moments) and does not implement interact().
- **conflicts**: WL126D opaque H2 responses act on moment states (alpha -> b), whereas the dielectric responses act on atoms. The interface is unified only nominally across opaque and dielectric boundaries.
- **effort_risk**: Low effort to adopt as the dielectric-side contract. Medium risk for a unified framework: adding eval/pdf (for MIS) and an opaque-side atom or radiance-query method is new design.
- **disposition**: INTEGRATE
- **disposition_reason**: This is the measured, frozen contract under which WL130 V3/V5/V6 were SUPPORTED. It is minimal, and the physical, learned and prior controls share it bit-compatibly.

### PhysK exact interface physics (smooth Fresnel/Snell/TIR; rough GGX VNDF splitting) = WL130 C0/B4 response

- **worklog**: WL128 physics (optics128), wrapped in WL130
- **paths_entry_points**: experiments/ecro_mch130/response130.py PhysK L99, interact L106. Wraps experiments/ecro_opt128/optics128.py smooth_interact L186 (geom121.interact L155 / fresnel L144) and rough_interact L213 (ggx_vndf L197, ggx_g1 L191).
- **revision**: response130 a5b2e9dd; optics128 51c2f049; geom121 8ae2b7e5
- **responsibility**: Exact unpolarised Fresnel (Mitsuba's dielectric formula) with mirror/Snell directions and TIR (F=1). Rough: one Heitz-2018 VNDF facet sample per interaction serves both branches, with weights F(m)G1 and (1-F(m))G1. The single-scatter masking loss is recorded as masked, matching Mitsuba roughdielectric.
- **state_io**: interact() as in the interface; smooth returns tir = (F >= 1); rough returns tir all False.
- **conventions**: Flux throughputs, float64. Rough interactions draw randomness from gen: torch.rand (n, 2).
- **training**: none
- **params**: none (ior, alpha from Domain)
- **geometry_needs**: Local normal and side.
- **runtime_deps**: torch
- **checkpoints**: n/a
- **qualification_scope**: B4 = B0 exactly (bias 0, |flux| and L1 <= 1e-9) on every light, beam and TIR configuration for all four fixtures (WL130 Stage B). The oracle is checked against Mitsuba (WL128 G_A).
- **known_failures**: None recorded.
- **conflicts**: None. Note the name collision: WL128 'B4/B4f' means CorrTable, not PhysK.
- **effort_risk**: Low
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: This is the exact reference and capacity control (C0/B4) for every learned arm. It must stay available alongside any learned response, but as a control rather than the learned HIGH path.

### LearnK SMOOTH — learned energy split with analytic mirror/Snell/TIR kinematics (WL130 C2, smooth material)

- **worklog**: WL130
- **paths_entry_points**: experiments/ecro_mch130/response130.py: features() L130 (21 inputs), Net L143 (3x64 SiLU, head 2 outputs), eval_fixed L161, decode_out L175, LearnK L193 (params L202, interact L210). Training: experiments/ecro_mch130/learn130.py train() L175, targets() L64, loss_tau L136, interface_eval L213. Driver: stage130.stage_t L209, gate_t L233, load_nets L253.
- **revision**: response130/learn130 a5b2e9dd; stage130 1431edb5
- **responsibility**: Learned tau_R(cos_i, side) and tau_T(cos_i, side) for one smooth material, passive by construction (total = sigmoid, split = sigmoid; tau_R + tau_T <= 1). Under smooth TIR the split is forced to 1, so the transmitted share is 0. Directions and the TIR classification are analytic (prior()); they are not learned.
- **state_io**: Same interact() signature. Inside, features are evaluated in float32 in fixed zero-padded 4096-row blocks; the outputs are cast to float64.
- **conventions**: Colourless scalar weights. Features: cos_i, side (+/-1), cos_t, tir flag, sin theta, and 4 Fourier octaves of cos_i and cos_t.
- **training**: Light-free, interface-level. Inputs: cos_i ~ U(0,1], side +/-1 at equal shares, on a canonical +z normal frame (learn130.frame_inputs L26). Target: exact Fresnel (tau_R = F, tau_T = 1 - F; TIR tau_R = 1). Loss: 4[(tau_R - y_R)^2 + (tau_T - y_T)^2]. AdamW lr 2e-3, OneCycle, 30,000 steps, batch 8192, n_train 2^20 (protocol stageT). Material domain: sphere_domain('SPH') with ior 1.5.
- **params**: 9,858 learnable, frozen after Stage T. Shared by SLAB, PRISM and SPH and by all four blocks through the side input.
- **geometry_needs**: Only the local normal, the side and the domain ior (via prior()).
- **runtime_deps**: torch 2.8.0+cu128; float32 GEMMs. eval_fixed loops over 4096-row blocks in Python, which is the main cost. K_learn takes 19.6-50.6 ms per ~1 M-atom interaction vs 0.63-3.6 ms for K_phys (Stage R).
- **checkpoints**: results/mch130/stageT/C2_SMOOTH_seed13001.pt (43,317 B, sha256 a738031d79566bd37c30e78cc7d68c6a5208565ef450dc4d05156e3de01d570c, param_hash f8b7c31bc38f6db8…) and C2_SMOOTH_seed13002.pt (43,317 B, sha256 d01fa73da43adce7790146d4dfaf26caf544ef00c4b22de6372c7711f9eb9247, param_hash 260e188ddc5bae86…). Both exist locally and both hashes match stageT.json and stageC.json. Format: Net.state_dict(); load with RS.Net(False).load_state_dict(torch.load(ck)). results/ is gitignored; the files are on the local d01 PC only.
- **qualification_scope**: G_T: K_ee/K_ie MAE 4.0-6.1e-5, K_ii/K_ei 1.1-1.4e-5, near-critical 5.9-6.7e-5, TIR transmission 0, passive max 1.0000000. G_C in composition: C2 bias_3.125 3.4e-5 to 3.1e-4 on SLAB/PRISM/SPH; PRISM TRT/TRkT <= 2.7e-4; TIR share 0.69 with tir_rel <= 1.8e-5. G_D R 0.9989-1.0000. G_E rigid edits reused with hashes unchanged. Scope: ior 1.5, a homogeneous interface, four convex fixtures, the D01 room.
- **known_failures**: None at the gates. Development PRISM H1 k=3 +6 % did not reproduce in the primary run. Composition is 5.4-10.7x slower than physical.
- **conflicts**: LearnK asserts only net.rough == (dom.alpha > 0) (response130.py L199). It does NOT check that the domain ior or alpha equals the training material (1.5 / 0.1), so a domain with another ior would silently feed out-of-distribution cos_t features. Name collision: WL128 'C2a/C2af' is a different (projected C3) arm.
- **effort_risk**: Low effort; small, CPU-portable weights. Medium risk: an adapter is needed for material binding (ior/alpha checks or per-material registry) and for performance (vectorised fixed-shape eval or CUDA graphs).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: SUPPORTED at every WL130 gate, the checkpoints are present and hash-verified, and the interface is clean. The adapter must enforce material identity (ior/alpha), keep the batch-invariant evaluation (fixed-shape blocks), and address the cost.

### LearnK ROUGH — learned throughput + facet-slope distribution (bivariate Student-t) with kinematic mirror/Snell about sampled facet (WL130 C2, rough material)

- **worklog**: WL130 (camera-side behaviour measured in WL130A)
- **paths_entry_points**: experiments/ecro_mch130/response130.py: Net(rough=True) L143 (head 12: total, split, then mu1, mu2, lsig1, lsig2, lnu per branch r/t), decode_out L175 (mu*0.1, log sigma - 2.5, nu = 1 + softplus(. + 1)), LearnK.interact L210 (slope_frame L56, student2 L86, facet_dirs L75, NRETRY = 8 facet resampling L72). Training: learn130.py lobe_samples L85, loss_lobe L141 (throughput-weighted Student-t NLL), rough_samples L38, lobe_compare L256.
- **revision**: a5b2e9dd
- **responsibility**: Learned E[wt_R] and E[wt_T] (Fresnel x G1 masking) and, per branch, the distribution of the effective facet slope in the macro slope plane. The outgoing direction is the mirror/Snell direction about the sampled facet. A facet that cannot produce the branch is resampled up to 8 times; after that the macro prior direction is used. A wrong-side sample is mirrored back.
- **state_io**: interact() returns one sampled direction per branch with a deterministic throughput (splitting estimator). It consumes torch.rand((n, 4)) plus retries from gen. tir is returned as all False.
- **conventions**: The facet slope frame has e1 in the plane of incidence and e2 = n x e1. Colourless weights.
- **training**: Interface-level, light-free, alpha 0.1, ior 1.5. tau targets are Monte Carlo means over M_tau = 256 VNDF samples. The lobe term uses fresh physical facet samples every step (M_LOBE 64, LAM_LOBE 0.01). 30,000 steps. The learn130 docstring still describes a 'gnomonic' lobe target; the code uses the Student-t NLL (stale docstring).
- **params**: 10,508 learnable, frozen.
- **geometry_needs**: Local normal, side, ior; alpha is implicit in the training material.
- **runtime_deps**: torch; stochastic (gen-dependent). Training 759-810 s per seed.
- **checkpoints**: results/mch130/stageT/C2_ROUGH_seed13001.pt (45,863 B, sha256 b8076e21b1be3d73aeb26fde2abd2540d16cb624d9d36dc599816b44e5032248, param_hash c845e7ef0fbefbe5…) and C2_ROUGH_seed13002.pt (45,863 B, sha256 bcbca36be4e1bf8002d86ac69b47446ec0017e8fccff19c41b8058f31607df45, param_hash f2654baa84e6a389…). Both exist locally and match stageT.json and stageC.json.
- **qualification_scope**: G_T: MAE 4.8e-4 / 6.4e-4 / 2.1e-3 / 1.5e-3 (K_ee/K_ie/K_ii/K_ei); lobe q50 error 0.19-0.42 deg, q90 1.7-5.8 deg. G_C on RSPH: bias_3.125 0.024-0.029; TRT/TRkT fam_bias3 0.089-0.099 against a gate of 0.15. G_D R 1.0025. G_E pass. Light-side use only; on the camera side (WL130A) the internal-reflection component is 0.82-0.86 of the reference (CONDITIONAL), at 3.95x cost.
- **known_failures**: Rough-lobe tail error (q90 up to 5.8 deg) propagates to TRT/TRkT 0.09-0.10, not attributed further. In development the per-order flux drifted -10 to -20 % for k >= 3. There is no density, so it cannot be used for NEE/MIS or light-direction evaluation on the camera side.
- **conflicts**: Same missing ior/alpha check as SMOOTH. WL128 C3's rough Gaussian-footprint branches are a different representation.
- **effort_risk**: Medium effort. Medium-high risk if a unified renderer expects BSDF eval/pdf: adding a density is a network-contract change.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It passed every frozen WL130 gate in light-side composition, with present and verified checkpoints. Integration must be limited to forward (light-side) sampling with a material-identity check. Camera-side use stays conditional per WL130A V5/V15.

### PriorK structural-prior control (WL130 C4)

- **worklog**: WL130
- **paths_entry_points**: experiments/ecro_mch130/response130.py PriorK L115 (interact L124)
- **revision**: a5b2e9dd
- **responsibility**: Same kinematic prior (mirror/Snell/TIR classification) with constant tau_R = F0 = ((ior-1)/(ior+1))^2 (1 under TIR) and a singular lobe. It isolates what the learned split adds.
- **state_io**: interact() signature
- **conventions**: Flux weights
- **training**: none
- **params**: none
- **geometry_needs**: normal, side, ior
- **runtime_deps**: torch
- **checkpoints**: n/a
- **qualification_scope**: C4 bias_3.125 9.5e-4 to 0.45 (FIX-H3). The 'beyond_C4' rule used it.
- **known_failures**: Inaccurate by design.
- **conflicts**: Name collision: WL128 C4 = exact R + TT only (arms128.arm_c4 L165).
- **effort_risk**: Low
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Needed only as the frozen structural-prior control for any future learned-response comparison.

### Concentrated optical atom state + order-separated composition compose_atoms (with inline internal one-flight coupling C_int and Beer attenuation, Ledger)

- **worklog**: WL130
- **paths_entry_points**: experiments/ecro_mch130/compose130.py: compose_atoms(pl, K, sink, Pb, f, d_in, flux, gen, ord_max=64, entry=True) L109. The 'entry' argument is unused. C_int is inline at L127-135 (dom.leave, Beer exp(-sigma_a t), lost/absorbed). Ledger L54 (report L66: closure_rel). ord_group L35; ORD_MAX = 64 L30; NORD = 9 L31. Driver: eval130.run_config L72 (B4/C2/C4 branch L142-144), stage130.evaluate L84.
- **revision**: a5b2e9dd
- **responsibility**: Takes exterior incident atoms through the exterior reflection (exit order R), then entry transmission, then for k = 0..63: interior chord to the next boundary hit (C_int, geometry only, object-local, rigid-invariant), Beer attenuation, interior K, exit transmission flushed to the sink as order 1+k, and the interior reflection continuing. Each atom has exactly one continuation per order, so the support does not grow. Ledger: input = sum exits + absorbed + masked + lost + trapped (closure ~1e-16).
- **state_io**: Input atom state, the 'concentrated optical state': Pb [n,3] float64 object-local boundary points, f [n] long face index, d_in [n,3] float64 object-local unit direction travelling TOWARDS the surface, flux [n,3] float64 RGB [W]. pl must provide .dom (normal, leave, sigma_a, alpha, ior), and also .ports/.rigid for the default sink. Output: calls sink.put(fam, og, o, w, flux, tir=None, face=None) once per order, with exit atoms o [m,3] object-local, w [m,3] outward, flux [m,3]; fam ∈ {0 R, 1 TT, 2 TRT, 3 TRkT}, og = order group 0..8. Returns a Ledger with RGB tensors and exit[65,3] by order.
- **conventions**: Object-local coordinates throughout; the caller converts with pl.rigid. Flux atoms carry RGB. sigma_a is per channel [1/m]. The TIR tag is a count of interior TIR events (smooth only). There is no self re-entry (convexity assumption).
- **training**: none (the learned part is K)
- **params**: none
- **geometry_needs**: Analytic convex leave()/normal(). The rigid transform is needed only for sinks and sources.
- **runtime_deps**: torch, float64. At ~1 M atoms, 64 orders without receivers take 0.19-0.52 s physical and 1.51-3.50 s learned (Stage R). Atom memory 45-83 MB.
- **checkpoints**: n/a
- **qualification_scope**: B4 = B0 exactly (all fixtures and configurations). With LearnK, every order group matches B4 within tol + 2 x noise. BOUNCE and MIX pass. 64 internal orders, prism TIR. Scope: convex homogeneous domains, a single domain per scene.
- **known_failures**: No interior-origin entry point: the composition always starts from exterior incidence. Exits flown into the open front or the emitter are dropped by the sink but still counted as 'exit' in the ledger. One sampled continuation per rough interaction increases variance; this was not measured as a failure.
- **conflicts**: Moment-state controls (compose_moments) and WL128 B2 use different state contracts on the same K. The opaque H2 side (WL126D) uses moment states and dense coupling, so no atom<->moment bridge exists apart from bounce_atoms.
- **effort_risk**: Medium effort: replace the D01-specific sink with a pluggable sink, accept world-space atoms through rigid, and add an interior-origin entry for multi-domain or nested cases. Medium risk: the convexity and single-domain assumptions are built in.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: This is the decisive mechanism of the SUPPORTED WL130 result (the state, not the response, separates the arms: atom beam separation 1.0 vs B3 0.18-0.35). It needs a sink/source adapter, because the current receivers are the analytic D01 room only.

### Moment-only composition compose_moments (B3: existing H2 SRC 7x3 -> OUT 3x7; B4d: SRCF 7x7 -> OUTF 5x11) + lattice encode/decode

- **worklog**: WL130 (lattices from WL128)
- **paths_entry_points**: experiments/ecro_mch130/compose130.py compose_moments L168, _decode_batches L156, _flush L214. experiments/ecro_opt128/arms128.py: SRC/SRCF/OUT/OUTF constants L31, encode L75, decode L88, encode_source L95, decode_source L99, sample_lattice2 L55. experiments/ecro_opt128/ports128.py Lattice L218 (stencil L236, splat L251, density L259).
- **revision**: compose130 a5b2e9dd; arms128 51c2f049; ports128 de2c46ad
- **responsibility**: H2-compatible distributed state on the dielectric's own ports: hat-weighted flux moments on bin-local multilinear lattices. Each order decodes the interior moments by lumped-mass importance sampling, applies K and C_int, and re-encodes the result.
- **state_io**: alpha [NP*64*per, 3] float64 exterior-incident source moments (side +1; direction = -d_in). per: SRC 441, SRCF 2401, OUT 441, OUTF 3025. The output sink receives decoded exit rays.
- **conventions**: The moments are hat-weighted flux, and decoding preserves flux in expectation per channel and exactly in the channel sum.
- **training**: none
- **params**: none
- **geometry_needs**: Ports of the domain
- **runtime_deps**: torch
- **checkpoints**: n/a
- **qualification_scope**: Control only.
- **known_failures**: Loses concentrated optical information. B3 bias_3.125 0.17-1.15 on FIX-H3 and 1.39-2.26 on beam/TIR; B4d 0.07-0.87; beam separation 0.18-0.70; per-order error grows with order. Projecting the gathered BOUNCE field onto SRC (B4m) costs 0.022-0.110.
- **conflicts**: Re-implements the WL125B/WL126D SRC (7x7 spatial x 3x3 angular) and local441 (3x3 x 7x7) lattices on a separate port partition (see the backend candidate).
- **effort_risk**: Low effort; no value as a production path.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: This is the 'existing H2 moment state' baseline of WL130 V2/V7. Keep it as the frozen baseline that shows why dielectric ports need atoms. Do not integrate it as the transport path.

### BOUNCE witness: RoomState (scalar Lambertian room outgoing state per 3.125 cm cell) + gather coupling bounce_atoms + independent bounce_forward

- **worklog**: WL130
- **paths_entry_points**: experiments/ecro_mch130/couple130.py: light_irradiance L34, coarse_cells L47, RoomState L58 (lookup L82), bounce_atoms(pl, lt, n, gen, room=None) L90, bounce_forward L112. Driver: stage130.room_state L52, ctx_for L60; eval130._atoms L50 ('bounce' and 'mix' sources). Stage A qualification at stage130.stage_a L99 (bounce_reference).
- **revision**: a5b2e9dd
- **responsibility**: The opaque -> dielectric path family: emitter -> room Lambert x (light->x occluded by the domain) -> domain entry -> internal composition -> exit -> room receivers. RoomState L = rho/pi * E_dir per 3.125 cm cell (stratified light-cone sampling with domain occlusion, m_per_cell 64, room_seed 1302500). The gather coupling samples an area-uniform domain boundary point y and a cosine-distributed outward direction w, takes the first room hit x, and sets atom flux = L(x) * pi * A / n with d_in = -w. room=None gives the exact per-hit E_dir (oracle input).
- **state_io**: RoomState.L [NC3 = 36,864, 3] float64 Lambert radiance [W m^-2 sr^-1]. lookup(face, u, v) -> L [n,3] via scene128.bin_index + compose130.LUT3. bounce_atoms -> (Pb, f, d_in, flux): exterior incident atoms that are directly consumable by compose_atoms.
- **conventions**: The room radiance is direction-independent (Lambertian, cell-constant); only direct light (one diffuse event) is included. The gather is one-way: dielectric outputs are never fed back into RoomState.
- **training**: none (physical)
- **params**: none
- **geometry_needs**: Analytic D01 room (geom121.room_hit, uv_to_world, face normals FACE_N), emitter sphere, domain occlusion via Domain.enter.
- **runtime_deps**: torch
- **checkpoints**: n/a. The room state is recomputed per placement: 0.12-0.16 s.
- **qualification_scope**: Stage A gather vs forward: |flux| <= 0.003, bias_25 <= 0.0051 on every fixture. B4 BOUNCE/MIX vs B0 <= 0.0121 (cell discretisation; gated at 25 cm). C2 through the same interface: bias vs B4 <= 0.017. Coverage of B0 over Q - N rises from 0.59-0.65 to 0.89-0.93 with BOUNCE.
- **known_failures**: At 3.125 cm the comparison is precision-limited (halves noise ~ L1), so the gate moved to 25 cm before the freeze. Room multi-bounce light into the dielectric, and dielectric -> room -> dielectric loops, are not covered.
- **conflicts**: It is NOT the WL126D learned H2 opaque state. V9 covers only a wrapper regression; the WL126D sender was never composed with the dielectric atoms (WL130 unresolved list).
- **effort_risk**: The gather mechanism is a ready template for an opaque -> dielectric adapter (any outgoing-radiance query L(x, -w) can replace RoomState.lookup). Medium effort and high risk for H2: the H2 outgoing state is directional moments on cohort patches, so a radiance-query adapter must be built and qualified.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: This is the physical witness that the same interface carries indirect light into and out of the medium. RoomState is a physical Lambert direct-only state, not a learned H2 sender, so it is a control and an adapter template, not an integrable opaque component.

### WL128 exact oracle B0 (optics128.exits / smooth_exits / rough_exits) and Mitsuba check

- **worklog**: WL128
- **paths_entry_points**: experiments/ecro_opt128/optics128.py: Exits L241 (streaming cb), smooth_exits L261, rough_exits L298, exits L335, first_order_exits L339. arms128.arm_b0 L159. eval130.run_config B0 branch L124-136. experiments/ecro_opt128/mitsuba_check128.py (Stage A light tracer).
- **revision**: optics128 51c2f049; mitsuba_check128 51c2f049
- **responsibility**: Exact branch enumeration R, T R^k T up to k = 63, with a ledger of exit / trapped / absorbed / masked / lost closing to <= 1e-9. Rough uses the splitting estimator.
- **state_io**: exits(dom, P, f, d_in, gen, kmax, cb) with cb(branch, o, w, tau [n,3], face, plen, ntir). Exits.trapped, .absorbed, .masked and .lost are per-ray [n,3] fractions.
- **conventions**: tau is a per-unit-flux throughput (RGB because of Beer). Flux transport.
- **training**: none
- **params**: none
- **geometry_needs**: Convex Domain
- **runtime_deps**: torch; mitsuba 3.5.1 / drjit 0.4.6 only for the Stage A check
- **checkpoints**: n/a
- **qualification_scope**: G_A all fixtures (Mitsuba flux 0.06 %, families 0.21 %). WL130 B4 = B0 to 0.
- **known_failures**: none
- **conflicts**: Functionally identical to the compose_atoms + PhysK path (B4), in a different code path.
- **effort_risk**: Low
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Independent exact reference for any optical arm.

### WL128 C3 object-level learned compiled branch response (Learned / Net 4x384)

- **worklog**: WL128 (comparison arm in WL130)
- **paths_entry_points**: experiments/ecro_opt128/learn128.py: features L44 (NFEAT 13 + 108), Net L60 (KB = 24 branches x [p(3), w(3), tau(3) sigmoid, +lsp, lsa for rough]), train L195, loss_fn L184, Pool L128, snap L263, Learned L287 (eval L295, modes 'all' / 'hyb'). WL130 loader: stage130.wl128_c3 L65.
- **revision**: 51c2f049
- **responsibility**: Maps an exterior incident ray (object-local x/R_s, n, d_in, analytic w_t, T_in) to 24 transmitted branches: exit point, exit direction and RGB throughput (Fresnel products, internal reflections incl. TIR, Beer). For rough domains it adds Gaussian position/angle footprints. External reflection is analytic. Exits are snapped to the boundary and forced outward.
- **state_io**: Learned.eval(sink, Pb, f, d_in, flux, gen, chunk=2^20) writes to an arms128.Sink (fam, o, w, flux).
- **conventions**: Object-local; domain-scale normalised (SPH/RSPH 0.30, SLAB |SLAB_HALF|, PRISM 0.30). RGB tau. Branches beyond KB = 24 are truncated (<= 0.2 % flux).
- **training**: Exact-physics branch targets on area-uniform boundary points with cosine incident directions, light-free. 100,000 steps, batch 16384, lr 2e-3, n_train 2^22 smooth / 2^20 rough, pool refresh 12.5 % every 2000 steps. Loss = 4 * tau_err^2 + lum * (pos^2 + dir^2) (+ 0.1 * lum * log-spread error for rough).
- **params**: 573,528 (smooth) / 592,008 (rough), frozen; one network per fixture (domain-specific).
- **geometry_needs**: Fixed domain (per-fixture network).
- **runtime_deps**: torch float32 network. NOT batch-invariant: Learned.eval calls self.net(features) on variable-size chunks.
- **checkpoints**: results/opt128/stageBC/{SLAB,PRISM,SPH,RSPH}/C3_seed{12801,12802}.pt (2,298,453 B smooth; 2,372,437 B RSPH); all exist locally. sha256: SLAB 62706af3…/ef038545…, PRISM b7212179…/0d3621a7…, SPH 92b12f56…/9bd28 1bd…, RSPH 5510a5b4…/39ac00fc… (full values in results/mch130/stageC/<fx>/stageC.json 'c3'; the on-disk files match).
- **qualification_scope**: WL128: G_C passes on SLAB/SPH/RSPH; G_D R ~ 1.0; G_E on SPH/RSPH. WL128 central NOT_SUPPORTED. In WL130 it is worse than C2 on every fixture (PRISM TRT/TRkT 0.08-0.26; beam/TIR 0.05-0.24; RSPH 0.20-0.33).
- **known_failures**: WL128 V8: PRISM G_C fails on learned-contract superposition 4.38e-5 / 3.66e-5 > 1e-9. Post hoc (labelled, not a gate change) this is float32 GEMM kernel selection by batch row count; fixed 4096-row blocks give 6.5e-17 / 7.0e-17 (experiments/ecro_opt128/posthoc/sup_diag*.py, results/opt128/posthoc_prism_superposition/). PRISM rendering and edits were never measured. V3 and V4 fail (family TRT/TRkT spatial error > 0.15 on PRISM/RSPH). The RSPH seed 12801 beyond_C4 miss.
- **conflicts**: Conflicts with the owner-approved WL130 direction ('Do not select an independent object-level optical MLP as the primary development architecture'). Overlaps C2 in function. Name collisions with WL128 C2a/C2af/C3a.
- **effort_risk**: High if integrated: per-object retraining, unfixed batch-shape nondeterminism, 2.3 MB per object.
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Superseded by the WL130 interface response and excluded as primary by the owner's direction. Keep the checkpoints frozen as a historical comparison arm (WL130 Stage E records their identity before and after).

### WL128 C1 scalar (patch,bin)->(patch,bin) table per family (ScalarTable)

- **worklog**: WL128 (control in WL130)
- **paths_entry_points**: experiments/ecro_opt128/arms128.py ScalarTable L284 (from_table, apply, fly), scalar_source L104; stage130.wl128_c1 L75.
- **revision**: 51c2f049
- **responsibility**: Native-compatible scalar optical response built from uniform-radiance input cells with all orders of exact physics.
- **state_io**: s [NP*64, 3] -> b [NFAM, NP*64, 3]; T [NFAM, nc, nc, 3] float32.
- **conventions**: Uniform radiance within cells
- **training**: none (tabulated from exact physics)
- **params**: tabulated
- **geometry_needs**: Ports
- **runtime_deps**: torch
- **checkpoints**: results/opt128/stageBC/<fx>/C1_table.pt: PRISM 38.5 MB (c36dd993…), SLAB 283.9 MB (7e7ba456…), SPH 201.3 MB (ff214d39…), RSPH 201.3 MB (336f8b3a…). All exist and match stageC.json c1_sha256.
- **qualification_scope**: Control
- **known_failures**: C1 bias_3.125 0.12-2.22 in WL130 (it loses position within the cell).
- **conflicts**: none
- **effort_risk**: n/a
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Measured inadequate. Retain the artifacts only as the frozen scalar control.

### WL128 B2/B2f explicit two-sided lattice composition and B4/B4f CorrTable

- **worklog**: WL128
- **paths_entry_points**: experiments/ecro_opt128/arms128.py arm_b2 L180, CorrTable L225 (eval), project_to_face L270; eval130 B2 branch L145.
- **revision**: 51c2f049
- **responsibility**: B2: exact interface physics with an interior outgoing state on the INT/INTF lattice and Neumann orders. CorrTable: exact smooth branches stored at the input-lattice nodes, interpolated multilinearly over nodes that share the exit face.
- **state_io**: Writes to arms128.Sink. B2 returns a ledger dict (no per-order record in WL130).
- **conventions**: Flux moments
- **training**: none
- **params**: none
- **geometry_needs**: Ports and convex Domain
- **runtime_deps**: torch
- **checkpoints**: n/a. CorrTable is built at runtime (2.0-5.5 GB).
- **qualification_scope**: B2f matches the oracle except PRISM at FIX/H1 (TIR resampling: TRT -21 % / +19 %). WL130 B2 bias_3.125 0.05-0.57.
- **known_failures**: Spreads caustics; prism TIR critical-angle resampling.
- **conflicts**: Superseded by the atom state.
- **effort_risk**: n/a
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Keep B2 only as the frozen explicit-composition control. CorrTable is smooth-only and memory-heavy, and is not a framework candidate.

### Exterior flight and receiver harness (scene128 atoms/beam_atoms/fly, compose130.Sink, arms128.Sink, render128 Stage D readout + Mitsuba Q / native N references)

- **worklog**: WL128 (reused by WL130 with the Amendment 1 reference-reuse fix)
- **paths_entry_points**: experiments/ecro_opt128/scene128.py atoms L148, beam_atoms L164, fly L197, bin_index L186, beam_pair L274, held_lights L315. experiments/ecro_mch130/compose130.py Sink L75 (put L82), new_sink L101. experiments/ecro_opt128/render128.py reference_q L96, native_n L100, first_hit L127, opt_readout L160. stage130.stage_d L394 (reference reuse L433-437).
- **revision**: scene128/render128 51c2f049; compose130 a5b2e9dd; stage130 1431edb5
- **responsibility**: Emitter light atoms on the domain boundary (flux = L cos Omega A / N). Exact flight of exit atoms to the analytic D01 room (geom121.room_hit with emitter blocking; the open front is lost). Receiver flux maps per 0.78125 cm bin. OPT1/OPT2 camera readout (rho/pi E at camera vertex 1 and one cosine bounce). Reference Q is Mitsuba 3.5.1 path, or volpath for the prism; native N is tracer_d01.render_b.
- **state_io**: Receiver maps [NFAM+1 = 5, NBIN = 589,824, 3] flux per bin (irradiance = flux/HB_R^2). Order maps [9, 36,864, 3]. xb [9, NP*64, 3] scalar exit histogram. opt_readout(maps) -> OPT [2, NFAM, res, res, 3].
- **conventions**: World coordinates via pl.rigid. Lambert receivers only. The camera ignores rays that hit the domain or the emitter: the domain's own appearance is outside WL130 scope; WL130A adds it.
- **training**: none
- **params**: none
- **geometry_needs**: Hard-wired D01 room box and a single sphere emitter (geom121 / common_d01).
- **runtime_deps**: mitsuba 3.5.1 + drjit 0.4.6 (render128 imports them at module load); D01_LOOP_RECORD=0 is required on the local RTX 5080 (render128.py L26); Windows venv path in run130.sh. Concurrent Mitsuba Stage D processes stalled for 51 min (Amendment 1, unattributed).
- **checkpoints**: References: results/opt128/stageD/<fx>[_moved]/images_<cam>.npz (5.0 GB total; reused by WL130 for SLAB, PRISM, SPH, RSPH, SPH_moved and RSPH_moved). PRISM_moved and SLAB_moved references are rendered in results/mch130/stageD/.
- **qualification_scope**: G_D on all fixtures. The unowned residual Q - N - B0 is shared by every arm, at 7-41 % of the ROI optical difference.
- **known_failures**: Amendment 1 defect: the reference-reuse comparison of tuples vs lists, fixed in JSON form. The ledger counts exits that miss the room as 'exit'.
- **conflicts**: Production external geometry coupling is a separate track. These receivers cannot feed WL126D H2 receivers (P1/Pm projection on cohort geometry).
- **effort_risk**: High effort to generalise; low value beyond evaluation.
- **disposition**: DEFER
- **disposition_reason**: This is an evaluation harness bound to the analytic D01 room. External coupling to general opaque receivers belongs to the separate production external coupling track. Keep it as the WL128/WL130 evaluation path.

### OpaqueK / OpaqueChain wrapper of the WL126D learned H2 Sender (opaque regression)

- **worklog**: WL130 (wraps WL126D)
- **paths_entry_points**: experiments/ecro_mch130/opaque130.py OpaqueK L43 (from_checkpoint L61, respond_moments L69), OpaqueChain L76 (couple L84, project L88, receive L92, transport L96), regression L151. Imports experiments/ecro_dft126d/learn126d.py (Sender L154, forward L195: x [B, n_is, n_ia, 3] -> b [B, n_os, n_oa, 3]; Group.couple L364 -> y [B, H, 3]; Group.project L370 -> e P4L [B, n_recv, 64*441, 3] or P1 [B, n_recv, 64, 3]).
- **revision**: opaque130 a5b2e9dd
- **responsibility**: Declares the opaque side of the interface (exterior only, no transmission, no interior port) around the unchanged WL126D sender, coupling and receiver. It adds no computation.
- **state_io**: H2 moments in and out (see the signatures above). No atom input or output.
- **conventions**: WL126D functional states: source 7x7 spatial x 3x3 angular hat moments; outgoing local441.
- **training**: WL126D (frozen)
- **params**: WL126D FLOOR group FF/SS modular seeds 1268101/1268102
- **geometry_needs**: WL126D cohort geometry (Group)
- **runtime_deps**: Sets torch.cuda.set_per_process_memory_fraction(0.4) at import (opaque130.py L30). The WL126D path uses non-deterministic CUDA sparse CSR @ dense products (P1 rerun diff 4.8e-7).
- **checkpoints**: results/dft126d/stageC1/checkpoints/FLOOR__{FF,SS}__modular__{1268101,1268102}.pt (85,229 B each) and receiver_E2_T0_opaque_{F,S}.pt; all exist locally.
- **qualification_scope**: Regression: b/y/T given e are bitwise; end-to-end within the rerun control; metric rel diff <= 1.5e-7; FLOOR group only (V9 scope).
- **known_failures**: Not composed with dielectric atoms anywhere.
- **conflicts**: The opaque state representation (moments) is incompatible with the dielectric atom input without an adapter.
- **effort_risk**: High: the integration value is the missing H2 -> atom / atom -> H2 bridge, not the wrapper.
- **disposition**: DEFER
- **disposition_reason**: This is a regression scaffold only. The unified opaque+dielectric composition it names was never implemented or measured (WL130 unresolved: 'The WL126D learned opaque sender was not composed with the dielectric state here').

#### Interface facts

ACCEPTING AN EXTERNAL INCIDENT STATE (opaque H2 sender -> dielectric):
1. The only dielectric entry point that is validated end to end is compose130.compose_atoms(pl, K, sink, Pb, f, d_in, flux, gen, ord_max=64, entry=True) -> Ledger (compose130.py L109; entry is unused). An external field must arrive as exterior incident ATOMS in object-local coordinates: Pb [n,3] float64 on the boundary, f [n] long (constraint index), d_in [n,3] unit direction travelling towards the surface (= -w, where w points from the surface toward the source), flux [n,3] float64 RGB in W (per atom, already divided by the sample count). To convert world rays use pl.rigid.to_local_p / to_local_d (optics128.Rigid L53).
2. The existing opaque -> dielectric converter is couple130.bounce_atoms(pl, lt, n, gen, room) (couple130.py L90). It needs only room.lookup(face, u, v) -> L [n,3]: the outgoing radiance of the opaque surface hit along a cosine-sampled outward direction from an area-uniform boundary point, with flux = L * pi * A_boundary / n. Today 'room' is RoomState, the physical Lambert direct-only radiance per 3.125 cm cell (L58). An H2 adapter would have to supply a directional L(x, -w) query from the WL126D outgoing state, b [B, n_os, n_oa, 3] local441 moments on cohort patches. No such query exists, and WL126D's own coupling (Group.couple -> y [B, H, 3] hit values on precomputed relation rays) cannot be evaluated at arbitrary points. Design constraint measured in WL130 development finding 3 (B4m): the gathered field must stay as atoms at dielectric ports; projecting it onto SRC 7x3 moments costs bias 0.022-0.110.
3. An H2-compatible moment entry exists but is measured inadequate: compose130.compose_moments(pl, K, sink, lat_src, lat_int, lat_ext, alpha [NP*64*per, 3], N, gen) (L168), with alpha encoded by arms128.encode_source(pl, lat, Pb, f, d_in, flux) (L95). Its lattices are defined on the DIELECTRIC's own ports (ports128), not on WL126D cohort patches.
4. The per-interaction primitive for custom compositions is K.interact(d, n_out, inside: bool scalar, gen) -> (w_r, wt_r, w_t, wt_t, tir) (response130.py). The weights are colourless flux throughputs; RGB lives in the flux.

RETURNING AN OUTGOING STATE TO AN OPAQUE RECEIVER (dielectric -> opaque):
1. compose_atoms emits every exit through sink.put(fam, og, o, w, flux, tir=None, face=None) and uses no other sink method (compose130.py L117, L138). A duck-typed capture sink can therefore collect exit atoms per order: o [m,3] object-local boundary point, w [m,3] outward direction, flux [m,3] RGB W, fam ∈ {0 R, 1 TT, 2 TRT, 3 TRkT}, og order group 0..8. Convert with pl.rigid.to_world_p / to_world_d. This is the exact hook for an outgoing atom state.
2. The current sinks are compose130.Sink (L75), which flies immediately to the analytic D01 room via geom121.room_hit and deposits into receiver flux maps [5, 589,824, 3] at HB_R = 0.78125 cm, order maps [9, 36,864, 3] at 3.125 cm and xb [9, NP*64, 3]; and arms128.Sink (L113, fly mode or projection onto an OUT local441 lattice on dielectric ports). The only implemented opaque consumer is Lambertian irradiance on D01 room bins, read by render128.opt_readout (L160) as rho/pi * E. No adapter produces the WL126D receiver incident state e (P4L [B, n_recv, 64*441, 3] / P1 [B, n_recv, 64, 3]; learn126d Group.project L370).
3. The flow is one-way. Dielectric outputs never feed back into the room state (no dielectric -> room -> dielectric loop), and only one domain per scene is supported (no inter-domain flight).

STATE FLOW IN WL130 (eval130.run_config L72):
- Sources (_atoms L50): light -> scene128.atoms; beam -> beam_atoms; bounce -> couple130.bounce_atoms with room=None (B0) or RoomState (all other arms); mix = light + bounce.
- Atoms are evaluated in batches of 2^18 per half, with flux scaled by nb/n_half. B4/C2/C4 call compose_atoms; the moment arms accumulate alpha and compose after the loop.
- Each arm has its own generator stream (stream_seed L44). B4 replays B0's stream.

CONVENTIONS:
- Flux (importance) transport; the eta^2 radiance factor is not applied and cancels only for closed air-medium-air excursions.
- Beer attenuation exp(-sigma_a * t) per channel per chord.
- Order groups: R, then k = 0..6, then k >= 7.
- Ledger closure ~1e-16.
- Everything is float64 except the learned networks: float32 GEMM, cast back to float64.
- Ports: 64 bins (4 cos rings x 16 azimuth). Lattices: SRC (7,3) per 441, SRCF (7,7) 2401, OUT (3,7) 441, OUTF (5,11) 3025.

FLOAT32 BATCH-SHAPE ISSUE:
- WL128 C3 (learn128.Learned.eval L295) evaluates the 4x384 network on variable-size chunks. cuBLAS kernel selection by row count changed outputs by up to 4.6e-5 (PRISM, 53,241 vs 26,620 rows), which failed the frozen 1e-9 superposition test (V8 NOT_SUPPORTED). The post hoc fixed 4096-row block control gives 6.5e-17. SLAB and SPH were bit-identical.
- WL130 LearnK always evaluates through Net.eval_fixed (response130.py L161, BLOCK = 4096 at L36), so it is batch-invariant by construction. tests130.t_linearity reports the unblocked diagnostic (0.0 for the small test net on PRISM/SPH).
- Any integration that calls Net.forward directly, or C3 without fixed blocks, reintroduces the effect.
- Rough LearnK and PhysK remain stochastic: superposition holds only in distribution, and random consumption depends on the batch partition.

GLOBAL SIDE EFFECTS AT IMPORT:
- geom121 sets torch.use_deterministic_algorithms(True) and CUBLAS_WORKSPACE_CONFIG; optics128 resets deterministic to False.
- common128 calls torch.cuda.set_per_process_memory_fraction(0.85) (OPT128_GPU_MEM_FRACTION; MCH130_GPU_MEM_FRACTION through common130); opaque130 sets 0.4.
- render128 imports mitsuba/drjit and monkey-patches tracer_d01.scene_dict (render128.py L79).
- The stage drivers exit with os._exit to avoid the Dr.Jit 0.4.6 jit_shutdown segfault.

ENVIRONMENT: external/8dna26/.venv-cu128 (Windows layout Scripts/python.exe): Python 3.11.9, torch 2.8.0+cu128, CUDA 12.8, mitsuba 3.5.1, drjit 0.4.6, all present locally. WL128 and WL130 ran on the local RTX 5080, with no machine-name asserts in code. Peak memory: <= 3.9 GB per WL130 B/C process, 5.5 GB in Stage A.

CHECKPOINT VERIFICATION: I ran sha256 on all 4 WL130 C2 checkpoints, all 8 WL128 C3 checkpoints and all 4 C1 tables locally; every value matches results/mch130/stageT/stageT.json and stageC/<fx>/stageC.json. Protocol sha256 values: mch130 11b3260f57975a981c76ffab96cd411805539bf6f64387c6014182d72709160d; opt128 93c614c5e0d806c89c7b9ee83f503979518e7a89bfb241e639e69c2712b1ba6c. Raw results are local and gitignored: results/mch130 69 GB, results/opt128 54 GB. Reviewer packages: evaluation/128 and evaluation/130 (manifest.json present).


#### Open questions (audit)

- No implementation exists that evaluates the WL126D learned opaque H2 outgoing state (local441 moments on cohort patches) as a directional radiance query L(x, ω) at arbitrary room points. That query is what couple130.bounce_atoms needs to turn an H2 sender into dielectric incident atoms. It has never been built or qualified; WL130 V9 covers only a wrapper regression on the FLOOR group.
- No adapter exists from dielectric exit atoms (the sink.put hook) to the WL126D receiver incident state (P1 / P4L via Group.project on precomputed relation hits). Whether exits should be flown to cohort patches, or splatted into relation hit values y, is undecided and unmeasured.
- LearnK checks only the rough/smooth class against the domain, not ior or alpha (response130.py L199). Both networks were trained only at ior 1.5 (smooth) and ior 1.5 / alpha 0.1 (rough). Behaviour at any other material is untested, and nothing guards against it.
- Rough LearnK has no density. Camera-side NEE/MIS or light-direction evaluation would need a network-contract change (WL130A V5 0.82-0.86, V15 3.95x cost). Whether the unified framework requires BSDF eval/pdf is an integration-protocol decision.
- Learned composition costs 5.4-10.7x the physical one (Python loop over 4096-row fixed blocks in Net.eval_fixed). Whether batch invariance can be kept with a vectorised or graph-captured evaluation is untested.
- Scope limits that every candidate inherits: convex analytic domains only (Domain.leave), a single optical domain per scene, no non-convex / nested / multi-medium / mesh (BMW27) support, the analytic D01 room as the only receiver geometry, and a direct-only Lambert RoomState (no multi-bounce room light into the medium; unowned residual Q − N − B0 at 7–41 % of the ROI optical difference).
- WL128 C3: PRISM rendering and rigid-edit behaviour were never measured, and the float32 batch-shape superposition failure was explained only post hoc. Re-evaluating it under a shape-invariant contract would be a protocol change and is the owner's decision.
- Arm labels collide across WL128 and WL130 (B4 = CorrTable vs PhysK atoms; C2 = projected C3 vs LearnK; C4 = exact R+TT vs PriorK). A frozen integration protocol needs unambiguous candidate identifiers.
- Whether ports128.Lattice (dielectric ports) is numerically equivalent to WL126D ports126 local441/SRC semantics has not been tested. The two use different port partitions.
- Global torch state set at import (deterministic algorithms toggled by geom121 and then optics128; per-process memory fraction 0.85 or 0.4) makes behaviour depend on import order inside a combined framework process.
- The four-process Mitsuba Stage D stall that led to WL130 Amendment 1 is not attributed.


## WL130A camera-visible optical readout and global path accounting (experiments/ecro_cam130a: scene130a, walk130a, camopt130a, stage130a, eval130a, verdict130a, tests130a), and how it composes with the native renderer N (tracer_d01.Ctx.render_b) and the WL128/WL130 OPT receiver-map readout. Audited read-only at HEAD e6ede631. Frozen code revision for every ecro_cam130a module is d350c4fe; the post hoc diag130a*.py files are e6ede631. Upstream modules: tracer_d01 42ffdff9, render128/optics128/scene128 51c2f049, response130/couple130/compose130/eval130/common130 a5b2e9dd, stage130 1431edb5.


### EMIT: exact direct-emitter readout (EMITVIS fix)

- **worklog**: WL130A (Stage A audit item 1; V1 SUPPORTED)
- **paths_entry_points**: experiments/ecro_cam130a/camopt130a.py:297-320 camera_half(): cls==2 -> emit.index_add_(pix, Ltab[lidx]/spp). Classification comes from scene130a.py:253-278 first_hit_ml(pl, lt, o, d) -> (cls, face, u, v, p, lidx), which tests every emitter sphere. The tracer_d01 counterpart is the EMITVIS bucket B_EMITVIS=1 in Ctx.camera() (tracer_d01.py:47-49, 255-266, direct = all_delta & emitter_hit).
- **revision**: d350c4fe
- **responsibility**: Radiance L of the first-hit emitter sphere for camera samples whose first hit is an emitter. Exact: black BSDF, constant radiance, no sampling of the emitter surface. The pt86 render_b loop and opt_readout give 0 on these samples.
- **state_io**: In: camera rays (torch, analytic pinhole cam_chunks camopt130a.py:48-61, render128.cam_frame convention); scene.lights list [{'pos','L'}]. Out: emit [res,res,3] linear HDR RGB, mean over spp; cover [res,res,4] (miss, domain, room, emitter fractions).
- **conventions**: Radiance in Mitsuba RGB units (emitter L, e.g. 60 white). The pixel box filter comes from jittered pinhole rays, row 0 at the top. Emitter radius is S.R_LIGHT=C.R_LIGHT (0.15 m per protocol). A light with L=0 still occludes.
- **training**: none
- **params**: none
- **geometry_needs**: Emitter sphere centres and radius. The analytic room box and open front plane (render128.first_hit logic). The optical domain enter() test.
- **runtime_deps**: torch (float64 on cuda via optics128/geom121 DT/DEV); no Mitsuba.
- **checkpoints**: n/a
- **qualification_scope**: 16 WL130A scenes x 2 views. EMIT bias 0.0000-0.0001 for B2/B3; B1 (original WL130 frame) bias 1.0.
- **known_failures**: None measured. Uses its own torch camera sampler, which differs from the Mitsuba sensor used by N_room, so coverage at the emitter silhouette is estimated by independent samples.
- **conflicts**: In tracer_d01.camera() the EMITVIS bucket also holds camera -> delta-only chain -> emitter. In WL130A that path is carried by CAM kind 'emit' on smooth spheres, not by EMIT. A global partition must decide whether CAM-smooth-emit is EMITVIS or GI.
- **effort_risk**: Low effort, low risk.
- **disposition**: INTEGRATE
- **disposition_reason**: Exact, trivial, and required for any camera-visible emitter. It needs only an explicit EMITVIS/event-0 label in a global partition.

### First-hit ownership frame assembly (N_room + OPT_room + EMIT + CAM) with native split render_n_split

- **worklog**: WL130A (correction; V10/V11 SUPPORTED)
- **paths_entry_points**: walk130a.py:26-63 render_n_split(ctx, spp, seed, chunk=64, depth=MAXD) -> (N_room [res,res,4,3] = events 1, 2, 3+, total; N_obj [res,res,3]). eval130a.py:48-61 frames(z). eval130a.py:64-75 separated(z, arm, src). stage130a.py:143-213 stage_render(). Arm wiring stage130a.py:28-29 (MAP_ARMS, CAM_SRC) and 137-140 arms_for().
- **revision**: d350c4fe
- **responsibility**: Each camera sample is owned by the class of its first hit. Room-first: N_room (pt86 paths whose camera vertex 1 is a room surface) plus OPT_room from the arm's receiver maps. Emitter-first: EMIT. Domain-first: CAM, which replaces N_obj. N = N_room + N_obj holds exactly because one sampling pass produces both (objf mask set at k==1, walk130a.py:38-39).
- **state_io**: Input npz arrays per view and half h: Nroom{h} [512,512,4,3]; Nobj{h}; OPT{h}_{B0|C2_s13001|C2_s13002}_{fix|bounce} [512,512,2(OPT1,OPT2),3]; EMIT{h}; CAM{h}_{B2|B3_s13001|B3_s13002|B4} [512,512,16,3] (index tag*4+kind); cover{h}; cls{h}; QD{h} [512,512,8,3]; Q{h}. Output: one frame per arm and half.
- **conventions**: EXACT WL130A FRAME (eval130a.py:53-60), per half h, with Nr = Nroom[...,3,:] (sum of R0 events 1, 2, 3+ of room-first pt86 paths) and ropt(a) = sum over the OPT1/OPT2 axis of (OPT_a_fix + OPT_a_bounce):   B2 = Nr + ropt(B0) + EMIT + sum_c CAM_B2[c]   B3_s = Nr + ropt(C2_s) + EMIT + sum_c CAM_B3_s[c]   B4 = Nr + ropt(B0) + EMIT + sum_c CAM_B4[c]   B1_s = Nr + Nobj + ropt(C2_s); B1_phys = Nr + Nobj + ropt(B0) (original WL130 frame) Here CAM[c] = sum over exits with tag in {R,T0,T1,T2p} of T_exit(arm, RGB) x {Le (emitter), Ln (walk_pt86 native from x), OPT_fix(x) = rho(x)/pi E_fix(x) + rho(x) rho(x2)/pi E_fix(x2), OPT_bounce(x) likewise}. separated() labels Nroom e1+e2 'native_LOW', Nroom e3+ 'native_TAIL', and 'optical_HIGH' = OPT_fix + OPT_bounce (room-first) + all CAM, so complete_frame = EMIT + Nr + optical_HIGH. The 'optical_HIGH' label is NOT an R0 event partition (see interface facts). V10 checks 'LOW = native events 1+2 of N_room' by convention only (verdict130a.py:277-297 checks tests and the N identity).
- **training**: none
- **params**: none
- **geometry_needs**: Mitsuba scene (tracer_d01.scene_dict wrapped by scene130a.scene_dict_ml) for N_room. Analytic torch geometry for OPT, EMIT and CAM ownership.
- **runtime_deps**: Mitsuba 3.5.1 cuda_ad_rgb, Dr.Jit 0.4.6, torch 2.8.0+cu128 (external/8dna26/.venv-cu128). D01_LOOP_RECORD=0 is required on the local RTX 5080 for mi.render (tracer_d01.py:35-41). It affects the Q reference, not the Python-loop walks. run130a.sh hard-codes the Windows venv path Scripts/python.exe and runs one GPU process at a time. GPU memory fraction is 0.85 (common128.py:10-12). chunk_for() is sized for a 16 GB card (render128.py:86-93).
- **checkpoints**: Uses WL130 checkpoints (see the CAM candidates) and receiver maps. Raw outputs are local: results/cam130a/ (8.8 GB): scenes/<16>/images_V{0,1}.npz (83-95 MB each, B_SPH), maps.pt (212 MB), render.json, maps.json, analysis.json, verdict130a.json, tests/tests.json, resource/resource.json, diag/. Reviewer package: evaluation/130A/ with manifest.json sha256.
- **qualification_scope**: One D01 room, convex homogeneous fixtures (SPH, RSPH, SLAB, PRISM, tinted spheres), 1-3 sphere emitters, 2 views, 512^2. All 32 scene-views are reference-qualified. nsplit max diff <=1.5e-7. N_obj is only 0.1-0.6% of N (tests.json). Pure-room preservation is exactly 0.0 (wiring check).
- **known_failures**: (1) Signed residual Q - B2 is positive in every region and scene (analysis.json residual_ref_minus_arm): OBJ +0.2 to +1.4%, SURR +0.3 to +1.7%, CAUSTIC +1.9 to +7.7%. Families are missing (see the OPT candidate), and these missing families could mask any double count. (2) Two independent camera samplers: N_room uses the Mitsuba sensor and OptiX float32 first hit; EMIT, OPT and CAM use the torch analytic cam_rays and first_hit_ml. Ownership is consistent only in expectation, and silhouette mismatches show up in the ring metrics. (3) V6 fails on A_SLAB/A_PRISM V1 (correspondence 0.918/0.946), shared with the physical arm. (4) V8 fails on C1_RGB CAUSTIC chroma 0.030 vs floor 0.011; the cause sits in the unchanged room-first readout.
- **conflicts**: Any integrator that uses the full N (render_b total) together with CAM double counts N_obj; only N_room may be combined with CAM. Inherits the suspected OPT/native overlaps (BOUNCE family R; rough FIX family R) described under the OPT candidate.
- **effort_risk**: Medium effort. Risk is medium-high: a global event partition, a single camera sampler (or a proof of ownership consistency), and deduplication of OPT families against native paths are all required.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: First-hit ownership is the only mechanism shown to remove the black-emitter and dark-glass failure, and it preserves the room-first frame exactly. It lacks a global R0 event index and carries inherited overlap risks that must be resolved before freezing a unified frame.

### Smooth camera-side optical excursion (shared analytic Fresnel chain)

- **worklog**: WL130A (V2, V3, V4 SUPPORTED; resource 2.10x)
- **paths_entry_points**: camopt130a.py:152-217 smooth_chain(pl, Ks{arm:K}, ol, dl, ord_max=64, stop=1e-9) -> (Exits, trunc{arm:[3]}, calls{arm:int}). Exits class camopt130a.py:133-149 (P, w, tag, sid, plen, thr{arm}). Called from camera_half camopt130a.py:326-332 when pl.dom.alpha==0 and smooth_group.
- **revision**: d350c4fe
- **responsibility**: Domain-first camera ray. Kinematics: one analytic mirror/Snell chain shared by all arms, with directions from the first arm's prior. Branches: entry reflection R; entry transmission; interior reflections with Beer exp(-sigma_a t) per channel on each chord; exit transmissions T_k after k internal reflections, masked under TIR. Every exterior exit is flushed with the arm's throughput.
- **state_io**: In: object-local camera origins and directions for domain-first samples (ol, dl), plus one K per arm. Out: exits in object-local coordinates: point P, outgoing direction w (propagation away from the domain), tag (0=R, 1=T0, 2=T1, 3=T2+ i.e. min(k,2)+1), sid (sample index), plen (interior path length), thr{arm} [m,3] RGB throughput. Also per-arm truncated weight (sum of per-lane throughputs, not normalised by spp) and invocation counts.
- **conventions**: The response is evaluated in the LIGHT direction on the camera chain (camopt130a.py:16-21, 170-175, 203-206): - entry R = K(d, ext).R - entry T = K(-w_t, int).T - interior R = K(D, int).R - exit T = K(-w_out, ext).T K weights are scalar flux throughputs (importance transport; no eta^2, WL128 convention). The (n_cam/n_cont)^2 factor cancels because camera and continuation are in air. The stop rule uses the physical chain importance (1-F) x prod(Fresnel x Beer), so it is arm-independent: the shared chain equals per-arm chains to <=2.7e-15. Zero-weight TIR lanes are still recorded as exits and continued. RGB enters only through Beer; K is colourless.
- **training**: Consumes the frozen WL130 LearnK SMOOTH network. The learned part is the per (cos_i, side) energy split (tau_R, tau_T), passive by construction. Mirror/Snell/TIR come from the analytic prior (response130.py:40-54, 176-189, 194-245).
- **params**: Frozen: results/mch130/stageT/C2_SMOOTH_seed13001.pt (43,317 B, sha256 a738031d...c570c, param_hash f8b7c31b...207f) and C2_SMOOTH_seed13002.pt (sha256 d01fa73d...9247, param_hash 260e188d...2382). Net: 3x64 SiLU MLP on 21 features (response130.py:144-173). Hashes are recorded unchanged in render.json.
- **geometry_needs**: Convex optical domain with enter/leave/normal in object-local coordinates (optics128.Domain), rigid placement, ior. Assumes no self re-entry. A degenerate interior chord ends the lane and its weight is counted as truncated.
- **runtime_deps**: torch only (float64 geometry; float32 network via eval_fixed in fixed 4096 blocks for batch-invariant GEMMs).
- **checkpoints**: Present locally (results/mch130/stageT/*.pt, plus stageT.json and log.txt). Hashes computed in this audit match render.json.
- **qualification_scope**: SPH, SLAB, PRISM, TSPH/TSPH2 (tinted), C1/C3 colour scenes. Components vs QD on OBJ: R 0.980-0.997, T0 0.985-0.998, IR 0.971-1.002 for physical and learned arms. Learned excursion minus physical excursion (B4-B2) OBJ bias <=1e-4, so on smooth interfaces the learned arm carries almost no information beyond the physical control.
- **known_failures**: (1) Torch vs Dr.Jit exit-class agreement is 0.60-0.90 on A_SLAB/A_PRISM. Post hoc it is fully explained by zero-weight tangent TIR lanes (throughput-weighted disagreement 0.0); those lanes still cost continuation work. (2) Truncated weight on A_SLAB V1 is about 18 units vs 0.03-0.07 on V0; its role in the V6 failure was not tested. (3) The T2p tag lumps k>=2, so an exact event index is lost.
- **conflicts**: Replaces N_obj; it must not be combined with full N. Continuation (walk_pt86 + room_opt) carries the OPT/native overlap risk.
- **effort_risk**: Low-medium effort, because the K interface interact(d, n_out, inside, gen) is generic. Risk is low for physics. Adapter needs: exact k per exit, an event offset for continuation, skipping zero-weight TIR exits, and an extension for non-convex or multiple domains.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Physically qualified and arm-agnostic. It needs event indices and convex/multi-domain generalisation to fit a unified partition.

### Rough camera-side excursion (adjoint use of the forward sampler)

- **worklog**: WL130A (V5 CONDITIONALLY_SUPPORTED; V15 cost 3.95x)
- **paths_entry_points**: camopt130a.py:220-260 rough_excursion(pl, K, a, ol, dl, gen, ord_max=64, stop=1e-9) -> (Exits, {a: trunc}, {a: calls}), called per arm from camera_half camopt130a.py:333-338. Learned sampler: response130.py:204-245 LearnK.interact (Student-t facet slopes, NRETRY=8). Physical: response130.py:108-120 PhysK -> optics128.rough_interact (GGX VNDF splitting, weights F*G1 and (1-F)*G1).
- **revision**: d350c4fe
- **responsibility**: Rough-interface camera excursion. Each interact call returns BOTH branches (deterministic split, one sampled direction per branch). The R exit and transmitted exits are flushed; the interior reflection continues. Beer is applied per chord. The arm-dependent stop is per-lane throughput <1e-9 or 64 orders.
- **state_io**: Same Exits format as smooth_chain. Exits are kept only where the branch weight is >0.
- **conventions**: K is called with the CAMERA direction as the incident propagation direction (adjoint use). This assumes reciprocity of the flux-throughput response. That holds physically: for air->glass->air the eta^2 factors cancel, and the VNDF weight with the camera as wi is the standard path-tracing estimator. For the learned response it is assumed, not trained or tested. Neither side exposes a density, so camera-side NEE and MIS through the rough interface are impossible. Emitter radiance reaches CAM only when a sampled exit ray hits the emitter. Learned rough returns tir=0 always and tau>0 always (sigmoid), so every interaction emits nonzero exits and chains run to the 1e-9 stop or the 64-order cap.
- **training**: WL130 learned medium-aware H2 response, ROUGH material. The network outputs total and split plus per-branch Student-t slope location, scale and tail index nu. It was trained in WL130 Stage T in the forward (light) direction; details are in WL130 stage130/learn130 and are not re-audited here.
- **params**: Frozen: results/mch130/stageT/C2_ROUGH_seed13001.pt (45,863 B, sha256 b8076e21...2248, param_hash c845e7ef...dc16) and C2_ROUGH_seed13002.pt (sha256 bcbca36b...df45, param_hash f2654baa...a0).
- **geometry_needs**: Convex domain, alpha>0 (O.RSPH_ALPHA=0.10), ior, normals.
- **runtime_deps**: torch; a generator gc seeded seed+7.
- **checkpoints**: Present locally; hashes match render.json.
- **qualification_scope**: A_RSPH, B_RSPH, C4_RTSPH. Learned components vs QD: R 0.985-0.994, T0 1.004-1.012, IR 0.822-0.863. Physical IR 0.978-1.004. B4-B2 OBJ bias 0.005-0.013. C4_RTSPH IR |ratio-1| up to 0.21 causes the V5 failure at the 1x tier.
- **known_failures**: (1) Learned internal-reflection deficit of 14-18%; cause unresolved (sampler density, the NRETRY fallback to the macro direction, wrong-side mirroring, or untested reciprocity). (2) Cost: invocations 15.6M vs physical 4.6M and exits 15.6M vs 2.3M (resource.json, B_RSPH 512^2 32 spp), camera side 3.95 s vs 1.00 s. (3) Truncated weight about 12.4-12.7 units learned vs 5.4-7.9 physical (render.json). (4) Variance: no NEE to the emitter on the camera side.
- **conflicts**: Overlap risk with native rough NEE (see the OPT candidate): native render_b performs NEE at rough dielectric vertices reached by front-side reflection.
- **effort_risk**: Medium effort. High risk for the learned arm: the contract gap (no density, MIS or NEE) cannot be closed without a new learned density or evaluation interface.
- **disposition**: DEFER
- **disposition_reason**: The physical adjoint path is qualified, but the learned rough response is only conditionally supported (IR deficit), costs 3.95x, and has no density for NEE/MIS. Keep the PhysK adjoint excursion as a physical control until a density-exposing interface exists.

### Exit continuation: native pt86 walk from arbitrary rays + receiver readout at the exit hit

- **worklog**: WL130A
- **paths_entry_points**: camopt130a.py:269-293 continuation(scene, ctx_dj, pl, ow, ww, Es_arms, gen, seed_native, batch=1<<21) -> (Le [m,3], Ln [m,3], opt{arm:{kind:[m,3]}}, diag). walk130a.py:66-96 walk_pt86(scene, obj_ptr, o np[n,3], d np[n,3], seed, depth=64) -> (L [n,3] float64, cls [n] in {-1 miss, 0 domain, 1 room, 2 emitter}). camopt130a.py:71-88 room_opt(pl, face, u, v, p, Es, gen).
- **revision**: d350c4fe
- **responsibility**: Radiance arriving back along each exterior exit ray. Emitter hit gives L (exact, Le). Room point x gives the native pt86 radiance from x (NEE at x and onward; no emission at hits; transmission ends the path; glass occludes shadow rays) plus the arm's optical receiver radiance at x: rho(x)/pi E(x), plus one cosine-sampled bounce rho(x) rho(x2)/pi E(x2) for each of FIX and BOUNCE. Miss gives 0.
- **state_io**: In: world exit rays (ow, ww), Es_arms {arm: {'fix': [NBIN,3], 'bounce': [NBIN,3]}} irradiance. Out: per-exit RGB radiances, combined by the caller as thr x value / spp into CAM components.
- **conventions**: walk_pt86 starts 0.1 mm along w (float32 OptiX must not re-hit the convex source domain). Torch classification starts at 1e-7 along w. The two classes are compared (class_agree_torch_drjit) but not gated. Ln is arm-independent within a group. The OPT rho2 bounce samples one direction per exit.
- **training**: none (consumes the learned receiver maps)
- **params**: none
- **geometry_needs**: Mitsuba scene with the object pointer (ctx_dj.scene, ctx_dj.obj). Analytic room bins (scene128.bin_index, HB_R = 0.78125 cm).
- **runtime_deps**: Mitsuba/Dr.Jit (Python-loop walk, TD.Rng PCG32, evaluated scatters), torch.
- **checkpoints**: n/a
- **qualification_scope**: As for the frame. Exit-class agreement >=0.99993 except slab/prism (zero-weight TIR lanes).
- **known_failures**: walk_pt86 is a physical stand-in for the native renderer. It has no event split, so it cannot place continuation contributions into LOW/HIGH. Paths beyond FIX/BOUNCE at x and x2 are missing (see OPT).
- **conflicts**: In the unified framework the native radiance at x would come from the ECRO native operator (physical LOW plus learned Q/P global tail), not from a physical pt86 walk. Overlap of 'native' and 'bounce'/'fix' kinds is inherited (see OPT).
- **effort_risk**: Medium effort: an event-offset-aware walk, plus replacing walk_pt86 with a native-renderer radiance query at arbitrary rays. Medium risk.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: The continuation structure is necessary for camera-visible glass. walk_pt86 itself should be kept as the physical control, and the integrated path should query the native renderer with an explicit event offset.

### Room-first OPT receiver-map readout (OPT1 + OPT2; FIX + BOUNCE) with textures and multiple emitters

- **worklog**: WL128 (render128.opt_readout), WL130 (FIX + BOUNCE maps), WL130A (opt_readout_ml, rho_at)
- **paths_entry_points**: camopt130a.py:91-129 opt_readout_ml(pl, cam, res, Es, spp1=16, spp2=256, seed=0) -> ({arm: {kind: [res,res,2,3]}}, clsmap [res,res,4], pmap). camopt130a.py:65-68 irradiance(maps_entry) -> [NBIN,3] = sum of families 0..NFAM-1 (R, TT, TRT, TRkT) / HB_R^2, mean of halves, TIR slot excluded. Original: render128.py:160-200 opt_readout keeps NFAM separate. Maps producer: stage130a.py:81-120 stage_maps (per emitting light: RoomStateTex + EV.run_config 'light'/'bounce', summed over lights); plain-room scenes reuse WL130 maps via stage130a.py:65-68 wl130_maps.
- **revision**: d350c4fe (opt_readout_ml); 51c2f049 (render128); a5b2e9dd (compose130/couple130/eval130)
- **responsibility**: Optical light-side families at camera vertex x1 (OPT1 = rho(x1)/pi E(x1)) and at x2 (OPT2 = rho(x1) rho(x2)/pi E(x2), with x2 reached by cosine sampling from x1 and required to be a room point). FIX = light -> domain excursion -> receiver. BOUNCE = light -> room y (Lambert, domain occluding) -> domain excursion -> receiver.
- **state_io**: Maps: maps.pt {'FIX|BOUNCE:B0|C2_s13001|C2_s13002': {'maps': [NFAM+1=5, NBIN=589,824, 3]}}. These are flux per 0.78125 cm room bin (mean of halves, summed over emitting lights). Slot 4 duplicates TIR-tagged flux (compose130.py:82-97) and must be excluded. Out: OPT [res,res,2,3] per arm and kind.
- **conventions**: E is irradiance (flux/bin area). rho_at(face,u,v) is the textured Lambert albedo (back wall tiles 0.125 m). x2 rays start 1e-7 off the surface. Camera or cosine rays hitting the domain or an emitter contribute 0. WL130A sums the families (irradiance()), so it loses the family/event identity that render128 kept. Event semantics (INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md §4; render128.py:17-19), R0: OPT1 family R = event 2, T R^k T = event k+3, OPT2 +1. R1: OPT1 = event 2, OPT2 = event 3.
- **training**: Learned C2 maps come from the WL130 learned response composed on the B4 state contract. B0 maps are from the exact oracle. The maps are an upstream subsystem.
- **params**: none here
- **geometry_needs**: Room box, bins, domain placement, emitter spheres.
- **runtime_deps**: torch.
- **checkpoints**: WL130 maps reused for plain-room scenes: results/mch130/stageC/{SPH,RSPH,SLAB,PRISM}/maps_C.pt (1.89-1.90 GB each, present locally; sha256 recorded in each WL130A maps.json). WL130A per-scene maps: results/cam130a/scenes/<scene>/maps.pt (e.g. B_SPH 212 MB).
- **qualification_scope**: opt_regression test: equals render128.opt_readout to 1e-16 (plain room, one light). CAUSTIC bias 0.045-0.077 in every arm including B1.
- **known_failures**: (1) SUSPECTED DOUBLE COUNT A (code-level, not measured in images): the BOUNCE family R (light -> y -> exterior reflection -> x) is also in native pt86. render_b at x samples a direction, hits the dielectric from the front, keeps the sampled reflection (bs.wo.z>0), and does NEE at room y with an opaque shadow ray (tracer_d01.py:359-394). OPT1/OPT2 BOUNCE and the CAM 'bounce' kind therefore re-add paths already in N_room events >=3 and in walk_pt86. Family R is 5.8-9.1% of BOUNCE map flux (this audit, CPU read of maps.pt: B_SPH 0.090, A_SPH 0.091, B_RSPH 0.081, A_SLAB 0.058). (2) SUSPECTED DOUBLE COUNT B (rough interfaces): render_b runs NEE at non-delta vertices, including rough dielectric vertices reached by front-side reflection (act = active & ~is_delta, wo.z>1e-6). So light -> rough exterior reflection -> x is in N_room at event 2 (LOW), and the FIX family R (7.3% of B_RSPH FIX flux) re-adds it. This contradicts INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md §6 and render128.py:17-18 ('native N contains no light-side delta family'), which holds only for smooth interfaces. No WL128/130/130A gate tests it: the ownership rule only checks for a negative residual, and missing families make the residual positive by 0.3-7.7%. (3) Missing families: optical transport after >=2 diffuse bounces beyond x2; BOUNCE with >=2 room events; glass-address paths (room vertex -> domain transmission -> room) for room-first pixels; cosine x2 hitting the domain is dropped; multiple domain excursions. (4) C1_RGB CAUSTIC chromaticity 0.030 vs floor 0.011 in every arm (cause unresolved).
- **conflicts**: A native renderer or learned global tail that keeps 'external reflection followed by NEE' (pt86 rules; WL128 worklog line 40) overlaps the BOUNCE R family. Rough native NEE overlaps the FIX R family. render128.opt_readout (family-resolved) vs opt_readout_ml (family-summed): use the former's layout for event accounting.
- **effort_risk**: Medium effort: restore family-resolved E, decide the owner of the R families (drop from maps or mask in native), extend the tagged reference to verify. Risk medium-high, because a double count of unknown magnitude interacts with any learned tail target.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the only room-side optical readout and it is preserved bit-identically, but the family/event identity must be restored and the two suspected overlaps resolved and verified before a frozen unified frame.

### QD tagged component reference (qd_camera)

- **worklog**: WL130A
- **paths_entry_points**: walk130a.py:103-176 qd_camera(ctx, spp, seed, sigma=None, chunk=16, depth=64) -> [res,res,NQ=8,3] buckets QB=('total','emit','room','R','T0','T1','T2p','unclassified') (walk130a.py:22-23, bucket_of 126-128, tagging 153-165). Test: tests130a.py:107-123 t_qd.
- **revision**: d350c4fe
- **responsibility**: An independent reference that is equivalent to Mitsuba 'path': NEE + BSDF sampling, balance-heuristic MIS, emitter hits after delta vertices with weight 1, Beer on segments inside a tinted sphere (equivalent to volpath with albedo 0). Contributions are tagged by the class of the camera's first hit and, for domain-first paths, by the first excursion's exit (R, or T0/T1/T2+ by kint internal reflections). NEE at an excursion vertex is tagged R if outside and T_kint if inside.
- **state_io**: In: TD.Ctx (Mitsuba scene, sensor), sigma_a RGB. Out: per-pixel bucket means.
- **conventions**: Every contribution is added to the total and to exactly one bucket (closure <=2e-6). Miss-first lanes fall into 'room'. The 'odd' mask ends an excursion that leaves without an interface event. There is no global event-order tag; tracer_d01.Ctx.camera() (tracer_d01.py:235-306) has R0/R1/R1x event buckets, EMITVIS, REACH/UNREACH, Bcov and dmed, but no excursion tag.
- **training**: none
- **params**: none
- **geometry_needs**: Mitsuba scene with a single object pointer.
- **runtime_deps**: Mitsuba 3.5.1 cuda_ad_rgb / Dr.Jit 0.4.6 Python loops; scatter_add with the evaluated-flush workaround (tracer_d01.py:74-83).
- **checkpoints**: n/a. QD{h} arrays are stored in every images_*.npz.
- **qualification_scope**: QD/Mitsuba total 0.9996-1.0002 on B_SPH, C2_TSPH, B_RSPH (tests.json). Q vs QD qualifies all 32 scene-views.
- **known_failures**: Cannot detect the OPT/native overlaps, because it tags only the first hit and the first excursion. About 80-87 s per view at 512^2 x 2048 spp on the 5080 (409 s on the anomalous C4_RTSPH V1).
- **conflicts**: None at runtime. A global R0 partition needs a merged reference with qd excursion tags plus tracer_d01 event counters (ev0) and family/dmed tags.
- **effort_risk**: Low-medium effort to merge with the tracer_d01.camera() counters. Low risk.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: A validated component reference for camera-visible optics. It should be extended with global event order and light-side family tags to qualify a unified partition.

### Native renderer N (tracer_d01.Ctx.render_b, pt86 rules) and its WL130A split

- **worklog**: WL119A (D01), WL128/130 consumption, WL130A split
- **paths_entry_points**: experiments/ecro_d01/tracer_d01.py:359-394 render_b(spp, seed, chunk=64, depth=MAXD) -> [res,res,4,3] (R0 events 1, 2, 3+, total). WL130A split: walk130a.py:26-63 render_n_split. WL128 wrapper: render128.py:100-102 native_n.
- **revision**: 42ffdff9 (tracer_d01)
- **responsibility**: Native ECRO estimand under pt86 rules: NEE with weight 1 at non-delta front-facing vertices; opaque shadow rays (glass occludes); a transmission or back-face hit ends the path; no emission at hits. The event index is the vertex depth k (camera vertex 1 = event 1). LOW = events 1+2; the e3+ bucket stands in for the global tail.
- **state_io**: Mitsuba scene from cfg; returns event-split images.
- **conventions**: Mitsuba dielectric samples reflection with probability F and weight 1, so reflected continuations survive and transmitted ones end. On rough dielectrics, NEE runs at the rough vertex.
- **training**: none
- **params**: none
- **geometry_needs**: Mitsuba scene dict (D01 rects, sphere/cube/prism OBJ, sphere emitters).
- **runtime_deps**: Mitsuba 3.5.1 / Dr.Jit 0.4.6. D01_LOOP_RECORD only matters for mi.render (the Q reference).
- **checkpoints**: Stage A re-rendered N equals the WL128 N (results/opt128/stageD/<fx>/images_V*.npz, present locally) to <=6e-9 relative.
- **qualification_scope**: D01/WL128 fixtures.
- **known_failures**: No camera-visible glass or emitter (Stage A audit). Contains 'external reflection followed by NEE' and rough-vertex NEE, which are the overlap sources for the OPT R families.
- **conflicts**: In the unified ECRO framework the native tail is ECRO's learned operator (ecro86 model86.py:1-15: B = a.(u1 + yg), yg = P.(sum area Q.u), the 'Q/P global tail', driven by the direct-irradiance source s with opaque shadow rays). Whether the learned tail target includes dielectric exterior reflection decides whether the BOUNCE R overlap is reproduced there.
- **effort_risk**: n/a (baseline).
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: The native estimand and event convention anchor; WL130A keeps it unchanged and uses only its room-first part.

### scene130a process-local scene wrappers (textured back wall, multi-emitter occlusion, tinted sphere interior media)

- **worklog**: WL130A
- **paths_entry_points**: scene130a.py:303-318 activate(scene)/deactivate() monkeypatch geom121.room_hit, couple130.light_irradiance, couple130.bounce_atoms, scene128.atoms, render128.first_hit/rho_of and tracer_d01.scene_dict. Wrappers: room_hit_ml 136-145; light_irradiance_ml 164-173; rho_at 176-185; bounce_atoms_ml 188-206; atoms_ml 209-222; RoomStateTex 225-250; first_hit_ml 253-278; scene_dict_ml 289-300 (bitmap texture, nearest, raw; homogeneous interior sigma_t=sigma_a, albedo 0). Scenes: Scene 91-116; catalogue 325-347; E3_MIX 350.
- **revision**: d350c4fe
- **responsibility**: Scene features absent from the WL128/130 modules: per-point albedo texture (tile lattice aligned with the 3.125 cm cells), several emitter spheres (each blocks every flight; light segments are occluded by the other spheres), tinted spheres with RGB Beer absorption in Mitsuba volpath.
- **state_io**: Global ACTIVE['scene']; originals kept in _ORIG.
- **conventions**: Back-wall uv: u = x + HALF in [0,3], v = y in [0,2]. Tile (i,j) = floor(u/0.125), floor(v/0.125). render128.rho_of is disabled (raises) to force rho_at. integrator() is 'volpath' when sigma_a>0.
- **training**: none
- **params**: none
- **geometry_needs**: D01 room; one optical placement per scene.
- **runtime_deps**: torch, Mitsuba (mi.Bitmap).
- **checkpoints**: n/a
- **qualification_scope**: texture test <=2.4e-8 vs Mitsuba reflectance; multilight test (a single light is identical to the original; the second sphere blocks).
- **known_failures**: Process-global monkeypatching is not thread-safe and is order-dependent (render128 import already patches TD.scene_dict). Only one optical domain per scene. Texture only on face 1.
- **conflicts**: Any module importing geom121/couple130/scene128 in the same process sees patched behaviour after activate().
- **effort_risk**: Medium effort to replace with an explicit scene API. Low physics risk.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: The features are needed (textures, multiple lights, tinted media), but the monkeypatch mechanism must become an explicit scene description.

### RGB transport and absorption handling (colourless K + per-channel Beer + RGB sources/albedo)

- **worklog**: WL130A (V9 SUPPORTED; V8 NOT_SUPPORTED, CAUSTIC only)
- **paths_entry_points**: Beer: camopt130a.py:195, 248 exp(-sigma_a t) per channel. Maps get RGB via atom flux x L and rho_at. Absorption fit: eval130a.py:234-268 absorption(). Superposition: eval130a.py:271-289.
- **revision**: d350c4fe
- **responsibility**: Colour enters through emitter RGB radiance, room albedo and per-channel Beer only. Interface weights are scalar.
- **state_io**: RGB [n,3] float64 throughputs.
- **conventions**: sigma_a in 1/m object-local. Linear HDR. No tone mapping in metrics.
- **training**: none
- **params**: sigma_a per fixture (SIGMA_T1 (0.4,1.2,3.0), SIGMA_T2 (2.5,1.0,0.3)).
- **geometry_needs**: chord lengths
- **runtime_deps**: torch
- **checkpoints**: n/a
- **qualification_scope**: sigma_eff error: reference 0.006-0.025, physical -0.002 to 0.010, learned -0.002 to 0.018. OBJ chroma at or below floor. E3 superposed-vs-direct WHOLE 0.0005-0.0012.
- **known_failures**: V8 CAUSTIC chromaticity (room-first readout, every arm). A colourless interface cannot represent dispersion or coloured interfaces.
- **conflicts**: none
- **effort_risk**: Low effort, low risk.
- **disposition**: INTEGRATE
- **disposition_reason**: Straightforward and qualified. The colourless-interface limitation should be recorded as scope.

### WL130A evaluation and verdict harness (regions, noise-corrected metrics, component, absorption, edit and superposition analyses)

- **worklog**: WL130A
- **paths_entry_points**: eval130a.py:78-95 regions; 97-106 img_metrics; 109-129 chroma; 132-147 channel_stats; 150-165 grad_corr; 182-230 view_metrics; 292-320 edit; verdict130a.py (V1-V15, central rule, lines 143 V5, 277-297 V10, 384 core).
- **revision**: d350c4fe
- **responsibility**: Arm-independent region masks (EMIT, OBJ, REFR, CAUSTIC, SURR, rings, PURE_ROOM), two-half noise-corrected bias, per-channel energy ratios, chroma floors, component checks against QD.
- **state_io**: images npz -> analysis.json -> verdict130a.json
- **conventions**: 4x4 pooling. bias = sqrt(max(L1^2 - noise^2, 0)).
- **training**: none
- **params**: protocol130a.json eval block
- **geometry_needs**: none
- **runtime_deps**: numpy
- **checkpoints**: results/cam130a/analysis.json, verdict130a.json (local)
- **qualification_scope**: WL130A scenes
- **known_failures**: The ownership check (V10 residual >= -(2 noise + 0.005)) cannot detect overlaps hidden by missing families.
- **conflicts**: none
- **effort_risk**: Low
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Evaluation and qualification tooling, not a runtime component. Reusable for the unified protocol, with an added signed per-family overlap test.

#### Interface facts

Signatures and shapes:
- scene130a.Scene(name, fx, room, lights, moved=False). Attributes: .pl (scene128.Placement), .tex [16,24,3] or None, .cfg() -> tracer_d01 cfg {'object', 'lights'}, .integrator() 'path' or 'volpath', .emitting() -> list of emitting light indices.
- scene130a.first_hit_ml(pl, lt, o[n,3], d[n,3]) -> (cls in {-1 miss, 0 domain, 1 room, 2 emitter}, face, u, v, p, lidx).
- rho_at(face, u, v) -> [n,3].
- RoomStateTex(pl, lt, m_per_cell, gen).L [NC3,3] (cell radiance rho/pi E_dir).
- walk130a.render_n_split(ctx, spp, seed, chunk, depth) -> (N_room [res,res,4,3] = e1, e2, e3+, total; N_obj [res,res,3]).
- walk_pt86(scene, obj_ptr, o, d, seed, depth) -> (L [n,3] f64, cls [n]).
- qd_camera(ctx, spp, seed, sigma) -> [res,res,8,3] in QB order.
- camopt130a.camera_half(scene, ctx_dj, cam, res, spp, seed, arms{name: K}, Es_arms{name: {'fix': [NBIN,3], 'bounce': [NBIN,3]}}, smooth_group=True, sub=16) -> {'emit' [res,res,3], 'cam' {arm: [res,res,16,3]} (index = tag*4 + kind; tags R=0, T0=1, T1=2, T2p=3; kinds emit=0, native=1, fix=2, bounce=3), 'cover' [res,res,4] (miss, domain, room, emitter), 't0_len', 't0_room_frac', 'truncated', 'invocations', 'diag'}.
- opt_readout_ml(pl, cam, res, Es, spp1, spp2, seed) -> ({arm: {kind: [res,res,2,3]}}, clsmap, pmap).
- irradiance({'maps': [h, NFAM+1, NBIN, 3]}) -> [NBIN,3].
- response K: interact(d [n,3] f64 propagation direction toward the boundary (object-local), n_out outward normal, inside bool (True = incident from the medium), gen) -> (w_r, wt_r [n], w_t, wt_t [n], tir [n] bool). Weights are scalar flux throughputs; 1 - wt_r - wt_t is masked loss (rough).

Constants: NBIN = 589,824 room bins at HB_R = 0.78125 cm. NFAM = 4 (R, TT, TRT, TRkT); map slot 4 is a TIR-subset duplicate. ORD_MAX = 64. STOP = 1e-9. MAXD = 64. Protocol render: 512^2; spp Q half 4096, N half 1024, QD half 2048, CAM half 256; OPT spp1 16, spp2 256; maps n_half 2^22, m_per_cell 64.

Arm wiring (stage130a.py:28-29, 137-140, 151-154): B2 = PhysK with B0 maps; B3_s = LearnK(net s) with C2_s maps; B4 = LearnK(net 13001) with B0 maps. Maps are per emitting light and summed (superposition), for both FIX (source 'light') and BOUNCE (source 'bounce'; B0 uses exact per-hit E_dir, C2 uses the RoomStateTex cell state).

State flow per camera sample:
1. Torch first hit classifies the sample.
2. Room-first: the value comes from Mitsuba render_n_split (N_room) plus opt_readout_ml (OPT1 at x1, OPT2 at a cosine x2).
3. Emitter-first: L.
4. Domain-first: object-local excursion (smooth_chain or rough_excursion) produces Exits with per-arm RGB throughput. Exits go to world rays and then to continuation(): Le, plus Ln from walk_pt86 (Mitsuba, 0.1 mm offset), plus room_opt (torch). They are accumulated as thr x value / spp into CAM[tag, kind].

Exact WL130A frame (eval130a.py:53-60): F_arm = N_room_total + sum over OPT1/OPT2 of (OPT_fix + OPT_bounce)[maps of the arm] + EMIT + sum of the 16 CAM components. N_obj is excluded. The original WL130 frame is N_room + N_obj + OPT.

R0 event semantics that apply to these components (INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md §4; tracer_d01 ev0 = vertex depth):
- N_room e1/e2/e3+ as rendered.
- OPT1 FIX: family R is event 2 (LOW), TT 3, TRT 4, TRkT >= 5. BOUNCE adds +1 (y). OPT2 adds +1.
- EMIT: event 0 / EMITVIS.
- CAM with camera-side event count m (R: m = 1; T_k: m = k + 2):
  - emit kind: smooth = all-delta, i.e. EMITVIS under tracer_d01, not GI; rough = event m.
  - native kind: NEE at x is event m + 1, later vertices +1 each.
  - fix: (m + 1) + light-side events (R 1, TT 2, TRT 3, TRkT >= 4), +1 for the x2 term.
  - bounce: +1 more.
- Under R0 the only LOW CAM contributions are smooth/rough R -> native NEE at x (event 2), rough R -> emitter (event 1) and rough T0 -> emitter (event 2). Everything else is HIGH.

To build a global R0 EMIT/LOW/HIGH partition:
(a) walk_pt86 must return per-depth event buckets with an event offset (m + 1).
(b) Exits must keep the exact k, not min(k,2) (needed for an exact event index; harmless for LOW/HIGH at threshold 2).
(c) Restore family-resolved irradiance (do not sum families in camopt.irradiance; use the render128.opt_readout layout), because OPT1 FIX family R is LOW, while WL130A labels all OPT as 'optical_HIGH'.
(d) Separate smooth CAM emitter hits (EMITVIS) from rough (GI).
(e) Resolve the overlaps between BOUNCE family R and native exterior-reflection-then-NEE, and between rough FIX family R and native rough-vertex NEE (event 2, LOW). Choose one owner and verify with a reference carrying global event plus light-side family tags (merge qd_camera excursion tags with the tracer_d01.camera ev0, REACH/UNREACH and dmed counters).
(f) If the HIGH part comes from the learned ECRO Q/P global tail (model86: yg = P.(sum area_j Q_j u_j), source s = NEE direct irradiance with glass occluding), confirm that its training target (pt86/Bcov rules) has the same dielectric-reflection coverage as render_b. Otherwise the BOUNCE R overlap moves into the tail.
(g) Use one camera sampler, or prove first-hit ownership consistency between the Mitsuba sensor (N_room) and the torch analytic camera (EMIT/OPT/CAM) at silhouettes.

Double-counting sites are therefore limited to OPT/CAM 'fix'/'bounce' vs native ('native' kind and N_room). EMIT and CAM 'emit' are disjoint from N because N counts no emission at hits. CAM is disjoint from N_room by first-hit ownership, and N_obj is dropped (nsplit test).

Cost reference (resource.json, B_SPH/B_RSPH, 512^2 x 32 spp, warm, 5080):
- N_split 64 spp: 0.81-0.85 s.
- OPT room-first for 3 map arms: 1.40 s.
- Camera side, smooth B2/B3: 0.86/1.27 s (6.0 M invocations, 3.0 M exits).
- Camera side, rough B2/B3: 1.00/3.95 s (4.6 M vs 15.6 M invocations; 2.3 M vs 15.6 M exits).
- Shared smooth chain: 2.10x speedup over per-arm chains, max diff 2.7e-15.

Machine assumptions: D01_LOOP_RECORD=0 is needed on the local RTX 5080 for mi.render. GPU memory fraction 0.85. chunk sizing assumes a 16 GB card. run130a.sh assumes the Windows venv path. No hard asserts on the GPU name.


#### Open questions (audit)

- Is the BOUNCE family R (light -> room y -> exterior reflection -> receiver) double counted against native pt86 paths (camera -> x -> sampled dielectric reflection -> y -> NEE)? Code says yes: render_b keeps reflected continuations, and its NEE uses opaque shadow rays. Family R is 5.8-9.1% of BOUNCE map flux. No WL128/130/130A test measures it, and the positive residual from missing families (+0.3 to +7.7%) would mask it.
- On rough interfaces, render_b performs NEE at the rough dielectric vertex (non-delta, front side), so light -> rough exterior reflection -> x is in N_room at event 2. The FIX family R (7.3% of B_RSPH FIX flux) appears to re-add it, which contradicts INTERNAL_OPTICAL_TRANSPORT_CONTRACT.md §6. Needs a tagged-reference test with light-side family tags.
- In the unified framework, is 'native' the physical pt86 render_b (as in WL130A) or ECRO's learned LOW + Q/P global tail? walk_pt86 would need replacing by a native radiance query at arbitrary exit rays with an event offset, and the tail's training-target coverage of dielectric reflection decides where the overlap lands.
- Event partition choice: R0 (every interface interaction is an event) or R1 (one excursion is one event). Under R0, OPT1 FIX family R and CAM R -> native NEE at x are LOW, yet WL130A labels them 'optical_HIGH'. Which convention does the unified protocol freeze?
- Should smooth CAM camera -> delta chain -> emitter contributions be classed as EMITVIS (tracer_d01 rule) or as GI events?
- Cause of the learned rough internal-reflection deficit (0.82-0.86 of QD): adjoint use of a forward sampler without a density, the NRETRY=8 fallback to the macro prior direction, wrong-side mirroring, or learned non-reciprocity.
- Why A_SLAB/A_PRISM V1 refracted-background correspondence is 0.918/0.946 for both physical and learned arms, and whether the large A_SLAB V1 truncated weight (about 18 units vs 0.03-0.07 on V0) contributes.
- Origin of C1_RGB CAUSTIC chromaticity error (0.030 vs floor 0.011) in the unchanged room-first readout.
- Consistency of the two camera samplers (Mitsuba sensor + OptiX float32 for N_room vs the torch analytic pinhole + first_hit_ml for EMIT/OPT/CAM) at silhouettes, especially for mesh fixtures (slab cube, prism OBJ).
- Generalisation beyond one convex optical domain per scene: smooth_chain and rough_excursion assume no self re-entry, and ctx.obj is a single pointer. BMW27-style multi-object or non-convex glass is outside the qualified scope.
- Why C4_RTSPH V1 ran 2.8-4.7x slower than V0 on the same GPU (unidentified; per-scene render seconds are not clean cost data).


## Geometry carrier, surface addressing and relation (coupling) backends: native B0 world grid (mesh102/pt114a), WL86 analytic grid (pt86/tracer115), WL129 B1/A1 carriers, WL129A B1-Q (CSA + legit invalidation), WL131 B1-QP (Amendment 1) + geometry-driven discovery R3 / relation-local quadrature R4 + persistent lifecycle, WL126/126D dense banks and render126d.Coupling (Functional Coupling Interface). Audited read-only at ecro_lr3_adapter HEAD e6ede631 (working tree clean). WL131 is IN PROGRESS: its Amendment-1 rerun (results/primaryA1 on LabServer69) is not mirrored locally. Local mirrors contain only results/gr131/{dev,diag,dry,primary(stopped v1: complete_b1_H1/H2/H3/lr3 only),qualA1}.


### B0 historical world-grid carrier + native relation statement (mesh102.MeshGeom + pt114a.Ctx)

- **worklog**: WL102 (patch rule, Amendment 1 exact cell clipping), WL114A (Mitsuba 3.6+ port); used as B0 in WL129
- **paths_entry_points**: experiments/ecro_lr3_102/mesh102.py: mesh_arrays(scene, mi) L18, MeshGeom.__init__(meshes, cell=0.25) L84-177 (assert N<32768 at L177), MeshGeom.encode L179, cell_pieces L64, frame L40. experiments/ecro_lr3_114a/pt114a.py: Ctx.__init__(scene, geom=None, table_seed=None) L91, set_tables L103, bin_of L124, dir_in_bin L130, patch_of(si,sid,w) L147, patch_bin L165, patch_point(pid,a,b) L171, state_rays(idx=None) L430-450, source L452
- **revision**: mesh102.py d7ee5995 (2026-11-17); pt114a.py fc6db07a (2026-11-26); scene86.py/protocol ecro86.json 7786d09b
- **responsibility**: Defines the historical native ECRO surface partition (patch = object x 6-way dominant-normal class x world 25 cm cell x optical side; triangles clipped at cell planes) and the native relation: per patch 512 rays (64 bins x kappa 8) from area-uniform points; each ray returns the first-hit patch and the hit patch's outgoing bin toward the origin, plus the segment for dirty tests.
- **state_io**: In: Mitsuba scene (posed float32 vertices). Out (numpy): tables PC/PN/PT/PB/PAREA/POBJ/PSIDE/PCOS, sampling pieces T_V0/T_E1/T_E2/T_CDF/P_TOFF/P_TCNT, lookup FACE_CLS/KEYS/KFRONT/KBACK/CMIN/CDIM. state_rays -> (hit int16 [N*512], -1 none; bh uint8 [N*512] outgoing bin at hit patch for direction -w; seg float32 [N*512,6] origin o and end e = o + w t, t = 30 on miss).
- **conventions**: World frame. Patch frame n = area-weighted mean face normal (side-signed), t = world axis least aligned with n projected off n, b = n x t (mesh102.frame L40). Bins: NZ=4 rings uniform in z = cos(theta) x NPHI=16 sectors, phi = atan2(y,x)+pi; bin = iz*16+iphi. Ray k of patch p: bin k//8, offsets u_state_np[4,1,512] shared by EVERY patch (table_seed 86001, scene86 REP). Origin p + 1e-4 * n_patch; grazing cut dot(w, n_patch) > 1e-3 (patch normal, not triangle normal). Weight of ray (native measure) = z * dOmega / kappa, dOmega = 2*pi/64 (model86.ray_weights L40); sum over 512 rays approx pi. Back hits on one-sided/closed objects map to -1 via KBACK=-1 (geometric-normal front test dot(si.n,-w)>0). GPU key codes are cast to uint32 with no overflow guard.
- **training**: none (geometric)
- **params**: none learnable; frozen constants CELL=0.25 m, NB=64, kappa=8, K=512, PSRC=16, table_seed 86001
- **geometry_needs**: triangle meshes per Mitsuba shape (scene loaded with one shape per object), BSDF two-sidedness flag, closedness test
- **runtime_deps**: Mitsuba >= 3.6 cuda_ad_rgb (pt114a sets variant at import), Dr.Jit 1.x; pt114a docstring: Mitsuba 3.5.1 hangs loading LR3 on the local RTX 5080. numpy-only mesh102.
- **checkpoints**: No learned state. Native ECRO model checkpoints that consume this relation belong to the native-ECRO subsystem (model86 consumes hit/dbin [N,512] and rw).
- **qualification_scope**: Historical native baseline on LR3/BMW27; reproduced as B0 in WL129 (identity control only in WL129A).
- **known_failures**: Not persistent: a rebuild after a rigid edit changes N_P on 16/28 WL129 steps and shifts the ids of up to 9,379 stationary patches (WL129 Module G; WL129A I). The relation is tracer-tie dependent on coincident surfaces (see B1-Q). int16 hit ids cap N at 32,767.
- **conflicts**: Its ids are incompatible with B1/B1-Q persistent ids after any edit; at T0 the B1 lookup equals B0 bitwise.
- **effort_risk**: Low effort to keep (already importable); high risk if used for dynamic/selective state because ids are not persistent.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: It is the historical native ECRO carrier/relation. Native checkpoints and baselines depend on it bit for bit. It fails persistent identity under edits, so it cannot carry selective or persistent state.

### WL86 analytic world-grid carrier + native relation (scene86.Geom / pt86.Ctx.state_rays / tracer115.Ctx115.subcoord) used by the WL126/WL126D fixtures

- **worklog**: WL86 (layout), WL115 (subcoord), WL126/WL126D (fixtures N5, N7, E2_T0, E2_T1)
- **paths_entry_points**: experiments/ecro86/scene86.py (Geom, stationary_rects L30, SPH_NZ/NPHI); experiments/ecro86/pt86.py Ctx.state_rays L353-375 (front test si.to_local(-w).z > 1e-6 at L367), patch_bin L158; experiments/ecro_sr115/tracer115.py Ctx115.subcoord(si,pid) L67 (continuous within-patch (a,b) for rectangles via e1/e2 and for sphere patches via phi/z)
- **revision**: pt86/scene86 7786d09b; tracer115.py f346df70
- **responsibility**: Fixed-layout analytic carrier for the WL86 room family: 1270 patches (25 cm grid on room faces, 20 cm panel, 3x3 per box face, 8x4 equal-area sphere). The layout is constant for every geometry, so box-face ids persist under box moves by construction. It is the only carrier that provides a continuous within-patch sender coordinate (subcoord), which the H2 consumer needs.
- **state_io**: Same (hit int16, bin uint8, seg [n,6]) state as pt114a. subcoord gives (a,b) in [0,1)^2 per hit.
- **conventions**: Same 64-bin layout and weights as native. Front test uses the SHADING frame (si.to_local(-w).z > 1e-6) whereas the B1/pt114a family uses the geometric normal + KBACK. Requires the env117.scene86_load_dict_shim (load_dict optimize=False) on Mitsuba >= 3.6 to keep the 3.5.1 per-shape ids.
- **training**: none
- **params**: none
- **geometry_needs**: analytic rectangles + sphere (scene86 fixture dictionary)
- **runtime_deps**: Historical: local RTX 5080, Mitsuba 3.5.1 / Dr.Jit 0.4.6. On LabServer69: env131 shims (env117 + scene86 load_dict shim + pt100 sss_walk -> rt101.RT.sss_walk + backend125.configure without its '5080' assert at experiments/ecro_ibft125/backend125.py:47). Values on 3.8 are reproductions, not bitwise (env131 docstring; WL131 stage_A_authentication: native rel L1 2e-8..9e-8, dense up to 2.6e-3, SSS draws regenerated).
- **checkpoints**: None for the relation. The WL126D C1 H2 checkpoints (44 files in results/dft126d/stageC1/checkpoints/*.pt, 85-917 KB, hashed in results/dft126d/stageD/run_identity.json) are specific to these fixtures and their 16-receiver cohorts.
- **qualification_scope**: WL126 fixtures and WL126D views only (E2 glossy room, N5, N7, one E2 box edit).
- **known_failures**: Fixture-only. With native 8 rays per address the H2 advantage is mostly lost (WL126D D4: native hits 196/899/1,085 vs dense 182,665/531,483).
- **conflicts**: Different carrier and front-test statement from the B1 lineage; WL131 must run its discovery through separate adapters (adapt131.proxies86/trace86 vs proxiesB1/relation_q).
- **effort_risk**: Low effort (unchanged, adapters exist in WL131). Risk: the version split (3.5.1 on 5080 vs 3.8 on 69) means the historical numbers are not bitwise.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: It is the native carrier/relation under which the H2 checkpoints and WL126D evidence were produced. Integration needs it as the fixture backend, but not as a general mesh carrier.

### B1 persistent object-local carrier (B1-Historical; carrier129.B1 + ctx129.Ctx129 kind 'B1')

- **worklog**: WL129 (APF-H2 CONTRACT_FAILED for B1 and A1), reproduced in WL129A
- **paths_entry_points**: experiments/ecro_apf129/carrier129.py: Obj L39, objects_from_scene L56, identity_poses L70, Tables.finish L94 (assert N<32768), transform_tables(tab, objs, poses) L157, B1.__init__(objs, cell) L200, B1.lookup_np L207 (CPU reference), _b0_piece_triangles L231. experiments/ecro_apf129/ctx129.py: ScenePoser.set(poses) L40, Ctx129(scene, objs, carrier, kind, table_seed) L57, set_poses L68, _set_lookup L79, to_object L104, patch_of L111-132 (B1 key lookup at x_o = R^T (x - t))
- **revision**: carrier129.py 3a3abb67; ctx129.py 1dfb50f7
- **responsibility**: B0's T0 support held in object frames. Piece geometry, ids, areas and sides are fixed at T0 and moved by rigid poses. Lookup = the B0 (object, class, 25 cm cell, side) key evaluated at the hit's object-frame position (identical to B0 at T0). The pt114a sampling, bin, state-ray and NEE statements are reused unchanged through _GeomView.
- **state_io**: In: objects (V,F,two-sided,VN) and poses [(R,t)]. Out: object-frame Tables (+ T_TRI piece->triangle, T_PID); world view via transform_tables; Ctx129 exposes pt114a's state_rays/patch_bin/patch_point with the B1 lookup.
- **conventions**: Object frame = T0 world as loaded; x_w = R x_o + t. Ctx129.RT stores R^T row-major plus t (12 floats per object). Poses update Mitsuba vertex_positions/vertex_normals (float32) and call params.update(); scenes are loaded with optimize=False (common129.load), so each XML shape stays one shape.
- **training**: none
- **params**: none
- **geometry_needs**: per-object meshes with scene-level vertex_positions keys (an assert in ScenePoser.set rejects objects without one)
- **runtime_deps**: WL117 stack via common129.gpu_stack (env117 -> pt114a): LabServer69 Mitsuba 3.8.0 / Dr.Jit 1.3.1 (~/rest_dyn101/external/mi_3.8.0), venv ~/NeuralShaderDemo/external/8dna26/.venv. Scene paths hard-coded with sha256 asserts (common129.SCENES/SCENE_SHA): ~/bmw27_scenes/... (NOT present on this local PC) and ~/TransGI-Reproduction-data/... (present locally).
- **checkpoints**: none
- **qualification_scope**: WL129 H1/H2/H3/LR3/BMW27 smooth NoGlass, rigid edits.
- **known_failures**: Receiver-label instability at coincident-surface ties after an OptiX BVH rebuild: LR3 898/1/431/439 records, BMW27 3. Invalidation coverage < 1. Original C1 round-trip fails on BMW27 (18 zero-area clip slivers). Posed barycentric test fails (float32 rounding on needle triangles).
- **conflicts**: Superseded by B1-Q for any validity claim. B1-Q differs from it on 0.12-0.84 % of records at T0.
- **effort_risk**: Low (tables and lookup are reused unchanged by B1-Q/B1-QP).
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: Its tables, lookup and relation statement are the bitwise base of B1-Q/B1-QP and should be integrated through them. As a standalone addressing mode it is kept only as the historical control (CONTRACT_FAILED for selective validity).

### A1 adaptive object-local partition (carrier129.A1)

- **worklog**: WL129
- **paths_entry_points**: carrier129.A1Config L270, A1.__init__(objs, n_target, ell_fn, cfg) L452, _best_split L551, _cone_split L595, lookup_np L685; ctx129.Ctx129 kind 'A1' tree traversal L133-151; ctx129.coupling_length L170
- **revision**: carrier129.py 3a3abb67
- **responsibility**: Greedy top-down partition at an equal patch count, using geometric error weighted by a coupling length (no radiance).
- **state_io**: Tables + tree arrays (NODE_TYPE/A/B/L/R/G, TRI_GROUP, G2P).
- **conventions**: Object frame; cone constraint 54.7356 deg.
- **training**: none (geometry fit at T0, seed 129001)
- **params**: frozen protocol apf129.json parameters
- **geometry_needs**: meshes; T0 coupling-length probes
- **runtime_deps**: as B1
- **checkpoints**: carrier builds under results/apf129/carriers (local mirror 337 MB total for results/apf129)
- **qualification_scope**: WL129 held-out cases
- **known_failures**: APF-H1 CONTRACT_FAILED: C1 GPU/CPU lookup disagreements on H2 (2) and H3 (1), 12-66 nm from split planes. Module E equivalent to B1 (no gain); APF-H3 NOT_SUPPORTED (relation-placement gain larger).
- **conflicts**: Competes with B1-Q for the carrier role. Not authorised for re-test (WL129A brief: A1 archived).
- **effort_risk**: n/a
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Frozen CONTRACT_FAILED / NOT_SUPPORTED verdicts. Archived by WL129A. 'Transport-aware APF' is a later roadmap item and is not authorised.

### B1-Q coincident-surface canonical addressing (b1q129a.CtxQ + coincide129a)

- **worklog**: WL129A (all seven items SUPPORTED under the replacement criteria)
- **paths_entry_points**: experiments/ecro_cq129a/b1q129a.py: Coincidence(objs, poses, pairs, delta) L38 (CSR partner lists, union-find components), detect_full(objs, poses, delta) L99, CtxQ(scene, objs, carrier, coinc) L105, set_coincidence L112, _test (float64 edge-line test) L130, _lookup L155, state_rays_q(idx=None, chunk=1<<22, ext=False) L172-268. experiments/ecro_cq129a/coincide129a.py: ulp32 L28, delta_for L32 (DELTA = 2 ulp32(scene diagonal)), detect(Vs, Fs, delta, log, focus) L114 (focus mask = incremental update), renderer_vertices(objs, poses) L193
- **revision**: b1q129a.py / coincide129a.py / inval129a.py / cq129a.json: cb933bb0 (freeze, 2026-12-14)
- **responsibility**: Makes the receiver address of a relation record independent of which coincident primitive the tracer reports. On a tie (two or more component members contain the ray's plane hit within EPS_X) or a residual, it addresses the canonical primitive (smallest global triangle id, +2^31 if the triangle does not face the ray) at its float64 plane distance t_c. Every other record keeps the B1 address bit for bit.
- **state_io**: In: CtxQ (B1 tables at the poses) + Coincidence tables for that pose. Out: hit int16, bin uint8, seg float32 [n,6], flags uint8 (bit0 coincident partner exists, bit1 canonical != reported, bit2 residual, bit3 tie); ext=True adds the intermediate fields.
- **conventions**: Same ray statement as pt114a (shared offsets, 1e-4 m offset, 1e-3 grazing cut, -w outgoing bin in the hit patch frame). WL129/WL129A terminology: the ray ORIGIN patch is called 'sender' and the hit patch 'receiver' (inval129a.mover_masks: send = repeat(arange(N), K)). WL131/H2 use the opposite naming.
- **training**: none
- **params**: none; DELTA/EPS_X derived from the renderer's float32 vertices
- **geometry_needs**: posed renderer float32 vertices of every triangle; coplanar-overlap coincidence detection per pose (full or focus-incremental)
- **runtime_deps**: WL129 stack (Mitsuba 3.8.0 / Dr.Jit 1.3.1, LabServer69). Coincidence detection is CPU numpy: full detection 41 s on BMW27, incremental up to 12.1 s (WL129A VI). Exact rational correspondence used a fork pool of 8 (evaluation only).
- **checkpoints**: none. Results: local results/cq129a/primary (analysis.json, eval_*.json, repro_*.json); LabServer69 ~/rest_cq129a/results; reviewer package evaluation/129A with a sha256 manifest
- **qualification_scope**: 5 WL129 cases (H1, H2, H3, LR3, BMW27 smooth NoGlass) + R1 fixture, 32 rigid-edit steps, both invalidation modes, 3 processes. Rigid edits only. 'Qualified spatial research baseline; production adoption pending' (RESEARCH_ROADMAP L147, BASELINE_ROLES L23).
- **known_failures**: WL131 Amendment 1 found that its canonical-path cell lookup at the float32 reconstructed end point o + w t_c is wrong when the canonical surface lies exactly on a 25 cm cell boundary: 599 wrong canonical addresses at LR3 T0 (5,982 over all LR3 poses; qualA1 qual_lr3.json Q/fail_no_piece). It caused the WL131 C6 stop (69 uncovered rays). WL129A's own criteria did not test end-point ownership. Further issues: H miss -> Q hit mechanism (BMW27, R1) unresolved; generality of the coplanar-within-2-ulp32 tie model untested; miss-ray bin computed in patch 0's frame (pose-dependent junk, WL131 item 2); flags bit1 BVH-dependent.
- **conflicts**: B1-QP overrides only CtxQ._lookup. WL131's lifecycle uses full coincidence detection per pose (envb1_131.set_pose), not WL129A's incremental update.
- **effort_risk**: Medium: GPU statement plus CPU coincidence tables. The CPU table maintenance dominates update time on BMW27. Risk: the known canonical-address defect on LR3.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the currently qualified (not adopted) addressing baseline. Integrate its carrier geometry layer: B1 tables, poses, coincidence tables, the candidate/canonical choice, flags and the legit rule. Do not integrate its canonical-path cell lookup as is: it has a measured defect. Which canonical lookup goes in (Q vs QP) is UNRESOLVED until WL131 closes and the owner decides.

### B1-QP piece-owned canonical address (b1qp131.CtxQP) - WL131 Amendment 1

- **worklog**: WL131 Amendment 1 (in progress; not closed)
- **paths_entry_points**: experiments/ecro_gr131/b1qp131.py: pt_tri_dist(p,a,e1,e2) L28 (float64 Voronoi closest point), PieceOwner(tab) L55 / lookup(tri, x, front) L69, CtxQP(scene, objs, carrier, coinc) L103, CtxQP._lookup L110 (host round trip: dr.eval + numpy). Selected by envb1_131.build(case, addressing=None) with env GR131_ADDRESSING (default 'QP')
- **revision**: b1qp131.py 8a7c89e6 (2026-12-14)
- **responsibility**: On canonical (tie/residual) records only, the address is the patch that owns the B1 piece cut from the canonical primitive, on the canonical side, nearest by float64 point-triangle distance to the object-frame end point. Ties go to the smaller patch id; no piece on that side gives -1. Everything else is bitwise B1-Q.
- **state_io**: Same outputs as CtxQ.state_rays_q.
- **conventions**: Object-frame float64 distances; T_TRI/T_PID/PSIDE of the B1 table.
- **training**: none
- **params**: none
- **geometry_needs**: B1 piece table with piece->source triangle (carrier129._b0_piece_triangles)
- **runtime_deps**: as B1-Q. The canonical lookup is synchronous CPU work: 21,366 canonical rays per LR3 bank and 93,722 on BMW27.
- **checkpoints**: none. Qualification outputs (local mirror): results/gr131/qualA1/qual_{H1,H2,H3,lr3,bmw,R1}.json, canon/, life/ (raw trace), life_A1b/ (item-2 canonical trace)
- **qualification_scope**: Focused regression (qualp131.py): every hit address at T0 and at every lifecycle step pose. Ownership failures QP 0 on all 6 cases (B1-Q: LR3 599 at T0, 5,982 over all poses). Minimality: changes only where Q failed. C2 relation_q = CtxQP.state_rays_q record for record (H1 673,792; LR3 4,122,112; BMW27 10,179,584). Lifecycle with seed 1319901 exact on all 32 steps under the item-2 representation. This is not a closed-batch verdict, and the primaryA1 rerun results are not available locally.
- **known_failures**: None measured after the correction. The raw (pre-item-2) lifecycle had LR3/BMW27 mismatches (results/gr131/qualA1/life: bmw wheel_lift steps 0-1, lr3 sofa 1-3, vase 0). They are identical under B1-Q and come from the undefined miss-bin and flag bit 1, not from QP.
- **conflicts**: Mutually exclusive with B1-Q's canonical lookup. Owned by the WL131 main session.
- **effort_risk**: Low code size. Risk: it is not yet owner-closed, and the host round trip costs time at scale.
- **disposition**: UNRESOLVED
- **disposition_reason**: It is the evidence-supported correction of B1-Q's canonical address, but it exists only inside the running WL131 Amendment 1. Integration should list it as the pending addressing candidate and freeze nothing until WL131 closes and the owner decides Q vs QP.

### Persistent relation-trace schema (WL131 Amendment 1 item 2: MISS_HBIN sentinel + STATE_FLAG_MASK)

- **worklog**: WL131 Amendment 1 item 2 (owner-approved 2026-12-14)
- **paths_entry_points**: experiments/ecro_gr131/lifecycle131.py: MISS_HBIN = 255, STATE_FLAG_MASK = 0b1101, DIAG_FIELDS ('raw_hbin','diag_bit1') L41-45; canonical_trace(t) L260; compare(S,F) L298; state_hash L324; rkey(ident) L66 (asserts pid < 2^17, pass < 4096, bin/technique < 2^20, j < 1024)
- **revision**: lifecycle131.py 8a7c89e6
- **responsibility**: Defines which traced fields are semantic persistent relation state (hit, hbin with 255 where hit < 0, t, flags bits 0/2/3, segment). The raw miss-bin and flag bit 1 become separate diagnostic fields, excluded from bitwise equality.
- **state_io**: Per ray: hit int32/int16, hbin uint8, t float32, flags uint8, seg float32[6]; diagnostics raw_hbin, diag_bit1.
- **conventions**: Bit 2 (residual) drives invalidation. No consumer reads hbin where hit < 0 (verified by the WL131 amendment).
- **training**: none
- **params**: none
- **geometry_needs**: none
- **runtime_deps**: numpy
- **checkpoints**: results/gr131/qualA1/canon/canon_*.json (P1-P6 checks)
- **qualification_scope**: WL131 qualcanon131 on 6 cases; lifecycle exact on all steps (life_A1b).
- **known_failures**: none measured
- **conflicts**: Native pt114a.state_rays and WL86 traces still emit the raw miss-bin. Consumers comparing raw native state against this schema will see miss-bin differences.
- **effort_risk**: Low
- **disposition**: DEFER
- **disposition_reason**: Owner-approved, but part of the running WL131. Adopt it as the target persistent schema of any integrated relation store once WL131 closes. Until then, reference it without copying.

### Legit stored-state invalidation rule for relation records (inval129a.legit_rule + moduleG129.seg_box)

- **worklog**: WL129A (V SUPPORTED: coverage 1, record-exact and operator-numeric equal to the full rebuild, both modes, 32 steps; VI invalidated fraction <= 0.167)
- **paths_entry_points**: experiments/ecro_cq129a/inval129a.py: legit_rule(tab, K, movers, prev, boxes, prev_flags) (origin on mover | stored hit on mover | stored segment meets previous or current mover AABB padded | flag bit 2), frozen_rule (reference only, reads the full rebuild), account; experiments/ecro_apf129/moduleG129.py seg_box(o,e,lo,hi) L91. Re-implemented inline for WL131 rays in lifecycle131.Life.splice L213-258 (PAD = 0.001 m)
- **revision**: inval129a.py cb933bb0; moduleG129.py 3a3abb67
- **responsibility**: Conservative relation invalidation under rigid edits that uses only the stored previous state and the mover poses, never a full rebuild.
- **state_io**: In: stored (hit, bin, seg, flags), movers, mover boxes at T_prev and T_cur (+1 mm). Out: boolean invalidation mask and accounting.
- **conventions**: 'sender' = ray origin in WL129A naming. Segment end for a miss = o + 30 w.
- **training**: none
- **params**: pad 1 mm
- **geometry_needs**: posed mover AABBs (previous and current)
- **runtime_deps**: numpy
- **checkpoints**: none
- **qualification_scope**: B1-Q, 5 scenes + R1, rigid edits. Over-invalidation about 1x (H3) to 4-6x (BMW27).
- **known_failures**: With B1-Historical, coverage < 1 because of tie label flips. Valid only together with canonical addressing.
- **conflicts**: none; WL131's lifecycle uses the same rule
- **effort_risk**: Low
- **disposition**: INTEGRATE
- **disposition_reason**: Qualified (WL129A V) stored-state-only rule. Its correctness is independent of the WL131 discovery/quadrature candidates. Use it for every relation backend on a persistent carrier, with canonical addressing.

### R-Control relation placement offsets (eval129.control_offsets; verbatim copy adapt131.control_offsets)

- **worklog**: WL129 (R-Control SA/A remove 10-17 % of Module E error; APF-H3), WL131 arm R1
- **paths_entry_points**: experiments/ecro_gr131/adapt131.py control_offsets(kind in {'iid','S','A','SA'}, n, seed, kappa=8) L121; eval_b1_131.arm_rcontrol(N, R, kind, seed, kappa) L82
- **revision**: eval129.py f3efced8; adapt131.py d3b5fbba
- **responsibility**: Same 64 bins x kappa rays and the same native weights, but per-patch independent offsets that are spatially and/or angularly stratified (SA permutes the spatial strata against the angular strata).
- **state_io**: offsets [4, N, 64*kappa] float32 -> rays (pid, b, u0..u3), weight native_w = z*dOmega/kappa
- **conventions**: Same measure as native. WL131 uses seed s + 7K.
- **training**: none
- **params**: seed
- **geometry_needs**: none beyond the carrier
- **runtime_deps**: numpy
- **checkpoints**: none
- **qualification_scope**: WL129 Module E; WL131 comparator
- **known_failures**: none (comparison baseline)
- **conflicts**: Changes the relation versus native, so any checkpoint trained on native offsets is invalid for it
- **effort_risk**: Low
- **disposition**: DEFER
- **disposition_reason**: Roadmap: Angular Stratification is 'kept as the later comparison baseline, not implemented as a candidate'. Expose it as a selectable relation backend for comparisons, not as the default.

### WL131 geometry-driven discovery + R3 geometry-only allocation (gr131)

- **worklog**: WL131 (regular, in progress; GR-H1 primary, verdict pending)
- **paths_entry_points**: experiments/ecro_gr131/gr131.py: hash_u01(seed,*keys) L53 (splitmix64, 24-bit float32), Proxies L63, Hierarchy(obj, c_canon) L93 / refit(px) L154, discover(px, H, nodes, receivers, cap, dev, chunk, objects=None) L175, footprints(px, nodes, recs, dev) L264, bin_weights(fp, recs, n_recv, dev) L311, apportion(total, w, floor=1) L349, stratified_rays(counts, receivers, seed, pass_id, budget_scale=1.0) L399, covered(...) L537 (C6 completeness). Adapters adapt131.proxiesB1(ctx, tab_canon) L148, proxies86(Gm) L26
- **revision**: gr131.py d3b5fbba (frozen gr131_v1)
- **responsibility**: Visibility-free conservative discovery of which hierarchy nodes a receiver patch can possibly see. Per-object canonical BVH over patches; plane and facing culls; per-receiver record cap 1024; unresolved node records are kept. Then geometry-only allocation of 512 rays over the 64 bins: n_b = 1 + LR(448, c_b), equal-solid-angle x equal-area cells, hashed jitter. Weight z*dOmega_b/n_b, which equals the native weight at n_b = 8.
- **state_io**: records {recv, ri, node, unresolved, touched (receiver, object)}, footprints {z0,z1,p0,pw,omega}, c [N,64] key density, counts [N,64], rays {pid, b, u0, u1, u2, u3, w, z, ident (pid, pass, bin, j)}
- **conventions**: Native measure (cos dOmega, patch-mean over the receiver area). Sample identity is canonical and pose-independent. Records are search indices, not transport units (§2). Torch float64 on GPU for discovery.
- **training**: none
- **params**: cap 1024, budget 512, pass ids 3/41/42/1042, seeds 1310001-8
- **geometry_needs**: per-patch posed AABB/sphere (+2e-4 m pad), normal cone, recv_min = inf over the patch of x.n_p, canonical T0 centroids for the BVH topology
- **runtime_deps**: torch (2.3.1+cu121 on 69), numpy, the B1 or WL86 tracer for the traced part
- **checkpoints**: none. Stopped v1 completeness (local): results/gr131/primary/complete/complete_b1_lr3.json: LR3 5.87 M records of 64.8 M pairs, 2,976/8,051 receivers at cap, 3.93 M unresolved, peak 2.0 GB, discovery 2.5 s
- **qualification_scope**: WL131 primaryA1 (not available locally): 6 B1-Q cases + 4 WL126 fixtures + 7 WL126D views
- **known_failures**: v1 C6 stop on LR3 (69 uncovered), attributed to B1-Q addressing, not to discovery. Design limit: records cover about 75 % of pairs in closed rooms (§7).
- **conflicts**: Owned by the WL131 main session. Any integration must not re-implement or fork it while WL131 runs.
- **effort_risk**: Medium effort after close-out (imports unchanged). Risk: verdict unknown.
- **disposition**: DEFER
- **disposition_reason**: GR-H1/GR-H5 verdicts are pending. WL131 is not authorised for adoption. Reserve a backend slot that consumes its rays in the plan §1 format, and decide after the WL131 close-out.

### WL131 R4 relation-local two-pass mixture quadrature (gr131.r4_plan)

- **worklog**: WL131 (GR-H2, conditional on R3 contracts; verdict pending)
- **paths_entry_points**: gr131.mixture_rays(receivers, tech, n_def, seed, pass_id, weight_scale, dev) L436, techniques L568, r4_pass2 L619, r4_plan(R, recs, fp, H, seed, budget, tmax, trace, dev) L639 (trace(rays) -> dict(hit,t))
- **revision**: gr131.py d3b5fbba
- **responsibility**: Pass 1: R3 at 256 rays (weight 1/2, kept). Pass 2: 256 rays from a balance-heuristic mixture of a defensive per-bin technique (max(K/4, 64) rays) and footprint techniques of the top 64 records, selected only from pilot hit identities and distances.
- **state_io**: rays + per-ray weights z/density*1/2; tech table {ri, z0, z1, p0, pw, n, tid, state}; n_def [N,64]
- **conventions**: Balance-heuristic weights are absolute, not per-bin uniform. Under render126d.Coupling's per-bin normalisation they become a self-normalised ratio estimator.
- **training**: none
- **params**: tmax 64
- **geometry_needs**: as R3 + pilot trace
- **runtime_deps**: as R3
- **checkpoints**: none
- **qualification_scope**: pending
- **known_failures**: Dev: the one-ray defensive part doubled the error (0.19 vs 0.09); changed before the freeze (disclosed).
- **conflicts**: As R3
- **effort_risk**: Higher risk than R3: the pilot must be traced inside the update loop.
- **disposition**: DEFER
- **disposition_reason**: Pending WL131 verdict; conditional on R3.

### WL131 persistent relation lifecycle / selective update (lifecycle131.Life)

- **worklog**: WL131 (GR-H4 required, pending; qualA1 regression exact)
- **paths_entry_points**: lifecycle131.Life(case, cap, seed, budget, tmax) L78: fresh() L106, selective(prev, movers, boxes) L139, splice(prev, regen, new_r, movmask, boxes) L213, compare L298; envb1_131.set_pose(st, poses) (Ctx129.set_poses + full coincidence detection)
- **revision**: lifecycle131.py 8a7c89e6
- **responsibility**: Updates the stored relation state from the previous state and the poses only. D = receivers on a mover, or that touched a mover root at T_prev (stored) or T_cur (mover-only traversal). Records of D are rediscovered, c and counts recomputed, rays whose counts changed regenerated with the same canonical ids, and each stored trace kept unless the legit rule invalidates it. R4 pass 2 is replanned for D and for receivers with a retraced pilot ray.
- **state_io**: State S = {ri, node, unres, touched, c, cnt3, cnt1, r3, p1, p2 (ray + trace fields, sorted by rkey), tech, ndef, timing}; accounting A per part (retraced fraction, regenerated, invalidated).
- **conventions**: Determinism: per-receiver sequential reduction (no atomics). Equality is bitwise on every persistent field.
- **training**: none
- **params**: pad 1 mm
- **geometry_needs**: posed proxies, refit BVH, mover AABBs
- **runtime_deps**: torch + the B1 tracer
- **checkpoints**: results/gr131/qualA1/life_A1b/*.json (all steps exact), life/*.json (raw-trace mismatches, historical)
- **qualification_scope**: Regression seed 1319901 on 28 + 4 steps; primary pending
- **known_failures**: The raw trace (pre-item 2) was not equal (miss-bin in patch 0's frame, BVH-dependent bit 1).
- **conflicts**: Overlaps with WL129A's legit rule (uses it) and its incremental coincidence update (WL131 uses full detection instead).
- **effort_risk**: Medium
- **disposition**: DEFER
- **disposition_reason**: It is the only implemented selective update that covers discovery, allocation and trace together, but its GR-H4 verdict is pending and WL131 owns it.

### adapt131.relation_q - generalised B1-Q/B1-QP relation statement for given per-ray offsets

- **worklog**: WL131 (C2 contract: with native offsets = state_rays_q record for record; H1 673,792, LR3 4,122,112, BMW27 10,179,584 equal)
- **paths_entry_points**: experiments/ecro_gr131/adapt131.py relation_q(ctx, pid, b, u0, u1, u2, u3, chunk=1<<22, seg=False, hist=False) L181 -> (hit int32, hbin uint8, z float64, t float32, flags uint8[, seg float32 [n,6]][, hist dict]); _csa_receiver(ctx, o, w, ok, hist) L226 (verbatim CtxQ receiver part)
- **revision**: adapt131.py d3b5fbba
- **responsibility**: The trace half of a coupling backend on B1 carriers: any (pid, bin, offsets) ray set -> canonical receiver address, outgoing bin at the hit, distance, flags and segment.
- **state_io**: rays in, trace out (above)
- **conventions**: z = receiver cosine recomputed from (b, u2) in float32 -> float64. t = 30 on a miss. Calls ctx._lookup, so it works with either CtxQ or CtxQP.
- **training**: none
- **params**: none
- **geometry_needs**: posed CtxQ/CtxQP
- **runtime_deps**: WL129 stack
- **checkpoints**: none
- **qualification_scope**: C2 exact on all 6 B1 cases (qualA1 C2_T0)
- **known_failures**: Does not return a sender endpoint (no within-patch parameterisation on B1 pieces), so the WL126D Coupling cannot be built from it directly.
- **conflicts**: WL131 file; frozen hash in deploy manifest
- **effort_risk**: Low to use unchanged; medium to add sender coordinates (new carrier feature)
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is exactly the replaceable trace boundary for B1 carriers and is already record-equal to the native statement with native offsets. Import it unchanged after the WL131 close-out, behind a backend interface. A sender-coordinate adapter is required for functional consumers.

### Functional Coupling Interface consumer: render126d.Coupling + trace_bank + native_banks (WL126D)

- **worklog**: WL126D (H2 CONDITIONALLY SUPPORTED, component level, dense coupling); WL131 GR-H3 substitutes candidate banks
- **paths_entry_points**: experiments/ecro_dft126d/render126d.py: Coupling(co, banks, per, lut) L139 (builds Qh via learn126d.local_stencil/evaluation_matrix, Pm [n*64*441, H] and P1 [n*64, H] CSR, seen, node_mass), couple(b, functional) L191, project(y, functional) L196, same_coupling L211, native_banks(ctx, recv, patches) L221, trace_bank(ctx, recv, patches, b, q) L236; learn126d.local_stencil(q, bn, basis) L94; h2sub131.bank_of / group_by_receiver (asserts exactly 512 rays per receiver)
- **revision**: render126d.py 735c6a2e; learn126d.py 7a837d2d
- **responsibility**: The H2 consumer of a relation bank. It gathers the sender outgoing functional at the hit (Qh, Local441 3x3 spatial x 7x7 angular stencil per sender bin) and projects incident radiance onto receiver nodes, per receiver bin (P1 pointwise, Pm functional with seen masks).
- **state_io**: bank dict: q float32 [n_recv*512, 4] = (u, v, z = cos theta in the receiver frame, phi01 = (phi+pi)/2pi); bn int64 receiver bin; ww float64 ray weight; hit int64 indices of rays whose sender is a cohort patch; src int32 sender patch; sq float32 [H,4] = (a, b in [0,1] within the sender patch, z_s = dot(-w, n_sender), phi01_s); sb int32 sender bin
- **conventions**: P1 and Pm normalise weights per receiver bin (vals = w / sum_bin w), so the consumer computes a per-bin weighted mean, not native E1 = sum w L. Requires ctx.subcoord (WL86/tracer115 only). The front test uses the shading frame. Ring 0 accepts z < 0 below the parent-frame horizon (learn126d.local_stencil L100-103).
- **training**: H2 sender/receiver are learned (H2 subsystem); the Coupling has no parameters
- **params**: none in the coupling
- **geometry_needs**: continuous within-patch sender coordinates; cohort patch lists; fixed 512 rays per receiver
- **runtime_deps**: torch (sparse CSR), Mitsuba via the WL86 ctx; historical 5080 / Mitsuba 3.5.1; on 69 via env131
- **checkpoints**: H2 C1 checkpoints results/dft126d/stageC1/checkpoints/*.pt (44 files, local), identities in results/dft126d/stageD/run_identity.json
- **qualification_scope**: WL86 fixtures, 16-receiver Lambertian cohorts
- **known_failures**: The advantage is conditional on dense coupling; native 8 rays lose most of it (D4). The dense apparatus costs 3.9-5.1 s + 77-180 MB per cohort. N7 P1 is 0.5 GB.
- **conflicts**: Owned by the H2 session (WL131 plan §1: 'WL131 supplies different rays and weights, never a different format').
- **effort_risk**: Medium to High for mesh carriers: needs a new piece/patch parameterisation for sq and a cohort definition. Fixed 512/receiver blocks forbid ladder budgets.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It is the agreed shared consumer format (plan §1). Integration should target it as the functional consumer contract. On B1/mesh carriers it is blocked by the missing sender endpoint parameterisation.

### WL126 dense physical banks / coverage decomposition (couple126.trace_bank, coverage126) and WL126D dense half-A coupling

- **worklog**: WL126 Stage A/B, WL126D Stage B''-E (dense coupling apparatus), WL131 R2
- **paths_entry_points**: experiments/ecro_dft126/couple126.py: BANK=128 Sobol rays per bin per receiver per bank, RECEIVERS=16, trace_bank(ctx, receiver, patches, cfg, sss, seed, draws) L73 (also returns physical response ref [2,n,3]), native(...) L50 (asserts native weights = model86.ray_weights), receiver_tensors L127, moments L148; coverage126.pair_codes / one L15-40; run126_131 extra dense banks seed 13170000 + 3001 i
- **revision**: couple126.py 885fe417; coverage126.py 9f767a36; physical126.py 0acdf099
- **responsibility**: Capacity/physical control: a dense, independently seeded relation (two halves) giving the reference coupling action and the missing-support vs within-key decomposition (key = receiver, receiver bin, sender patch).
- **state_io**: bank dict as trace_bank + ref (physical incident hit values, two draws)
- **conventions**: ww = z*2*pi/(64*128); same frame and measure as native
- **training**: none
- **params**: none
- **geometry_needs**: WL86 ctx with subcoord and physical126.response
- **runtime_deps**: historical 5080 / Mitsuba 3.5.1; reproduced on 69 (not bitwise)
- **checkpoints**: stored banks under local results/dft126/primary/physical, plots/composition_*.npz (344 MB total results/dft126; 5.7 GB results/dft126d)
- **qualification_scope**: WL126 fixtures; precision by half-split
- **known_failures**: E2_T0 stored-bank precision 0.145 needed extra banks (WL131 run126_131 docstring)
- **conflicts**: none
- **effort_risk**: Seconds per cohort; not a production relation
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: WL126D explicitly calls it an experimental apparatus, not a production relation. It is the capacity control that qualifies every coupling backend.

### B1-Q dense hashed-iid relation reference (eval_b1_131.DenseB1)

- **worklog**: WL131 R2 on B1-Q cases
- **paths_entry_points**: experiments/ecro_gr131/eval_b1_131.py DenseB1 L118 (kappa_d = 512 rays per bin, two halves), e1_and_keys(R, r, tr, table, N) L104 (E1[p,b] = sum w*T[hit,hbin]), metrics L153, observed_dense L160
- **revision**: eval_b1_131.py d3b5fbba
- **responsibility**: Dense reference coupling on evaluation receivers of mesh scenes, for the missing/within-key decomposition of a relation backend.
- **state_io**: E1 [n,64,3], key codes
- **conventions**: Absolute E1 (sum of weights x sender table), native measure
- **training**: none
- **params**: seed 131710, n_eval 1024
- **geometry_needs**: B1-Q ctx
- **runtime_deps**: WL129 stack
- **checkpoints**: none locally for primaryA1
- **qualification_scope**: pending WL131
- **known_failures**: none recorded
- **conflicts**: WL131-owned
- **effort_risk**: Low
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: It is the only dense coupling reference on mesh carriers. Keep it as the control for any backend comparison.

### geom121 analytic float64 dielectric fixture geometry (WL121)

- **worklog**: WL121 (relationship-centric transport, rapid feasibility)
- **paths_entry_points**: experiments/ecro_rc121/geom121.py: Body L86, sphere_body/lens_body L134-138, diel_split L171, room_hit L205, face_uv L229, hist_index L250, object_exits L290
- **revision**: geom121.py 8ae2b7e5
- **responsibility**: Analytic room + glass sphere/lens geometry with exact Fresnel branches for first-object transport. It is not the native ECRO relation and has no patch/bin relation layout.
- **state_io**: torch float64 rays/histograms
- **conventions**: face (u,v) in metres; evaluation bins 3.125 cm/16
- **training**: none
- **params**: none
- **geometry_needs**: analytic only
- **runtime_deps**: torch, deterministic algorithms
- **checkpoints**: none
- **qualification_scope**: WL121 fixtures
- **known_failures**: n/a for this subsystem
- **conflicts**: none
- **effort_risk**: n/a
- **disposition**: REJECT_FOR_CURRENT_INTEGRATION
- **disposition_reason**: Not a relation or addressing backend (the task's 'geom121?' guess is incorrect). It belongs to the dielectric/optical fixture line, if anywhere.

### Optical boundary port addressing and exterior gather coupling (WL128 ports128.Ports/Lattice; WL130 couple130 C_ext)

- **worklog**: WL128, WL130 (central SUPPORTED), WL130A
- **paths_entry_points**: experiments/ecro_opt128/ports128.py: Ports(dom) L117 / locate(P, f) -> (patch id, u_p, v_p), Lattice(n_xy, n_ang) L218 (bin-local hats, H2 local441 = (3,7)); experiments/ecro_mch130/couple130.py: RoomState L58, bounce_atoms L90 (exterior incident atoms: area-uniform boundary point, cosine outward direction, flux), bounce_forward L112
- **revision**: see ecro_opt128 / ecro_mch130 (not modified since their close-outs)
- **responsibility**: Optical consumer-side addressing: per-domain analytic port partitions (sphere 8x4 equal-area lat-long, rectangles, prism caps), interior/exterior hemispheres, 64-bin ECRO layout, bin-local q = (u_p, v_p, zz, pp). Free-space coupling to the room by analytic torch gather on 3.125 cm receiver cells, not by the B1/WL86 relation.
- **state_io**: flux atoms -> hat moments
- **conventions**: q is BIN-LOCAL (zz = 4 cos - ring, pp = 16 phi/2pi - sector), whereas the WL126D bank q is absolute (z = cos, phi01). Ports point into the port's medium.
- **training**: learned interface response (optical subsystem)
- **params**: optical subsystem
- **geometry_needs**: analytic convex domains
- **runtime_deps**: torch (optics128), local RTX 5080
- **checkpoints**: optical subsystem
- **qualification_scope**: four convex homogeneous fixtures
- **known_failures**: No mapping onto B1-Q mesh carriers exists. WL131 GR-H6 K1 is analysis only.
- **conflicts**: Room coupling in WL130 bypasses the native relation entirely.
- **effort_risk**: High: needs a port<->carrier identity map (B1 per-side patches PSIDE, KFRONT/KBACK) and a coupling backend that emits atoms in port coordinates
- **disposition**: DEFER
- **disposition_reason**: Owned by the optical/H2 subsystem. For this subsystem it defines a third consumer that the coupling-backend boundary must allow. No integration of its geometry is warranted until a port->carrier mapping is specified.

#### Interface facts

1. ADOPTION STATUS (from code and living docs).
- Production/native addressing: mesh102 B0 world grid with pt114a.Ctx.patch_of (ids NOT persistent under edits).
- Currently qualified, NOT adopted: B1-Q (WL129A; RESEARCH_ROADMAP.md L140-149: "qualified as a spatial research baseline ... Production adoption is pending"; BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md L23).
- Candidate inside running WL131: B1-QP (Amendment 1, envb1_131.build default addressing 'QP', overridable by env GR131_ADDRESSING='Q'). Its focused regression is clean: ownership failures 0 vs B1-Q LR3 599 at T0 / 5,982 over all poses; C2 exact; lifecycle exact under item 2. Not closed.
- WL131 R3/R4/lifecycle: candidates, verdicts pending. Their design doc says "Nothing here is adopted".
- Roadmap owner order: Carrier qualification (done) -> Angular Stratification (comparison baseline, not a candidate) -> Adaptive Relation Sampling (separate regular WL, not authorised) -> transport-aware APF -> Incremental Generator. None of these is authorised.

2. NATIVE RELATION LAYOUT (pt114a.py L430-450, pt86.py L353-375, scene86 REP via ecro86.json 'representation').
- NB=64 = NZ 4 rings uniform in z = cos theta x NPHI 16 sectors (phi = atan2(y,x)+pi in the patch frame (t,b,n)). bin = iz*16 + iphi (bin_of L124; dir_in_bin(bn,a,b) L130).
- KAPPA=8, K=512 rays per patch. Ray index r = pid*512 + k, incident bin k//8.
- Offsets: u_state_np (4,1,512) float32 from np.random.default_rng(table_seed=86001), SHARED by every patch (broadcast in set_tables L120). u0,u1 = patch sample (piece CDF + uniform triangle), u2,u3 = in-bin.
- Origin = patch_point + 1e-4 * n_patch. Valid iff dot(w, n_patch) > 1e-3.
- Outputs: hit int16 (-1 none or back face of a one-sided object); bh uint8 = outgoing bin at the HIT patch for direction -w (toward the origin); seg float32 [n,6] = (o, o + w t), t = 30 on a miss.
- Native weight per ray = z*dOmega/kappa, dOmega = 2pi/64 (model86.ray_weights L40, shared across patches, asserted in couple126.native L57). The sum over a patch's rays approximates pi.
- Native E1 (model86.ECRO.apply L109-124) = sum over rays of Bq[hit, dbin] * rw -> E1 [L, N, 64, 3] in absolute measure (cos-weighted integral over the bin, RGB linear). model86.GeoState(geom, hit, dbin, dev) L49 reshapes hit/dbin to [N, K]. A fixed N x 512 bin-major layout and globally shared weights are hard-wired.
- The generator input uses form factors Ft = scatter of rw/pi over (origin, hit) (form_factors L83) plus global message passing with a global mean. Hence ANY relation change (offsets, counts, weights, addressing) changes every learned factor. A native checkpoint is valid only for the relation statement + offsets + carrier it was trained on. Selective relation updates do not yield selective generator updates ('Incremental Generator' is not authorised).

3. NAMING INVERSION (must be fixed in the protocol).
- WL129/WL129A call the ray ORIGIN patch 'sender' and the hit patch 'receiver' (inval129a.mover_masks; ADAPTIVE_SPATIAL_CARRIER_WL129 C6 r = (i, x_i, omega_i, j, x_j, omega_j, w_r)).
- WL131/H2 call the origin the 'receiver patch' (it gathers incident radiance) and the hit the 'sender patch' (plan §1; render126d.Coupling src/sb = hit patch/bin).
- Physically: origin patch p, incident bin b in p's frame, gathers L_out(hit patch, bin bh).

4. B1 CARRIER (carrier129.py, ctx129.py).
- Object frame = T0 world as loaded; x_w = R x_o + t. transform_tables(tab, objs, poses) L157 returns a world view with the same ids.
- Ctx129.set_poses(poses) L68 writes float32 vertex_positions/normals into Mitsuba (scene loaded with optimize=False) and refreshes the GPU tables. B1 lookup L117-132: key (object, face class, floor(x_o/0.25), side), cell fallback order (0, -1, +1) along the class axis, GPU codes as uint32 (no overflow guard anywhere; MeshGeom.encode is int64).
- Patch ids are int16 in every trace (asserts N < 32768 at mesh102.py L177 and carrier129 Tables.finish). Measured N: H1 1,316, H2 1,412, H3 1,416, R1 3,636, LR3 8,051, BMW27 19,882.
- lifecycle131.rkey asserts pid < 2^17.

5. B1-Q / B1-QP TRACE API.
- b1q129a.CtxQ(scene, objs, carrier, coinc).state_rays_q(idx=None, chunk=1<<22, ext=False) -> (hit int16, bin uint8, seg float32 [n,6], flags uint8 [bit0 coincident, bit1 canonical != reported (diagnostic), bit2 residual (invalidation), bit3 tie]).
- Generalised to arbitrary rays by adapt131.relation_q(ctx, pid, b, u0, u1, u2, u3, chunk, seg=False, hist=False) -> (hit int32, hbin uint8, z float64, t float32, flags uint8[, seg][, hist]). With native offsets it equals state_rays_q record for record (C2).
- Coincidence state: coincide129a.delta_for(V) (DELTA = 2 ulp32 of the scene diagonal), detect(Vs, Fs, delta, focus=None) (focus = incremental), b1q129a.Coincidence(objs, poses, pairs, delta). envb1_131.set_pose(st, poses) = Ctx129.set_poses + FULL detection + set_coincidence. The plan (§5.4) says coincidence tables are carrier geometry shared by the selective and fresh paths, not relation state.
- B1-QP: b1qp131.CtxQP overrides only _lookup (host numpy PieceOwner.lookup(tri, x_obj, front)).

6. PERSISTENT TRACE SCHEMA (WL131 Amendment 1 item 2; lifecycle131 L41-45, L260).
- Persistent: hit; hbin (255 where hit < 0); t; flags & 0b1101; seg float32 [6].
- Diagnostic only: raw_hbin, diag_bit1.
- Sample identity: (receiver pid, pass, bin or technique node, j) -> rkey; counter-hash RNG gr131.hash_u01(seed, pid, pass, b, j, dim).

7. WL131 RELATION INTERFACE (plan §1 'Functional Coupling Interface'; gr131 docstring).
- A coupling = per receiver patch, a list of relation rays carrying:
  - receiver endpoint (u, v, z, phi) and receiver bin;
  - weight in the native measure (cos dOmega, patch-mean);
  - at a hit, the sender patch, sender bin and sender endpoint (u, v, z, phi).
- Ray generators return dicts {pid, b, u0, u1, u2, u3, w, z, ident} (stratified_rays L399, mixture_rays L436, r4_plan L639 with trace(rays) -> dict(hit, t)).
- Budget 512 per receiver; bins, patches and the relation statement are unchanged. Discovery records are search indices, independent of E1/Bq/Local441 (C9). Allocation reads geometry and pilot hit identities/distances only (C5).
- On B1 carriers WL131 produces (rays + relation_q trace) but NO sender endpoint, because pieces have no (a,b) parameterisation. The C3 joint-endpoint bank is realised only on WL86 fixtures through render126d.trace_bank, which needs ctx.subcoord (tracer115.Ctx115.subcoord L67).
- render126d.Coupling normalises weights per receiver bin (P1 vals = w / sum_bin w, render126d L178-179) and h2sub131.group_by_receiver asserts exactly 512 rays per receiver. Absolute weights from R3/R4 are therefore used as relative weights within a bin there, but as absolute E1 weights in native ECRO / eval_b1_131.e1_and_keys L104.

8. PROPOSED REPLACEABLE COUPLING-BACKEND BOUNDARY (does not touch WL131 internals).
(a) Carrier layer, shared and owned outside WL131:
- B1 tables + poses (transform_tables);
- coincidence tables per pose;
- canonical addressing mode (Q or QP; UNRESOLVED);
- persistent per-patch identities, sides (PSIDE, KFRONT/KBACK) for optical ports.
(b) RelationBackend protocol, one implementation per arm:
- generate(carrier_state, receivers, budget, seed) -> rays {pid int64, b int64, u0..u3 float32, w float64 absolute native measure, ident int64 [n,4]};
- trace(ctx, rays) -> {hit int32 (-1), hbin uint8 (255 on miss), t float32, flags uint8 & 0b1101, seg float32 [n,6]} = adapt131.relation_q on B1, trace86 on WL86;
- optional sender_coords(ctx, rays, trace) -> sq [H,4], available only where the carrier has a within-patch parameterisation;
- update(prev_state, movers, boxes_prev_cur, poses) -> (state, accounting), with the contract update == fresh build bitwise (C8).
- Implementations: R0 native offsets (default; checkpoint-compatible), R1 R-Control SA/A (comparison), R2 dense (control only), R3/R4 = gr131 imported unchanged after the WL131 close-out.
(c) Consumer adapters, each reading only the bank:
- native ECRO: E1 = scatter_add over (pid, b) of w*Bq[hit, hbin] plus a Ft builder from per-ray w/pi; checkpoint valid only for R0 on the trained carrier;
- H2: render126d bank (q, bn, ww, hit-index, src, sq, sb) with fixed 512 per receiver; requires sq;
- optical: an atom view (point, direction, flux weight, port id) through a port->carrier identity map (not implemented).
- The boundary freezes only the bank schema (plan §1 + item-2 schema) and the trace signature, both already declared by WL131, so it does not compete with WL131's discovery, quadrature, storage or cache-validity ownership.

9. REBUILD / SELECTIVE SUPPORT AND INVALIDATION DEPENDENCIES.
- B0: rebuild only (ids shift).
- WL86 grid: fixed layout; WL126D Stage E rebuilt the dense banks and the Coupling after the edit with frozen weights.
- B1-Q + legit rule: invalidate if origin on a mover | stored hit on a mover | stored segment meets the T_prev or T_cur mover AABB + 1 mm | residual flag. Retrace those records. Record-exact to the full rebuild (WL129A V); invalidated fraction <= 0.167.
- WL131 lifecycle adds:
  - records: rediscover D = mover receivers U receivers that touched a mover root at T_prev (stored 'touched') or T_cur;
  - allocation: recompute c/counts for D;
  - regeneration: same canonical ids;
  - R4 pass 2: replan for D plus receivers with retraced pilot rays.
- Dependency chain: object poses -> posed vertices (float32 in Mitsuba) -> carrier world tables + proxies/BVH refit -> coincidence tables -> canonical addresses -> relation traces -> (native) Ft and E1 -> ALL generator factors; (H2) Qh / Pm / P1 rebuild.
- Relation state does not depend on light, materials or fields (C5). The native generator does depend on materials via mat_states.

10. RUNTIME FACTS.
- B1 lineage: LabServer69, RTX 3090 shared with TransGI (admission lock /tmp/transgi_admit.lock), Mitsuba 3.8.0 / Dr.Jit 1.3.1 (RT117_MI_DIR ~/rest_dyn101/external/mi_3.8.0), torch 2.3.1+cu121, Python 3.10.21 (results/gr131/primary/complete/complete_b1_lr3.json env).
- Scenes hard-coded with sha256: BMW27 ~/bmw27_scenes/... is absent on this local PC; LR3 ~/TransGI-Reproduction-data exists locally.
- WL126D lineage: local RTX 5080, Mitsuba 3.5.1 / Dr.Jit 0.4.6, torch 2.8.0+cu128. backend125.configure asserts '5080' (experiments/ecro_ibft125/backend125.py:47); env131 replaces it. Results on 3.8 are reproductions, not bitwise.
- Local external/mi39_dyn101 (Mitsuba 3.9.1 / Dr.Jit 1.5.0) is env117's local default.

11. MEASURED SCALE (stopped v1, LR3, local file): 4,122,112 native rays, 2,528,632 hits, 5.87 M discovery records (9 % of 64.8 M pairs), 2,976 receivers at cap 1024, 3.93 M unresolved, discovery 2.5 s, peak 2.0 GB, hierarchy 16,077 nodes, state_rays_q 4.9 s.


#### Open questions (audit)

- Which canonical addressing goes into the integration: B1-Q (WL129A-qualified, with the measured LR3 cell-boundary defect: 599 wrong canonical addresses at T0) or B1-QP (WL131 Amendment 1, regression-qualified, but inside an unclosed batch)? This needs the WL131 close-out and an owner decision.
- WL131 primaryA1 results (GR-H1..H6, including the rerun C6 gate) are not mirrored locally. The integration protocol cannot freeze R3/R4/lifecycle dispositions until they are reported.
- The H2 consumer (render126d.Coupling) requires a continuous sender endpoint (ctx.subcoord), which exists only for the WL86 analytic grid. No within-patch parameterisation exists for B1/B1-Q mesh pieces. Which subsystem owns defining one, and is it an architecture change (new carrier feature) needing its own brief?
- Native ECRO checkpoints are tied to the relation statement + shared offsets (table_seed 86001) + carrier. At T0, B1-Historical equals B0 bitwise, but B1-Q/B1-QP differ on 0.12-0.84 % of records. Must the native checkpoints be retrained, or evaluated as a labelled mismatch, when the carrier switches to B1-Q/QP?
- Weight semantics conflict: native E1 uses absolute per-ray weights (sum approx pi), while render126d.Coupling normalises per receiver bin. Should the integrated bank carry absolute weights and leave normalisation to the consumer? Is a per-bin-normalised R4 mixture (ratio estimator) acceptable to the H2 owner?
- The 'sender'/'receiver' naming is inverted between WL129/WL129A (origin = sender) and WL131/H2 (origin = receiver). The frozen protocol must pick one convention and map the other explicitly.
- GPU lookup key codes are cast to uint32 with no overflow guard (pt114a/ctx129/b1q129a _lookup). Patch ids are int16 (N < 32768; BMW27 already 19,882). Neither limit has been tested on larger assets.
- WL131 lifecycle uses FULL coincidence detection per pose (envb1_131.set_pose), while WL129A qualified an incremental focus detection (12.1 s vs 41 s on BMW27, CPU). Which does the integration use, and does the incremental path remain equal to full detection at scale?
- The front-test statements differ: the WL86/WL126 traces use the shading frame (si.to_local(-w).z > 1e-6); the B1 family uses the geometric normal and KBACK = -1. Is a unified backend required to reproduce both bitwise, or are they carrier-specific?
- WL129A unresolved: the per-record mechanism of 'H miss -> Q hit' records (BMW27 2,044, R1 5,191 at T0), and whether the coplanar-within-2-ulp32 coincidence model covers non-coplanar near-coincident, curved or instanced geometry.
- Optical consumers (WL128 ports, WL130 C_ext gather) use analytic torch geometry with bin-local q coordinates, not the B1/WL86 relation. A port -> carrier identity map (PSIDE / KFRONT / KBACK) is analysis only (WL131 GR-H6 K1). Who specifies it?
- The WL126D H2 advantage is conditional on dense coupling (seconds per 16-receiver cohort). Whether any production relation backend (R3/R4 or other) recovers it is the deferred 'production geometry-coupling' question. WL131 GR-H3 tests only non-inferiority to R1_SA, on WL126D views.
- Runtime split: the B1 lineage runs on LabServer69 (Mitsuba 3.8, BMW27 scene only there), while the WL126D lineage was produced on the local 5080 (Mitsuba 3.5.1, '5080' assert in backend125.configure). Which machine and stack does the unified framework target, and are 3.8 reproductions (not bitwise) acceptable as the integration reference?


## Existing frame reconstruction / denoising (WL118A integration of the Denoising Track; WL132 Amendment 1 scope). Code: experiments/ecro_recon_xri (glue) + 54 byte-identical imported files in experiments/{ecro_rep117, ecro_rep116a, ecro_rep116, ecro_rep115, ecro_rep114, ecro_rep113, ecro_recon111, ecro_recon111a, ecro_denoise105}, wrapping Main's native runtime experiments/ecro_rt117 (Main WL117).


### RAW native pass-through + camera-input renderer adapters (ReconPipeline RAW over rtsss_r117.Runtime / rtlr3_r117.Runtime)

- **worklog**: WL117 (Denoise_Reconstructor) built the adapters and pipeline; WL118A (Main, filed as XRI) integrated them. Main WL117 (docs/worklogs/117_WORKLOG_ECRO_RUNTIME_OPTIMIZATION_AND_COST_ATTRIBUTION.md) is a different document: it built the native runtime ecro_rt117 (frozen Dr.Jit programs, gen117, table_b3) that these adapters wrap. Keep the two WL117s apart.
- **paths_entry_points**: experiments/ecro_recon_xri/recon_xri.py:293 open_renderer(scene, **kw); :261 ReconPipeline (RAW = PP.Pipeline.render inherited unchanged, experiments/ecro_rep117/pipe_r117.py:95-100); experiments/ecro_rep117/rtsss_r117.py:332 Runtime(arm='CAR1', compile=True), :343 set_state(geom, light_cfg), :351 set_light(light_cfg), :361 frame(cam, spp, sd, frozen=True) -> State.frame :279 (program :255 _frame_prog = Ctx115.prefix2 + 'pc' lookup + scatter); experiments/ecro_rep117/rtlr3_r117.py:110 Runtime(res=(640,360)), :137 update('source'|'full'), :169 sensor(cam) (persistent Mitsuba sensor, Amendment 1), :214 frame(cam, spp, sd, frozen=True, sens=None) -> :191 _frame_prog (pt114a Ctx.trace mode 'ecro', kmax 2). Native statements: experiments/ecro_sr115/tracer115.py:166 prefix2, :211 lookup; experiments/ecro_lr3_114a/pt114a.py:219 trace.
- **revision**: recon_xri.py aa26f5c6; pipe_r117.py / rtsss_r117.py / rtlr3_r117.py 39e71ef9 (blob-equal to Denoise_Reconstructor 18d94c94); wrapped native code: ecro_rt117/rt117_rep.py e442c83f, rt117_lr3.py b4162c63, gen117.py bb8868c5, ecro_sr115/tracer115.py f346df70, ecro_lr3_114a/pt114a.py fc6db07a. All 16 runtime-dependency trees listed in manifest_xri.json are tree-identical at HEAD e6ede631 (checked with git rev-parse).
- **responsibility**: Returns the native ECRO estimator's per-pixel component means unchanged. frame() returns torch (9,H,W) float32 in key order [E1 rgb, E2 rgb, HIGH rgb]. SSS: E1 = event-1 direct + SSS walk; E2 = event-2 direct + event-1 ballistic; HIGH = 'x|c' = throughput x 'pc' table value at event 2 (Main CAR1: camera events 3-24). LR3: e1/e2 = NEE at events 1/2; hl = throughput x B[patch, bin(-d)] at event 2. The pipeline returns LOW = E1+E2 and HIGH. TOTAL = LOW + HIGH is left to the caller. The only change from Main's frame is execution: the camera (SSS: camera-basis Dr.Jit scalars; LR3: one persistent sensor updated with mi.traverse) and the launch state become explicit frozen-program inputs. This fixes Main's stale-camera hazard in frame_b3.
- **state_io**: In: cam dict {origin, target, up, fov_deg}; spp (one launch, spp <= 64, asserted on LR3); sd = PCG launch state (Main rule seed*1000003, recon_xri.main_launch_state:62). SSS state: geom + light_cfg (pt86.Lights pos/rgb/axis/cc), CAR1 model, gen117 factors, GPU 'pc' table (State.Td, meta Kp/off). LR3: lr.Bd (DLPack table), scene, SceneLights(64). Revision tuple: SSS (geometry_rev, light_rev); LR3 (1, transport_rev). Out: (LOW, HIGH), each (3,H,W) float32 linear HDR RGB (Mitsuba cuda_ad_rgb). SSS resolution is fixed at RES = 512 square; LR3 any (W,H) per Runtime.
- **conventions**: Component means divided by spp (rtsss_r117.py:289, rtlr3_r117.py:227). SSS RNG: R101.pcg_046 (emulates Dr.Jit 0.4.6 seeding); LR3: mi.PCG32(initstate=sd). Camera: SSS pt86.cam_basis (o, fwd, right, up, s); LR3 lr3_r115.sensor look_at + x_fov. LOW/HIGH ownership: LOW = camera events 1-2 (physical NEE), HIGH = learned table readout at event 2 times path throughput.
- **geometry_needs**: Mitsuba scene with the fixture's shape ids (SSS Ctx116X, patch tables PMATU, ALBF; LR3 load_file optimize=False to keep the 25 XML shapes). The SSS tracer bakes the sphere centre, so the frozen programs belong to one geometry State.
- **runtime_deps**: Main host RTX 5080 (driver 610.88). C:\Users\dna10\rest_rt117_venv: Python 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21, numpy 1.26.4. Mitsuba 3.9.1 / Dr.Jit 1.5.0 from RT117_MI_DIR = DYN101_MI_DIR = C:\Projects\ReST-GI\external\mi39_dyn101 (present). rt117_rep.py:32 asserts mi.__version__ == DYN101_MI_VERSION (default '3.9.1') and Dr.Jit >= 1. env117.py defaults to LabServer69 ~/rest_dyn101/external/mi_3.8.0 if that exists. RT117_REP_STACK=new. No hostname or '5080' assert exists in code; '5080' appears only in docstrings. LabServer69 (torch 2.3.1 / Mitsuba 3.8.0) is explicitly NOT qualified.
- **checkpoints**: Native transport checkpoints (bindings in recon_checkpoints_xri.json transport_bindings): SSS CAR1 results/ecro_sr115/primary/stageC/CAR1/model.pt (3,315,641 B, sha256 816f5c5d..., verified locally); CAR2 present, refused (9f5d35da..., verified); LR3 results/ecro_lr3_114c/server/VDEN/F_10202/model.pt (5,182,326 B, 3efd1573..., verified). Also needed: LR3 scene XML ~/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml (present) and results/ecro_lr3_114a/primary/data/geometry.npz (present).
- **qualification_scope**: WL118A: native preservation QUALIFIED under the labelled post hoc N2 correction (frozen output NOT_SUPPORTED, caused by an analysis defect: wall-clock field). RAW overhead LR3 640x360 1 spp B/A0 1.018 [1.009, 1.032], QUALIFIED against the 1.05 contract. Integration overhead B/Q NOT_MATERIAL: LR3 0.993, SSS 0.998. SSS RAW/A0 1.096 is descriptive only (no SSS contract exists). Scope: Main-host stack, SSS CAR1 and static LR3 VDEN F_10202 snapshots.
- **known_failures**: Owner-accepted residuals of a RAW session (WL118A §6.2 N6): Triton plus 8 reconstruction modules are imported; LR3 Runtime.perm (int32 x 8,051 = 32,204 B on the GPU) is allocated in __init__ (rtlr3_r117.py:121); SSS ALBF (24 floats) stays resident. LR3 public RAW at a camera record differs from the native scene-sensor frame by per-component mean rel <= 3.5e-5 (look_at rounding); it is bitwise when the native sensor is passed. SSS public RAW costs about +0.1 ms over Main's raw-buffer frame (512^2, 1 spp; torch stack and LOW/HIGH split); this is inherited, not added by integration. Inherited native limits: an SSS geometry edit re-records the frozen programs (~1.2 s first frame, because the tracer bakes the sphere centre); gen117 raises FailOnRecompileLimitHit at about the 8th distinct geometry state per process; LR3 is static only. Main test117_lr3 T3/T8 fail on this RTX 5080 (inherited).
- **conflicts**: Must not be confused with Main's own lifecycle ops (rt117_lr3 op_*, direct apply_graph, SSS State.set_light), which bypass the revisions and are unsupported while a pipeline is attached. A change to ecro_rt117 frame or state statements forces a re-run of the RAW-equivalence regression, because the adapters duplicate those statements.
- **effort_risk**: Reuse as the native baseline: low effort, low risk. Port to an H2 renderer: medium-high, because a new adapter must reproduce component ownership (E1/E2/HIGH), revisions and a camera-input frozen program. If the H2 renderer is torch-side rather than Dr.Jit frozen, the dr.freeze and recording assumptions do not apply.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: The RAW contract carries over: native frame unchanged, nothing created or read, revisions exposed, camera as explicit input. The code itself is welded to ecro_rt117 statements: Ctx115.prefix2, the 'pc' lookup, pt114a.trace, table_b3, and the rt117_rep assert on the Mitsuba version (rt117_rep.py:32). An H2 functional/optical renderer must ship its own adapter with the same signature (frame(cam, spp, sd) -> (9,H,W) [E1,E2,HIGH], .revision, scene guard), plus a RAW-equivalence regression. Keep the existing adapters as the native ECRO baseline path.

### U mode: scene-independent CT-AK reconstructor (AMNet + SCF-9 + material descriptor), checkpoints U_r0-5 / U_LR3_r0-5

- **worklog**: WL115 (Denoise_Reconstructor) introduced it on top of the WL114 (DR) M architecture and the WL111/WL111A (DR) CT-AK backbone. Integrated in WL118A.
- **paths_entry_points**: experiments/ecro_rep115/recon_r115.py:23 features_u, :33 run_u(net, low, high, spp, g, fused=True), :48 GraphU(net, H, W).run(low, high, spp, g); experiments/ecro_rep114/recon_r114.py:24 AMNet (extends recon_r111a.FullResNet; stem conv CIN=24), :44 load_am(path), :30 descriptors('M', alb, alb_std); experiments/ecro_recon111/recon_r111.py:86 features, :129 spatial_fused (Triton kern_r111._atrous), :109 spatial_ref. Pipeline routing: pipe_r117.py:53 _graph -> RU.GraphU; recon_xri.py:202 _net -> RU.load_am.
- **revision**: 39e71ef9 (all imported files; blob-equal to 18d94c94)
- **responsibility**: Image-space post-readout denoiser of the native low-spp frame. A compact U-Net-like predictor outputs 150 logits per pixel: 3 passes (dilations 1/2/4) x 2 components (LOW, HIGH) x 5x5 taps. These become per-pixel softmax kernels, normalised and nonnegative, with 29x29 effective support. They are applied separately to LOW and HIGH; TOTAL' = LOW' + HIGH'. HDR, no clipping, constant field preserved.
- **state_io**: Input packing (24 channels, order fixed): log1p(LOW) 3, log1p(HIGH) 3, SCF-9 9, mean camera-facing normal 3, mean hit distance / 5, log2(clamp(ESS,1))/11 with ESS = spp (no temporal history in the integrated pipeline), material descriptor 4 = [alb rgb mean, alb_std of luminance]. Guides g: {scf (9,H,W), normal (3,H,W), depth (H,W), alb (3,H,W), alb_std (H,W)} from the 4x4 lattice. Output: (LOW', HIGH') (3,H,W) fp32. In graph mode these are static buffers, valid until the next run.
- **conventions**: Linear HDR RGB inputs, log1p compression inside the network. Depth = ray parameter t (distance along the camera ray, not z), divided by 5 (scene units). Normal = world-space, flipped toward the camera (dot(n,d) < 0), averaged over valid sub-samples and not renormalised. Network runs in fp16 autocast with channels_last. Kernels are applied in fp32. Reflect padding.
- **training**: WL111/WL115 contract (recon111.json training; rep115.json): 20,000 steps, batch 16 random 128x128 crops, Adam lr 2e-4 cosine to 1e-5, fp16 autocast. Loss = relMSE(LOW', LOW_t) + relMSE(HIGH', HIGH_t) + relMSE(TOTAL', TOTAL_t). Targets T_ECRO = high-spp expectation of the SAME frozen native ECRO estimator (component means), NOT path-traced ground truth. Mixed-age input synthesis over an spp ladder. SSS U was trained on the historical stack (Mitsuba 3.5.1 / Dr.Jit 0.4.6); WL117 (DR) showed exact transfer to the current runtime (SSS to 1e-5; LR3 +0.2 % transport-boundary MSE from Mitsuba 3.9.1 texture evaluation). All parameters learnable at training time; frozen in deployment.
- **params**: 216,214 parameters (manifest check_params enforces this after load).
- **geometry_needs**: Per-sub-sample primary hit on a 4x4 sub-pixel-centre lattice: valid flag, t, normal, surface key, diffuse reflectance.
- **runtime_deps**: torch 2.8 + Triton (kern_r111._atrous is imported lazily via recon_r111._triton). CUDA graphs. Qualified only on the Main host stack.
- **checkpoints**: Store C:\Projects\restgi_artifacts\ecro_recon_xri\store\ecro_rep115\models\U_r{0-5}.pt (871,489 B each; params 216,214; seeds 114900001+k) and U_LR3_r{0-5}.pt (873,081 B; seeds 115900001+k). All 12 exist locally and their sha256 matches recon_checkpoints_xri.json (re-hashed in this audit, 0 mismatches). Example: U_r0 sha256 d63d910f6670..., U_LR3_r0 4e4b048d7383.... The default store <repo>/results/ecro_recon_xri/store does NOT exist locally, so RESTGI_RECON_STORE must be set. The originals in C:\Projects\rep115\repo\results\ecro_rep115\models are present (untouched historical copies).
- **qualification_scope**: SSS CAR1 fixture (512^2) and LR3 VDEN F_10202 static (640x360 decision; 1280x720 cost-only). WL118A R1/R2: bitwise identical-input replay vs the qualified D' pipeline. Utility at 4 spp: U/R0 primary RMSE 0.070 (SSS) and 0.076 (LR3).
- **known_failures**: WL115: zero-shot cross-scene weights NOT_SUPPORTED (SSS-trained U on LR3 gives RMSE 1.99x LR3-trained). WL116/WL117 (DR): U absolute quality UNQUALIFIED. SSS contract C fails in 2/6 realizations: silhouette bias -1.04 % (r1) and material-boundary bias +1.27 % (r2). LR3 silhouette RMSE vs R3U is 1.111 (> 1.05). R3U is 8 % better at equal spp on LR3. The texture-boundary question was open in WL115.
- **conflicts**: Do not confuse with WL57's 'D', T0/T1, or SSS-gate R-labels (Architecture §10 terminology). Frame reconstruction differs from F/S transport-state reconstruction and from Surface-Owned unit reconstruction.
- **effort_risk**: As native baseline: none, already integrated. For an H2 renderer: adapter for the guides is medium effort; scientific risk is high because new LOW/HIGH semantics require retraining and requalification.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: The mechanism (CT-AK on LOW/HIGH plus generic guides) is renderer-agnostic in principle. The checkpoints, however, are per scene and per native snapshot (trained against CAR1 / VDEN F_10202 radiance distributions with LOW/HIGH = native ECRO components) and are not portable. Under an H2 functional/optical renderer, HIGH semantics and distribution change, so these weights would be used out of distribution. Retraining or requalification is a separate track (the H2 contract §8 lists 'denoiser requalification and final reconstruction' as distinct). Keep U as the native-snapshot reference reconstructor. The mechanism could later be reused through an adapter that supplies the same guide dict.

### G mode: generic-transport TCK (TNet with one edir relation), checkpoints G_r0-5 / G_LR3_r0-5

- **worklog**: WL116 (Denoise_Reconstructor) mechanism; WL116A (DR) exact fused execution; integrated in WL118A.
- **paths_entry_points**: experiments/ecro_rep116/recon_r116.py:50 TNet(nrel), :122 load_t(path) (nrel inferred from head_b.bias.numel()//6), :84 relation, :96 modulate, :153 field, :130 run_t; experiments/ecro_rep116a/recon_r116a.py:47 tck_fused, :73 run_x, :88 GraphX(net, H, W).run(low, high, spp, g, xd); descriptor field: acq_r116a.py:187 _fields, :162 field_fused. Pipeline: pipe_r117.py:30 XN['G'] = ('edir',).
- **revision**: 39e71ef9
- **responsibility**: U plus one transport-compatibility relation. For each pass p, component c and tap q: logits' = logits + beta[p,c] * logA_edir(p,q), with logA = max(-(mu_p - mu_q)^2 / (2(0.05^2 + s_p^2 + s_q^2)), -20). The term is 0 if either pixel has no valid sample. beta = softplus(head_b) >= 0 (initialised at bias -9). The softmax is unchanged, so kernels stay normalised and nonnegative, and beta = 0 reduces to U exactly. The edir field also enters as 4 extra stem channels: log1p of the RGB mean and the sigma of log luminance.
- **state_io**: Input: as U, plus xd = {feat (4,H,W), mu (1,H,W), sig (1,H,W), valid (1,H,W)} from the edir field. Output: (LOW', HIGH').
- **conventions**: edir units are irradiance: SSS sum_l rgb_l * cos / d^2 (point intensity, cone test cc, contact-valid spawn_to); LR3 (1/4) sum_j ew_j * max(cos,0) with ew = emitter weight (radiance/pdf) from scene.sample_emitter_direction(test_visibility=True), using fixed stratified u per sub-sample (deterministic). Field eps = 1e-3 x the frame's mean valid descriptor luminance (a runtime statistic). LUMA = (0.2126, 0.7152, 0.0722).
- **training**: Same as U (rep116.json 'training': WL115 U contract unchanged, 20k steps, LOW + HIGH + TOTAL relMSE vs T_ECRO). The AMNet part starts from U_k's exact initial weights; stem_x and head_b are zero-initialised under a forked RNG. 6 realizations per scene.
- **params**: 216,988
- **geometry_needs**: Primary hit, normal, light visibility (shadow rays), light parameters.
- **runtime_deps**: Triton (kern_r116a._atrous_tck, _cl2nchw); torch 2.8; Mitsuba 3.9.1 for acquisition.
- **checkpoints**: store\ecro_rep116\models\G_r{0-5}.pt (875,375 B, params 216,988, sha256 e.g. c281530b3061...) and G_LR3_r{0-5}.pt (877,107 B, e.g. 8e8407fcc86a...). All present locally and hash-verified.
- **qualification_scope**: WL117 (DR): G/U primary RMSE 0.937 (SSS) and 0.924 (LR3). WL118A: bitwise identical-input replay; R5a 96/96 synthetic TCK cases bitwise.
- **known_failures**: WL117 (DR): G absolute quality UNQUALIFIED (LR3 silhouette vs R3U 1.077). Cost: G/U camera-changing subsystem 1.36 (SSS) and 1.67 (LR3), against the 1.15 budget (NOT_MET). LR3 edir with 4 emitter samples per sub-sample is the largest acquisition cost (1.3 ms at 640x360, 4.8 ms at 1280x720). WL116A: one emitter sample loses the information (approximate acquisition NOT_EVALUATED, no retraining).
- **conflicts**: G and T share the edir relation. On LR3, T ~ G (the gain is generic edir).
- **effort_risk**: Medium (adapter for edir in a new renderer); retraining risk is high.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: edir (BSDF-free direct irradiance with shadow rays) is generic renderer information, so it could be acquired from any renderer through an adapter. The weights are bound to native snapshot radiance distributions and to each scene's light model: SSS uses fixture point/spot lights, LR3 uses SceneLights emitter sampling. Reuse under H2 needs retraining and requalification. Keep G as the generic control baseline for the native snapshots.

### T mode: ECRO-aware TCK (edir + R1 relations), checkpoints T_r0-5 / T_LR3_r0-5

- **worklog**: WL116 (Denoise_Reconstructor) (the refined, component-semantic arm, commit babc7fb2; protocol frozen a6d8b441); WL116A (DR) exact execution; WL117 (DR) current-runtime qualification; integrated in WL118A.
- **paths_entry_points**: As G with XN['T'] = ('edir','R1') (pipe_r117.py:30). R1 acquisition: SSS rtsss_r117.py:109-116 (ctx.lookup(rep {'kind':'pc', Kp, off, T}, {pid, bin, a, b, w=-d, act=front}) at the primary hit); LR3 rtlr3_r117.py:60-67 (gather of the table at (pid*NB + bin_of(-d in patch frame))*3 + c on the front side).
- **revision**: 39e71ef9
- **responsibility**: Adds a second relation from R1: the native learned transport representation read at the PRIMARY vertex toward the camera. This is the learned outgoing radiance of events >= 2 at x, an expectation-level prediction of E2 + HIGH. It is used only as a filtering relation and stem feature, never added to the output. The learned beta places R1 mostly on HIGH kernels (pass-2 HIGH), and edir on pass-3 LOW.
- **state_io**: Input: as G, plus the R1 field (validity rw = front-facing hit). xd stacks 2 relations: feat (8,H,W), mu/sig/valid (2,H,W). The guide cache key includes the full revision (camera, geometry_rev, light/transport_rev).
- **conventions**: R1 is read in the outgoing direction -d (toward the camera), front-facing only (SSS wi.z > 1e-6; LR3 okp & wi.z > 1e-6, normal flipped to the front side). SSS addressing: patch_bin(si, min(sid,8), -d) and subcoord(a,b) -> sub_k(a,b,Kp); NB = 64. Values are RGB radiance before any throughput factor.
- **training**: As U (rep116.json). Descriptor contract (information_contract.T): deterministic, owned by camera x transport revision, never a reference. Seeds = U_k seeds.
- **params**: 217,762
- **geometry_needs**: Native patch addressing (pid, bin, sub-cell) at the primary hit. This needs the native Ctx patch tables (SSS PMATU / patch_bin / subcoord; LR3 ctx.patch_of / patch_frame / bin_of) and the current native table.
- **runtime_deps**: As G, plus the native table resident on the GPU (SSS State.Td; LR3 lr.Bd).
- **checkpoints**: store\ecro_rep116\models\T_r{0-5}.pt (878,447 B, params 217,762, e.g. T_r0 fb519f673558...) and T_LR3_r{0-5}.pt (880,179 B, e.g. 6814260e8b2f...). All present and hash-verified locally. trained_against CAR1 816f5c5d... / VDEN_F_10202 3efd1573....
- **qualification_scope**: WL117 (DR) current runtime, 6 realizations: SSS T/U primary RMSE 0.866 [0.841, 0.892], TB MSE 0.815; LR3 0.916 / 0.908. Contract C T passes 6/6 (SSS). Edited SSS views (descriptive) 0.806. WL118A: bitwise identical-input replay; end-to-end rel L1 <= 2.5e-6 (SSS) and 1.1e-5 (LR3) vs the stored WL117 arrays.
- **known_failures**: WL116 (DR): ECRO_INCREMENTAL_UTILITY INCONCLUSIVE (T/D TB HIGH 0.969 [0.924, 1.017]); INFORMATION_UTILITY INCONCLUSIVE. On LR3's coarse table R1 adds nothing over generic light in HIGH (T/G TB HIGH 1.035). Regressions: SSS sphere rim T/U 1.174 (variance); development states T/G TB 1.061; key-only boundaries; LR3 texture. The SSS texture gain is fixture-specific (checker = patch materials). Cost: T/U subsystem 1.55 (SSS) and 1.78 (LR3 640x360) vs 1.15, NOT_MET; QUALITY_PERFORMANCE PARTIAL_PRACTICAL_GAIN.
- **conflicts**: Its R1 relies on the same native table the RAW frame reads. R1 is invalidated by every light/source/full update and geometry edit (cache miss forced). Do not use R1 as an additive prior: TCK forbids it, and WL113 prior-relative reconstruction is a different mechanism.
- **effort_risk**: Native: none. H2 port: high. It needs semantic redefinition of R1, an adapter on H2 state, and retraining, and the ECRO-specific gain was itself unresolved.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: R1 is a native scalar-table lookup: the SSS 'pc' table indexed by (patch, CAR sub-cell, one of 64 direction bins), and the LR3 B[patch, bin]. An H2 functional/optical renderer has no such per-(patch,bin) scalar table. R1 would need a new semantic adapter, for example evaluating H2's outgoing functional state at the primary vertex toward the camera. The event ownership must match: R1 is 'events >= 2 = E2 + HIGH', while H2 keeps physical LOW for events 1-2 and Event-3 plus a global tail. Any such R1' changes the descriptor distribution, so T checkpoints would be invalid and retraining is needed. T is the only mode with absolute quality QUALIFIED (contract C 6/6 SSS, LR3 pass), so it is the strongest native-snapshot baseline. The H2 port remains an open, unscoped question.

### D research control (T with within-shape / within-object deranged R1), checkpoints D_r0-5 / D_LR3_r0-5

- **worklog**: WL116 (Denoise_Reconstructor); integrated in WL118A as research_control_only.
- **paths_entry_points**: recon_xri.py:286 ResearchPipeline (MODES include 'D'; ROLES include research_control_only); pipe_r117.py:90 guides(..., corrupt=(mode=='D')) and :110 reconstruct(comps, spp, cam, mode, k) (paired, returns clones). SSS deranged table: rtsss_r117.py:231 State.rep_dict(corrupt=True) -> core113.corrupt_car (host numpy, CORRUPT_SEED 116990001), reset by set_light (:228) and by a new State. LR3: rtlr3_r117.py:129 _corrupt() = lr.B[perm] with perm = common_r116.shape_permutation(POBJ, 116990001) (rtlr3_r117.py:121), reset by update() (:164).
- **revision**: 39e71ef9; glue aa26f5c6
- **responsibility**: Information-destroying semantic control. Same mechanism and field statistics as T, but the R1 correspondence is deranged. It isolates the correspondence-dependent share of T's gain.
- **state_io**: As T. Guide slot ('edir','R1D') is distinct from the T slot ('edir','R1').
- **training**: As T (seeds = U_k seeds).
- **params**: 217,762
- **checkpoints**: store\ecro_rep116\models\D_r{0-5}.pt (878,447 B, 217,762 params, e.g. dbd0cd672cb6...) and D_LR3_r{0-5}.pt (880,179 B, e.g. ca05393ea4d3...). Present and hash-verified.
- **known_failures**: Not a runtime mode. The ordinary ReconPipeline refuses it (_validate, recon_xri.py:213-221; reconstruct raises NotImplementedError at :282). The SSS deranged table is rebuilt on the host with CPU numpy (slow, research only).
- **effort_risk**: None to preserve; meaningless without the native R1.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: A research-only semantic control tied to native R1. It must never be designated a mode. Keep it in ResearchPipeline as the native-snapshot control. Its meaning under H2 depends on an R1' definition that does not yet exist.

### CT-AK a-trous kernel operator (recon_r111.spatial_fused / spatial_ref, kern_r111._atrous)

- **worklog**: WL111 (Denoise_Reconstructor); WL111A (DR) backbone FullResNet.
- **paths_entry_points**: experiments/ecro_recon111/recon_r111.py:100 split_logits, :109 spatial_ref(low, high, logits), :129 spatial_fused(low, high, logits, block=256); experiments/ecro_recon111/kern_r111.py (Triton _atrous, _temporal); experiments/ecro_recon111a/recon_r111a.py FullResNet.
- **revision**: 39e71ef9
- **responsibility**: Pure image-space operator: 3 passes of per-pixel 5x5 softmax kernels at dilations 1/2/4 (29 px support) on LOW and HIGH separately, with reflect indexing. Normalised and nonnegative; preserves constant fields; HDR-safe.
- **state_io**: low/high (1,3,H,W) fp32; logits (1,150,H,W) fp16/fp32, NCHW or channels_last, read in place through strides (asserts sH == W*sW). Returns (1,3,H,W) views of a (2,3,H,W) buffer.
- **conventions**: Logit layout [pass][component][tap]; reflect padding without edge repeat.
- **runtime_deps**: Triton (triton-windows 3.4 on Main) for spatial_fused; spatial_ref is torch only.
- **checkpoints**: None (operator, no weights).
- **qualification_scope**: WL111 Stage E contract 13 (fused = reference); WL116A fused vs reference 6.9e-8.
- **known_failures**: None recorded; Stage E contracts (constant preservation <= 1e-5, TOTAL = LOW' + HIGH', HDR) passed in WL111/WL115.
- **effort_risk**: Low.
- **disposition**: INTEGRATE
- **disposition_reason**: Renderer-independent tensor math on (3,H,W) radiance components. Directly reusable by any renderer that produces per-pixel LOW/HIGH (or any component split) together with a logits predictor. It is already on Main and blob-identical.

### TCK fused operator (recon_r116a.tck_fused, kern_r116a._atrous_tck) and TNet relation semantics

- **worklog**: WL116 (DR) statements; WL116A (DR) exact-execution realization (EXACT_EXECUTION QUALIFIED; bitwise to WL116 on 96 synthetic and 16,992 real reconstructions).
- **paths_entry_points**: experiments/ecro_rep116a/recon_r116a.py:47 tck_fused(low, high, logits, beta, mu, sig, valid, block=256, transpose=True), :35 to_nchw, :73 run_x, :88 GraphX._body; experiments/ecro_rep116a/kern_r116a.py; experiments/ecro_rep116/recon_r116.py:84 relation, :96 modulate (reference).
- **revision**: 39e71ef9
- **responsibility**: Evaluates the descriptor relation in registers inside the a-trous kernel, for R in (1, 2) relations. Exact equivalent of modulate + spatial_fused.
- **state_io**: low/high (1,3,H,W); logits (1,150,H,W); beta (1,6R,H,W) fp32; mu/sig/valid (1,R,H,W). Asserts R in (1,2) and beta.shape[1] == 6R.
- **conventions**: S0SQ = float32(0.05^2); LOGA_MIN = -20; invalid-hit rule logA = 0.
- **runtime_deps**: Triton.
- **checkpoints**: None.
- **qualification_scope**: WL116A / WL118A R5.
- **known_failures**: Limited to R <= 2 relations (assert). Cost of the logit transpose is +0.77 ms on SSS (WL116A).
- **effort_risk**: Low.
- **disposition**: INTEGRATE
- **disposition_reason**: Renderer-independent filtering operator with qualified bitwise equivalence (R5a 96/96, R5b real frames bitwise in WL118A). Any renderer's descriptor fields can feed it if they follow the field contract.

### SCF-9 surface correspondence field (surf_r115.scf / scf_ref / scf_triton)

- **worklog**: WL115 (Denoise_Reconstructor).
- **paths_entry_points**: experiments/ecro_rep115/surf_r115.py:289 scf(keys, fused=True), :65 scf_ref, :262 scf_triton, :296 cover9, :82 mixed_mask.
- **revision**: 39e71ef9
- **responsibility**: A fixed-size, 9-channel, scene-independent surface-correspondence field from per-sub-sample surface keys on an n x n lattice. Channels: v, S, A_E, A_S, A_SE, A_SW, Rg2, Rg4, Rg8, all exact integer counts / m^2 in [0,1]. Uses only key equality, so it is invariant to bijective relabelling and to object count.
- **state_io**: keys (m,H,W) int32, key >= 0 = surface key of the primary hit, < 0 = miss; m = 16 (4x4) in the pipeline. Output (9,H,W) fp32.
- **conventions**: SSS keys = ctx.shape_id(si) (15 = miss, mapped to -1 when not ok, rtsss_r117.py:100 and :142); LR3 keys = reinterpret of the Mitsuba shape registry id (rtlr3_r117.py:43). Reflect index map matches CT-AK padding.
- **runtime_deps**: Triton for scf_triton (torch fallback scf_ref).
- **checkpoints**: None.
- **qualification_scope**: WL115 permutation tests (2 / 9 / 25 / 200 / 5,000 surfaces); WL118A R11.
- **known_failures**: WL115: the loss of absolute surface identity is the plausible, unisolated cause of the texture-boundary gap. The fused kernel's work is 28 x m^2 comparisons per pixel.
- **effort_risk**: Low.
- **disposition**: INTEGRATE
- **disposition_reason**: Fully renderer-agnostic given a per-sub-sample surface key buffer. WL118A R11: bitwise invariant under seeded relabelling; fused = reference. A new renderer only needs to emit stable keys per primary hit, and misses must be -1.

### Descriptor field statistics (acq_r116a.field_fused / recon_r116.field / field_dev)

- **worklog**: WL116 (DR) definition; WL116A (DR) fused Triton realization.
- **paths_entry_points**: experiments/ecro_rep116/recon_r116.py:153 field(z_rgb, w, luma); experiments/ecro_rep116a/acq_r116a.py:162 field_fused(c0, c1, c2, w, luma), :38 field_dev, :187 _fields(L, xnames, wR, wE, impl); recon_r116.py:112 stack_fields.
- **revision**: 39e71ef9
- **responsibility**: Per pixel, over the valid 4x4 sub-samples: mu and sigma of log(lum(X) + eps), and the RGB mean. eps = 1e-3 x the frame's mean valid luminance plus 1e-12. Output feat = [log1p(RGB mean), sigma], plus mu, sig and valid = (n > 0).
- **state_io**: z_rgb per sub-sample (m,3,H,W) or 3 channel lanes (m,H,W); weights w (m,H,W). Output dict {feat (4,H,W), mu, sig, valid (H,W)}.
- **runtime_deps**: Triton (impl 'fused'); torch reference available.
- **checkpoints**: None.
- **known_failures**: WL117 (DR): SSS R1 sig shows a 1.3e-4 float-level shift between stacks (near-constant pixels).
- **effort_risk**: Low.
- **disposition**: INTEGRATE
- **disposition_reason**: Generic statistic for any per-sub-sample descriptor. R6 is fused = torch bitwise.

### Guide / descriptor acquisition programs (4x4 lattice: keys, normal, depth, valid fraction, material, edir, R1)

- **worklog**: WL115/WL116/WL116A (DR) statements; WL117 (DR) made the camera an explicit input; integrated in WL118A.
- **paths_entry_points**: SSS: rtsss_r117.py:95 guide_lanes(ctx, ray, xnames, rep, lights), :136 guide_post(L, sidt, m, xnames, impl), :68 lattice_rays_in(cv, nsub), :292 State._guide_prog, :301 State.guides(cam, xnames=(), corrupt=False, frozen=True, impl='fused'); eager reference :317 guides_eager_wl116a -> acq_r116a.guide_pass_sss (acq_r116a.py:203). LR3: rtlr3_r117.py:28 guide_lanes(lr3ctx, scene, sens, res, nsub, xnames, table), :84 guide_post, :235 Runtime.guides(cam, xnames=(), corrupt=False, frozen=True, impl='fused', sens=None); eager acq_r116a.guide_pass_lr3 (:269), stageB_lr3_r116.guide_pass_x (stageB_lr3_r116.py:162; KLIGHT=4 at :27).
- **revision**: 39e71ef9
- **responsibility**: Acquires the reconstruction guides on a FIXED 4x4 sub-pixel-centre lattice. It never uses the native random camera samples, so the native RNG is untouched (WL118A N4 bitwise). It runs as a dr.freeze program with camera, lights and table as explicit inputs, followed by torch post-processing.
- **state_io**: Output dict g: keys (16,H,W) int32, scf (9,H,W), normal (3,H,W), depth (H,W), valid_frac (H,W), alb (3,H,W), alb_std (H,W), plus x (stacked fields) when xnames is non-empty. Lane names are sorted and fixed (_lane_names, rtsss_r117.py:323; rtlr3_r117.py:101).
- **conventions**: Sub-sample positions (s % 4 + 0.5)/4, (s // 4 + 0.5)/4. Normals flipped toward the camera. alb_std = sub-pixel std of LUMA-weighted reflectance, masked to cnt > 0. LR3 edir quasi-random u: vv = sub*0.618... + (j+0.5)*0.754....
- **geometry_needs**: Primary hits; native patch/bin/sub-cell addressing (R1, SSS material); light visibility (edir).
- **runtime_deps**: Mitsuba 3.9.1 / Dr.Jit 1.5.0 dr.freeze (frozen=True default); torch; Triton.
- **checkpoints**: None (reads the native table and, for SSS, the ALBF context table).
- **qualification_scope**: WL117 (DR) Stage C field classes (all WITH_ADAPTER or EXACT, none SEMANTICALLY_INCOMPATIBLE on the native stack); WL118A R7/R8 (cached == eager bitwise, devcam 10 cameras with <= 2 recordings).
- **known_failures**: Acquisition cost: LR3 edir Dr.Jit G-U is 1.3 ms at 640x360 and 4.8 ms at 1280x720, plus 0.9-4.8 ms of torch post-processing; R1 adds <= 0.17 ms. SSS guide programs re-record after a geometry edit. Approximate acquisition (4 of 16 lattice points, 1 emitter sample) lost information (WL116A).
- **effort_risk**: Medium for geometry guides; high for R1 and the SSS material guide on a non-native renderer.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Geometry guides (keys, normal, depth, valid fraction) are generic primary-hit queries (Mitsuba ray_intersect) and are reusable through an adapter for any renderer able to cast lattice primary rays. Three items are renderer- or native-specific. (a) SSS material uses a native patch-material scalar table, alb = ALBF[PMATU[pid]] with pid from patch_bin(min(sid,8)) (rtsss_r117.py:105-108); this is fixture-specific and incompatible with a generic H2 scene. LR3 uses the generic bsdf.eval_diffuse_reflectance, which is the reusable form. (b) edir is tied to each renderer's light model. (c) R1 is a native scalar-table lookup, incompatible with an H2 functional state without a new semantic adapter. If the H2 renderer is torch-side (WL128-WL130 code appears to be torch-based, e.g. experiments/ecro_mch130 imports torch/optics128 and uses Mitsuba only in checks), the dr.freeze programs do not carry over and the guides would need a torch or Mitsuba side-channel ray caster.

### Activation / residency / cache / resource contract (recon_xri glue over pipe_r117.Pipeline)

- **worklog**: WL117 (DR) pipeline; WL118A glue (activation policy, eviction, release fixes).
- **paths_entry_points**: recon_xri.py:189 _XRIPipeline(renderer, scene=None, store=None); :223 set_mode(mode, k=0); :227 set_renderer; :234 guides (renderer-token guard); :243 release(); :257 resident(); :261 ReconPipeline (:264 set_mode with :270 _evict; :282 reconstruct refused); :286 ResearchPipeline; :67 scene_of (ADAPTERS = {'rtsss_r117':'sss','rtlr3_r117':'lr3'} keyed by module name); :173 release_runtime_reconstruction(renderer). pipe_r117.py:33 cam_key, :37 Pipeline (:53 _graph keyed (name,H,W); :79 guides cache).
- **revision**: recon_xri.py aa26f5c6; pipe_r117.py 39e71ef9
- **responsibility**: Policy only. RAW is the default and creates or reads nothing. U/G/T are opt-in; set_mode validates on the CPU only (manifest role, store sha256/size, transport binding). Checkpoints and graphs load lazily on the first non-RAW frame. The ordinary pipeline keeps at most one (mode, realization) resident: switching evicts the other nets, graphs and cache slots. release() drops everything, clears the adapter guide programs and D tables, flushes the Dr.Jit malloc cache, clears per-stream cuBLAS workspaces, and returns to RAW. The scene guard refuses a renderer from another scene. A renderer object replaced without set_renderer drops the guide cache (_xri_token).
- **state_io**: Cache: one entry per slot. Slot = ('U',) for U, else the descriptor tuple ('edir',) / ('edir','R1') / ('edir','R1D'). Key = (cam_key(cam) = repr of the sorted exact camera record, rev), with rev = full renderer.revision for G/T/D and (geometry_rev,) for U. Graph key (ckpt_name, H, W); net key ckpt_name. Adapter-side caches: SSS State._frames[(RES,spp)], _guides[(xnames,frozen)], _cvs[camera record] (grows per distinct camera within a State); LR3 _frames[(spp,frozen)], _guides[(xnames,frozen)], one persistent sensor (or _sens per camera in 'fresh' mode). Invalidation: U on camera or geometry change; G/T/D also on light (SSS) or source/full update (LR3); D tables are rebuilt; a resolution change uses a new graph (old-resolution graphs of the same checkpoint are kept).
- **conventions**: Mode names U/G/T/D are unrelated to T0/T1 and to WL57 D (Architecture §10).
- **runtime_deps**: torch 2.8 (torch._C._cuda_clearCublasWorkspaces is used if present); Dr.Jit flush_malloc_cache.
- **checkpoints**: Uses CheckpointStore (see the checkpoint store candidate).
- **qualification_scope**: WL118A R7-R11 and N4/N6 on both scenes: whole-GPU memory per activation SSS 4.4-5.1 GB, LR3 640x360 5.1-5.9 GB; allocated memory after release equal over 3 cycles.
- **known_failures**: Defect found and fixed before V: cuBLAS workspaces of 8,519,680 B grew per U->G->T cycle, now cleared in release(). Residuals not freed: LR3 perm, SSS ALBF. Outputs alias graph static buffers until the next render. Unsupported: Main lifecycle ops (rt117_lr3 op_*, direct apply_graph), SSS State.set_light, LR3 scene-emitter edits, direct renderer assignment. scene_of and check_binding are hard-coded to the two native adapter modules and their CKPT attributes (recon_xri.py:59, :144-160), so a new renderer adapter is refused with TypeError until these are extended.
- **conflicts**: ResearchPipeline multi-residency must not be used as runtime. Paired reconstruct() returns clones; render() does not.
- **effort_risk**: Low-medium to generalise. The risk is mostly in defining correct invalidation revisions for a new state type.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: The contract (RAW default, lazy load, single residency, dependency-keyed cache, revision-based invalidation, full release) is renderer-agnostic and qualified (WL118A ACTIVATION_CACHE_RESOURCE_CONTRACT QUALIFIED). The implementation keys on two hard-coded native adapter module names, a native transport-binding check and a scene-name checkpoint scheme (ckpt_name: '<arm>[_LR3]_r<k>'). Extending it to an H2 renderer needs a registry of adapters and bindings, revision semantics for H2 state (geometry, source and functional-state revisions) and new checkpoint routing.

### Checkpoint manifest + external store (CheckpointStore, recon_checkpoints_xri.json)

- **worklog**: WL118A.
- **paths_entry_points**: recon_xri.py:98 CheckpointStore(root=None, manifest=None) (:116 entry, :122 require(scene, arm, k, roles), :128 path(name) sha256/size verify once per process, :139 check_params, :144 check_binding(scene, renderer)); :166 default_store(); env RESTGI_RECON_STORE (default <repo>/results/ecro_recon_xri/store, absent locally); manifest experiments/ecro_recon_xri/checkpoints/recon_checkpoints_xri.json (schema xri-checkpoints-1).
- **revision**: aa26f5c6
- **responsibility**: Identity and provenance of 60 reconstruction checkpoints: U/G/T/D x 6 x 2 scenes, plus R3C x 6 and R3U_LR3 x 6. Each entry has sha256, size, params, role, seed, iters, trained_against binding, protocol sha and freeze commit, training-log refs on Denoise_Reconstructor, and known copies. Also 3 transport bindings and 12 test/replay inputs.
- **state_io**: Store layout: store/ecro_rep115/models (U, U_LR3, R3U_LR3), store/ecro_rep116/models (G, T, D), store/ecro_rep114/models (R3C). Inputs live in a SEPARATE folder: C:\Projects\restgi_artifacts\ecro_recon_xri\inputs\{ecro_lr3_114c_eval, ecro_rep117/native, ecro_rep117/vis}.
- **checkpoints**: Local Main host: store C:\Projects\restgi_artifacts\ecro_recon_xri\store (89 MB) has all 60 entries, re-hashed in this audit with 0 mismatches. Inputs folder (404 MB) has all 12, sha256 match. A store_copy_log.json (26,505 B) sits beside them. Transport bindings CAR1 / VDEN_F_10202 / CAR2 hash-match. Originals under C:\Projects\rep115|rep116|rep114\repo\results remain. A second R3C copy is on the Mac (per manifest; not checkable here).
- **known_failures**: The default store path does not exist in this checkout, so callers must set RESTGI_RECON_STORE. The SSS binding check also refuses CAR2 by design.
- **effort_risk**: None to preserve.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: Authenticated, complete record of the native-snapshot reconstruction checkpoints. It should be preserved unchanged and reused as the routing mechanism pattern. New H2-era checkpoints would need new entries and new bindings, not edits to these.

### R3C / R3U engineering anchors (WL105 R3 recipe) and historical M arm

- **worklog**: R3C: WL114 (DR); R3U_LR3: WL115 (DR); R3 architecture WL105 (DR); M: WL114 (DR).
- **paths_entry_points**: experiments/ecro_rep114/recon_r114.py:116 r3_model, :121 load_r3, :127 r3_aux, :134 run_r3; recon_r115.py:98 r3u_aux, :106 run_r3u; experiments/ecro_denoise105/model105.py Reconstructor('R3'), kpn_triton105.py. Loaded only by the research replay harness experiments/ecro_rep117/eval_r117.py, never by a pipeline. M: recon_r114.run_am(arm='M') / GraphAM (:66).
- **revision**: 39e71ef9
- **responsibility**: Conventional equal-spp anchors: two half-capacity U-Nets, 15x15 kernels on LOW and HIGH, 8x8 guides plus log2(spp)/5.
- **state_io**: comps (9,H,W) component means; g8 guides on an 8x8 lattice (cover/scf 9, normal 3, depth/5, log2(spp)/5).
- **checkpoints**: store\ecro_rep114\models\R3C_r{0-5}.pt (4,246,589 B, 1,055,624 params, e.g. b9c30ad0355c...) and store\ecro_rep115\models\R3U_LR3_r{0-5}.pt (4,247,285 B, e.g. 3332b11e2f8d...). Present and hash-verified. M checkpoints are NOT in the store or manifest.
- **known_failures**: R3U is 1.5-2.5x slower end-to-end than U on LR3.
- **effort_risk**: None.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: Research replay anchors only (role research_replay_anchor). BASELINE_ROLES row 22 says 'not integrated' and reproducible from Denoise_Reconstructor at pinned commits.

### Temporal history accumulation (recon_r111.History, WL111 ST mode)

- **worklog**: WL111 (Denoise_Reconstructor).
- **paths_entry_points**: experiments/ecro_recon111/recon_r111.py:168ff temporal_par, class History (causal per-pixel history of raw LOW/HIGH, kern_r111._temporal); not referenced by pipe_r117 or recon_xri.
- **revision**: 39e71ef9
- **responsibility**: Validated causal temporal accumulation of the raw LOW/HIGH observations before spatial reconstruction. Global reset on any transport revision change.
- **state_io**: Per-pixel acc (6,n), cnt, rinv (ESS), age; validity from the previous camera.
- **checkpoints**: None (the S and ST arms used the same weights).
- **known_failures**: Not wired into the integrated pipeline. The integrated pipeline fixes ESS = spp.
- **effort_risk**: Not applicable to the current integration.
- **disposition**: DEFER
- **disposition_reason**: The code was brought in only because it lives in a closure module. It is not part of the qualified WL118A modes. Architecture §10 / Roadmap say each further reconstruction mechanism, including temporal reconstruction, needs its own owner decision.

### Regression / validation harness (WL118A protocol + focused checks + inherited tests)

- **worklog**: WL118A (protocol frozen in V aa26f5c6); inherited WL117 (DR) and Main WL117 tests.
- **paths_entry_points**: Protocol experiments/ecro_recon_xri/protocol/xri_validation.json. Scripts in experiments/ecro_recon_xri/validation/: v_identity_xri.py (trees, store, evidence hashes), v_rawonly_xri.py --scene sss|lr3 (N6), v_focused_xri.py --scene sss|lr3 (N3, N4, R5b-R11), v_rawqc_xri.py --scene lr3|sss (T1/T2 timing), v_replay_xri.py --root <tree> --scene --phase dump|check --io --vis (R1/R2), analyze_xri.py --root --blobs, plus rules_xri.py and common_xri.py. Inherited: experiments/ecro_rep117/test_r117.py --scene (R4), amend_qc/upint_qc.py, amend_qc/rawqc_qc.py, devcam_r117.py (R8); experiments/ecro_rep116a/equiv_r116a.py synthetic --tag _xri (R5a); Main native experiments/ecro_rt117/test117_lr3.py --ref-eval <inputs>/ecro_lr3_114c_eval --spp-hq 512 and bench117_rep.py --arms CAR1 --quick (N2); Denoise_Reconstructor@18d94c94 amend_qc/upcmp_qc.py (N1, deployed as a tool). Chain: experiments/ecro_recon_xri/main/job_xri.cmd via launch.ps1 (Win32_Process detached), wrapper pyxri.cmd (sets RT117_MI_DIR, RESTGI_RECON_STORE, REP11x_OUT, WL117_LR3_XML). Deploy: main/deploy_xri.sh A C D (run from the Mac over ssh host 'Main'; builds new C:\Projects\recon_xri\{A,C,D} trees with results junctions to C:\Projects\rep115\repo\results\{ecro_lr3_114c, ecro_sr115, ecro_fd114, ecro_material100} and C:\Projects\ReST-GI\results\ecro_lr3_114a). Post hoc: evidence/posthoc_n2_xri.py --eval evaluation/118A.
- **revision**: validation aa26f5c6; evidence 512e6c59; README 349f568e
- **responsibility**: Proves native RAW preservation (N1-N6), reconstruction preservation (R1-R6), the activation/cache contract (R7-R11) and the RAW-overhead contract (T1/T2). Timing method: 12 warm-up + 120 measured blocks covering all 24 orders of labels A0/A1 (Main native), Q (qualified pipe_r117 RAW) and B (public ReconPipeline RAW), 5 times each. Statistic: ratio of medians with a 95 % block bootstrap (2,000 draws, fixed rng seeds 1190301993 LR3 / 1190300993 SSS). Exclusivity gate before and after.
- **state_io**: Raw outputs are local at C:\Projects\recon_xri\out\<run> (present: analysis, f_*, id_*, n1_*, n2_*, n6_*, r4_*, r5a_C, r8_C, replay_io, rp_*, t1_lr3, t2_sss). Reviewer copies are in evaluation/118A/ (34 files incl. analysis__verdict_xri.json, posthoc_n2_xri.json, xri_raw_timing.png).
- **runtime_deps**: Main host Windows, rest_rt117_venv, Mitsuba 3.9.1; deployment assumes the Mac with ssh access to 'Main'.
- **checkpoints**: Uses the store and inputs above.
- **qualification_scope**: Single evidence chain 2026-12-05 02:26-02:36 on trees A be08e0bd, C aa26f5c6, D' 18d94c94.
- **known_failures**: The frozen analyze_xri.n2() compared the whole T8 dict, including wall-clock readout_s, for exact equality, so the push gate came out false by construction. The labelled post hoc correction is posthoc_n2_xri.json. Main test117_lr3 T3/T8 FAIL in both A and C (inherited).
- **effort_risk**: Low to rerun on the Main host; medium to port.
- **disposition**: PRESERVE_AS_PHYSICAL_CONTROL
- **disposition_reason**: This is the regression duty in Architecture §10: any change to ecro_rt117 frame or state statements must re-run the integrated RAW-equivalence regression. It is a preservation and equivalence control, not a mechanism. It is Main-host, Windows and path specific (C:\Projects\recon_xri, ssh host 'Main', Mac-side deploy) and would need path adaptation to run elsewhere.

#### Interface facts

PROVENANCE (verified with git in this checkout):
- Tested deployment Denoise_Reconstructor 18d94c94 (2026-12-04, WL117 Amendment QC scripts).
- Source head at integration ececcadd (= 18d94c94 + c60a66bc reviewer helpers + report).
- origin/Denoise_Reconstructor has since moved to 63bf67eb via two docs-only closure commits, b0e2dc0d (2026-12-05) and 63bf67eb (2026-12-07), touching only docs/BASELINE_ROLES and RESEARCH_ROADMAP. The local Denoise_Reconstructor branch is at b0e2dc0d, 1 behind origin.
- Main pre-integration be08e0bd (WL118 close-out). Merge base c0daf390 (WL101G).
- Import 39e71ef9: 54 files. Every imported directory's last commit is 39e71ef9, and git diff 18d94c94..HEAD over those directories shows only deletions (the 245 not-brought files), so the imported files are unchanged.
- V = aa26f5c6 (glue, manifests, protocol, validation). 512e6c59 close-out added evidence/. 349f568e renumbered to WL118A (README text only).
- git diff aa26f5c6 HEAD -- experiments/ecro_recon_xri touches only README.md (renumber) and evidence/.
- All 16 runtime-dependency trees in manifest_xri.json match their recorded tree_target at HEAD e6ede631 (checked by git rev-parse): ecro_rt117, ecro86, ecro_dyn101, ecro_fd114, ecro_lr3_102, ecro_lr3_114a, ecro_lr3_114c, ecro_material100, ecro_sr115, ecro_sss112, ecro_sss113, fnto_compiled81/82/83/80c, ecro_nearmirror93e.
- No downstream code outside ecro_recon_xri / ecro_rep117 imports recon_xri, pipe_r117 or the adapters (grep); only docs reference them.

PUBLIC API (experiments/ecro_recon_xri/recon_xri.py):
- import: sys.path.insert(0,'experiments/ecro_recon_xri'); import recon_xri as XR. This imports pipe_r117, recon_r115 and recon_r116, which import torch and no Mitsuba. The adapter import selects Mitsuba 3.9.1.
- XR.open_renderer('sss', arm='CAR1') -> rtsss_r117.Runtime; then rt.set_state(geom, light_cfg).
- XR.open_renderer('lr3', res=(640,360)) -> rtlr3_r117.Runtime.
- XR.ReconPipeline(renderer, scene=None, store=None): .set_mode(mode in {'RAW','U','G','T'}, k=0..5), .render(cam, spp, sd) -> (LOW, HIGH) torch (3,H,W) fp32, .set_renderer(r), .release(), .resident() -> {nets, graphs, cache_slots}, .stats {guide_hits, guide_misses, graph_builds}.
- XR.ResearchPipeline adds mode 'D' and reconstruct(comps(9,H,W), spp, cam, mode, k) -> cloned (LOW', HIGH').
- XR.main_launch_state(seed) = seed*1000003.
- XR.CheckpointStore(root, manifest); XR.ckpt_name(scene, arm, k) = f"{arm}{'' if scene=='sss' else '_LR3'}_r{k}".
- cam = {'origin':[3], 'target':[3], 'up':[3], 'fov_deg':float}; the cache key is the repr of the sorted exact record.
- TOTAL = LOW + HIGH is composed by the caller.

RENDERER ADAPTER CONTRACT (what any new renderer must provide to plug into pipe_r117.Pipeline):
- frame(cam, spp, sd) -> torch (9,H,W) fp32 means in order [E1 rgb, E2 rgb, HIGH rgb].
- .revision -> tuple with geometry_rev at [0]; G/T/D use the full tuple.
- guides(cam, xnames, corrupt=False) -> dict {keys (16,H,W) int32, scf (9,H,W), normal (3,H,W), depth (H,W), valid_frac (H,W), alb (3,H,W), alb_std (H,W), [x: {feat (4R,H,W), mu/sig/valid (R,H,W)}]}.
- Module name must be in recon_xri.ADAPTERS; check_binding reads module.CKPT (dict per arm for SSS, path for LR3).
- Pipeline.render (pipe_r117.py:95): comps = r.frame(...); low = comps[0:3] + comps[3:6]; high = comps[6:9]; if RAW return; else g = guides(cam, mode); graph = _graph(mode, k, H, W); U: gr.run(low, high, spp, g); G/T/D: gr.run(low, high, spp, g, g['x']).

MODE -> INPUTS (pipe_r117.XN):
- RAW = none.
- U = () geometry and material guides only.
- G = ('edir',).
- T = ('edir','R1').
- D = ('edir','R1D'); acquired as ('edir','R1') with corrupt=True.

Network input (24 + 4R channels):
- log1p LOW 3, log1p HIGH 3, SCF-9 9, normal 3, depth/5 1, log2(max(spp,1))/11 1, alb 3, alb_std 1, then per relation [log1p RGB mean 3, sigma 1].
- Logits are (150,H,W) in layout [pass 3][comp 2][tap 25]. beta (6R,H,W) layout [relation][pass][comp].
- Operator: 3 a-trous passes, dilations 1/2/4, 5x5 softmax, reflect padding. Applied separately to LOW and HIGH.

SEMANTICS OF INPUTS:
- LOW = E1 + E2: native camera events 1-2 (physical NEE, plus the SSS walk at event 1 and the ballistic term in E2 on SSS).
- HIGH = path throughput x native learned table at event 2 (SSS CAR1 'pc' readout = camera events 3-24; LR3 VDEN B[patch,bin], kmax 2).
- R1 = the same native table read at the PRIMARY vertex toward the camera (-d), front-facing only. That is the learned outgoing radiance of events >= 2, a prediction of E2 + HIGH, deterministic.
  - SSS: ctx.lookup({'kind':'pc', Kp, off, T}) with idx = off[pid] + sub_k(a,b,Kp[pid])*64 + bin.
  - LR3: B[(pid*NB + bin_of(-d · patch_frame))*3 + c].
- R1D = R1 from deranged tables: SSS core113.corrupt_car, seed 116990001, host numpy; LR3 B[perm], perm = shape_permutation(POBJ, 116990001).
- edir = BSDF-free direct irradiance with shadow rays.
  - SSS: sum over fixture point/spot lights of rgb * cos / d^2 with cone test and contact-valid spawn_to.
  - LR3: mean over 4 fixed stratified emitter samples per sub-sample of ew * max(cos,0), with scene.sample_emitter_direction(test_visibility=True).
- material:
  - SSS: native patch-material table ALBF[PMATU[pid]] (lam_0 reflectance; 24 floats = 8 materials x RGB). This is a native scalar-table lookup.
  - LR3: si.bsdf().eval_diffuse_reflectance (generic).
- keys:
  - SSS: ctx.shape_id (15 = miss mapped to -1).
  - LR3: reinterpret of the Mitsuba shape id.
- normal is camera-facing, mean over valid sub-samples, not renormalised. depth is the mean ray t.
- Sub-sample lattice: 4x4 pixel-centre positions (m = 16). It never uses the native random camera samples.
- Resolution: SSS fixed 512x512 square (RES); LR3 any (W,H) per Runtime (640x360 qualified; 1280x720 and 512^2 cost-only).
- spp: one launch, spp <= 64. ESS = spp (no temporal history in the integrated pipeline).

CACHE / INVALIDATION:
- Guide cache slot ('U',) is keyed (cam_key, (geometry_rev,)). Slots ('edir',), ('edir','R1'), ('edir','R1D') are keyed (cam_key, full revision). One entry per slot (latest only).
- Revision bumps:
  - SSS Runtime.set_state bumps geometry_rev and light_rev and builds a new State (frozen programs re-recorded).
  - SSS set_light bumps light_rev (gen117 factors reused, outputs and table re-run, repD reset).
  - LR3 update('source'|'full') bumps transport_rev and resets BD/BdD.
- Graphs are keyed (ckpt_name, H, W). ReconPipeline._evict keeps only the requested ckpt_name and its slot.
- Non-RAW render outputs are graph static buffers (out_lo/out_hi), valid until the next render in that (mode, k).

RAW OVERHEAD METHOD (WL118A §6.3, v_rawqc_xri.py):
- One exclusive process per scene. Labels: A0/A1 = Main native frame (LR3 rt117_lr3.LR3.frame(Bd,1,s) on the scene sensor; SSS rt117_rep.Rep.frame_b3 on a Main-built state); Q = pipe_r117.Pipeline RAW; B = ReconPipeline RAW.
- 12 warm-up + 120 measured blocks covering all 24 label orders, 5 times each. Ratio of medians with a 95 % block bootstrap.
- Results:
  - LR3 640x360 1 spp: medians 0.641 / 0.638 / 0.657 / 0.652 ms; B/A0 1.018 [1.009, 1.032] QUALIFIED; B/Q 0.993 NOT_MATERIAL.
  - SSS 512^2 1 spp: 1.096 / 1.098 / 1.204 / 1.201 ms; B/A0 1.096 (descriptive, fails the base rule; no SSS contract); B/Q 0.998.
- Residuals: about 0.1 ms SSS torch stack/split (inherited); LR3 look_at rounding <= 3.5e-5 rel; RAW-session imports of Triton and 8 modules, LR3 perm 32,204 B, SSS ALBF.

COSTS (WL117 (DR) §8, 4 spp, ms; RAW / U / G / T):
- SSS camera-changing 3.43 / 6.15 / 7.15 / 7.71.
- LR3 640x360: 2.10 / 4.51 / 6.51 / 7.02.
- Subsystem T/U: 1.55 (SSS), 1.78 (LR3), against the 1.15 budget (NOT_MET).
- SSS geometry-edit first frame about 1.2-1.3 s (native re-recording).
- Memory per activation 4.4-5.9 GB whole-GPU.

CHECKPOINTS (local Main host, verified this audit):
- C:\Projects\restgi_artifacts\ecro_recon_xri\store (89 MB): 60/60 sha256 match the manifest.
- C:\Projects\restgi_artifacts\ecro_recon_xri\inputs (404 MB): 12/12 match.
- Transport bindings match: CAR1 816f5c5d, CAR2 9f5d35da, VDEN 3efd1573.
- The default store <repo>/results/ecro_recon_xri/store is absent, so set RESTGI_RECON_STORE.
- Param counts: U 216,214; G 216,988; T/D 217,762; R3C/R3U 1,055,624.

TRAINING (all U/G/T/D):
- Loss relMSE(LOW') + relMSE(HIGH') + relMSE(TOTAL') against T_ECRO, the high-spp expectation of the same frozen native ECRO estimator (not path tracing).
- 20k steps, batch 16 x 128^2, Adam 2e-4 cosine to 1e-5, fp16 autocast, mixed-age synthesis.
- Seeds: SSS 114900001+k, LR3 115900001+k.
- SSS checkpoints were trained on the historical Mitsuba 3.5.1 stack and transfer exactly to 3.9.1. LR3 was trained on the TransGI Mitsuba 3.6.4 stack, with +0.2 % TB MSE on 3.9.1.

ENVIRONMENT:
- rest_rt117_venv (Python 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21, numpy 1.26.4).
- RT117_MI_DIR = DYN101_MI_DIR = C:\Projects\ReST-GI\external\mi39_dyn101 (present).
- rt117_rep.py:32 asserts Mitsuba == DYN101_MI_VERSION (default 3.9.1) and Dr.Jit >= 1.
- LR3 XML at ~/TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml (present).
- results/ecro_sr115, ecro_lr3_114c, ecro_lr3_114a, ecro_fd114 and ecro_material100 are present locally.

H2 COMPATIBILITY SUMMARY:
- Directly reusable: CT-AK operator, TCK fused operator, SCF-9, field statistics, activation/cache policy (needs an adapter registry).
- Needs an adapter: the frame adapter (E1/E2/HIGH ownership), geometry guides, edir, LR3-style generic material guide.
- Incompatible without semantic redefinition and retraining: R1/R1D (native scalar (patch, cell, bin) table lookup), the SSS material guide (native ALBF patch table), and every U/G/T/D checkpoint (per-scene, per-native-snapshot, trained on native LOW/HIGH distributions; zero-shot portability NOT_SUPPORTED in WL115).


#### Open questions (audit)

- Does WL132 include retraining or requalification of a reconstructor on an H2 functional/optical renderer, or only preserving U/G/T as native-snapshot baselines? The H2 contract §8 lists 'denoiser requalification and final reconstruction' as a separate track, and Roadmap §'Integrated experimental frame reconstruction' requires an owner decision for each further mechanism.
- What is the H2 equivalent of R1? Native R1 = learned outgoing radiance of events >= 2 at the primary vertex toward the camera (E2 + HIGH prediction), read from a scalar (patch, sub-cell, bin) table. H2 keeps physical LOW (events 1-2) plus Event-3 and a native Q/P global tail. Would an R1' be the H2 outgoing functional state evaluated at the primary vertex in direction -d, and which events would it cover?
- Will an H2 / optical renderer emit per-pixel components with the same ownership as the native frame: [E1, E2, HIGH] with LOW = events 1-2 and HIGH = events >= 3? For dielectric/optical scenes (WL128-WL130), the E1/E2/HIGH split and HIGH semantics are not defined in this subsystem's code.
- The WL128-WL130A code (experiments/ecro_opt128, ecro_mch130, ecro_cam130a) appears to be torch-side transport, with Mitsuba used for checks only. Not traced in depth here; the owning auditor should confirm. If so, the dr.freeze camera-input frame and guide programs cannot be reused, and guides need a separate primary-ray source. Which component provides lattice primary hits (keys, normal, t, reflectance) for an H2 scene?
- The SSS material guide uses the native fixture table ALBF[PMATU[pid]] (patch-material lam_0), while LR3 uses the generic bsdf.eval_diffuse_reflectance. Should a unified framework standardise on the generic form? That would change the SSS U/G/T input distribution and require requalification.
- recon_xri.scene_of / check_binding are hard-coded to the module names rtsss_r117 / rtlr3_r117 and their CKPT attributes. Is a renderer-adapter registry with per-binding checkpoint routing in WL132 scope, or should the native ReconPipeline stay frozen as a baseline and a new pipeline class be added?
- What revision semantics should apply under H2 (geometry, source and functional-state revisions; per-object edits)? The current cache keeps one entry per slot keyed (camera record, revision tuple), with global invalidation.
- Native dynamic limits matter for any integrated dynamic session and are unresolved owner items (Architecture §10 OPEN 1-2): gen117 FailOnRecompileLimitHit at about 8 geometry states per process, and SSS geometry-edit re-recording (about 1.2 s first frame).
- Qualification covers only the Main-host stack (RTX 5080, Mitsuba 3.9.1 / Dr.Jit 1.5.0, torch 2.8 + triton-windows). Is LabServer69 (torch 2.3.1 / Mitsuba 3.8.0) or any other host in scope? env117 defaults to LabServer69's mi_3.8.0 if that path exists, and rt117_rep asserts 3.9.1 unless DYN101_MI_VERSION is set.
- Should the WL118A validation harness be ported (it hard-codes C:\Projects\recon_xri, ssh host 'Main', Mac-side deploy_xri.sh and results junctions to C:\Projects\rep115\repo\results) or rerun only on the Main host after any ecro_rt117 change?
- origin/Denoise_Reconstructor (63bf67eb) and the local branch (b0e2dc0d) differ by one docs-only commit. Should the WL132 protocol cite 18d94c94 (tested), ececcadd (head at integration) or the current origin head as the source revision?
- The temporal History in recon_r111 (WL111) is present in imported code but unwired, and the integrated pipeline uses ESS = spp. Is temporal reconstruction explicitly out of WL132 scope?


## Execution environments, data / checkpoint placement and shared entry points for integrating native ECRO + WL126D H2 + WL128/WL130/WL130A optical + WL118A (XRI) reconstruction in one framework. This was a read-only audit at HEAD e6ede631 on 2026-12-14. Checks were local `ls`, `du` and `sha256sum`, CPU-only Python and read-only `ls` over ssh on LabServer69. No GPU job was run.


### ENV-NEW: shared ECRO runtime bootstrap on Mitsuba >= 3.7 / Dr.Jit >= 1.1 (env117 + rt101 shims)

- **worklog**: WL117 (docs/worklogs/117_WORKLOG_ECRO_RUNTIME_OPTIMIZATION_AND_COST_ATTRIBUTION.md); WL101 rt101 precedent; WL101 Amendment 1 (LabServer69 3.8.0)
- **paths_entry_points**: experiments/ecro_rt117/env117.py:18-31 (_default_mi_dir tries ~/rest_dyn101/external/mi_3.8.0 then <repo>/external/mi39_dyn101; RT117_MI_DIR overrides; RT117_MI_SYSTEM=1 uses the interpreter's own mitsuba), env117.maybe_freeze, env117.scene86_load_dict_shim():45. experiments/ecro_dyn101/rt101.py:27-37 (MI39 = DYN101_MI_DIR or external/mi39_dyn101; asserts mi.__version__ == DYN101_MI_VERSION, default '3.9.1'; dr.eq / dr.neq shims; load_dict(optimize=False)). experiments/ecro_rt117/rt117_rep.py:17-21 (RT117_REP_STACK, default 'new', imports rt101 and swaps pt100.Ctx.sss_walk to rt101.RT.sss_walk).
- **revision**: ecro_rt117 0712686d; rt101.py de48c52a
- **responsibility**: Selects one Mitsuba / Dr.Jit build per process before anything imports mitsuba. Adds the 0.4.6-to-1.x compatibility shims so the frozen pt86 / pt100 / model86 sources run unchanged. Provides dr.freeze replay. Hosts native ECRO LR3 (rt117_lr3.LR3) and the SSS fixture F0 (rt117_rep.Rep).
- **state_io**: Process-global: sys.path prepend of the Mitsuba --target dir; mi.set_variant('cuda_ad_rgb'); monkeypatches dr.eq / dr.neq / mi.load_dict; FREEZE flag. Exports F, U, I32, U64, maybe_freeze and sync.
- **conventions**: cuda_ad_rgb (RGB). load_dict(optimize=False) keeps the 3.5.1 per-shape ids, which define the patch ids for the scene86 / WL115 rooms. The LR3 XML loads via load_file; rt117_lr3 passes optimize=False on >= 3.7 so the 25 XML shapes are kept. PCG32 lane seeding differs from 0.4.6, so Monte Carlo values are reproductions, not bitwise (env131.py:30-33).
- **runtime_deps**: Local: external/mi39_dyn101 (mitsuba-3.9.1 + drjit-1.5.0 dist-info) under C:\Users\dna10\rest_rt117_venv (Py 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21, numpy 1.26.4, psutil; sitecustomize.py = ecro_rt117/venv_sitecustomize.py, a TerminateProcess wrapper for the Dr.Jit >= 1 os._exit crash 0xC0000409). RTX 5080 16 GB, driver 610.88. LabServer69: ~/rest_dyn101/external/mi_3.8.0 (mitsuba 3.8.0 / drjit 1.3.1, confirmed) with ~/NeuralShaderDemo/external/8dna26/.venv (Py 3.10.21, torch 2.3.1+cu121, triton 2.3.1). Driver 550.54 rejects Mitsuba 3.9.1 / Dr.Jit 1.5 kernels; libatomic comes from ~/toolchains/xb69_gcc11/lib. vislab70: 3.8 only through the run70.sh container (glibc 2.17).
- **checkpoints**: None owned. Consumes the native checkpoints listed under DATA-NATIVE.
- **qualification_scope**: WL117: same-machine exactness vs the 3.5.1 / 3.6.4 reference stacks (tables <= 1.3e-7 rel L1; frames bitwise or <= 1e-7) for coarse ECRO LR3 VDEN, the scene86 workloads, dense 4x4 and CAR-16 on SSS. WL131 Stage A ran the WL126 / WL126D stack on 3.8.0 on 69: arm tables <= 2.1e-6 vs stored (experiments/ecro_gr131/protocol/gr131.json:18-22).
- **known_failures**: No in-place sphere edit under freeze: tracer112 / pt86 bake the sphere centre as Python constants (rt117_rep.py docstring). gen117 has a recompile limit at about 8 geometry states per process (XRI README). The WL117 test117_lr3 T3 / T8 reference failures are documented. Under Dr.Jit 1.5 on Windows, os._exit crashes after outputs are written unless the sitecustomize wrapper is installed.
- **conflicts**: Cannot share a process with ENV-LEGACY: one 'mitsuba' module name per interpreter. backend124.py:13 unconditionally sets os.environ['RT117_REP_STACK']='orig'. If rt117_rep is already imported (new stack), the cached module wins; otherwise H2 would select the venv's 3.5.1. Import order therefore decides the stack. rt101 asserts version '3.9.1' unless DYN101_MI_VERSION is set (needed on 69: 3.8.0).
- **effort_risk**: Low-medium. The precedent (env131) exists. Risk: Monte Carlo values are no longer bitwise against historical 3.5.1 records, so every reproduced historical number needs a cross-stack label.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: This is the only stack that hosts native LR3 (3.5.1 hangs on LR3 on the local 5080), the XRI reconstruction adapters (they require 3.9.1 / Dr.Jit 1.5) and dr.freeze. H2 has a measured port to it (WL131, on 3.8.0). It needs one framework bootstrap that pins DYN101_MI_VERSION / RT117_MI_DIR per machine and owns the import order.

### ENV-LEGACY: Mitsuba 3.5.1 / Dr.Jit 0.4.6 stack (external/8dna26/.venv-cu128) used by WL126D H2, WL128 / WL130 / WL130A optical and SSS / WL86 native on the 'orig' stack

- **worklog**: WL126D, WL128, WL130, WL130A (all local RTX 5080)
- **paths_entry_points**: Interpreter C:\Projects\ReST-GI\external\8dna26\.venv-cu128\Scripts\python.exe (pyvenv: Py 3.11.9; mitsuba-3.5.1, drjit-0.4.6, torch-2.8.0+cu128, numpy 1.26.4, scipy 1.17.1, matplotlib 3.11.2; 60 dist-infos; no triton, no pytest). Launchers: results/dft126d/stageD.sh, experiments/ecro_mch130/run130.sh:10 and run130_a1.sh:10, experiments/ecro_cam130a/run130a.sh:7 (exports D01_LOOP_RECORD=0, PYTHONDONTWRITEBYTECODE=1, PYTHONIOENCODING=utf-8). Mitsuba is selected by plain `import mitsuba`: fnto_compiled81/layered81.init:28, ecro86/pt86.py:20-21, ecro_d01/tracer_d01.py:32-41, ecro_opt128/mitsuba_check128.py:20-22.
- **revision**: ecro_dft126d 12c24f8c; ecro_mch130 3abed71b; ecro_cam130a e6ede631; ecro_opt128 f9bba7e0; tracer_d01.py 42ffdff9
- **responsibility**: Historical bitwise reference stack: the exact environment of the WL126D / WL128 / WL130 / WL130A evidence.
- **state_io**: tracer_d01.py:41 sets dr.JitFlag.LoopRecord from D01_LOOP_RECORD (default '1'; it must be '0' on the local 5080, where cuda film accumulation of mi.render with recorded loops is wrong).
- **conventions**: cuda_ad_rgb RGB. Dr.Jit 0.4.6 API (dr.eq, mi.Loop in pt100.sss_walk, PCG32 seeding).
- **runtime_deps**: Local only. external/8dna26/.venv (torch 2.3.1+cu121) cannot run CUDA on sm_120 (5080). C:\Users\dna10\rest_rt117_venv is a strict superset (diff = psutil + triton_windows) and also carries Mitsuba 3.5.1 in its own site-packages. On 69 the same venv path holds mitsuba 3.5.1 / drjit 0.4.6 / torch 2.3.1 (Py 3.10.21), where recorded loops are exact (tracer_d01.py:33-40).
- **checkpoints**: See DATA-H2 and DATA-OPTICAL.
- **qualification_scope**: Exact environment of the historical runs. The LR3 scene cannot be loaded on it locally (hangs), and dr.compress with n >= 5000 hangs on the local 5080 (memory note).
- **known_failures**: Local 5080: recorded-loop film accumulation is wrong; ptracer is about 1.95x wrong; LR3 load hangs. Dr.Jit 0.4.6 can crash at exit (jit_shutdown), so scripts end with os._exit(0).
- **conflicts**: Exclusive with ENV-NEW in one process (same 'mitsuba' module). XRI (requires 3.9.1 + triton) cannot run here.
- **effort_risk**: None to keep. It is high-risk as a unified host because it excludes LR3-local and XRI.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: It is needed to reproduce the frozen H2 / optical evidence bitwise and to serve as the regression reference for any port. It cannot host XRI or LR3 locally, so it cannot be the single-process framework stack.

### ADAPTER-H2-PORT: WL131 env131 cross-stack bootstrap (WL126 / WL126D H2 on Mitsuba 3.8, no 5080 assert)

- **worklog**: WL131 (in progress, another session; experiments/ecro_gr131)
- **paths_entry_points**: experiments/ecro_gr131/env131.py: sets IBFT125_ASSETS / FSR124_ASSETS to the repo (line 20); sys.path for 12 lineage dirs; imports env117 and calls scene86_load_dict_shim() (line 29); pt100.Ctx.sss_walk = rt101.RT.sss_walk (line 40); configure() (line 45, without the 5080 assert) installed as backend125.configure (line 51); _RecordedDigest (line 57) and record_digest_mismatch() patch workload126d.Cohort.geometry_digest so the equality is recorded, not asserted; device() records gpu / torch / mitsuba / drjit / mi_path.
- **revision**: d3b5fbba (frozen); Amendment 1 8a7c89e6 touched envb1_131 / lifecycle131, not env131
- **responsibility**: Runs the frozen WL126 / WL126D H2 chain unchanged on the new stack. The only behaviour change is removing the RTX-5080 device assert (TF32 off and matmul precision 'highest' are kept).
- **state_io**: Process-global monkeypatches as listed in paths_entry_points.
- **conventions**: Native measure cos·dΩ/κ, identical in the WL126 and WL129 lineages (memory wl131). The WL126D H2 checkpoints live on the WL86 1,270-patch world grid, not on B1-Q.
- **runtime_deps**: LabServer69 venv (torch 2.3.1) + RT117_MI_DIR=~/rest_dyn101/external/mi_3.8.0 (experiments/ecro_gr131/run131.sh:6,10). Deploy root ~/rest_gr131/repo/results holds dft126 (344M), dft126b (60M), dft126c (167M), dft126d (1.8G: stageC0, stageC1/checkpoints, stageD/tables) and ecro_material100 (712K) (verified by ssh ls).
- **checkpoints**: Uses results/dft126d/stageC1/checkpoints/*.pt as copied to 69.
- **qualification_scope**: Stage A authentication on 69 (gr131.json:18-22). WL126 coverage decomposition: dense action rel L1 vs stored 1e-7 to 2.6e-3, native 2e-8 to 9e-8. WL126D H2 consumer: every arm table <= 2.1e-6 vs stored; physical half tables 2e-8 (E2) and 2.1e-3 to 3.0e-3 (N5 / N7, SSS draws regenerated). Results are only in ~/rest_gr131/results/auth/ on 69; there is no local copy under results/gr131.
- **known_failures**: Regenerated dense-bank sq float bits differ from the 3.5.1 banks (digest recorded, not asserted). Not tested on 3.9.1 / Dr.Jit 1.5 (the local new stack).
- **conflicts**: WL131 is still running and may amend its ecro_gr131 modules, so importing env131 directly creates a live dependency on an unfinished batch.
- **effort_risk**: Low. It is a 100-line pattern. Risk: digest relaxation must be disclosed. Unverified on Dr.Jit 1.5 / torch 2.8.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: This is the measured way to host H2 on the same stack as native LR3 / XRI. Copy and freeze the pattern into the WL132 framework rather than importing ecro_gr131 while WL131 is open, and requalify it on 3.9.1 with the auth126d_131-style table comparison.

### GATE-5080: backend125.configure device assertion (H2 / WL124-126 stack)

- **worklog**: WL125 (ecro_ibft125), inherited by WL125A/B, WL126/B/C/D
- **paths_entry_points**: experiments/ecro_ibft125/backend125.py:46-49: def configure(): assert torch.cuda.is_available() and "5080" in torch.cuda.get_device_name(0); torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32=False. Re-exported via ecro_fc125a/block125a.py:14, ecro_fs125b/source125b.py:10 and ecro_dft126/ports126.py:12. Called by learn126d.py:919, render126d.py:1348, workload126d.py:849, physical126d.py:394, audit126d.py:252, and opaque130.py:154 (L.configure()). Also: ASSETS defaults to r'C:\Projects\ReST-GI' (backend125.py:14, IBFT125_ASSETS) and backend124.py:8 (FSR124_ASSETS). The grep found no other '5080' assert in experiments/.
- **revision**: backend125.py 54d55752; backend124.py 2804eceb
- **responsibility**: Machine gate plus precision policy (no TF32) for the H2 chain. gen117.py:31 independently asserts that TF32 matmul is disabled.
- **state_io**: Global torch precision flags.
- **runtime_deps**: RTX 5080 only.
- **checkpoints**: n/a
- **qualification_scope**: All WL126D primary evidence was produced on the local 5080 under this gate.
- **known_failures**: Fails on LabServer69 / vislab70 (3090 / 3080 Ti). It is the reason WL126D was 5080-only (memory wl126d).
- **conflicts**: It blocks any non-5080 placement of H2. Other lineages rely on the same no-TF32 policy (gen117 assert), so a replacement must keep it.
- **effort_risk**: Trivial technically (env131 precedent). Scientific risk: cross-machine numbers must be labelled reproductions.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: Replace it with a framework configure() that keeps the precision policy and records, rather than asserts, the device. The frozen file stays unchanged.

### ENV-XRI: WL118A reconstruction host (rest_rt117_venv + Mitsuba 3.9.1 + triton-windows + external checkpoint store)

- **worklog**: WL118A (filed as XRI; docs/worklogs/118A_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md)
- **paths_entry_points**: experiments/ecro_recon_xri/recon_xri.py: open_renderer(scene, **kw):293 ('sss', arm='CAR1' -> ecro_rep117/rtsss_r117.Runtime; 'lr3', res -> rtlr3_r117.Runtime); ReconPipeline:261 (modes RAW/U/G/T); ResearchPipeline:286 (+D); CheckpointStore (RESTGI_RECON_STORE, default <repo>/results/ecro_recon_xri/store, which does NOT exist locally); main_launch_state(seed) = seed*1000003. Launcher experiments/ecro_recon_xri/main/pyxri.cmd sets PYTHONUTF8=1, RT117_MI_DIR = DYN101_MI_DIR = C:\Projects\ReST-GI\external\mi39_dyn101, DYN101_MI_VERSION=3.9.1, RT117_REP_STACK=new, WL117_LR3_XML / REP115_LR3_XML = C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml, RESTGI_RECON_STORE / REP114_OUT / REP115_OUT / REP116_OUT under C:\Projects\restgi_artifacts\ecro_recon_xri\store. Deployment trees: C:\Projects\recon_xri (9.3 GB: A, C, D, blobs, dev).
- **revision**: ecro_recon_xri 349f568e; ecro_rep117 39e71ef9 (byte-identical to Denoise_Reconstructor@18d94c94 per integration/manifest_xri.json)
- **responsibility**: Optional post-readout frame reconstruction (U: SCF-9 + CT-AK; G / T: TCK with edir / edir+R1) on native LOW / HIGH.
- **state_io**: render(cam, spp, sd) -> (LOW, HIGH), each (3, H, W) torch CUDA; TOTAL = LOW + HIGH is composed by the caller. The renderer frame returns 9 channels: E1 = [0:3], E2 = [3:6], HIGH = [6:9] (pipe_r117.py:95-107). Non-RAW outputs are CUDA-graph static buffers (clone to keep).
- **conventions**: Camera record {origin, target, up, fov_deg}. Cache keys are the exact camera record plus (geometry_rev, transport_rev).
- **geometry_needs**: SSS: geometry + light via set_state. LR3: static only.
- **runtime_deps**: Qualified only on the local RTX 5080, driver 610.88, rest_rt117_venv (Py 3.11.9, torch 2.8.0+cu128, triton-windows 3.4.0.post21) and Mitsuba 3.9.1 / Dr.Jit 1.5.0 (README 'Environment'). Triton kernels: ecro_rep116a/acq_r116a.py, kern_r116a.py; ecro_rep115/surf_r115.py has a non-triton fallback. Not qualified on 69 (torch 2.3.1, Mitsuba 3.8.0, Linux triton 2.3.1).
- **checkpoints**: See DATA-XRI (60 / 60 present, sha256-verified).
- **qualification_scope**: SSS CAR1 and LR3 VDEN F_10202 (static, glass removed) only. Any change to the native checkpoints, table layout, estimator, guide semantics or ecro_rt117 statements requires re-running protocol/xri_validation.json.
- **known_failures**: Documented residuals (README): a RAW session imports Triton and allocates LR3 perm (~32 KB) and SSS ALBF; SSS geometry-edit first-frame re-recording; gen117 recompile limit; TCK quality-performance budget failure; LR3 static only.
- **conflicts**: Requires ENV-NEW at 3.9.1 exactly (rt101 assert) and triton, so it cannot co-host with ENV-LEGACY. It binds to CAR1 / VDEN only, so the H2 cohorts (WL86 room E2, SSS N5 / N7) or the optical D01 scenes are outside its binding.
- **effort_risk**: Medium. Process composition works on the local 5080; any other host needs re-qualification.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: It already exposes the most complete renderer-to-postprocess interface (open_renderer / Pipeline / revisions) on the target new stack. Keep RAW as the default and limit the integration to its qualified bindings and host.

### ENV-OPTICAL: WL128 / WL130 / WL130A optical stack (torch float64 analytic optics + tracer_d01 Mitsuba 3.5.1 references)

- **worklog**: WL128, WL130, WL130A (D01 lineage from WL119A / XDT)
- **paths_entry_points**: experiments/ecro_rc121/geom121.py:29-34 (DT float64; DEV cuda unless WL121_CPU=1; torch.use_deterministic_algorithms(True, warn_only=True) at import). experiments/ecro_opt128/optics128.py:22-31 (imports geom121, resets use_deterministic_algorithms(False) at :28). experiments/ecro_opt128/common128.py:10-12 (set_per_process_memory_fraction(OPT128_GPU_MEM_FRACTION, default 0.85) at import). experiments/ecro_mch130/common130.py:11-19 (MCH130_GPU_MEM_FRACTION; MCH130_DEV / MCH130_PROTOCOL). experiments/ecro_opt128/render128.py:26-33 (D01_LOOP_RECORD=0, imports tracer_d01 and mitsuba). experiments/ecro_cam130a/scene130a.py:29-34. Drivers: stage130.py <A|B|T|C|D|E|DE> [fixture]; stage130a.py tests|maps|render|resource; eval130a.py; verdict130a.py.
- **revision**: opt128 f9bba7e0; mch130 3abed71b; cam130a e6ede631; geom121 8ae2b7e5; tracer_d01 42ffdff9
- **responsibility**: Object-local boundary response K (PhysK / LearnK / PriorK, response130.py:99-248), composition (compose130.compose_atoms / compose_moments), room coupling (couple130), and camera-visible optical appearance (camopt130a). Mitsuba 'path' / 'volpath' independent references (B0 / Q).
- **state_io**: WL130 interface (response130.py docstring): K.interact(d, n_out, inside, gen) -> (w_r, wt_r, w_t, wt_t, tir), with flux throughputs (importance transport, no eta^2). Receiver maps are saved as maps_B.pt / maps_C.pt / maps.pt.
- **conventions**: D01 room in metres, y up, 3 m x 2 m, 25 cm patches, NB = 64 bins (NZ 4 x NPHI 16), KAPPA 8, PSRC 16 (ecro_d01/common_d01.py). This geometry differs from the WL86 room / SSS F0 (scene86) used by H2 and native SSS, from LR3 (8,051 patches) and from BMW27 (19,882 B1-Q).
- **runtime_deps**: ENV-LEGACY on the local 5080 (WL130A worklog Reproducibility: .venv-cu128, cuda_ad_rgb). Not ported to Dr.Jit 1.x. Assessment: dr.eq calls are covered by the env117 shim, but `dr.eq(em, None)` (tracer_d01.py:375) is unverified on 1.x. JitFlag.LoopRecord survives in Dr.Jit 1.5 only as a deprecated alias (external/mi39_dyn101/drjit/__init__.pyi:701). mi.load_dict merges shapes on >= 3.6 unless optimize=False. PCG32 seeding differs.
- **checkpoints**: See DATA-OPTICAL.
- **qualification_scope**: 4 convex homogeneous fixtures (SPH, RSPH, SLAB, PRISM; WL130A adds TSPH, RTSPH, TSPH2) and 2 materials, all on the local 5080 / 3.5.1.
- **known_failures**: WL130 Amendment 1: 4 concurrent Mitsuba render processes stalled the 5080 for 51 min, so renders run one at a time. WL130A V6 / V8 are NOT_SUPPORTED (shared with the physical arm).
- **conflicts**: Process-global torch settings conflict with other lineages: memory fraction 0.85 at import (vs learn126d dev 0.3, opaque130 0.4, render126d control file) and deterministic-algorithm toggling. WL130 stage A runs the H2 opaque regression (opaque130.py) as a SUBPROCESS (stage130.py:107-118), not in-process.
- **effort_risk**: Medium-high to port to Dr.Jit 1.x (no precedent, not qualified). Low to keep as a separate process.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: The torch-only parts (response / compose / couple) are stack-agnostic and can be hosted in-process. The Mitsuba reference renders (tracer_d01, mitsuba_check128) need either a Dr.Jit 1.x port with qualification or execution as an isolated legacy-stack subprocess, as stage130 already does for opaque130.

### PRECEDENT-H2-IN-OPTICAL: opaque130 OpaqueK wrapper (WL126D Sender behind the WL130 boundary-response interface)

- **worklog**: WL130
- **paths_entry_points**: experiments/ecro_mch130/opaque130.py: OpaqueK (sides=('ext',), has_transmission=False, interior_port=None; respond_moments(alpha) = learn126d.Sender.forward). regression(out_json). Run as `python opaque130.py results/mch130/dev/opaque/regression.json`. Sets set_per_process_memory_fraction(0.4) at import (line 30) and calls L.configure(), so the 5080 assert applies.
- **revision**: 3abed71b (ecro_mch130)
- **responsibility**: Shows that H2 (learned Sender alpha[B, n_is, n_ia, 3] -> local441 outgoing state b[B, n_os, n_oa, 3], couple + project, Receiver -> 21 functionals T) runs behind the optical interface in one process on ENV-LEGACY.
- **state_io**: FLOOR group, cohort E2_T0 / opaque, family BEAMD, 5 patches, 16 receivers; FF / SS modular checkpoints, both seeds.
- **checkpoints**: results/dft126d/stageC1/checkpoints/{FLOOR__FF__modular__1268101,1268102, FLOOR__SS__modular__*}.pt
- **qualification_scope**: results/mch130/stageA/opaque_regression.json summary: all_bitwise_b_y_T_given_e true, end-to-end within rerun control (max_abs_T 5.6e-9 vs rerun 4.7e-9), params unchanged, digests match, max_metric_rel_diff 1.5e-7, peak 2.52 GB, torch 2.8.0+cu128 on the 5080.
- **known_failures**: The WL126D CUDA sparse CSR @ dense projection is not run-to-run deterministic (P1 max abs rerun diff 4.8e-7), so end-to-end results are never bitwise.
- **conflicts**: None beyond ENV-LEGACY.
- **effort_risk**: Low.
- **disposition**: INTEGRATE
- **disposition_reason**: This is a working, regression-qualified adapter between two of the target lineages. Reuse its pattern and regression test as a framework regression gate.

### DATA-H2: WL126D checkpoints, C0 banks and upstream native inputs

- **worklog**: WL126D (plus WL114, WL115, WL124, WL125, WL125A/B, WL126/B/C upstream)
- **paths_entry_points**: results/dft126d/stageC1/checkpoints/*.pt: 37 files, about 85-917 KB each, 6.6 MB total, including receiver_E2_T0_opaque_F.pt. Hashes are recorded in results/dft126d/stageD/run_identity.json['inputs_sha256'] (46 entries incl. 44 checkpoints): all 46 match locally (verified). results/dft126d/stageC0 (1.8 GB; c0_{BEAM,BEAMD,LIGHT,SSS_N5,SSS_N7}.npz / .json + decision_stageC0.json); stageD (1.2 GB; tables 236 KB); dev_* about 4 GB. Upstream reads: results/fs125b/primary/render (render126d.py:68; fs125b 4.5 GB); results/ecro_fd114/primary (stageB streams, stageC OB1 / B1; 44 GB); results/ecro_sr115/primary (refs, stageC CAR1 / CAR2; 25 GB); results/ibft125/primary/learn_data (3.1 GB; data125a.py:19); results/ecro86/results/models/ecro_s860{1,2}.pt (data125a.py:20); results/fc125a 1.5 GB; results/fsr124 3.6 GB; dft126 344 MB; dft126b 60 MB; dft126c 167 MB. External code input experiments/ecro_dft126c/incident126c.py, sha256 55fb511f... (now committed in 3c95f881; matches protocol126D.json).
- **revision**: ecro_dft126d 12c24f8c; ecro_dft126 8f639232; ecro_dft126c 3c95f881
- **responsibility**: Learned H2 Sender / Receiver chains per cohort (E2P, FLOOR, N5, N7, SYN, SYNL) x arms FF / SS / FS / SF / FF_r16 / FF_r256 / SS_r16, modular or e2e, seeds 1268101 / 1268102.
- **state_io**: See learn126d.Sender / Group / ARMS. The native base for E2 is the WL86 coarse ECRO ecro_s860{1,2} (data125a.load_glossy); for SSS N5 / N7 it is CAR{seed} (train124.load_base -> rt117_rep.ARMS).
- **training**: WL126D Stage C1 (learn126d.py, protocol126D.json stageC1). Learned seeds 1268101 / 1268102 on a shared GPU (duty cap).
- **checkpoints**: Present locally, sha256-verified (46 / 46). On LabServer69, ~/rest_gr131/repo/results/dft126d holds stageC1 / C0 / stageD-tables copies. Whether fd114 / sr115 / fs125b / ibft125 exist there was not checked.
- **qualification_scope**: WL126D: Stage D PASS_RENDERED_H2_ADVANTAGE; Stage E PASS_FROZEN_EDIT_REUSE; conditional H2 verdict CONDITIONALLY SUPPORTED (component, dense coupling). The learned chain exists only for each C1 receiver cohort (16 Lambert receivers).
- **known_failures**: SYN sender collapsed to zero (2 vacuous instances). N7 has no rank checkpoint. Rank arms have one seed.
- **conflicts**: WL86 1,270-patch world grid, not B1-Q (WL129A) or the D01 room.
- **effort_risk**: Data is local and complete. Moving it to another machine means relaying about 80 GB of upstream inputs, unless only the stage-D tables and C1 checkpoints are needed.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: The checkpoints are intact and hash-bound. A framework needs a data-root abstraction (IBFT125_ASSETS / FSR124_ASSETS already exist) and an explicit list of which upstream stores each stage reads.

### DATA-NATIVE: native ECRO checkpoints (WL86 coarse, WL114 OB1 / B1, WL115 CAR1 / CAR2, WL114C LR3 VDEN, WL100 sss / near)

- **worklog**: WL86, WL100, WL114, WL114C, WL115 (runtime WL117)
- **paths_entry_points**: Local, all present, sha256 computed. results/ecro86/results/models/ecro_s8601.pt = 9d332cd6..., ecro_s8602.pt = 4d993121... results/ecro_fd114/primary/stageC/OB1/model.pt (2,962,879 B) = 52683ca8...; B1/model.pt (3,135,900 B) = 82d6ea8d... results/ecro_sr115/primary/stageC/CAR1/model.pt (3,315,641 B) = 816f5c5d... (= XRI qualified binding); CAR2 = 9f5d35da... (= XRI not_qualified). results/ecro_lr3_114c/server/VDEN/F_10202/model.pt (5,182,326 B) = 3efd1573... (= XRI LR3 binding); also F_10203, F_10208, D6_10202 / 10203 / 10208. results/ecro_material100/sss/model.pt = 2d9cb580...; near/model.pt = b3550787... (WL110A rest_ecro_live). Loaders: rt117_rep.load_model(arm) (ARMS at rt117_rep.py:39), data125a.load_glossy(seed), train124.load_base(seed), rt117_lr3.LR3(ckpt, mode='B3', ...).
- **revision**: rt117_rep / rt117_lr3 0712686d; pt114a fc6db07a; pt86 7786d09b
- **responsibility**: Learned ECRO generator (model86.ECRO coarse; model113.ECROL4 dense; model115.ECROCAR CAR-16) producing HIGH table B[patch, bin] from geometry state + source.
- **state_io**: Source s[N, 64(, 3)] -> table B. The LR3 runtime needs results/ecro_lr3_114a/primary/data/geometry.npz (rt117_lr3.py:38, WL117_LR3_DATA).
- **conventions**: NB = 64 = 4 cos-uniform rings x 16 azimuth sectors, patch-local front hemisphere; KAPPA 8 state rays / bin; PSRC 16; event convention of pt86 (e1, e2, h = events 3..D-1, D = 6).
- **runtime_deps**: WL86 / SSS: either stack. LR3: ENV-NEW only locally, or the TransGI venv Mitsuba 3.6.4 via RT117_MI_SYSTEM=1 (WL114A / C stack).
- **checkpoints**: As listed. No learned native ECRO checkpoint exists for BMW27: WL118B training collapsed, WL118C / WL118D found it not learnable, and WL127 / WL127A were ineligible (memory notes).
- **qualification_scope**: WL117 exact execution for LR3 VDEN and SSS CAR1 / OB1 / B1.
- **known_failures**: WL86 frozen ECRO v0 sharp / held-out failures remain unresolved (Architecture.md:13). The ECRO tracers implement no refractive dielectric (LR3 runs with its glass removed; Architecture.md:117-123).
- **conflicts**: The checkpoints are bound to different geometries (WL86 room, SSS F0 N = 1,270, LR3 8,051 patches) and cannot be swapped.
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: These are the frozen native references that H2 (as base) and XRI (as binding) both depend on. They must remain bit-identical; their hashes should be pinned in the framework manifest.

### DATA-OPTICAL: WL128 C1 / C3 and WL130 C2 learned responses, receiver maps, references

- **worklog**: WL128, WL130, WL130A
- **paths_entry_points**: results/mch130/stageT/C2_{SMOOTH,ROUGH}_seed{13001,13002}.pt (43-46 KB each). Their sha256 match stageT.json materials.*.checkpoint_sha256 (a738031d / d01fa73d / b8076e21 / bcbca36b, verified). Loaded by stage130.load_nets (stage130.py:256-258: RS.Net(rough).load_state_dict). results/opt128/stageBC/<FX>/C3_seed1280{1,2}.pt and C1_table.pt (loaded at stage130.py:69-77). Maps: results/mch130/stageB|C|E/<FX>/maps_*.pt; results/cam130a/scenes/<16 scenes>/maps.pt (stage130a.wl130_maps reuses mch130 stageC maps for the 'plain' room, stage130a.py:65-68). Sizes: results/mch130 69 GB, results/opt128 54 GB, results/cam130a 8.8 GB; generated prism meshes results/opt128/meshes.
- **revision**: mch130 3abed71b; opt128 f9bba7e0; cam130a e6ede631
- **responsibility**: Material-specific learned boundary response (about 10k parameters; throughputs + rough facet-slope Student-t lobe; smooth = energy split only) and oracle / reference maps.
- **state_io**: Input features (cos_i, side, cos_t, tir) -> decoded throughputs tau_R / tau_T and (rough) Student-t slope lobe parameters (response130.features:130, Net:143, decode_out:175, LearnK.interact:210). Receiver maps are torch tensors keyed '<KIND>:<arm>' (FIX / BOUNCE / MIX / BEAM_A / BEAM_B x B0 / B4 / C1 / C2_s* / C3_s* / C4).
- **training**: WL130 stage T (stage130.py:210-228). Seeds 13001 / 13002, torch 2.8 on the 5080.
- **checkpoints**: Present locally and verified. There is no copy on any server.
- **qualification_scope**: WL130 central SUPPORTED (V13 conditional on time); WL130A central PARTIALLY_SUPPORTED.
- **known_failures**: Rough learned camera side 3.95x; V6 / V8 not supported (also shared with physical arms).
- **conflicts**: Only valid on the D01 room fixtures.
- **effort_risk**: Low. Loading under torch 2.3.1 (69) is untested.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: These are frozen, hash-recorded evidence weights. A framework should load them read-only through the WL130 interface and not retrain.

### DATA-XRI: reconstruction checkpoint store and native replay inputs

- **worklog**: WL118A (provenance WL114 / WL115 / WL116 / WL116A on Denoise_Reconstructor)
- **paths_entry_points**: Manifest experiments/ecro_recon_xri/checkpoints/recon_checkpoints_xri.json (60 entries: sss / lr3 x experimental_mode 18 + 18, research_control_only 6 + 6, research_replay_anchor 6 + 6; arms U, G, T, D, R3C, R3U; fields sha256, size, params, store_relpath, trained_against). Store C:\Projects\restgi_artifacts\ecro_recon_xri\store (ecro_rep114 / 115 / 116): 60 / 60 present, 60 / 60 sha256 match, 93,049,068 bytes (verified). Inputs C:\Projects\restgi_artifacts\ecro_recon_xri\inputs: all 12 present (ecro_lr3_114c_eval/VDEN_F_10202_spp512_h{0,1}.npz, table_VDEN_F_10202.npz, ecro_rep117/native/hist_*.npz, vis_*.npz). The default store <repo>/results/ecro_recon_xri/store is absent, so RESTGI_RECON_STORE must be set.
- **revision**: 349f568e
- **responsibility**: Frozen post-readout reconstructors per scene, bound to the native snapshot.
- **state_io**: Lazy load on the first non-RAW frame through CheckpointStore.require(scene, arm, k, roles) / path(name) / check_params / check_binding (recon_xri.py:103-160). Input: native (LOW, HIGH) plus guides (geometry guides, edir, R1 / R1D fields). Output: reconstructed (LOW', HIGH') CUDA-graph static buffers.
- **training**: Denoise_Reconstructor branch on the RTX 5080. Example U_r0: seed 114900001, 20,000 iterations, 216,214 parameters.
- **checkpoints**: As listed (local only).
- **qualification_scope**: Bound to CAR1 / VDEN_F_10202 (sha256) only.
- **known_failures**: Pre-existing U / G absolute-quality limits; TCK budget failure.
- **conflicts**: Not usable with any other native checkpoint, H2 table, optical frame or BMW27.
- **effort_risk**: Low.
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: These are frozen qualified artefacts outside git. A framework must reference them through the manifest and the env var and never copy them into new paths without hashing.

### ASSETS-SCENES: LR3, BMW27 NoGlass (Smooth), SSS / WL86 room, D01 optical fixtures

- **worklog**: WL114 / WL114C (LR3), WL118K / WL118KS / WL127 (BMW27 NoGlass Smooth), WL86 / WL101 / WL115 (scene86 SSS F0), WL119A / WL128 / WL130A (D01)
- **paths_entry_points**: LR3: C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml (94 MB dir). The local file is CRLF: raw sha256 bd062579...; LF-normalised = 62583fb9..., the protocol hash in apf129.json:21, wl117.json:28 and fd114.json:28. Defaults: rt117_lr3.py:37 (Path.home()/TransGI-Reproduction-data/...; WL117_LR3_XML), eval114a.py:18, qual114a.py:18, common129.SCENES['lr3'] (common129.py:24-31, raw-byte sha check, which fails on the CRLF local copy unless normalised). On 69 the same relative path exists. Also C:\Users\dna10\ReST-GI-Datasets\external\original\bitterli_living_room_3_mitsuba3. BMW27: common129.SCENES['bmw'] = ~/bmw27_scenes/scene_v2_noglass_smooth/scene_bmw27_noglass_smooth.xml (sha dc28384d...). It exists on 69 (~/bmw27_scenes: scene_v2_noglass, scene_v2_noglass_smooth, scene_v2_original, make_bmw27_noglass.py, chk_ng.py) and on vislab70, NOT locally (no C:\Users\dna10\bmw27_scenes). Local XML-only copies are evaluation/118KS/scene_bmw27_noglass_smooth.xml and results/ecro_mis118ks/raw69/... (same dc28384d). results/ecro_bmw118b/scene_v2/meshes holds 140 of 142 files because of case-only name collisions on Windows, so BMW27 cannot be built locally. external/bmw27_official has BMW27_2.blend.zip and extracted. SSS / WL86 room: procedural (ecro86/scene86 + experiments/ecro86/data/mats86.npz, 2,940 B, tracked; common100.materials('sss')). D01 optical: procedural (ecro_d01/common_d01.py, tracer_d01.scene_dict; scene130a.catalogue() at scene130a.py:325-347 defines 16 scenes over SPH / RSPH / SLAB / PRISM / TSPH / RTSPH / TSPH2 and rooms plain / chk / cchk). Prism meshes are generated into results/opt128/meshes.
- **responsibility**: Geometry inputs.
- **state_io**: XML paths -> Mitsuba scene (load_file for LR3 / BMW27; load_dict for scene86 / D01). Per-scene patch tables (LR3 geometry.npz; scene86.Geom; common_d01 patch layout). No learned state.
- **geometry_needs**: LR3 shape order defines patch ids (optimize=False on >= 3.7). BMW27 B1-Q N = 19,882; LR3 N = 8,051; SSS F0 N = 1,270; D01 floor 12x12, walls 12x8, sphere 8x4.
- **runtime_deps**: LR3 needs Mitsuba >= 3.6.4 locally (3.5.1 hangs). BMW27 needs a case-sensitive Linux filesystem (69 / 70).
- **checkpoints**: n/a
- **known_failures**: Local BMW27 mesh case collisions. LR3 CRLF hash mismatch with raw-byte checks.
- **conflicts**: BMW27 forces Linux placement while XRI forces the local 5080 / Windows: no single machine currently hosts both.
- **effort_risk**: Medium (placement).
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: A framework scene registry should resolve paths through env vars and verify LF-normalised hashes. It must record that BMW27 cannot be built on the local host.

### ENTRY-LIVE: rest_ecro_live packaged viewer (pip-installable WL100 ECRO + WL101 runtime)

- **worklog**: WL110A (docs/worklogs/110A_WORKLOG_ECRO_LIVE_PORTABLE_MACOS_BACKEND.md)
- **paths_entry_points**: experiments/ecro_live110a/pyproject.toml: project rest-ecro-live 0.1.0, console script rest-ecro-live = rest_ecro_live.app:main; pins mitsuba==3.8.0, drjit==1.3.1, torch==2.3.1, numpy<2, Python >=3.10,<3.13. Modules: rest_ecro_live/backend.py (Backend:23, configure(backend, generator_device, mi_dir, freeze):46), runtime.py (find_root, authenticate, add_import_paths), selfcheck.py, runtime_manifest.json.
- **revision**: ca856cdb
- **responsibility**: The only existing installable package and CLI in the ECRO line. Runs the frozen WL100 checkpoint each frame with a cuda or llvm backend.
- **state_io**: Reads results/ecro_material100/{configs.json, sss/model.pt, near/model.pt}.
- **runtime_deps**: Pinned to the 69 stack (3.8.0 / 1.3.1 / torch 2.3.1). Not the local XRI stack.
- **checkpoints**: results/ecro_material100/sss/model.pt (2d9cb580...), near/model.pt (b3550787...), present locally.
- **qualification_scope**: WL110 cuda on 69 (30 FPS at 512²); llvm on Linux vs CUDA.
- **known_failures**: Dr.Jit 1.3.1 kernel replay corrupts relation state on LLVM (replay off).
- **conflicts**: Version pins conflict with XRI (3.9.1 / torch 2.8 / triton-windows) and with H2 / optical legacy.
- **effort_risk**: High if used as the host (pins).
- **disposition**: PRESERVE_AS_NATIVE_BASELINE
- **disposition_reason**: It is a template for packaging (pyproject, runtime authentication, backend configure), not a host: its pins exclude XRI and the legacy lineages.

### ENTRY-PIPELINE: renderer-adapter protocol (pipe_r117.Pipeline + rtlr3_r117 / rtsss_r117 Runtime + rt117_lr3 lifecycle ops)

- **worklog**: WL117 (Denoising-track amendment), WL118A
- **paths_entry_points**: experiments/ecro_rep117/pipe_r117.py: Pipeline(renderer, scene):37-38; set_mode(mode, k):67; set_renderer:61; release:71; guides(cam, mode):79; render(cam, spp, sd) -> (low, high):95; reconstruct:110. experiments/ecro_rep117/rtlr3_r117.py: Runtime(res=(640, 360), timings=None):113; update(kind in {'source', 'full'}):137 (bumps transport_rev); sensor(cam):169; frame(cam, spp, sd, frozen=True, sens=None):214 -> 9-channel tensor; guides(cam, xnames, corrupt, frozen, impl):235; revision (geometry_rev, transport_rev). experiments/ecro_rep117/rtsss_r117.py: Runtime(arm='CAR1', compile=True):335; set_state(geom, light_cfg):343; set_light:351; revision:358; frame:361; guides:364. experiments/ecro_rt117/rt117_lr3.py: LR3(ckpt, mode in {B1, B2, B3}, graph, res, xml, data, gen_opts, timings):46; relation_full:151; source:162; frame(Bd, spp, seed):225; init_state(use_npz_relation=True):259; op_static / op_source_update / op_full_recompute(spp, seed):282 / 285 / 294.
- **revision**: ecro_rep117 39e71ef9; ecro_rt117 0712686d
- **responsibility**: The only existing cross-lineage execution protocol: transport state ownership plus revisions plus a frame / guide API, consumed by reconstruction.
- **state_io**: frame -> torch (9, H, W) = E1 | E2 | HIGH. Dependency-keyed cache on the exact camera record and revisions.
- **runtime_deps**: ENV-NEW (3.9.1 local).
- **checkpoints**: CAR1 / VDEN F_10202.
- **qualification_scope**: WL117 + WL118A on the local 5080.
- **known_failures**: Main's own lifecycle ops (rt117_lr3 op_*, direct apply_graph), SSS State.set_light and LR3 scene-emitter edits bypass the revisions (unsupported).
- **conflicts**: Its frame semantics (E1 / E2 / HIGH of pt86 rules, NEE only, no emission at hits) differ from the WL128 / WL130A frame = N + OPT (+ camera excursion, EMITVIS). H2 enters only as a HIGH-table contribution on WL86 / SSS cohorts.
- **effort_risk**: Medium: H2 and optical components would need adapters exposing the same frame / revision contract.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: WL132 can extend this existing protocol rather than create a disconnected renderer. It already owns revisions and RAW-equivalence regression (xri_validation.json).

### TEST-INFRA: historical regression suites (standalone scripts, no pytest)

- **worklog**: WL86, WL117, WL118A, WL128, WL130, WL130A, WL131
- **paths_entry_points**: There is no pytest: no conftest.py, pytest.ini or pytest dist-info in .venv-cu128 / rest_rt117_venv / rest_x99_venv; the only pyproject is ecro_live110a. 81 test*.py scripts at experiments/*/ depth 2. Each takes an OUT json, applies tolerances frozen in its protocol and writes per-check value / tolerance / pass. Relevant: ecro86/tests86.py <root> (V1-V8); ecro_rt117/test117_lr3.py OUT_JSON [--ckpt] [--ref-eval DIR] [--spp-hq N] (T1-T8; T3 / T8 known reference failures); ecro_rt117/test117_compile.py; ecro_rep117/test_r117.py --scene sss|lr3 (native + integrated execution); ecro_opt128/tests128.py [out.json]; ecro_mch130/tests130.py [out.json] (trains a small net if none is given; linearity <= 1e-12); ecro_mch130/opaque130.py regression (H2 behind WL130); ecro_cam130a/tests130a.py [out.json] [quick]; XRI protocol/xri_validation.json runs id_before, n1, n2, t1_lr3, t2_sss, n6, f_* via validation/v_identity_xri.py, v_rawonly_xri.py, v_rawqc_xri.py, v_replay_xri.py, v_focused_xri.py and analyze_xri.py, launched on the Main host by main/job_xri.cmd through launch.ps1 with deployment trees A / C / D under C:\Projects\recon_xri; ecro_gr131/auth126_131.py and auth126d_131.py (cross-stack H2 authentication on 69). Chains call tests as steps (run130a.sh step tests; stage130.py A runs tests130 in-process and opaque130 as a subprocess).
- **revision**: see the individual dirs
- **responsibility**: Regression evidence for the native, H2, optical and reconstruction contracts.
- **state_io**: JSON reports under results/<batch>/...
- **runtime_deps**: Each suite runs in its own lineage env (ENV-LEGACY for 86 / 128 / 130 / 130A / opaque130; ENV-NEW for test117 / test_r117 / XRI; 69 for auth126*).
- **checkpoints**: n/a
- **qualification_scope**: Per batch.
- **known_failures**: test117_lr3 T3 / T8; WL126D spmm nondeterminism limits bitwise checks.
- **conflicts**: Suites assume their own sys.path setup and process-global settings (memory fraction, determinism), so they are not safe to run in one interpreter.
- **effort_risk**: Low-medium: a WL132 runner can call them as subprocesses per env.
- **disposition**: INTEGRATE_WITH_ADAPTER
- **disposition_reason**: A framework regression gate should invoke the existing frozen scripts unchanged, one subprocess per env, and collect their JSON. Re-implementing them would re-open their qualification.

### PLACEMENT-69 / PLACEMENT-70 / PLACEMENT-LOCAL machine matrix

- **worklog**: memory notes labserver69 / vislab70-server / local-pc-environment / machine-placement; WL131, WL127A
- **paths_entry_points**: LabServer69: RTX 3090 24 GB, driver 550.54.15, CentOS 8, Py 3.10.21 venv (torch 2.3.1+cu121, triton 2.3.1, mitsuba 3.5.1 site-packages) + ~/rest_dyn101/external/mi_3.8.0. BMW27 / LR3 scenes present. Shared with TransGI (5,964 MiB in use at audit time). vislab70: 3090 + 3080 Ti (sharing rule), glibc 2.17; 3.8 only in the run70.sh container; ~/rest_mis127 copy. Local: RTX 5080 16 GB, driver 610.88, Windows 11, the owner's personal PC; 234 GB free on C: of 1.9 TB, results/ = 455 GB.
- **responsibility**: Execution placement constraints.
- **state_io**: Data relay between machines goes through the PC only (no ssh 69 <-> 70; about 10 MB/s). Deploy with `git -c core.autocrlf=false -c core.eol=lf archive` (CRLF breaks hashes / .sh). 69 frozen repos are symlink trees, so copy the layout as is.
- **runtime_deps**: See the individual entries above.
- **checkpoints**: H2, optical, XRI and native SSS / LR3 checkpoints are local. Partial H2 copies are on 69. BMW27 scenes are only on 69 / 70.
- **qualification_scope**: WL126D, WL128 / 130 / 130A and XRI were qualified only on the local 5080. WL129 / 129A / 131 and the BMW27 lines ran on 69 / 70.
- **known_failures**: 69 cannot run Mitsuba 3.9.1 (driver). Local cannot build BMW27 or load LR3 on 3.5.1. Placement rules from memory: the owner decides placement; no parallel execution across machines; long runs are not to stay on the 5080.
- **conflicts**: No machine currently hosts all four lineages qualified: XRI = local only, BMW27 = Linux only.
- **effort_risk**: High (organisational).
- **disposition**: UNRESOLVED
- **disposition_reason**: This needs an owner placement decision. Every option requires either re-qualifying XRI off-host or ruling BMW27 out of the local integration.

#### Interface facts

1. One process, one Mitsuba. All lineages import the module name `mitsuba` (and `drjit`). A process gets 3.5.1 / 0.4.6 from the venv site-packages, or 3.9.1 / 1.5.0 (local) or 3.8.0 / 1.3.1 (69) when env117 / rt101 prepends a --target dir (env117.py:25-31, rt101.py:27-32).
- The stack is fixed by the first import. backend124.py:13 hard-sets RT117_REP_STACK='orig' before `import rt117_rep`. A framework must import env117 first, as env131 does, or H2 silently selects 3.5.1.
- rt101 asserts mi.__version__ == DYN101_MI_VERSION (default '3.9.1'), so 69 needs DYN101_MI_VERSION=3.8.0.

2. Which lineage runs where:
- XRI: only 3.9.1 + triton (rest_rt117_venv).
- Native LR3, locally: only >= 3.6.4.
- H2: 3.5.1 (frozen) or 3.8.0 via env131 (measured), never tested on 3.9.1.
- Optical Mitsuba references (tracer_d01, mitsuba_check128): 3.5.1 only, unported. The torch-only optical modules (optics128, response130, compose130, couple130, camopt130a) are stack-agnostic float64 torch.
- Single-process feasibility today: native ECRO (SSS / WL86 / LR3) + XRI + torch-side optical on 3.9.1 is plausible. H2 needs an env131-style shim plus requalification on 3.9.1. Optical Mitsuba references need a port or an isolated 3.5.1 subprocess (WL130's stage130.py:107-118 already runs the H2 regression opaque130.py as a subprocess).

3. Process-global side effects to arbitrate in one interpreter:
- backend125.configure (ecro_ibft125/backend125.py:46-49): asserts '5080', sets matmul precision 'highest', TF32 off. gen117.py:31 asserts TF32 off.
- geom121.py:34 sets use_deterministic_algorithms(True, warn_only=True); optics128.py:28 resets it to False.
- set_per_process_memory_fraction: common128.py:12 at import (default 0.85, OPT128_GPU_MEM_FRACTION / MCH130_GPU_MEM_FRACTION), opaque130.py:30 (0.4), learn126d.py:921 (0.3 in dev), render126d.py:98 (control file).
- tracer_d01.py:41 sets JitFlag.LoopRecord from D01_LOOP_RECORD; it must be 0 on the local 5080 with 3.5.1. Dr.Jit 1.5 keeps LoopRecord only as a deprecated alias of SymbolicLoops (= 32).
- env117 / rt101 monkeypatch dr.eq / dr.neq / mi.load_dict(optimize=False). env131 replaces backend125.configure, pt100.Ctx.sss_walk and workload126d.Cohort.geometry_digest.
- The rest_rt117_venv sitecustomize wraps os._exit with TerminateProcess when Dr.Jit >= 1.
- No module basename collisions were found among the top-level .py files of the 36 directories in the four import closures.

4. Data flow and shapes:
- XRI / renderer: frame(cam, spp, sd) -> torch (9, H, W) = E1 [0:3], E2 [3:6], HIGH [6:9]. Pipeline.render returns (LOW = E1 + E2, HIGH), each (3, H, W). The camera record is {origin, target, up, fov_deg}; sd = seed*1000003; revisions are (geometry_rev, transport_rev).
- Native ECRO: source s[N, 64(, 3)] -> table B[N*64, 3]. NB = 64 = 4 cos-uniform rings x 16 azimuth sectors in the patch-local front hemisphere; KAPPA 8; PSRC 16; pt86 event convention e1 / e2 / h (D = 6).
- H2 (WL126D): Sender alpha[B, n_is, n_ia, 3] (functional 7x7 spatial x 3x3 within-bin hat moments, or scalar native s) -> b[B, n_os, n_oa, 3] (local441 outgoing state) -> Group.couple + Group.project (CUDA sparse CSR, nondeterministic at about 5e-7) -> Receiver -> 21 functionals T. It is on the WL86 1,270-patch world grid.
- Optical (WL130): K.interact(d, n_out, inside, gen) -> (w_r, wt_r, w_t, wt_t, tir) as flux throughputs (no eta^2). The D01 room is in metres, y up, 25 cm patches, same NB = 64.
- The geometries are disjoint: WL86 room / SSS F0 N = 1,270; LR3 N = 8,051; BMW27 B1-Q N = 19,882; D01 room. No checkpoint transfers across them.

5. Environment variables that already act as config:
- Mitsuba selection: RT117_MI_DIR, RT117_MI_SYSTEM, RT117_FREEZE, DYN101_MI_DIR, DYN101_MI_VERSION, RT117_REP_STACK, FREEZE.
- Asset roots and scenes: IBFT125_ASSETS, FSR124_ASSETS, WL117_LR3_XML, WL117_LR3_DATA, REP115_LR3_XML.
- XRI stores and outputs: RESTGI_RECON_STORE, REP114_OUT, REP115_OUT, REP116_OUT, REP117_OUT, XRI_OUT.
- Optical: D01_LOOP_RECORD, D01_VARIANT, WL121_CPU, OPT128_* / MCH130_* / CAM130A_* (DEV, PROTOCOL, DEVTAG, GPU_MEM_FRACTION).
- WL131: GR131_ADDRESSING.
- There is no shared config dataclass or CLI across the ecro_* packages. The only ones are carrier129.A1Config (WL129-local), the rest_ecro_live CLI (pinned 3.8.0 / torch 2.3.1) and the XRI public API (recon_xri.open_renderer / ReconPipeline).

6. Hash anchors verified on 2026-12-14:
- Native checkpoints: CAR1 816f5c5d; CAR2 9f5d35da; VDEN F_10202 3efd1573; ecro_s8601 9d332cd6; ecro_s8602 4d993121; OB1 52683ca8; B1 82d6ea8d; WL100 sss 2d9cb580; WL100 near b3550787.
- WL130 C2: a738031d / d01fa73d / b8076e21 / bcbca36b.
- WL126D: 46 / 46 run_identity inputs match.
- XRI: 60 / 60 store checkpoints match, 12 / 12 inputs present.
- Scenes: LR3 LF sha 62583fb9 (the local file is CRLF, raw bd062579); BMW27 Smooth NoGlass XML dc28384d.
- Code: incident126c.py 55fb511f (committed 3c95f881).

7. Python 3.11.9 runs on all local venvs, Python 3.10.21 on 69 / 70. torch 2.8.0+cu128 is used locally; torch 2.3.1+cu121 on 69 (WL126D checkpoints load and reproduce there per WL131 auth; WL130 / XRI checkpoints are untested under 2.3.1). Triton: Windows 3.4.0.post21 (rest_rt117_venv only), Linux 2.3.1 (69).


#### Open questions (audit)

- Which Mitsuba / Dr.Jit stack hosts the WL132 framework? 3.9.1 / 1.5 is local-only, 3.8.0 / 1.3.1 runs on 69 / 70 (container on 70), and 3.5.1 / 0.4.6 is the historical bitwise stack. Each choice relabels some historical numbers as cross-stack reproductions.
- Placement is an owner decision. XRI is qualified only on the local 5080 (Windows, triton-windows, driver 610.88). BMW27 can be built only on Linux (local meshes 140 / 142 because of case-only name collisions; ~/bmw27_scenes exists only on 69 / 70). No single machine currently hosts all lineages qualified.
- The H2 port is measured on Mitsuba 3.8.0 / torch 2.3.1 (WL131 Stage A, results only on 69 at ~/rest_gr131/results/auth/). It is unmeasured on Mitsuba 3.9.1 / Dr.Jit 1.5 / torch 2.8, the stack XRI needs.
- The optical Mitsuba reference path (tracer_d01, mitsuba_check128, walk130a / camopt130a Dr.Jit parts) has never run on Dr.Jit 1.x. Open items: dr.eq(em, None) at tracer_d01.py:375, PCG32 seeding, the load_dict merge, and the LoopRecord deprecated alias. Should it be ported and requalified, or kept as an isolated 3.5.1 subprocess?
- Is the WL126D upstream data on 69 complete? Only dft126 / b / c / d and ecro_material100 were seen under ~/rest_gr131/repo/results. Whether results/ecro_fd114 (44 GB), ecro_sr115 (25 GB), fs125b (4.5 GB), ibft125 (3.1 GB learn_data) and ecro86 models are present on 69 was not checked.
- Do the WL130 C2 / WL128 C3 networks and the XRI reconstructors load and reproduce under torch 2.3.1 (69)? Only WL126D has cross-torch evidence.
- WL131 (another session) is still running and has amended envb1_131 / lifecycle131 (Amendment 1, 8a7c89e6). Should WL132 copy the env131 pattern into its own frozen module, or wait for WL131 close-out before referencing ecro_gr131?
- How should WL132 arbitrate process-global torch settings in one interpreter (memory fractions 0.85 / 0.4 / 0.3 set at import, deterministic-algorithm toggling, TF32 off)?
- What frame-semantics contract should a unified renderer use? XRI / native frames are pt86 E1 / E2 / HIGH (no emission at hits, NEE only). The WL128 / WL130A frame is N + OPT + camera excursion + EMITVIS. H2 contributes only cohort HIGH-table components on the WL86 / SSS grids.
- No learned native ECRO checkpoint exists for BMW27 (WL118B / WL118C / WL118D / WL127 / WL127A). What would a BMW27 native arm in WL132 be: physical oracle only, or new training (a new batch decision)?
- The default XRI store <repo>/results/ecro_recon_xri/store is absent locally (the store is at C:\Projects\restgi_artifacts\ecro_recon_xri\store). Should the framework pin RESTGI_RECON_STORE / REP11x_OUT itself?
- Local raw-byte scene hash checks fail on the CRLF LR3 XML (common129.SCENE_SHA expects the LF hash 62583fb9). Should the framework standardise on LF-normalised hashes?
- Should regression gates call the frozen per-lineage test scripts as subprocesses (each in its own env) or through a new pytest layer? No pytest is installed in any local venv, and a new layer must not re-open the frozen tolerances.
- Local disk is 88 % full (234 GB free; results/ = 455 GB; mch130 69 GB, opt128 54 GB, fd114 44 GB). Is there budget for new WL132 evidence locally?


## Critic: corrections, conflicts, missing items, architecture sketch, blockers

WL132 Stage A integration inventory: completeness and conflict critique (read-only, HEAD e6ede631, 2026-12-14)

I checked the load-bearing claims against the code. A file:line is cited only where I confirmed it.

## Repo-level facts confirmed
- There is no WL132 plan, protocol or experiment directory in the repo. Nothing matches 132 in docs/plans or experiments/.
- The WL131 worklog is not in docs/worklogs yet (the batch is still running).
- Any "witness D" or other witness definitions from the brief therefore cannot be checked against repo text.

---

## (1) Factual errors and unverified claims

### Errors, with corrections

**E1. WL126D checkpoint count (environment audit).**
- The audit says "37 files, ~6.6 MB".
- Actual: `results/dft126d/stageC1/checkpoints` holds **44 `.pt` files**: 36 sender files (E2P 11, FLOOR 4, N5 9, N7 4, SYNL 4, SYN 4) and 8 `receiver_*`.
- This matches the H2 audit's "44 checkpoints of 46 run_identity inputs".
- `SS_r16`, `FF_r16`, `FF_r256`, `FS` and `SF` exist only for E2P and N5, with seed 1268101 only. N7 has no rank arms.

**E2. Location of the Mitsuba version assert (XRI audit).**
- The audit places it at `rt117_rep.py:32`. That line is actually `import model86`.
- The assert is at `experiments/ecro_dyn101/rt101.py:32`: `mi.__version__ == DYN101_MI_VERSION (default '3.9.1')`.
- It is reached through `rt117_rep.py:19`, which runs `import rt101` only when `RT117_REP_STACK` is `'new'` (the default).
- `experiments/ecro_fsr124/backend124.py:13` forces `'orig'`. If backend124 is imported before rt117_rep, rt117_rep silently uses the Mitsuba 3.5.1 path. Both audits mention this.

**E3. int16 patch-id assert (geometry audit).**
- It is at `mesh102.py:166`, not L177.
- In carrier129 it is at `carrier129.py:109`.

**E4. Native base for the H2 E2 cohort is a SUM checkpoint (H2 audit, C15, not flagged).**
- `data125a.load_glossy` (data125a.py:28-30) loads `results/ecro86/results/models/ecro_s860{1,2}.pt`. These are the WL86 SUM-objective checkpoints, not OWN.
- WL92A measured component compensation in these checkpoints: single −0.09..−0.10, global +0.11..+0.13.
- Consequence: in the WL126D E2 decomposition B = REST + COH + TAIL, COH (single flight) is replaced by a learned H2 term while TAIL (Q/P global) still comes from a model whose global head partly compensates single-flight errors. "Event ownership stays native" is true in code but not physically separated for E2.
- SSS N5/N7 use CAR, and LR3 VDEN F is OWN-separated. Neither has this problem.

**E5. `render128.py` ownership docstring is wrong for BOUNCE family R.**
- The docstring (render128.py:19-20) says "native N contains no light-side delta family, so OPT adds a disjoint set of paths". The camera-side audit's suspected double count A is confirmed in code.
- Path of interest: light → room y → smooth dielectric exterior reflection → x → camera.
- `tracer_d01.render_b` (tracer_d01.py:372-389) handles the dielectric vertex as Delta. It does no NEE there, keeps a sampled reflection (`bs.wo.z > 1e-6`), and then does NEE at room vertex y with an opaque shadow ray. So this path is in N_room at event ≥ 3.
- The BOUNCE maps also contain it: `compose_atoms` emits family 0 = exterior R (compose130.py:114-117).
- Suspected double count B (rough FIX family R) is also confirmed. A rough dielectric is not Delta, so `act = active & ~is_delta` performs NEE at the rough vertex (event 2, LOW). That contradicts INTERNAL_OPTICAL_TRANSPORT_CONTRACT §6.
- The flux shares (5.8-9.1 % and 7.3 %) were **not** re-measured here.

**E6. H2 source/chart portability is understated (H2 audit, C3/C5).**
- The audit says an "addressing adapter" is needed off the WL86 grid. On LR3/B0/B1 it is a semantic gap, not plumbing.
- `pt114a.Ctx.patch_point(pid, a, b)` (pt114a.py:171-183) treats (a, b) as piece-CDF and `square_to_uniform_triangle` **sample coordinates**, not a geometric chart.
- So the 7×7 spatial hats of alpha and the 3×3 spatial hats of local441 would be discontinuous and meaningless on mesh patches.
- `subcoord` exists only in `tracer115.Ctx115` (L67). It is absent from pt114a and from the B1 contexts.
- A geometric (u, v) chart per mesh patch (for example a tangent-frame box projection) is a new carrier feature and an architecture decision.

### Confirmed claims
- `backend125.configure` asserts "5080" (backend125.py:47).
- env117 prefers `~/rest_dyn101/external/mi_3.8.0`, then `external/mi39_dyn101` (env117.py:18-23).
- `gen117.py:31` asserts TF32 is off.
- `LearnK` checks only the rough/smooth class, with no ior/alpha check (response130.py:199).
- `compose_atoms(..., entry)` never uses `entry` (compose130.py:109).
- `camopt130a.irradiance` sums families 0..NFAM-1 (camopt130a.py:65-68).
- `render126d.Coupling` P1 is normalised per receiver bin: `vals_1 = wr / bmass[bn]` (~L180).
- `h2sub131` asserts exactly 512 rays per receiver (h2sub131.py:47).
- `chain70a.sh` exits 4 when GPU memory is below 20,000 MiB (L22-24).
- `opaque130` sets a 0.4 memory fraction (L30). `common128` sets 0.85 (L12).
- `model86.apply`:
  - The global term uses the source projection `u = c·s`, not the single-flight output.
  - The once-scattered Bq is never emitted.
  - Output = a·(c·E1 + P·Σ area·Q·u) (model86.py:109-124).
- WL130A frame formula (eval130a.py:48-60): B2 / B3 / B4 = N_room + OPT + EMIT + CAM; B1 = N_room + N_obj + OPT.
- `results/ecro_recon_xri` is absent, so `RESTGI_RECON_STORE` must be set. `restgi_artifacts/.../store` exists.
- `results/ecro_own92a/results/models` contains only `*.json`, so the WL92A `.pt` files are not local.
- Present locally (existence and size checked, not re-hashed): F_10202 (5,182,326 B), CAR1 (3,315,641 B), C2 SMOOTH/ROUGH ×2, ecro_s860{1,2}, WL100 near and sss.

### Not verified in this pass (treat as audit-reported)
- Every sha256 I did not recompute.
- The OPT family flux shares.
- WL131 primaryA1 results (they are on LabServer69 only).
- Retention and hashes of the WL127A checkpoints/datasets and the WL118C/D runs on LabServer69.
- Which WL126D upstream stores exist on LabServer69 (fd114, sr115, fs125b, ibft125).
- Loadability of WL130 C2 and XRI checkpoints under torch 2.3.1.

---

## (2) Cross-candidate conflicts

### a. Spatial carriers and grids are disjoint. No checkpoint transfers between them.

| Carrier | Used by |
|---|---|
| WL86 analytic grid, N=1,270 (scene86/pt86; WL115 F0 via Ctx115) | all H2 checkpoints, WL100/WL101, the SSS CAR1 native snapshot, XRI SSS |
| LR3 B0 world grid (mesh102/pt114a), N=8,051 | VDEN F_10202, XRI LR3 |
| BMW27, N=19,882 / 19,951 / 20,911 | 19,882 = smooth NoGlass B0 (= B1/B1-Q T0 ids); 19,951 = WL127 fixture with panels; 20,911 = original with glass. Not interchangeable. |
| D01 room (common_d01, 25 cm, analytic) | all optical evidence (WL128/130/130A) |
| ports128 per-domain partitions | optical domains |

- B1-Q/QP differ from B0 on 0.12-0.84 % of relation records at T0. Native checkpoints under B1-Q are a labelled relation mismatch unless they are retrained.
- **No existing scene contains both a learned H2 cohort and an optical domain.** The WL86 room and the D01 room are different rooms.
- `tracer_d01` provides `state_rays` / `source` / `build_table` on D01, but there is no learned native ECRO or H2 checkpoint for D01.

### b. Mitsuba stacks: one per process

| Stack | Required by |
|---|---|
| 3.5.1 / 0.4.6 | historical bitwise reference for H2, optical references (`tracer_d01`, `mitsuba_check128`) and scene86 'orig' |
| ≥ 3.6.4 | LR3 locally (3.5.1 hangs loading it); the LR3 datasets were made on 3.6.4 |
| 3.8.0 / 1.3.1 | LabServer69 / vislab70. The H2 port is measured there via env131. |
| 3.9.1 / 1.5.0 + triton-windows | XRI only, on the 5080 |

- H2 has never been run on 3.9.1.
- The optical Mitsuba references have never been run on Dr.Jit 1.x. Specific risks: `dr.eq(em, None)` at tracer_d01.py:375, LoopRecord now a deprecated alias, PCG32 seeding changes.

### c. Units and measures
- Native E1 is absolute: Σ w·L with Σw ≈ π.
- `render126d.Coupling` normalises per receiver bin (a weighted mean). The WL131 R4 absolute mixture weights become a ratio estimator there.
- Native s and H2 alpha are incident **irradiance** by bin, or hat moments of it.
- B, local441 b and P4L e are **radiance**. e is a radiance-valued dual, not expansion coefficients.
- Optical `K.interact` returns colourless **flux** throughputs with no η² (importance transport). RGB is carried only by atom flux, Beer attenuation and albedo.
- OPT maps are flux per 0.78125 cm bin, converted to irradiance. RoomState is Lambert radiance per 3.125 cm cell.
- Every bridge needs an explicit measure conversion, for example a radiance query → atoms via flux = L·π·A/n (`bounce_atoms`).

### d. Angular coordinates and front tests
- Native and WL126D banks use absolute (z = cos, φ01) per bin.
- ports128 uses bin-local (zz, pp).
- The local441 ring 0 accepts z < 0 (sphere extension), but the source encoder clamps z to [0, 1].
- The pt86/WL86 front test uses the shading frame. The pt114a/B1 front test uses the geometric normal plus KBACK = −1.
- Sender/receiver naming is inverted between WL129/129A (origin = sender) and WL131/H2 (origin = receiver).

### e. Event ownership and double counting
- **Native frame:** LOW = camera events 1-2, explicit NEE. HIGH = throughput × B at vertex 2, covering camera events 3..6 (D6) or 3..96 (full depth). There is no EMIT term.
  - The brief's wording "Single Flight (LOW)" is wrong. Single Flight (f2, camera event 3) and Global are **both** inside HIGH.
- **H2 (WL126D):** replaces only cohort single flight, i.e. camera event 3 at 16 Lambert receivers. The TAIL is still the native Q/P term driven by native scalar s.
  - The H2 output never feeds the tail, so there is no double count, but also no propagation.
  - For E2 the tail comes from a SUM checkpoint (see E4).
- **Optical:**
  - OPT1 FIX family R is R0 event 2 (LOW), but WL130A `separated()` labels all of OPT and CAM as "optical_HIGH".
  - BOUNCE family R and rough FIX family R overlap native paths (E5).
  - If native ECRO is ever trained on a scene with glass, the pt114a probe targets follow the same rules. The BOUNCE-R overlap would then move into the **learned HIGH table**.
  - Relation rays that hit glass would address a glass patch as an opaque glossy surface. That patch's outgoing B would carry the reflection-continued part only.
  - **No ownership rule exists for native relation rays or source shadow rays that meet an optical domain.**
- **EMIT:** native frames have none. The WL130A EMIT is exact. CAM smooth delta-chain→emitter counts as EMITVIS under the `tracer_d01` rule but as GI in WL130A. These must be partitioned explicitly.
- **Residual masking:** missing families make Q − frame positive by 0.3-7.7 %. That positive residual can hide the overlaps. WL130A V10 cannot detect them.

### f. Terminal receiver vs composable needs
- The WL126D Receiver outputs 21 functionals. Only the 4 diffuse probes reach rendering, through `rows_from_T`.
- It produces no outgoing state, so it cannot chain into:
  - a second flight;
  - the native tail;
  - an optical domain (`bounce_atoms` needs an L(x, −w) lookup).
- For Lambert receivers the learned part adds nothing over the analytic readout albedo/π ∫φ e cos dω.
- The optical exit atoms go only to the analytic D01 sink. No path leads into H2 receivers (Group.project needs y at precomputed bank hits) or into native s.

### g. Reconstruction guides are native-scalar lookups
- R1 and R1D are lookups into the native (patch, sub-cell, bin) table at the primary vertex.
- The SSS material guide is the native `ALBF[PMATU[pid]]` table. The LR3 material guide is the generic `eval_diffuse_reflectance`.
- Every U/G/T/D checkpoint is sha-bound to CAR1 or VDEN_F_10202 (`check_binding`, recon_xri.py:144). `ADAPTERS` is hard-coded to `rtsss_r117` and `rtlr3_r117` (recon_xri.py:59).
- Under any H2 or optical frame only **RAW** is valid.
- The XRI frame contract [E1, E2, HIGH] has no slot for EMIT, CAM (domain-first) or OPT. Assigning them is an ownership decision.

### h. Two camera samplers
- N_room and XRI use the Mitsuba sensor with OptiX float32 first hit.
- EMIT, OPT and CAM use the torch analytic pinhole with `first_hit_ml`.
- First-hit ownership is consistent only in expectation, and silhouettes are estimated independently.

### i. Process-global state
- GPU memory fractions differ: 0.85 (common128 import), 0.4 (opaque130), 0.3 (learn126d dev), plus the render126d control file.
- `geom121` turns `use_deterministic_algorithms` on and `optics128` turns it off.
- TF32 is asserted off (gen117) and configured off (backend125).
- Monkeypatches: env117/rt101 (dr.eq, load_dict), env131 (configure, sss_walk, geometry_digest), scene130a (`activate()` patches geom121/couple130/scene128/render128/tracer_d01), render128 (patches `TD.scene_dict`).

### j. Hashes and labels
- Historical manifests record CRLF-copy hashes while git holds LF blobs. The local LR3 XML is CRLF (bd062579) against the LF hash 62583fb9, so `common129`'s raw-byte check fails locally.
- Arm names collide between WL128 and WL130: B4, C2, C4.

---

## (3) Missing candidates and missing information for the freeze

### Missing candidates
- **The native SSS CAR lineage (WL112-WL115: tracer115 / candidate115 / model115 CAR-16, `pc` readout, F0 fixture) as its own entry.** Both H2 rendering (`NativeSSS`, the `pc_rep` 16-subcell table) and XRI SSS depend on it. Its SSS excursion counts as one event, which differs from `tracer_d01` R0 counting.
- **The ecro_dielectric ECRO-dielectric lineage, WL119B-WL123A** (relationship-centric WL121, CL122 STOP, SI123 STOP_OUTPUT_DOMINANT, OI123A partial). Only geom121 was touched. These should be listed as preserved/rejected, so the freeze records why dielectric transport is owned by the WL128/130 interface and not by native ECRO.
- **The `tracer_d01` native-ECRO table builder on D01** (`state_rays:424`, `source:397`, `build_table:446`). This is the only existing native-relation implementation on the optical room. It is a candidate physical/oracle native arm for a unified D01 scene.
- **A unified witness scene.** None exists (see 2a). A scene choice (D01 room plus WL86-style cohort, or the WL86 room plus an optical Domain) plus its training data is a prerequisite.
- **A common emitter model.** H2 alpha supports point/spot lights only. D01 uses sphere emitters, LR3 uses an area light, WL127 uses panels. No source encoder covers all three.

### Missing information the protocol must fix
1. Host and stack. This needs an owner placement decision:
   - XRI is qualified only on the 5080 with 3.9.1;
   - BMW27 can be built only on Linux (local meshes are 140/142 because of case collisions);
   - LR3 cannot be loaded on 3.5.1 locally.
2. Event convention, R0 or R1, and the LOW/HIGH/EMIT assignment of OPT1-R, CAM-R→NEE and CAM-smooth-emit.
3. One owner each for BOUNCE-R and rough FIX-R, plus a tagged reference that can verify the choice. Candidate: merge the `qd_camera` excursion tags with the `tracer_d01.camera` ev0 / family counters.
4. A relation-ray and shadow-ray ownership rule at optical boundaries, for native relations and for the source s.
5. Parity anchors and tolerances per scene. Same-machine B1 vs integrated on F_10202 with the WL117 tolerances (tables ≤ 1.3e-7, frames ≤ 1e-7), or the stored 3090 artifacts within T3/T8. LR3 relation: stored npz or recomputed (0.029 % rays differ across GPUs).
6. Q vs QP addressing, and a disposition for the WL131 R3/R4/lifecycle. Both must wait for the WL131 close-out.
7. Weight semantics at the coupling boundary: the bank carries absolute native measure and the consumer normalises.
8. Whether the WL126D receiver is replaced by an analytic Lambert readout.
9. Whether any H2 or native training on LR3, D01 or BMW27 is in scope. Any such training is a new decision.
10. Disk budget: about 234 GB free locally; results/ is 455 GB.

---

## (4) Minimal-adapter integration architecture

Labels: [E] existing function used unchanged, [A] new adapter that cannot be avoided, [X] missing component that needs a design decision.

```
0  Bootstrap         [A] wl132_env: env131-pattern copy (not imported from the live ecro_gr131) that
                     - pins RT117_MI_DIR / DYN101_MI_VERSION per host;
                     - imports env117 first (scene86_load_dict_shim, dr.eq/neq shims);
                     - replaces backend125.configure with a version that records the device
                       (TF32 off, 'highest' precision kept);
                     - sets the torch globals after all imports;
                     - sets D01_LOOP_RECORD.
                     Legacy-stack pieces (tracer_d01 / mitsuba_check128 references) run as
                     subprocesses, as stage130.py:107-118 already does for opaque130.

1  Scene/geometry    [A] SceneSpec registry (paths via env, LF-normalised hashes).
                     Carriers: [E] scene86.Geom + pt86.Ctx / tracer115.Ctx115 (WL86 grid, has subcoord);
                               [E] mesh102.MeshGeom + pt114a.Ctx (B0, LR3 parity);
                               [E] carrier129.B1 + ctx129.Ctx129 + b1q129a.CtxQ (b1qp131.CtxQP pending).
                     Optical: [E] optics128.Domain + scene128.Placement.
                     [X] combined scene (opaque cohort + optical domain in one room).

2  Relation          [A] RelationBackend {generate, trace, sender_coords?, update}.
                     Native: [E] pt86.Ctx.state_rays / pt114a.Ctx.state_rays / stored geometry.npz
                             (rt117_lr3.init_state(use_npz_relation=True)).
                     Dense H2 control: [E] workload126d.bank_geometry, render126d.trace_bank / native_banks.
                     B1: [E] adapt131.relation_q (after close-out).
                     Invalidation: [E] inval129a.legit_rule.

3  Source            Native s: [E] pt86.Ctx.source, pt114a.Ctx.source(SceneLights(64)), rt117_lr3.source.
                     H2 alpha: [E] source125b.acquire + workload126d.encode_local
                               (point/spot only; WL86 chart only).
                     Optical: [E] scene128.atoms (light→domain), couple130.bounce_atoms (room→domain).

4  Native generator  [E] model86.ECRO.factors / apply, or gen117.Gen117 (exact).
                     Split: [E] render126d.NativeE2 / NativeSSS:
                            REST = base(y − yc), COH = base(yc), TAIL = native_global.

5  Learned H2 sender [E] learn126d.Sender.forward via render126d.Chain / learn126d.load_params
                     (cohort-scoped checkpoints) → b local441 [B, P, 64, 441, 3].

6  Coupling backend  [E] render126d.Coupling.couple / project (dense or native banks) → e (P4L / P1).
                     [A] sender-coordinate adapter for non-WL86 carriers (needs the [X] mesh chart).

7  Dielectric        [E] response130.make('learn' | 'phys') → LearnK / PhysK.interact.
   response          [A] material-identity guard (ior / alpha equal to the training material),
                     with Net.eval_fixed kept for batch invariance.

8  Internal          [E] compose130.compose_atoms (convex, single domain).
   composition       [A] CaptureSink: duck-typed sink.put collecting world-space exit atoms per
                     order/family through pl.rigid.

9  Exterior          D01 only: [E] compose130.Sink + render128 maps.
   coupling          Opaque→dielectric: [A] H2 outgoing radiance query L(x, −w) for bounce_atoms'
                     room.lookup, built from [E] ports126.evaluate(q, bn, co, basis) plus carrier
                     patch_of / subcoord (WL86 grid only).
                     Dielectric→opaque: [X] exit atoms → H2 receiver incident y at bank hits
                     (fly-to-cohort or splat); [X] exit atoms → native s of receiving patches
                     (today a missing family, not a double count).

10 Learned receiver  [E] learn126d.Receiver (terminal) for H2 regression only.
                     [A] analytic Lambert readout producing an outgoing state
                     (b_out = albedo/π · E, scalar Bq or local441), the only composable form
                     for witness D on Lambert receivers.
                     [X] glossy / chainable receiver.

11 Camera readout    Native: [E] rt117_lr3._frame_prog / rtsss_r117 frame / render126d er_render
                     and sss_render.
                     Optical: [E] walk130a.render_n_split (N_room), camopt130a.camera_half (EMIT, CAM),
                     render128.opt_readout (family-resolved, preferred over opt_readout_ml).
                     [A] single camera sampler with first-hit ownership and an event-tagged
                     component schema {EMIT, E1, E2, HIGH_native, HIGH_H2coh, OPT_by_family/event,
                     CAM_by_tag/kind}.
                     [A] walk_pt86 with event offset and exact k per exit.

12 RAW + recon info  [E] pipe_r117.Pipeline RAW contract (frame → (9,H,W), .revision, guides).
                     [A] adapter registry beyond ADAPTERS = {rtsss_r117, rtlr3_r117}.
                     [A] geometry guides (keys, normal, depth, valid fraction, generic albedo)
                     for new scenes; edir only where a light model is defined.
                     R1 is undefined under H2 [X].

13 Optional U/G/T    [E] recon_xri.ReconPipeline, only in native-parity scenes with the CAR1 /
                     VDEN_F_10202 bindings. Every unified or H2 / optical frame is RAW-only.
```

Regression gate: [E] the frozen per-lineage scripts, run as subprocesses in their own environments: test117_lr3, test_r117, tests86, tests128, tests130, tests130a, opaque130 regression, the XRI xri_validation chain, auth126d_131. Collect their JSON. Do not add a pytest layer that re-opens the frozen tolerances.

---

## (5) Hardest blockers, ranked

1. **No composable H2 outgoing state, and no H2↔optical bridge (witness D).**
   - The Receiver is terminal.
   - No L(x, ω) query from local441 at arbitrary points exists. `ports126.evaluate` covers only the sender-side evaluation; the patch_of/subcoord lookup for arbitrary hit points still has to be added.
   - No exit-atom → P4L/P1 or → native s adapter exists.
   - WL130 V9 is only a FLOOR wrapper regression. The WL126D sender has never been composed with dielectric atoms.
2. **No LR3 (or any mesh-scene) H2 training path.**
   - Mesh patches have no continuous chart (pt114a (a, b) is sample space).
   - `trace_bank` and `subcoord` exist only for WL86.
   - The physical one-event sender targets (`workload126d.reference_sender_batched`, `er_beam`, `sss_light`) are WL86/WL115-specific.
   - The source encoder supports point/spot lights only, but LR3 is evaluated under its area light.
   - The Sender is a dense O(n_out·n_in) map per fixed cohort, with no material input and one network per material/cohort.
   - LR3 H2 would therefore be new training on a new carrier feature (an owner/batch decision). The `trained_against` binding means U/G/T would also need retraining.
3. **Host/stack split, with no single qualified machine.**
   - XRI: 5080 + 3.9.1 + triton-windows.
   - BMW27: Linux only.
   - H2 and optical references: 3.5.1 (H2 measured on 3.8.0 only, never on 3.9.1).
   - LR3 locally: ≥ 3.6.4.
   - The `backend125` '5080' assert is trivial to shim (env131 precedent), but every cross-stack number becomes a labelled reproduction.
4. **Native ECRO has no dielectric semantics, and the native and optical lineages share no scene.**
   - No rule says who owns relation or shadow rays at glass.
   - LR3 has its glass removed.
   - The optical evidence is D01-only, with an analytic room sink and a single convex domain.
5. **Undetected double counts.** BOUNCE-R vs native reflection-then-NEE, and rough FIX-R vs native rough-vertex NEE. They must be resolved, with a tagged reference, before any unified frame is frozen. With learned ECRO on a glass scene the overlap would move into the HIGH table.
6. **Missing or remote checkpoints.**
   - No H2 checkpoint for LR3, BMW27 or D01.
   - No native ECRO checkpoint for D01 or BMW27 (every BMW27 OWN run collapsed).
   - The WL92A OWN `.pt` files are not local (LabServer63).
   - WL127A checkpoints and datasets are on LabServer69 only.
   - WL131 primaryA1 results are not local.
   - The E2 H2 native base is the SUM checkpoint (E4).
7. **Reconstruction is RAW-only outside the native snapshots.** R1 and the SSS ALBF guide have no H2 or optical equivalent. The XRI frame has no EMIT/CAM/OPT slots.
8. **Two camera samplers** (Mitsuba sensor vs torch pinhole) disagree at silhouettes.
9. **Cost.**
   - Dense coupling: 3.9-5.1 s plus 77-180 MB per 16-receiver cohort.
   - local441 state: about 410 MiB for 1,270 patches.
   - LearnK composition: 5.4-10.7× physical.
   - Rough learned camera side: 3.95×, with no density, so no camera-side NEE or MIS.
10. **Live dependency on the unclosed WL131.** Q vs QP, R3/R4 and the lifecycle are all pending, and the ecro_gr131 modules may still change. Copy patterns now; reference code only after the close-out.
