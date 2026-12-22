# External Benchmark Dataset Registry

Category 1 of [docs/datasets](README.md). Created on 2026-11-30 by the external acquisition batch WL115A, originally filed non-numbered ([worklog](../worklogs/115A_WORKLOG_EXTERNAL_BENCHMARK_DATASET_ACQUISITION.md)).

**Nothing here is adopted for the final paper.** Acquired means the files are present and hash-recorded; it does not mean qualified for experiments.

## How to read and reproduce this registry

**Status vocabulary.** Statuses are cumulative.
- `DISCOVERED`: a candidate source is known.
- `SOURCE_VERIFIED`: an official source and license were checked.
- `ACQUIRED`: files are stored and every file is hashed.
- `ASSETS_VALIDATED`: dependencies resolve, meshes and textures are readable, and archives test OK.
- `SCENE_LOADABLE`: a renderer loads the original scene description.
- `ADAPTER_REQUIRED`: ReST-GI cannot ingest the scene without adapter work.
- `PHYSICAL_QUALIFICATION_REQUIRED`: no qualified reference exists for the version.
- `BLOCKED`: progress is stopped.

**Storage root:** `C:/Users/dna10/ReST-GI-Datasets/external` (11 GB in total).

**Machine records** (all under `datasets/external_benchmarks/`):
- `manifests/<id>.json`: per-file size and SHA-256, source, version, acquisition date and status.
- `inspection.json`: Mitsuba 3 scene summaries, version comparisons, load tests and previews.
- `inspection_bistro.json` and `inspection_bistro_anim.json`: Bistro, from Blender 4.5.4.

**Reproduce:**
```
python datasets/external_benchmarks/acquire_external.py
python datasets/external_benchmarks/inspect_external.py --preview
```
The second command needs the Mitsuba 3.6.4 TransGI venv. The six scenes acquired for the external-baseline run paths (XB-ZERODAY-ORCA through XB-SANMIGUEL-MCGUIRE) are hashed by `python datasets/external_benchmarks/manifest_xb_runpaths.py`; their run paths are in [experiments/external_baselines/README.md](../../experiments/external_baselines/README.md). A re-run re-hashes and compares against the stored manifests. The 2026-11-30 re-run reported INTEGRITY_OK for every acquired and registered entry.

**Previews:** `evaluation/115A/external_mitsuba3_scenes_identification_previews_original_cameras.png`. They are CPU, 8 spp, with the original camera, lighting and resolution, and serve identification only. They are not references.

## Summary

| Dataset id | Publication | Version | Acquisition | License | Original dynamic sequence | Asset completeness | Scene load | ReST-GI compatibility | Required future work |
|---|---|---|---|---|---|---|---|---|---|
| XB-DR-DNR | Dynamic Neural Radiosity (SIGGRAPH Asia 2024) | dynamic-neural-radiosity @ 010d39a, `scenes/dining-room` | ACQUIRED | code MIT; scene CC BY 3.0 (Wig42, through Bitterli) | **yes, parametric** (7 variables: wall reflectance, 5 rigid translations, env-map rotation; camera inactive) | complete: 0 missing references | Mitsuba 3.6.4 scalar: loads; preview OK | ADAPTER_REQUIRED: env-map emitter, rectangle primitive, material-parameter and env-rotation playback | adapter + physical qualification |
| XB-DR-NVF | Vertex Features for Neural GI (SIGGRAPH Asia 2025) | neural-vertex-features @ 178482b, `scenes/dining-room` | ACQUIRED | code MIT; scene CC BY 3.0 | **yes, parametric** (the same 7 entries as DNR; different inactive camera pose; config v = 0.7, 0.4, …) | complete | loads; preview OK | ADAPTER_REQUIRED (env map; the rectangle is already an OBJ) | adapter + qualification |
| XB-DR-BITTERLI | Bitterli Rendering Resources ("The Breakfast Room") | `mitsuba/dining-room.zip` sha256 46425c5a… | ACQUIRED (authentication base) | CC BY 3.0 | no (static) | complete | loads; preview OK | ADAPTER_REQUIRED (env map, rectangle) | n/a (base version) |
| XB-VA-RESTIRPT | ReSTIR PT (SIGGRAPH 2022) | ReSTIR_PT @ 8d12332, `VeachAjar.pyscene` / `VeachAjarAnimated.pyscene` | ACQUIRED | code BSD-3; scene CC0 (Bitterli) | **yes** (animated pyscene: door + handle keyframed rigid rotation about y, angles −90 → −16.68 → 2 → −16.68 → −90° at t = 0 / 2 / 8 / 14 / 16 s, animation length 18 s; its own camera) | complete per pyscene references | ReSTIR PT's Falcor 4.4 build renders VeachAjarAnimated.pyscene (local RTX 5080; run path in experiments/external_baselines) | ADAPTER_REQUIRED: Falcor pyscene format, Falcor StandardMaterial semantics, transmissive pot | Falcor or a conversion path + qualification |
| XB-VA-BITTERLI | Bitterli ("Veach, Ajar") | Mitsuba 3 / pbrt-v4 / Tungsten zips (sha256 70f1cf84… / 1b70cbc7… / 448130c7…) | ACQUIRED | CC0 | no | complete | Mitsuba 3: loads; preview OK | ADAPTER_REQUIRED: dielectric pot (unsupported material); rectangle area light | adapter + qualification |
| XB-VA-NVF | Vertex Features for Neural GI | @ 178482b, `scenes/veach-ajar/scene.xml` + `dynamic_scene.xml` + `animation.json` | ACQUIRED | code MIT; scene CC0 | **yes, parametric** (6 variables: 2 floor-colour parameter changes, 3 pot translations, door + handle rotation −15 → 65°; camera inactive) | complete | both XMLs load; previews OK | ADAPTER_REQUIRED (static XML: dielectric; dynamic XML: the dielectric is replaced by roughplastic) | adapter + qualification |
| XB-LR3-BITTERLI | TransGI (base scene: Bitterli "The Modern Living Room") | local copy `TransGI-Reproduction-data/scenes/living-room-3/scene.xml` = Bitterli `mitsuba/living-room-3.zip` (sha256 44320268…) | REGISTERED (existing, authenticated) | CC BY 3.0 | no | complete | loads; preview OK | original version: dielectric vases + 10 homogeneous media + sphere emitter are unsupported | the original semantics are not used by ReST-GI |
| XB-LR3-TRANSGI-CONV | TransGI reproduction conversion used by ReST-GI | `scene_transgi.xml` (glass removed, sphere light → 64×128 mesh) | REGISTERED | as above | no (TransGI's dynamic tests are qualitative only, Fig. 10; no released sequence) | complete | used by WL102 / WL114 / WL114A | **SCENE_LOADABLE in ReST-GI** (LR3 adapter, Mitsuba 3.6.4 port, WL114A); Ref-65 / Ref-7 qualified for this conversion | no dynamic validation (never authorised) |
| XB-BISTRO-ORCA | Amazon Lumberyard Bistro, NVIDIA ORCA | `Bistro_v5_2.zip` (894 MB, sha256 0d50e3c7…) | ACQUIRED | CC BY 4.0 (LICENSE.txt in the archive) | **yes, embedded in the FBX** (read with the Blender 4.5.4 importer). Interior: camera path only. Interior_Wine: camera path only. Exterior: camera path + 13 wind-animated lanterns / string lights (rigid rotations) | complete: 642 files, 0 missing images in all 3 FBX | FBX loads in Blender (CPU); ReSTIR PT's Falcor 4.4 renders BistroInterior_Wine.pyscene; Falcor 7 (NIRCPython build) loads BistroExterior.pyscene headless (2,832,120 instanced triangles) | ADAPTER_REQUIRED: FBX + DDS metal-rough PBR, emissive surfaces + analytic lights, alpha / transmission, env map (exterior); 1.04 / 1.32 / 2.83 M triangles likely exceed the int16 patch-id limit (anticipated, not measured) | format conversion + new adapter + scale + qualification |
| XB-BISTRO-RTXGI-GLTF | RTXGI / NRC SDK sample assets (whole RTXGI-Assets repository: Bistro, Bathroom, LivingRoom, Sponza, Cornell, glTF samples) | RTXGI-Assets @ 6c3caa6 (current `main`), shallow submodule `C:/Projects/NRC_RTXGI-SDK/Assets/Media` | ACQUIRED (614 files, 2.61 GB; `manifests/rtxgi_assets.json`) | **no repository license file**; per-scene notes inside (e.g. Bathroom: CC BY 3.0, BlendSwap); upstream Bistro CC BY 4.0 | none verified (the scene JSON adds a directional sun) | not checked file by file | RTXGI SDK Pathtracer (D3D12, NRC v0.15): Bistro renders with NRC (window capture); Cornell runs with NRC; other scenes not tried | glTF derivative; distinct from ORCA | identity with the NRC paper's scenes UNVERIFIED |
| XB-CLASSROOM-BITTERLI | Bitterli ("Japanese Classroom", NovaZeeke) | Mitsuba 3 / pbrt-v4 / Tungsten zips (sha256 a421390a… / c921202e… / 91b4b698…) | ACQUIRED | CC BY 3.0 | no | complete | Mitsuba 3: loads; preview OK | ADAPTER_REQUIRED: env-map emitter; conductor / plastic | adapter + qualification; publication-specific identity not authenticated |
| XB-ZERODAY-ORCA | Zero-Day (Beeple), NVIDIA ORCA; scene of NRC Fig. 10 and the ReSTIR PT real-time figures | `ZeroDay_v1.zip` (1.14 GB, sha256 a9d040fe…), v1 "optimized for Falcor 4.0" | ACQUIRED | CC BY 4.0 (LICENSE.txt in the archive) | Falcor 7 import reports animation data in MEASURE_ONE (content not characterised) | complete: 1,431 files; archive test OK | MEASURE_ONE.fbx: Falcor 7 (NIRCPython build) loads headless; ReSTIR PT's Falcor 4.4 renders it with its default camera. MEASURE_SEVEN not tried | ADAPTER_REQUIRED: FBX + DDS PBR, 10,103 emissive triangles, 7,293 instances | external-baseline input only; identity with the papers' versions UNVERIFIED |
| XB-SPONZA-KHRONOS-GLTF | Crytek Sponza, Khronos glTF sample; NIRC Fig. 7 scene and the RTXGI DDGI test-harness `sponza.ini` scene | glTF-Sample-Models @ d7a3cc8, `2.0/Sponza` (sparse checkout) | ACQUIRED | Crytek Sponza terms (README "Licensing notes"; CC BY 3.0) | no | complete: 74 files | Falcor 7: loads (262,267 triangles); RTXGI DDGI test harness: loads | external-baseline input only | — |
| XB-KITCHEN-BITTERLI-PBRTV4 | Bitterli ("Country Kitchen", Jay-Artist); NIRC Fig. 7 scene | `pbrt-v4/kitchen.zip` (sha256 8506052f…) | ACQUIRED | CC BY | no | complete: 312 files | Falcor 7 pbrt importer: `scene-v4.pbrt` loads (1,441,789 triangles) | external-baseline input only | identity with the paper's version UNVERIFIED |
| XB-WHITEROOM-BITTERLI-PBRTV4 | Bitterli ("The White Room", `living-room-2`, Jay-Artist); NIRC Fig. 7 scene | `pbrt-v4/living-room-2.zip` (sha256 9e995f49…) | ACQUIRED | CC BY | no | complete: 197 files | Falcor 7 pbrt importer: loads (601,115 triangles) | external-baseline input only | identity UNVERIFIED |
| XB-SPONZA-MCGUIRE | Crytek Sponza, McGuire Computer Graphics Archive (OBJ) | `crytek_sponza/sponza.zip` (sha256 da005cbe…) | ACQUIRED | Crytek terms (copyright.txt in the archive) | no | complete: 57 files | Falcor 7: loads (262,267 triangles) | external-baseline input only (alternative to the glTF Sponza) | — |
| XB-SANMIGUEL-MCGUIRE | San Miguel 2.1 (Guillermo M. Leal Llaguno), McGuire archive; NIRC Fig. 7 scene | `San_Miguel.zip` (536 MB, sha256 85874077…) | ACQUIRED | "free for research and educational use with attribution" (license.txt in the archive) | no | complete: 328 files | Falcor 7: `san-miguel.obj` loads (9,978,497 triangles, 23 s) | external-baseline input only | identity UNVERIFIED |

## Entries

### XB-DR-DNR: Dining Room, Dynamic Neural Radiosity release

**Publication and source**
- Paper: Su et al., "Dynamic Neural Radiosity with Multi-grid Decomposition", SIGGRAPH Asia 2024.
- Repository: https://github.com/woAIxuexiSR/dynamic-neural-radiosity (MIT).
- Pinned at 010d39a (2026-11-26). It differs from bb01b6d only in readme.md. The branch `modern-mitsuba` (ff125a7) has identical scenes and differs only in `config.json`.

**Storage**
- `original/dnr_repo/repo/scenes/dining-room`, a pristine clone made with `core.autocrlf=false`.
- `C:/Projects/DNR` is a working clone with CRLF-converted text. It is registered as `dnr_local_working_clone` and is not authoritative.

**Content**
- 53 shapes (52 OBJ + 1 rectangle), 269,536 triangles, 4 textures.
- BSDFs: diffuse, roughplastic, roughconductor, twosided.
- Lighting: one env-map emitter.
- Camera: fov 60, 1024 × 1024, max_depth 8.
- Also in the folder: `ref.exr` and `animation.json`.

**Relation to Bitterli.** Every common mesh and texture file is byte-identical to Bitterli `dining-room.zip` (56 files). The scene XML differs:
- resolution and depth;
- WallsBSDF, ArtworkBSDF and others changed from two-sided to one-sided diffuse;
- an added `textures/picture3.png`.

**Animation.** Parametric. `animation.json` has 7 independent variables v ∈ [0, 1]:
- `WallsBSDF.reflectance` (0.2 grey → 0.5 / 0.05 / 0.3): a material change;
- Ceramic_0005/6 translated along z and along x;
- Artwork translated along y;
- 2 lamp groups translated along y;
- the EnvironmentMapEmitter rotated 90 → 120° about y: a lighting change.

The camera is inactive. `config.json` gives v = [0.5, 0.4, 0.6, 0.7, 0.2, 0.8, 0.5]. **The paper's exact evaluation sequence (which v trajectories) is not in the repository: UNAUTHENTICATED.**

**Other paper scenes.** The paper also evaluates Living Room, Veach Door, Bedroom and others; they are not in the repository (P2 inventory).

**Statuses:** SOURCE_VERIFIED, ACQUIRED, ASSETS_VALIDATED, SCENE_LOADABLE (Mitsuba 3.6.4), ADAPTER_REQUIRED, PHYSICAL_QUALIFICATION_REQUIRED.

### XB-DR-NVF: Dining Room, Vertex Features release

**Publication and source**
- Paper: "Vertex Features for Neural Global Illumination", SIGGRAPH Asia 2025.
- Repository: https://github.com/woAIxuexiSR/neural-vertex-features (MIT), pinned at 178482b.
- The repository uses a modified Mitsuba 3 fork (submodule pin 7168bb7, not fetched).

**Relation to the other versions**
- All 57 common mesh and texture files are byte-identical to Bitterli.
- The rectangle `Walls_0002` is replaced by `models/rectangle.obj` (plus `rect.obj`): 269,664 triangles.
- WallsBSDF is one-sided diffuse.
- `animation.json` equals DNR's except the (inactive) camera pose.

**It is a distinct version from XB-DR-DNR; do not merge them.**

**Configuration.** `pretrained_model/dining-room/dynamic.json`: v = [0.7, 0.4, 0.6, 0.7, 0.2, 0.8, 0.5], cam_v 0.5.

**Statuses:** as XB-DR-DNR.

### XB-VA-RESTIRPT: Veach Ajar, ReSTIR PT release (static and animated)

**Source.** https://github.com/DQLin/ReSTIR_PT (BSD-3), pinned at 8d12332. The pristine clone is at `original/restirpt_repo/repo`.

**Format.** Falcor `.pyscene` files plus OBJ and textures, in `Source/RenderPasses/ReSTIRPTPass/Data/VeachAjar`.
- The common OBJ files equal Bitterli's after the CRLF normalisation of the working clone.
- Extra files: split pot meshes, `DoorTranslated.obj` and `DoorHandleTranslated.obj` (door pivot), three teapots and `Light.obj`.

**Materials and lighting.** These are Falcor StandardMaterial re-authorings, not the Bitterli BSDFs:
- the light's emissive is 1000;
- the pot is specular transmission with IoR 1.5;
- a metallic handle and hinges.

This is a distinct version.

**Animated version.** `VeachAjarAnimated.pyscene`, with AnimatedVersion = True:
- `DoorAnimation` and `DoorHandleAnimation`: rigid rotation about y around the translated pivot (−2.79817, 0, −4.67015);
- keyframes at t = 0, 2, 8, 14, 16 s with angle + 16.68° offsets from [−90, −16.68, 2, −16.68, −90];
- Falcor animation length 18 s;
- camera at (2.140, 1.781, −0.539), focal length 36.95.

The static pyscene has a different camera.

**Not done.** It is not loaded in Falcor (no Falcor build was exercised).

**Statuses:** SOURCE_VERIFIED, ACQUIRED, ASSETS_VALIDATED (references resolve), ADAPTER_REQUIRED, PHYSICAL_QUALIFICATION_REQUIRED.

### XB-VA-BITTERLI and XB-VA-NVF: Veach Ajar, Mitsuba-compatible

**Bitterli**
- Format: Mitsuba 3 (`scene_v3.xml`; a `scene_v0.6.xml` is also included), plus pbrt-v4 and Tungsten. Tungsten is the authoring format. Bitterli states that the Mitsuba and pbrt-v4 exports are approximate automatic conversions.
- Content: 22 shapes, 130,592 triangles, one area light (rectangle), 1 dielectric BSDF, 1280 × 720.

**NVF `scene.xml` (static)**
- All 21 common files are identical to Bitterli.
- The XML differs: a GGX roughness changed from 0.1 to 0.25, and light radiance halved from 1000 to 500.

**NVF `dynamic_scene.xml`**
- The dielectric pot becomes roughplastic.
- The floor keeps its roughconductor BSDF, but the `twosided` wrapper is removed, so that the animated parameter path `FloorBSDF.specular_reflectance.color1` exists.
- `animation.json` animates the door rotation, three pot translations and two floor-colour parameters.

**The ReSTIR PT and NVF animations are different sequences.**

**Statuses:** SOURCE_VERIFIED, ACQUIRED, ASSETS_VALIDATED, SCENE_LOADABLE, ADAPTER_REQUIRED (dielectric), PHYSICAL_QUALIFICATION_REQUIRED.

### XB-LR3-BITTERLI and XB-LR3-TRANSGI-CONV: Living Room 3

**Authentication.** The existing copy `C:/Users/dna10/TransGI-Reproduction-data/scenes/living-room-3/scene.xml` and all 42 of its common files are byte-identical to the freshly downloaded Bitterli `mitsuba/living-room-3.zip` (`scene_v3.xml`).
- The copy holds 7 extra local files: TransGI / ReST-GI conversions and two stale `.tmp` files.
- The scene: 36 shapes (35 OBJ + 1 sphere emitter), 786,208 triangles, 1 dielectric BSDF, 10 homogeneous media (the vases), 1280 × 720, fov 50.

**What ReST-GI uses: the conversion `scene_transgi.xml`**
- Built by the TransGI reproduction: glass removed, the sphere light converted to a 64 × 128 equal-area mesh.
- WL102 records 25 objects, 507,424 triangles and camera V0 at 640 × 360.
- Adapter: WL102 `pt102`, ported to Mitsuba 3.6.4 as `experiments/ecro_lr3_114a/pt114a.py` (WL114A port qualification).
- Known platform difference: a 208-pixel direct-light wall patch (cols 317–326, rows 94–115) differs between the local and the server Mitsuba 3.6.4 renders. GI agrees within 1.2e-4.

**References** (for the conversion, camera V0):
- Ref-65 `runs/living_room_3/reference/static_V0.npz`, sha256 62625251….
- Ref-7 `static_V0_d7.npz`, sha256 904a3d91….
- Both are qualified in WL114 and re-authenticated in WL114A.

**Publication.**
- The TransGI paper (Deng, Han, Fang; arXiv 2506.09909) uses six Bitterli scenes with transparent objects removed.
- Its dynamic tests are qualitative (Fig. 10). No downloadable evaluation sequence exists.
- The TransGI reproduction found the paper's GT consistent with Falcor's default pbrt-v4 import (`TransGI_Reproduction/docs/worklog/2026-11-30_scene_source.md`).

Nothing is modified and no new LR3 work is started.

### XB-BISTRO-ORCA: Amazon Lumberyard Bistro v5.2

**Source**
- Page: https://developer.nvidia.com/orca/amazon-lumberyard-bistro (CC BY 4.0).
- Download: `https://developer.nvidia.com/downloads/bistro`, which issues a public time-limited signed CDN redirect to `Bistro_v5_2.zip` (no login).
- Archive headers: Last-Modified 2026-06-06, ETag c0c587bb…-107.

**Content**
- BistroInterior.fbx, BistroInterior_Wine.fbx and BistroExterior.fbx.
- Falcor `.pyscene` files for Interior_Wine and Exterior (the Exterior file sets the env-map intensity to 10).
- `san_giuseppe_bridge_4k.hdr` and DDS textures (BaseColor + opacity, Specular = occlusion / roughness / metalness, DirectX normal, emissive).

README triangle counts: Interior 1,046,609; Interior_Wine 1,293,691; Exterior 2,832,120.

**Blender 4.5.4 import** (loop-triangle counts differ slightly from the README):

| FBX | Meshes | Triangles | Materials | Images (0 missing) | Lights | Animations |
|---|---|---|---|---|---|---|
| Interior | 1,186 | 1,043,077 | 71 | 284 | 4 point | camera path, frames 2–1431 at 24 fps |
| Interior_Wine | 1,415 | 1,316,791 | 74 | 270 | 0 | camera path, frames 1–1432 |
| Exterior | 1,296 | 2,829,226 | 132 | 537 | 1 sun | camera path (frames 1–2401) + 13 wind-animated lanterns / string lights (rigid Euler rotations up to frame ~3700) |

v5 changelog: "Embedded camera path and lights into FBX". Timing is as interpreted by Blender's importer; Falcor's interpretation is not verified.

**Statuses:** SOURCE_VERIFIED, ACQUIRED, ASSETS_VALIDATED, ADAPTER_REQUIRED, PHYSICAL_QUALIFICATION_REQUIRED.

### XB-BISTRO-RTXGI-GLTF

RTXGI-Assets is the `Assets/Media` submodule of NVIDIA-RTX/RTXGI, loaded by the NRC / SHaRC samples. The repository moved from NVIDIAGameWorks to NVIDIA-RTX; `main` is still 6c3caa6, the SDK v2.9.0 pin. It is kept in place at `C:/Projects/NRC_RTXGI-SDK/Assets/Media` (shallow), where the samples load it, rather than under the storage root.

Contents (614 files, 2.61 GB):
- a glTF conversion `Bistro/bistro.gltf` (with `bistro.bin` and DDS textures), 394 files, 2.44 GB;
- Bathroom, LivingRoom, Sponza, CornellBox and Khronos glTF sample models;
- `*.scene.json` files for the samples.

The repository has no license file. Some scenes carry their own notes (Bathroom: `BLENDSWAP_LICENSE.txt`, CC BY 3.0). `manifests/rtxgi_assets.json` holds per-file SHA-256 (from `manifest_xb_runpaths.py rtxgi_assets`); `manifests/rtxgi_assets_bistro_gltf.json` is the earlier git-blob listing of `Bistro/`. It is a distinct derivative of the ORCA release, and whether the NRC paper used it is UNVERIFIED.

**Statuses:** SOURCE_VERIFIED (contents; license unresolved), ACQUIRED, SCENE_LOADABLE (RTXGI SDK samples).

### XB-CLASSROOM-BITTERLI: Japanese Classroom

**Source.** Bitterli Rendering Resources: NovaZeeke, CC BY 3.0, original BlendSwap 75940. Mitsuba 3, pbrt-v4 and Tungsten zips were acquired.

**Content**
- 79 OBJ shapes, 103,832 triangles.
- BSDFs: diffuse, roughplastic, roughconductor, conductor, plastic.
- One env-map emitter.
- 1280 × 720, fov 60, max_depth 17.

**Publication identity.** Whether this is the exact Classroom of a particular neural-GI publication is **not authenticated**. The Mitsuba 3 gallery link was not separately acquired, because Bitterli's page labels these zips "Mitsuba 3".

**Statuses:** SOURCE_VERIFIED, ACQUIRED, ASSETS_VALIDATED, SCENE_LOADABLE, ADAPTER_REQUIRED, PHYSICAL_QUALIFICATION_REQUIRED.

## P2 candidates (not acquired)

See [external_p2_candidate_inventory.md](external_p2_candidate_inventory.md). It is a read-only web inventory: verification labels per scene, nothing downloaded.

Officially released scene sets with dynamic or variable definitions:
- Active Exploration (Inria GitLab): 7 parametric Mitsuba 2 scenes, custom Inria license.
- DNR: dining-room only.
- ReSTIR PT: animated Veach Ajar.

Not released or not found:
- LightFormer's animated scenes;
- ReSTIR PT Enhanced's scenes;
- NRC's exact scene versions (Zero Day and Bistro exist on ORCA; their identity with the paper's versions is UNVERIFIED);
- "NeLP" (no paper found; NeLT is the closest match).

8DNA assets: an official Google Drive bundle, static, license unresolved.

## Compatibility notes (anticipated, not implemented)

**Supported by the current LR3 adapter** (`pt114a` / `mesh102`, WL102 contract):
- triangle meshes, patched on a 25 cm grid × 6 normal classes;
- two-sided surfaces;
- mesh area emitters and synthetic point lights;
- textured diffuse, roughplastic and roughconductor.

**Not supported:**
- dielectric / transmission;
- participating media;
- env-map and analytic directional emitters;
- Mitsuba primitive shapes (rectangle, sphere), unless meshed;
- Falcor pyscene and FBX formats;
- animation playback of parameter changes;
- more than 32,767 patches (int16 patch ids, a WL102 A3 stop).

**Scale.** The Bistro variants (1–2.8 M triangles, a 10–170 m extent) would very likely exceed the patch-id limit. That is an anticipated architecture-scale issue, not an observed failure.
