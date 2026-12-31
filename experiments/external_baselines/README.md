# External baseline run paths (local PC)

How to run each external GI baseline's own released code on the local PC (RTX 5080 16 GB, driver 610.88, Windows 11). Each section gives the code location, environment, build, run command, data and the current smoke status.

- **Measured on common scenes** (worklog 163): path tracing, NRC, ReSTIR PT Enhanced, DDGI, TransGI, by the protocol in [benchmark/](benchmark/PROTOCOL.md). What follows here is about getting each program to run.
- **Smoke level only.** A PASS here means the program builds, loads its data and writes plausible output on this machine. It does not mean the paper's figures are reproduced, and nothing here is a qualified baseline result (see `docs/BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md`).
- **Datasets** are registered in [docs/datasets/EXTERNAL_BENCHMARK_REGISTRY.md](../../docs/datasets/EXTERNAL_BENCHMARK_REGISTRY.md). The storage root is `C:/Users/dna10/ReST-GI-Datasets/external/original/<id>/` (`archive/` + `extracted/`).
- **Machine-local paths.** Toolchains and venvs outside the repo: `C:/Users/dna10/xb_tools` (cmake 4.5.1, ninja), `C:/Users/dna10/xb_src` (Mitsuba 3.5.0 and tiny-cuda-nn sources/builds), `C:/Users/dna10/xb_envs/{dnr,nirc}`.
- **Smoke logs and images:** `results/extbase_setup/` (gitignored).

## Status at a glance

| Project | Code | Smoke on this PC | Paper figures that the shipped data covers |
|---|---|---|---|
| ReSTIR PT (Falcor 4.4) | `C:/Projects/ReSTIR_PT` @ 8d12332 + 1 patch | PASS: VeachAjarAnimated, ZeroDay MEASURE_ONE, BistroInterior_Wine render | real-time scenes only (VeachAjar, Bistro, Zeroday; Kitchen version unverified). Fig. 1 Carousel / Opera are TurboSquid assets, not shipped |
| DDGI (RTXGI v1.3 test harness) | `C:/Projects/DDGI_RTXGI-DDGI` @ f33e496 | PASS: Sponza loads, main loop reached | paper is mostly qualitative; no figure-level numbers to compare |
| DNR (Dynamic Neural Radiosity) | registered release `dnr_repo/repo` @ 010d39a | PASS: Dining Room LHS 1 spp with the pretrained model, MAPE 0.0855 vs shipped `ref.exr` | Fig. 8 / Fig. 12 Dining Room only (Living Room, Bedroom, Veach Door not shipped) |
| NeLT, Living Room 3 | `C:/Projects/NeLT_LR3` (separate copy of `NeLT_Reproduction` d9de2f7; `benchmark/src_nelt_lr3.patch`) | IN TRAINING on LabServer69 since 2027-01-01 (`~/nelt_lr3`, `scripts/lr3/main.sh`, progress: `logs/status`) | Our reproduction, no code by the authors is public. Settings and limits: `benchmark/PROTOCOL.md`, amendment 7 |
| NIRCPython (Falcor 7) | `C:/Projects/NIRC_NIRCPython` @ 78776f4 | PASS: headless device, Cornell Box + 7 benchmark scenes load. Notebook not run | Fig. 7 scenes acquired (Sponza, Country Kitchen, Bistro Exterior, White Room, San Miguel); versions unverified |
| RNA (Relightable Neural Assets) | `C:/Projects/RNA_relightable-neural-assets` @ 66b5b09 (WSL) | PASS: lego / lego_rt checkpoints load, CUDA OK | as WL35 |
| 8DNA | `C:/Projects/8DNA_8dna26` @ 4a2157c (copy of `external/8dna26`) | PASS: Seal neural and PT render (200², 8 spp) with `VCallRecord` on | Seal, Teaset rendered on this GPU in WL21 |
| NRC (RTXGI 2.x SDK sample) | `C:/Projects/NRC_RTXGI-SDK` @ 04372d7, built against NRC v0.15 | PASS: Bistro / Cornell with NRC (D3D12). The pinned NRC v0.16 crashes on driver 610.88 | Zero Day (Fig. 10) acquired from ORCA; identity with the paper's version unverified |
| NRC, Dining Room (headless) | `C:/Projects/NRC_DiningRoom` (separate copy of the SDK with our own program `DiningBench`, NRC v0.15) | PASS: the DNR release's Dining Room, still and moving, agrees with Mitsuba; runs over SSH | SDK, not the paper's renderer. Use, settings and numbers: its `DiningRoom/README.md` |
| IVD-NIRC (Falcor 4.4) | `C:/Projects/NIRC_IVD-NIRC` @ 097364d + local build changes, CUDA 11.8 (user-local) | PASS: builds; `mgpt_flip.py` graph renders Arcade | paper scenes not shipped |
| ReSTIR PT Enhanced (RTXDI 3.2 SDK) | `C:/Projects/ReSTIR_PT_Enhanced_RTXDI` @ v3.2.0 (fdbd9b3) | PARTIAL: builds; Cornell Box renders with ReSTIR PT under Vulkan; D3D12 device creation fails; Bistro (Vulkan) stalls at NRD initialisation | SDK implementation, paper scenes not shipped; the author's own code is in Falcor 9.0 (next row) |
| ReSTIR PT Enhanced (Falcor 9.0, by the paper's first author) | `C:/Projects/ReSTIR_PT_Enhanced_Falcor9` @ 9.0 (759aad03) | PASS: with [our patch](restirpt_enhanced/falcor9_benchmark.patch) (Mitsuba's materials) its path tracer agrees with Mitsuba in five scenes; ReSTIR PT without error of its own at rest; run in worklog 163 through its Python test bed (`restirpt_enhanced/falcor_batch.sh`) | paper scenes not looked for |
| ReSTIR PT Enhanced (third-party, Falcor 8) | `C:/Projects/ReSTIR_PT_Enhanced_EvanLuo42` @ b6d30d9 | builds (Mogwai + `ReSTIRPTPass`); not run yet | — |

**Two run conditions** apply to all Falcor 4.4 / D3D12 windowed programs (ReSTIR PT, IVD-NIRC, DDGI, NRC's own samples): an interactive desktop session (no SSH / session 0, the swapchain fails), and nobody else saturating the GPU when timing matters.

## ReSTIR PT

**Code:** `C:/Projects/ReSTIR_PT` @ 8d12332 (Falcor 4.4) with local changes:
- `Source/Falcor/Core/API/D3D12/D3D12Device.cpp`: the raytracing-tier check `== D3D12_RAYTRACING_TIER_1_1` changed to `>=`. The RTX 5080 driver reports tier 1.2, and the stock check refuses to start. The edit also converted the file to LF line endings.
- NVAPI is not shipped. A clone of NVIDIA/nvapi 51e5aae (R620) sits at `Source/Externals/.packman/nvapi`. Slang prints `__SHADER_TARGET_MAJOR` preprocessor warnings for its headers; they are harmless in the runs below.
- packman packages are cached in `C:/packman-repo`.

**Build** (PowerShell, because Git Bash mangles `/wd4819`):
```
$env:CL="/wd4819"   # cp949 code page: C4819 is promoted to an error by /WX
& "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe" C:\Projects\ReSTIR_PT\Falcor.sln /p:Configuration=ReleaseD3D12 /p:Platform=x64 /m
```

**Run.** [restirpt/run_restirpt.py](restirpt/run_restirpt.py) builds the shipped `ReSTIRPTDemo.py` graph, optionally loads another scene, captures frames and exits. Working directory `C:/Projects/ReSTIR_PT`:
```
XB_SCENE=<scene> XB_OUT=<dir> XB_NAME=<name> XB_FRAMES=10,60,120 XB_RES=1920x1080 \
  ./Bin/x64/Release/Mogwai.exe --script=C:/Projects/ReST-GI/experiments/external_baselines/restirpt/run_restirpt.py --logfile=<dir>/<name>.log
```
Without `XB_SCENE` it renders the shipped `VeachAjar/VeachAjarAnimated.pyscene`. Outputs are `AccumulatePass.output` (EXR, HDR) and `ToneMapper.dst` (PNG) per frame.

**Data:**
- `VeachAjar*.pyscene`: shipped in `Source/Mogwai/Data` / `Media` (registry XB-VA-RESTIRPT).
- ZeroDay: `orca_zeroday_v1/extracted/MEASURE_ONE/MEASURE_ONE.fbx` (`MEASURE_SEVEN*.fbx` not tried).
- Bistro: `orca_bistro_v5_2/extracted/Bistro_v5_2/BistroInterior_Wine.pyscene` / `BistroExterior.pyscene`.

**Smoke (2026-12-20):**

| Scene | Frames | Wall time | Output |
|---|---|---|---|
| VeachAjarAnimated | 120 frames, 1080p | 37 s | plausible image |
| ZeroDay MEASURE_ONE | 30 frames | 36 s | renders with the FBX default camera (dark view) |
| BistroInterior_Wine | 30 frames | 29 s | renders with the pyscene camera; tone mapping is not the paper's |

Evidence: `results/extbase_setup/restirpt_smoke/`, `results/extbase_setup/restirpt_scenes/`.

**Toward the paper:**
- The paper measures MAPE on HDR at 1080p on an RTX 3090, against references the release does not ship. References would have to be rendered with the same build (long accumulation).
- The paper's camera paths and exposure for Zeroday / Bistro are not in the release.

## DDGI (RTXGI v1.3 test harness)

**Code:** `C:/Projects/DDGI_RTXGI-DDGI` @ f33e496, submodules initialised.

**Build** (PowerShell; cmake from `xb_tools`):
```
$env:CL="/wd4819"
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build --config Release --parallel 16
```

**Data:** the harness expects `samples/test-harness/data/gltf/sponza/Sponza.gltf`. The 72 files of the Khronos glTF Sponza (registry XB-SPONZA-KHRONOS-GLTF) were copied there; `Sponza.cache` is written on first start.

**Run** (working directory = the exe's folder):
```
cd C:\Projects\DDGI_RTXGI-DDGI\build\samples\bin\d3d12\Release
TestHarness-D3D12.exe ..\..\..\..\..\samples\test-harness\config\sponza.ini
```
Other configs in `samples/test-harness/config/`: cornell, furnace, multi-cornell, tunnel, two-rooms.

Screenshots, debug images and the benchmark are **keypress-only**: F1 screenshot, F2 debug images, F4 benchmark. There is no command-line capture, so an unattended run needs a key-injection wrapper (not written).

**Smoke (2026-12-20):** Sponza loads, shaders compile, main loop reached (startup 12.8 s). Killed after 40 s. Log: `build/samples/bin/d3d12/Release/log.txt`.

## DNR (Dynamic Neural Radiosity)

**Pretrained model configuration.** `pretrained_model/dining-room/model.pth` matches the shipped `config.json` and the paper exactly. Its tensor sizes check out:
- `encoding.params` 31,180,800 = 3D HashGrid 27,525,120 (hard-coded in `model/model.py`: 8 levels × 8 features, log2 T = 19, base 32) + 21 2D variable planes × 174,080 (config `n_levels 4`, `n_features_per_level 2`).
- `vvmlp.params` 79,872.
- `mlp.params` 303,104 (CutlassMLP 4 × 256).

**Code:** the hash-registered release `C:/Users/dna10/ReST-GI-Datasets/external/original/dnr_repo/repo` @ 010d39a (registry XB-DR-DNR). It is run in place without writing into it. `C:/Projects/DNR` is an older checkout (bb01b6d) and is not used.

**Environment:** `C:/Users/dna10/xb_envs/dnr`, built by [dnr/build_local.ps1](dnr/build_local.ps1). Launch it from cmd so that MSVC 14.38 is active:
```
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.38 && powershell -ExecutionPolicy Bypass -File experiments\external_baselines\dnr\build_local.ps1
```
It contains:
- System Python 3.11, torch 2.7.1+cu128.
- Mitsuba 3.5.0 built from source with variants `scalar_rgb;cuda_rgb`, attached through a `.pth` file. The release's `mitsuba` submodule points to the fork `cuteday/mitsuba3` @ 4577713, which is the official v3.5.0 tag commit (same hash), so the official tag was built. MSVC 14.38 is required (14.44's STL breaks Mitsuba 3.5.0). The `.pyi` stub target fails and is not needed.
- tiny-cuda-nn torch bindings @ c91138b.

**Run** with [dnr/run_dnr_local.bat](dnr/run_dnr_local.bat), which sets PATH, disables bytecode and runs from the release folder:
```
run_dnr_local.bat render_img.py -t LHS -s 1 -m pretrained_model\dining-room\model.pth -o <abs path>\lhs.exr
run_dnr_local.bat render_img.py -t path -s <spp> -o <abs path>\pt.exr
run_dnr_local.bat utils\metrics.py <img.exr> scenes\dining-room\ref.exr MAPE
```
`render_img.py` uses the fixed variable vector `v` of `config.json`, which is also the configuration of `ref.exr`. `train.py` and `test.py` take the same `-c` / `-m` arguments.

**Smoke (2026-12-20), Dining Room, 1024 × 1024:**

| Method | MAPE vs `ref.exr` (repo metric, 0.1 % outliers discarded) | Wall time (process total) |
|---|---|---|
| LHS, 1 spp, pretrained | 0.0855 | 4 s |
| path tracing, 1 spp | 0.644 | — |

Images: `results/extbase_setup/dnr_smoke/`. The LHS image matches the reference configuration visually, with aliasing and sparkle noise.

**Deviations from the paper's setup:**
- The release lists CUDA 12.2, Python 3.10 and PyTorch 2.1.0. This environment uses CUDA 12.8, Python 3.11 and torch 2.7.1, because the RTX 5080 (sm_120) needs CUDA ≥ 12.8 and torch ≥ 2.7.
- The release's `modern-mitsuba` branch (a newer Mitsuba API, about 10× faster training) is not used; the paper-era `main` @ 010d39a is.
- tcnn c91138b caps its build at compute capability 90. On the RTX 5080 (sm_120) it runs from compute_90 PTX through JIT and warns "Performance may be suboptimal", so **timings are not comparable**. A native sm_120 build needs a newer tcnn; master 3daa6e5 supports sm_120 (see NIRC below).
- FXAA is not part of the release. The paper's Fig. 12 lists No-FXAA 0.061 and full 0.055 for its own frame. This smoke's 0.0855 comes from a single LHS 1-spp render at the config's `v` and was not investigated further.

## NIRCPython (Falcor 7)

**Code:** `C:/Projects/NIRC_NIRCPython` @ 78776f4. `setup.bat` was run (submodules, packman dependencies).

**Build:** [nirc/build_nircpython_local.bat](nirc/build_nircpython_local.bat) uses the Ninja preset with nvcc 12.8, because no CUDA 12.8 Visual Studio integration is installed. Output: `build/windows-ninja-msvc/bin/Release` (FALCOR_HAS_CUDA ON, OptiX OFF).

**Environment:** `C:/Users/dna10/xb_envs/nirc` contains:
- packman CPython 3.10.11, torch 2.7.1+cu128;
- numpy<2, pandas, matplotlib, tqdm, pyexr, pyyaml, jupyter, nbconvert, ipykernel;
- tiny-cuda-nn 2.0 @ 3daa6e5 for sm_120, built by [nirc/build_tcnn_nirc.bat](nirc/build_tcnn_nirc.bat) with `/bigobj`, because `encoding.cu` exceeds the default COFF section limit. NIRC's README pins no tcnn revision.

**Run** with [nirc/run_nirc_local.bat](nirc/run_nirc_local.bat), which puts the Falcor bin folder on PATH and PYTHONPATH:
```
run_nirc_local.bat experiments\external_baselines\nirc\smoke_falcor.py
run_nirc_local.bat experiments\external_baselines\nirc\load_scene.py <scene file> [...]
run_nirc_local.bat -m jupyter nbconvert --to notebook --execute C:\Projects\NIRC_NIRCPython\scripts\ours\ours.ipynb --output <out>
```
The method itself lives in `scripts/ours/ours.ipynb` (config `scripts/ours/config.json`; scenes under `scripts/ours/models`).

**Smoke (2026-12-20):**
- `smoke_falcor.py`: headless D3D12 device on the RTX 5080, `CornellBox/cornell_box.pyscene` loaded.
- `falcor` and `tinycudann` import into one process and a tcnn HashGrid runs on CUDA, with no compute-capability warning.
- `load_scene.py`, headless Falcor 7 loads:

| Scene | Load time | Triangles |
|---|---|---|
| Khronos Sponza glTF | 1.5 s | 262,267 |
| Country Kitchen pbrt-v4 | 2.0 s | 1,441,789 |
| White Room pbrt-v4 | 1.4 s | 601,115 |
| McGuire Sponza OBJ | 1.8 s | 262,267 |
| ZeroDay MEASURE_ONE FBX | 6.8 s | 1,308,170 unique / 5,869,965 instanced |
| San Miguel OBJ | 22.9 s | 9,978,497 |
| BistroExterior pyscene | 7.1 s | 2,832,120 instanced |

The notebook has not been executed.

**Toward the paper:** Fig. 7 (RTX 3080, 1080p, FLIP / MRSE) uses the five scenes above. Their exact versions, cameras and the reference renders are not in the release.

## RNA (Relightable Neural Assets)

**Code / environment:** `C:/Projects/RNA_relightable-neural-assets` @ 66b5b09 in WSL Ubuntu-22.04 with its `.venv` (torch 2.8.0+cu128, PyTorch Lightning 2.5.5, custom bpy 3.5.1). Checkpoints are in `data/ckpts`; the `neumat` → `rna` unpickling alias is required.

**Run** (WSL; anything longer than about a minute must follow AGENTS.md "Running long jobs in local WSL"):
```
cd /mnt/c/Projects/RNA_relightable-neural-assets
PYTHONPATH=. .venv/bin/python /mnt/c/Projects/ReST-GI/experiments/external_baselines/rna/smoke_ckpt.py
```

**Smoke (2026-12-20):** `lego.ckpt` (epoch 249, 7,354,374 parameters) and `lego_rt.ckpt` (6,309,638) load, as in WL35, and CUDA works. Full evaluation paths are those of WL35.

**Old path:** `external/relightable-neural-assets` is a junction to the new location, so historical scripts and the venv's absolute paths still resolve (checked from WSL through both paths).

## 8DNA

**Code / environment:** `C:/Projects/8DNA_8dna26` @ 4a2157c with `.venv-cu128` (Mitsuba 3.5.1, Dr.Jit 0.4.6, torch 2.8.0+cu128). The `cu8dna_ext` extension is JIT-built. This is a full copy (robocopy, 59,466 files, 13.2 GB, 0 failures) of `external/8dna26`. The original stays in place because ReST-GI's own runs use `external/8dna26/.venv-cu128` as their interpreter. The copied venv resolves to its own location (`sys.prefix`, torch, Mitsuba) and has no path-bound `.pth` or editable installs.

**Run:** [8dna/run_local.bat](8dna/run_local.bat) uses the copy, wraps `experiments/8dna_public_repro21a/render.py` and passes `--vcall 1`:
```
C:\Projects\ReST-GI\experiments\external_baselines\8dna\run_local.bat --asset seal --method neural|pt --spp <n> --res <r> --out <dir>
```
Call it by full path (cmd does not find it relative to a Git Bash working directory).

**Required on this GPU: `VCallRecord` on.** With Dr.Jit 0.4.6's `VCallRecord` off (the notebook's setting and the `render.py` default), wavefront virtual-call dispatch never returns on the RTX 5080 once a render exceeds 8,192 lanes. With it on, WL21 rendered Seal and Teaset here (1,024-spp Seal reference in 7 s); on vs off agree to 1.1e-5 at 4,096 and 8,192 lanes (`experiments/8dna_deformation_replication/probe_vcall_dispatch.py`, `ednalib.py`). The Linux / RTX 3080 Ti runs of WL21A used `--vcall 0`.

**Smoke (2026-12-22): PASS.** Seal, 200², 8 spp, GPU otherwise idle. Neural: load 27.3 s (includes the extension build), render 0.44 s, mean 0.2490. PT: load 2.1 s, render 1.41 s, mean 0.2545. Outputs and `seal_neural_vs_pt_8spp.png`: `results/extbase_setup/8dna_smoke_v2/`. The earlier 12-20 smoke hung with `VCallRecord` off (`results/extbase_setup/8dna_smoke/`).

## NRC (RTXGI 2.x SDK sample)

**Code:** `C:/Projects/NRC_RTXGI-SDK` @ 04372d7 (v2.9.0, the latest tag). Submodules Donut, RayTracingDenoiser, Nrc (v0.16.0.0 binary), Sharc and `Assets/Media` (RTXGI-Assets @ 6c3caa6, shallow; registry XB-BISTRO-RTXGI-GLTF) are initialised.

**NRC v0.16 does not run on this driver.** The SDK's pinned NRC v0.16.0.0 ships its CUDA runtime as NVRTC 13.4 (`nvrtc-builtins64_134.dll`). Driver 610.88 supports CUDA 13.3. `nrc::d3d12::Context::Create` fails with "Internal error setting up device"; Release builds skip the sample's `assert`, and both D3D12 and Vulkan then crash (0xC0000005 in `NRC_D3D12.dll` / `NRC_Vulkan.dll`). The path tracer without `-nrc` runs.

NRC v0.15.0.0 ships NVRTC 13.3. Its headers differ from v0.16 only in the version macro (v0.16's only change is Arm64 support), and the library rejects a header/library version mismatch. So the samples are rebuilt against v0.15 through the SDK's own `NRC_CUSTOM_DISTRO_PATH` option, without touching the submodule:
```
git -C Libraries/Nrc archive v0.15.0.0 | tar -x -C C:/Users/dna10/xb_src/nrc_v0.15.0.0
$env:CL="/wd4819"
cmake -S . -B build_nrc015 -G "Visual Studio 17 2022" -A x64 -DNRC_CUSTOM_DISTRO_PATH=C:/Users/dna10/xb_src/nrc_v0.15.0.0
cmake --build build_nrc015 --config Release --parallel 16
```
- Output: `Bin/x64/Pathtracer.exe`, `Bin/x64/IndirectDiffuse.exe` (NRC v0.15).
- The v0.16 build is kept in `Bin/x64_nrc016` (`build/`).
- With a driver that supports CUDA 13.4, the v0.16 build is expected to work; that is not tested.

**Run** (working directory `Bin/x64`; interactive desktop):
```
Pathtracer.exe -dx12 -scene Bistro -nrc [-width 1280 -height 720] [-camera N] [-noaccumulation] [-noautoexposure]
```
- `-scene` names a `<Name>.scene.json` in `Assets/Media`: Bistro, Bathroom, LivingRoom, SponzaPlus, Cornell.
- `-nrc` / `-sharc` select the technique; without them, Reference.
- `-vk` selects Vulkan.

NRC logs only through `OutputDebugString`. [nrc_capture_debug_output.ps1](nrc_capture_debug_output.ps1) runs a program and records its debug output; only that process's messages are kept. [capture_window.ps1](capture_window.ps1) saves a PNG of the program's own window after N seconds.

**Smoke (2026-12-20), NRC v0.15 build:**
- Cornell `-nrc` (D3D12): "NRC v0.15 (25 March 2026) Network is successfully initialized", alive after 30 s.
- Bistro `-nrc` (D3D12, 1280 × 720): renders; the UI reads NRC mode, accumulation denoiser, 8 bounces, 1 spp, 354 FPS.
- Evidence: `results/extbase_setup/nrc_smoke/`.

**Toward the paper:** NRC Fig. 10 (Zero Day, MRSE 20.52 → 3.55, RTX 3090) is measured with the paper's own renderer. This SDK sample is a later productised integration, so comparisons are qualitative. Zero Day (XB-ZERODAY-ORCA) has no `.scene.json` for the sample.

## IVD-NIRC (Falcor 4.4)

**Code:** `C:/Projects/NIRC_IVD-NIRC` @ 097364d. This is "Neural Two-Level Monte Carlo Real-Time Rendering" (EG 2025): Falcor 4.4 plus an adapted tiny-cuda-nn; the method is the `DummyNeuralNetwork` render pass. The README was validated with CUDA 11.3, OptiX 7.3, VS2019 (v142) and NVAPI R495.

**CUDA without a system install.** The session has no administrator rights, and a CUDA installer would reset the system `CUDA_PATH` / `PATH` that the other environments rely on. So the following NVIDIA redistributable archives of **CUDA 11.8** are unpacked to `C:/Users/dna10/xb_tools/cuda-11.8`, each sha256-checked against `redistrib_11.8.0.json`:
- cccl, cudart, nvcc, nvrtc, nvtx, profiler_api;
- curand, cublas, cusparse;
- visual_studio_integration, moved to `extras/visual_studio_integration`.

Nothing in the system environment, the registry, the driver or Visual Studio changed.

CUDA 11.8 was chosen over 11.3 for two reasons:
- The projects already import the **CUDA 11.8** Visual Studio integration.
- The installed MSVC 14.38 STL rejects CUDA < 11.6 (STL1002), and nvcc 11.3 rejects VS2022.

**Local changes**, all in the clone unless noted:
- `Falcor/Source/Externals/.packman/cuda`: junction to the CUDA 11.8 tree, the location the README asks for. The toolkit reaches the projects' `$(CUDA_PATH_V11_3)` as an MSBuild property.
- Five vcxproj files: `$(VCTargetsPath)\BuildCustomizations\CUDA 11.8.props/.targets` changed to the `.packman\cuda\extras\...\MSBuildExtensions` copy (writing into Program Files needs admin). The release's own `FalcorCUDA.props` already imports this way.
- Built with `PlatformToolset=v143` and Windows SDK 10.0.19041.0, because no v142 toolset is installed. The VS2022 source fixes are the ones ReSTIR PT's authors made in their VS2022 upgrade (8d12332): `typename T::value_type` in `Gui.cpp` and `ComputeParallelReduction.cpp`, and one `static_assert(false)` removed in `BufferTests.cpp`.
- `DummyNeuralNetwork.cpp` / `DummyNeuralNetworkCV.cpp`: `#include "cub/cub.cuh"` is wrapped in `push_macro` / `#undef` / `pop_macro` for `align_to` and `small`. Falcor's `align_to` macro and Windows' `small` macro collide with CUDA 11.8's thrust / cub.
- D3D12 raytracing-tier check `==` → `>=` (as for ReSTIR PT).
- NVAPI R620 clone copied to `.packman/nvapi`.
- OptiX 7.3 headers from NVIDIA/optix-dev v7.3.0 (`C:/Users/dna10/xb_src/optix-dev-7.3.0`), junctioned as `.packman/optix7.3`.
- Packman: the bundled packman 6.15 asks the CDN for extension-less URLs, which now return 403; the same packages are served as `.7z`. `falcor_media@f9ee5206` and `dxcompiler@1.5.2010` were downloaded as `.7z` and unpacked into `C:/packman-repo/chk/<name>/<version>` with an empty `.packman.sha1`; the other packages were already cached by ReSTIR PT.

**Build:** [ivdnirc/build_ivdnirc_local.ps1](ivdnirc/build_ivdnirc_local.ps1) (MSBuild, `ReleaseD3D12|x64`). Output: `Falcor/Bin/x64/Release` (Mogwai, Falcor, DummyNeuralNetwork, OptixDenoiser, …).

**Run:** [ivdnirc/run_ivdnirc_local.bat](ivdnirc/run_ivdnirc_local.bat) puts the CUDA 11.8 DLLs on PATH for the process and sets the working directory to `Falcor\Source\Mogwai`. `DummyNeuralNetwork` reads `<parent of cwd>\RenderPasses\DummyNeuralNetwork\pyramid_config.json`, which assumes Visual Studio's debugging directory. [ivdnirc/run_ivdnirc.py](ivdnirc/run_ivdnirc.py) builds the release's `mgpt_flip.py` graph, loads `XB_SCENE` (default `Arcade/Arcade.pyscene`), captures `DummyPass.dst` frames and exits:
```
set XB_OUT=<dir>& set XB_NAME=arcade& set XB_FRAMES=10,60,120
run_ivdnirc_local.bat --script=C:\Projects\ReST-GI\experiments\external_baselines\ivdnirc\run_ivdnirc.py --logfile=<dir>\arcade.log
```
**Run one instance at a time.** `Resource::getSharedApiHandle` creates *named* shared handles, so a second concurrent Mogwai fails with "failed to create shared handle".

**Smoke (2026-12-20):** Arcade, 1080p, frames 10 / 60 / 120 captured, no errors, 95 s including shader compilation. The images are 1-spp path-traced frames (accumulation off in `mgpt_flip.py`). Whether the NIRC cache path is active with the script defaults was not checked. Evidence: `results/extbase_setup/ivdnirc_smoke/`.

**Toward the paper:** the paper's scenes and references are not in the release. The scenes acquired for NIRCPython (registry) can be passed as `XB_SCENE` if Falcor 4.4's importers accept them; this has not been tried.

## ReSTIR PT Enhanced

**Paper:** Lin, Kettunen, Wyman, "ReSTIR PT Enhanced: Algorithmic Advances for Faster and More Robust ReSTIR Path Tracing", I3D 2026 (PACMCGIT 9, art. 13, DOI 10.1145/3804494). The project page (research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/) links paper, supplemental and video, and no code.

**Correction, 2026-12-30: the author's code exists.** Falcor 9.0 (released 2026-09-21 by DQLin, commit 759aad03 by Daqi Lin; missed when the two trees below were fetched on 2026-12-22) adds ReSTIR PT Enhanced and Area ReSTIR to `PathTracer`: module `Source/Modules/ReSTIRPathTracing`, graph `scripts/PathTracerReSTIRPT.py`. Found there: paired (reciprocal) neighbours and direct light in the same reservoirs, both on by default; the footprint criterion for reconnection; duplication maps, off by default (`enableDupMapMCapDownweighting`) and not switched on by the graph. The project page still links no code.

- Code: `C:/Projects/ReSTIR_PT_Enhanced_Falcor9` = github.com/NVIDIAGameWorks/Falcor, tag 9.0, shallow clone of 2026-12-30, no local change. (`C:/Projects/Falcor`, a clone of 2026-11-24 without submodules, is the same commit and was left alone.)
- Setup: [restirpt_enhanced/setup_falcor9_local.bat](restirpt_enhanced/setup_falcor9_local.bat), with a packman cache of its own, `C:/Users/dna10/xb_tools/packman-repo-falcor9` (4.0 GB). CMake fetches DLSS, the Agility SDK, DXC and NVAPI into the build tree.
- Build: [restirpt_enhanced/build_falcor9_local.bat](restirpt_enhanced/build_falcor9_local.bat) (Release, 8 jobs, 176 s, 4.8 GB of RAM at most). Output `build/windows-ninja-msvc/bin/Release`. The OptiX SDK is not there (`FALCOR_HAS_OPTIX: OFF`), so the `OptixDenoiser` pass is missing; NRD and DLSS are built. Logs `results/extbase_setup/falcor9_*.log`.
- Not run: Slang shaders are compiled at the first launch, so the build says nothing about them.
- Dining Room: `MitsubaImporter` knows every type of BSDF, emitter and shape that the scene uses, but warns and goes on without `nonlinear` (true on all 7 `roughplastic`) and any distribution but its own (6 of the materials are `beckmann`). The pixel filter was not looked at. Not loaded yet, not compared with Mitsuba.

**Implementation in the RTXDI SDK.** RTXDI 3.0 (2026-03-10, commit 274141af, from Daqi Lin's RTXDI fork) added ReSTIR PT. `Doc/RestirPT.md` cites the Enhanced paper for the footprint reconnection criterion (`--restirPT.reconnection.reconnectionMode FOOTPRINT`) and for duplication-based history reduction (`--restirPT.temporalResampling.duplicationBasedHistoryReduction 1`). Whether every technique of the paper is in the SDK is not checked. It is an SDK sample, not the paper's research code. License: NVIDIA RTX SDKs license.

- Code: `C:/Projects/ReSTIR_PT_Enhanced_RTXDI` = github.com/NVIDIA-RTX/RTXDI @ v3.2.0 (fdbd9b3), recursive clone, 12 submodules, `Assets/Media` LFS (462 files: Bistro, BistroMirror, Arcade, Cornell Box), 5.8 GB.
- Build (PowerShell, cmake from `xb_tools`; quote the `-D` argument, PowerShell splits `=3.5` otherwise):
```
$env:CL = "/wd4819"
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
cmake --build build --config Release --parallel 16
```
- Run (from `build/bin`; `--profiling.saveFile` saves frame `--profiling.saveFrame` and should exit):
```
FullSample.exe --device.vk 1 --scene.asset CornellBox --denoiser.mode OFF --lighting.indirectMode RESTIRPT --device.backBufferWidth 1280 --device.backBufferHeight 720 --profiling.saveFrame 120 --profiling.saveFile <out.png>
```

**Smoke (2026-12-22): PARTIAL.**
- D3D12 (default): `CreateWindowDeviceAndSwapChain` fails ("Cannot initialize a D3D12 graphics device", no further reason logged), and the process then waits without a window. The failing step is not identified.
- Vulkan, Cornell Box, denoiser off: frame 120 saved (`cornell_vk_restirpt_f120.png`, plausible indirect light), but the process did not exit afterwards (one core busy, no window handle) and was stopped after 90 s.
- Vulkan, Bistro, default denoiser: all textures load, then no progress after "Initializing NRD integration..." within 2–5 min. Bistro with the denoiser off was not tried.
- From 12:51 another ReST-GI job shared the GPU, so the last Bistro run and the Cornell run were not on an idle GPU. Testing stopped there.
- Logs and images: `results/extbase_setup/restirpt_enhanced_smoke/`; build logs `results/extbase_setup/rtxdi_*.log`.

**Third-party implementation:** `C:/Projects/ReSTIR_PT_Enhanced_EvanLuo42` = github.com/EvanLuo42/ReSTIR-PT-Enhanced @ b6d30d9 (single commit 2026-08-21, no license file detected by GitHub). It is a Falcor 8.0 tree with `Source/RenderPasses/ReSTIRPTPass` and `scripts/ReSTIRPT.py` (options include duplication map, vector weights, dual motion, forced NEE reconnect, presampled lights). Not an NVIDIA or author release.

- Setup: [restirpt_enhanced/setup_evanluo_local.bat](restirpt_enhanced/setup_evanluo_local.bat) runs the checkout's `setup.bat` (git submodules, packman pull, `.vscode` copy) with `PM_PACKAGES_ROOT=C:/Users/dna10/xb_tools/packman-repo-ptenh` (4.4 GB), so the shared `C:/packman-repo` used by the other Falcor checkouts is not touched. packman uses its own Python; no system setting changes. The optional conda `environment.yml` (PyTorch interop) is not used.
- Build: [restirpt_enhanced/build_evanluo_local.bat](restirpt_enhanced/build_evanluo_local.bat), the NIRCPython route (packman CMake + Ninja preset `windows-ninja-msvc`, VS2022 x64, CUDA 12.8, all variables local to the cmd process). Output `build/windows-ninja-msvc/bin/Release` (Mogwai.exe, plugins incl. `ReSTIRPTPass.dll`).
- Both wrappers clear `NoDefaultCurrentDirectoryInExePath`, which the agent shell sets to 1; with it set, cmd does not find batch files in the current directory.
- Run (not done yet): Mogwai with `scripts/ReSTIRPT.py` (graph VBufferRT → ReSTIRPTPass → DLSS (disabled) → AccumulatePass (disabled) → ToneMapper). Not run on 2026-12-22 because another ReST-GI job was using the GPU.

