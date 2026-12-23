# Build the DNR (Dynamic Neural Radiosity, SIGGRAPH Asia 2024) runtime on the local Windows PC (RTX 5080).
#   venv   : C:\Users\dna10\xb_envs\dnr   (system CPython 3.11, torch 2.7.1+cu128; torch 2.1 has no sm_120 support)
#   mitsuba: official v3.5.0 (= DNR submodule pin 4577713), variants scalar_rgb + cuda_rgb, VS2022 Community, MSVC 14.38
#            (MSVC 14.44 STL breaks Mitsuba 3.5.0 src/core/thread.cpp)
#   tcnn   : tiny-cuda-nn torch bindings at $TcnnRef, CUDA 12.8, arch 120
# Run:  powershell -ExecutionPolicy Bypass -File build_local.ps1   (writes progress to $Log)
param(
  [string]$Src = "C:\Users\dna10\xb_src",
  [string]$Env = "C:\Users\dna10\xb_envs\dnr",
  [string]$TcnnRef = "c91138b",
  [string]$Log = "C:\Projects\ReST-GI\results\extbase_setup\dnr_build_local.log"
)
$ErrorActionPreference = "Continue"   # native tools write warnings to stderr; failures are checked via $LASTEXITCODE
function Step($m) { "$(Get-Date -Format s) $m" | Tee-Object -FilePath $Log -Append }
$cmake = "C:\Users\dna10\xb_tools\Scripts\cmake.exe"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
$env:CL = "/wd4819"   # Korean code page 949 warning in third-party headers
$env:CMAKE_POLICY_VERSION_MINIMUM = "3.5"   # CMake 4.x refuses Mitsuba 3.5's sub-scripts (bin2c.cmake) otherwise

Step "venv"
if (-not (Test-Path "$Env\Scripts\python.exe")) { python -m venv $Env }
$py = "$Env\Scripts\python.exe"
& $py -m pip install -q --upgrade pip wheel ninja "setuptools<70"   # tcnn setup.py imports pkg_resources
& $py -m pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -q "numpy<2" tqdm matplotlib tensorboard imgui pyopengl
& $py -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" | Tee-Object -FilePath $Log -Append

Step "mitsuba 3.5.0 cuda_rgb"
$mb = "$Src\build\mitsuba-3.5.0-cuda_rgb"
if (-not (Test-Path "$mb\.build_done")) {
  & $cmake -S "$Src\mitsuba3-v3.5.0" -B $mb -G "Visual Studio 17 2022" -A x64 -T "version=14.38" "-DCMAKE_GENERATOR_INSTANCE=C:/Program Files/Microsoft Visual Studio/2022/Community" "-DMI_DEFAULT_VARIANTS=scalar_rgb;cuda_rgb" "-DPython_EXECUTABLE=$py" "-DCMAKE_POLICY_VERSION_MINIMUM=3.5" 2>&1 | Out-File -Append $Log
  if ($LASTEXITCODE -ne 0) { throw "mitsuba configure failed" }
  & $cmake --build $mb --config Release --parallel 16 2>&1 | Out-File -Append $Log
  if ($LASTEXITCODE -ne 0) { throw "mitsuba build failed" }
  New-Item -ItemType File "$mb\.build_done" | Out-Null
}
# Make the build importable from the venv (setpath equivalent): a .pth file pointing at the build's python dir
$site = & $py -c "import site; print(site.getsitepackages()[-1])"
Set-Content -Path "$site\mitsuba_350_cuda_rgb.pth" -Value "$mb\Release\python"
& $py -c "import os; os.add_dll_directory(r'$mb\Release'); import mitsuba as mi; mi.set_variant('cuda_rgb'); print('mitsuba', mi.__version__, mi.variants())" | Tee-Object -FilePath $Log -Append

Step "tiny-cuda-nn $TcnnRef"
Push-Location "$Src\tiny-cuda-nn"
git checkout -q -f $TcnnRef
git submodule update --init --recursive -f
git log -1 --format="tcnn %h %ad %s" --date=short | Tee-Object -FilePath $Log -Append
Pop-Location
$env:TCNN_CUDA_ARCHITECTURES = "120"
Push-Location "$Src\tiny-cuda-nn\bindings\torch"
& $py -m pip install -q --no-build-isolation . 2>&1 | Out-File -Append $Log
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "tcnn build failed" }
Pop-Location
& $py -c "import torch, tinycudann as tcnn; m=tcnn.Network(16,3,{'otype':'CutlassMLP','activation':'ReLU','output_activation':'None','n_neurons':64,'n_hidden_layers':2}); print('tcnn ok', m(torch.rand(128,16,device='cuda')).shape)" | Tee-Object -FilePath $Log -Append
Step "done"
