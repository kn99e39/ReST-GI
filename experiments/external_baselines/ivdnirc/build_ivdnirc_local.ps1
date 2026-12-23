# IVD-NIRC (Falcor 4.4 + adapted tiny-cuda-nn) local build on VS2022 without a system CUDA 11.x install.
# Prerequisites prepared once (see README "IVD-NIRC"):
#   - CUDA 11.8 redistributable components unpacked to C:\Users\dna10\xb_tools\cuda-11.8 (VS integration under extras\),
#     junctioned as Falcor\Source\Externals\.packman\cuda;
#   - NVAPI R620 clone copied to Falcor\Source\Externals\.packman\nvapi;
#   - vcxproj CUDA 11.8 imports pointed at the .packman integration; D3D12 raytracing-tier check '==' -> '>='.
# The projects read the toolkit from $(CUDA_PATH_V11_3); it is passed as an MSBuild property (no env change).
$env:CL = "/wd4819"
$msb = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe"
$log = "C:\Projects\ReST-GI\results\extbase_setup\ivdnirc_build.log"
& $msb C:\Projects\NIRC_IVD-NIRC\Falcor\Falcor.sln /p:Configuration=ReleaseD3D12 /p:Platform=x64 `
  /p:PlatformToolset=v143 /p:WindowsTargetPlatformVersion=10.0.19041.0 `
  "/p:CUDA_PATH_V11_3=C:\Users\dna10\xb_tools\cuda-11.8" /m /nologo /v:minimal *> $log
"build exit=$LASTEXITCODE"
