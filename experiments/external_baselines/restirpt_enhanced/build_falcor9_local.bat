@echo off
rem Build Falcor 9.0 (ReSTIR PT Enhanced by the paper's first author) on the local PC. The same route as build_evanluo_local.bat:
rem the checkout's packman CMake + Ninja, the VS2022 x64 toolchain and CUDA 12.8 nvcc. All variables are local to this cmd process.
rem Prerequisite: setup_falcor9_local.bat ran. First argument: number of parallel jobs (default 8).
setlocal
set JOBS=%1
if "%JOBS%"=="" set JOBS=8
set NoDefaultCurrentDirectoryInExePath=
set "PM_PACKAGES_ROOT=C:\Users\dna10\xb_tools\packman-repo-falcor9"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set CL=/wd4819
cd /d C:\Projects\ReSTIR_PT_Enhanced_Falcor9
tools\.packman\cmake\bin\cmake.exe --preset windows-ninja-msvc
if errorlevel 1 exit /b 1
tools\.packman\cmake\bin\cmake.exe --build --preset windows-ninja-msvc-release -j %JOBS%
exit /b %errorlevel%
