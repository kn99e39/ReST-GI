@echo off
rem Build NIRCPython (Neural Two-Level Monte Carlo, EG 2025; Falcor 7 based) on the local Windows PC.
rem Uses the repo's packman CMake 3.22 + Ninja, the VS2022 x64 toolchain and CUDA 12.8 nvcc
rem (CUDA 12.8 has no VS integration installed here, so the VS-generator preset is not used).
rem Prerequisite: setup.bat already ran (packman dependencies fetched).
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set CL=/wd4819
cd /d C:\Projects\NIRC_NIRCPython
tools\.packman\cmake\bin\cmake.exe --preset windows-ninja-msvc
if errorlevel 1 exit /b 1
tools\.packman\cmake\bin\cmake.exe --build --preset windows-ninja-msvc-release
exit /b %errorlevel%
