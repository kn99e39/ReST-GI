@echo off
rem Build the third-party ReSTIR PT Enhanced Falcor 8 tree (github.com/EvanLuo42/ReSTIR-PT-Enhanced) on the local PC.
rem Same route as NIRCPython: the checkout's packman CMake + Ninja, the VS2022 x64 toolchain and CUDA 12.8 nvcc.
rem All variables are local to this cmd process (setlocal); nothing is installed or changed system-wide.
rem Prerequisite: setup_evanluo_local.bat ran (packman dependencies fetched into the checkout / project packman cache).
setlocal
set NoDefaultCurrentDirectoryInExePath=
set "PM_PACKAGES_ROOT=C:\Users\dna10\xb_tools\packman-repo-ptenh"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set CL=/wd4819
cd /d C:\Projects\ReSTIR_PT_Enhanced_EvanLuo42
tools\.packman\cmake\bin\cmake.exe --preset windows-ninja-msvc
if errorlevel 1 exit /b 1
tools\.packman\cmake\bin\cmake.exe --build --preset windows-ninja-msvc-release
exit /b %errorlevel%
