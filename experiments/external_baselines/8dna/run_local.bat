@echo off
rem 8DNA (SIGGRAPH 2026) local runner on the Windows PC (RTX 5080).
rem Loads the VS2022 x64 toolchain (torch JIT-builds/loads cu8dna_ext with cl + nvcc), CUDA 12.8,
rem the 8DNA venv (torch 2.8 cu128, Mitsuba 3.5.1) and ninja, then runs the WL21A render script.
rem VCallRecord must be on (--vcall 1): with it off, Dr.Jit 0.4.6 dispatch hangs on this GPU above 8192 lanes (WL21).
rem Usage: run_local.bat --asset seal --method neural --spp 128 --res 800 --out <dir> [--rep N]
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=C:\Projects\8DNA_8dna26\.venv-cu128\Scripts;%CUDA_HOME%\bin;%PATH%"
set PYTHONUTF8=1
set TORCH_CUDA_ARCH_LIST=12.0
python -u C:\Projects\ReST-GI\experiments\8dna_public_repro21a\render.py --upstream C:\Projects\8DNA_8dna26 --vcall 1 %*
