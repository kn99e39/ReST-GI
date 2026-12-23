@echo off
rem tiny-cuda-nn torch bindings for the NIRC venv (Python 3.10). NIRC's README pins no tcnn revision; master 3daa6e5
rem is the first checked-out revision whose setup.py targets sm_120 with CUDA 12.8 (c91138b clamps to 90). /bigobj: encoding.cu exceeds the default COFF section limit (C1128).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.38 >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "CUDA_HOME=%CUDA_PATH%"
set "PATH=C:\Users\dna10\xb_envs\nirc\Scripts;C:\Users\dna10\xb_tools\Scripts;%CUDA_PATH%\bin;%PATH%"
set CL=/wd4819 /bigobj
set TCNN_CUDA_ARCHITECTURES=120
set "SRC=C:\Users\dna10\xb_src\tiny-cuda-nn-3daa6e5"
if not exist "%SRC%" git -C C:\Users\dna10\xb_src\tiny-cuda-nn worktree add "%SRC%" 3daa6e5 || exit /b 1
git -C "%SRC%" submodule update --init --recursive || exit /b 1
C:\Users\dna10\xb_envs\nirc\Scripts\python.exe -m pip install -q wheel ninja "setuptools<70" || exit /b 1
cd /d "%SRC%\bindings\torch"
C:\Users\dna10\xb_envs\nirc\Scripts\python.exe -m pip install --no-build-isolation . || exit /b 1
C:\Users\dna10\xb_envs\nirc\Scripts\python.exe -c "import torch,tinycudann as t; e=t.NetworkWithInputEncoding(3,3,{'otype':'HashGrid'},{'otype':'FullyFusedMLP','n_neurons':64,'n_hidden_layers':2}); print('tcnn ok', e(torch.rand(128,3,device='cuda')).shape)"
