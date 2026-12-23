@echo off
rem DNR local runner. Runs inside the hash-registered pristine release (dynamic-neural-radiosity @ 010d39a) without
rem writing into it (no bytecode); give -o an absolute path outside the tree.
rem Usage: run_dnr_local.bat render_img.py -t LHS -s 1 -m pretrained_model\dining-room\model.pth -o C:\...\out.exr
set "DNR_REPO=C:\Users\dna10\ReST-GI-Datasets\external\original\dnr_repo\repo"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=C:\Users\dna10\xb_src\build\mitsuba-3.5.0-cuda_rgb\Release;%CUDA_PATH%\bin;%PATH%"
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
pushd "%DNR_REPO%"
C:\Users\dna10\xb_envs\dnr\Scripts\python.exe %*
set RC=%ERRORLEVEL%
popd
exit /b %RC%
