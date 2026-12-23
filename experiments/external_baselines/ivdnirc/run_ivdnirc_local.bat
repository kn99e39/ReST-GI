@echo off
rem IVD-NIRC Mogwai runner: puts the user-local CUDA 11.8 runtime DLLs on PATH for this process only.
rem Usage: run_ivdnirc_local.bat [--script=<file>] [--logfile=<log>]   (XB_* env vars as in run_ivdnirc.py)
set "PATH=C:\Users\dna10\xb_tools\cuda-11.8\bin;%PATH%"
rem Working directory must be Falcor\Source\Mogwai: DummyNeuralNetwork reads <parent of cwd>\RenderPasses\DummyNeuralNetwork\pyramid_config.json
rem (the release assumes Visual Studio's default debugging directory).
pushd C:\Projects\NIRC_IVD-NIRC\Falcor\Source\Mogwai
..\..\Bin\x64\Release\Mogwai.exe %*
set RC=%ERRORLEVEL%
popd
exit /b %RC%
