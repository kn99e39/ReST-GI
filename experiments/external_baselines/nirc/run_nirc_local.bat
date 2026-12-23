@echo off
rem NIRCPython local runner: NIRC venv (packman CPython 3.10.11, torch 2.7.1 cu128) + Falcor 7 build on PATH/PYTHONPATH.
rem Usage: run_nirc_local.bat <script.py> [args]   or   run_nirc_local.bat -m jupyter nbconvert --to notebook --execute ...
set "FALCOR_DIR=C:\Projects\NIRC_NIRCPython\build\windows-ninja-msvc\bin\Release"
set "PATH=%FALCOR_DIR%;C:\Users\dna10\xb_envs\nirc\Scripts;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"
set "PYTHONPATH=%FALCOR_DIR%\python;%PYTHONPATH%"
set PYTHONUTF8=1
C:\Users\dna10\xb_envs\nirc\Scripts\python.exe %*
