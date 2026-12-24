@echo off
rem The same as CoFLO.ps1, for cmd.exe (the shell of a plain SSH login on Windows).
setlocal
set PYTHONUTF8=1
cd /d "%~dp0.."
"external\8dna26\.venv-cu128\Scripts\python.exe" -u -m coflo_playground --tailnet %*
