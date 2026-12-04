@echo off
rem WL117 (Denoise_Reconstructor) wrapper on Main, HISTORICAL SSS runtime (ECRO cu128 venv, Mitsuba 3.5.1 / Dr.Jit 0.4.6):
rem pyh117.cmd LOGFILE script args...
set PYTHONUTF8=1
set PYTHONPATH=C:\Projects\recon111\pylib
set CC=C:\Projects\recon111\pylib\triton\runtime\tcc\tcc.exe
set RT117_MI_DIR=C:\Projects\ReST-GI\external\mi39_dyn101
set DYN101_MI_DIR=C:\Projects\ReST-GI\external\mi39_dyn101
set DYN101_MI_VERSION=3.9.1
set WL117_LR3_XML=C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml
set REP115_LR3_XML=C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml
set REP117_OUT=C:\Projects\rep117\repo\results\ecro_rep117
set REP116A_OUT=C:\Projects\rep116a\repo\results\ecro_rep116a
set REP116_OUT=C:\Projects\rep116\repo\results\ecro_rep116
set REP115_OUT=C:\Projects\rep115\repo\results\ecro_rep115
set REP114_OUT=C:\Projects\rep114\repo\results\ecro_rep114
set MPLCONFIGDIR=C:\Projects\rep117\mpl
cd /d C:\Projects\rep117\repo\experiments\ecro_rep117
set LOGF=%1
set ARGS=
shift
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
%PYPRE% C:\Projects\ReST-GI\external\8dna26\.venv-cu128\Scripts\python.exe -B %ARGS% > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
