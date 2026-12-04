@echo off
rem WL116A wrapper on Main (LR3 practical scene, Mitsuba 3.6.4 TransGI env): pyl3_116a.cmd LOGFILE script args...
set PYTHONUTF8=1
set PYTHONPATH=C:\Projects\recon111\pylib
set CC=C:\Projects\recon111\pylib\triton\runtime\tcc\tcc.exe
set REP116A_OUT=C:\Projects\rep116a\repo\results\ecro_rep116a
set REP116_OUT=C:\Projects\rep116\repo\results\ecro_rep116
set REP115_OUT=C:\Projects\rep115\repo\results\ecro_rep115
set REP114_OUT=C:\Projects\rep114\repo\results\ecro_rep114
if defined REP116_OUT_OVERRIDE set REP116_OUT=%REP116_OUT_OVERRIDE%
set MPLCONFIGDIR=C:\Projects\rep116a\mpl
cd /d C:\Projects\rep116a\repo\experiments\ecro_rep116a
set LOGF=%1
set ARGS=
shift
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
%PYPRE% C:\Projects\TransGI_Reproduction\.venv\Scripts\python.exe -B %ARGS% > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
