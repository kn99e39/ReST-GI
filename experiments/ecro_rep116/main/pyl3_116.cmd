@echo off
rem WL116 wrapper on Main (LR3 practical scene, Mitsuba 3.6.4 TransGI env): pyl3_116.cmd LOGFILE script args...
rem Arguments are forwarded with a loop (no eight-argument limit; WL115's wrapper dropped arguments beyond %9).
set PYTHONUTF8=1
set PYTHONPATH=C:\Projects\recon111\pylib
set CC=C:\Projects\recon111\pylib\triton\runtime\tcc\tcc.exe
set REP116_OUT=C:\Projects\rep116\repo\results\ecro_rep116
set REP115_OUT=C:\Projects\rep115\repo\results\ecro_rep115
set REP114_OUT=C:\Projects\rep114\repo\results\ecro_rep114
set MPLCONFIGDIR=C:\Projects\rep116\mpl
cd /d C:\Projects\rep116\repo\experiments\ecro_rep116
set LOGF=%1
set ARGS=
shift
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
C:\Projects\TransGI_Reproduction\.venv\Scripts\python.exe -B %ARGS% > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
