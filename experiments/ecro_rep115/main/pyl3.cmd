@echo off
rem WL115 wrapper on Main (LR3 practical scene, Mitsuba 3.6.4 TransGI env): pyl3.cmd LOGFILE script args...
set PYTHONUTF8=1
set PYTHONPATH=C:\Projects\recon111\pylib
set CC=C:\Projects\recon111\pylib\triton\runtime\tcc\tcc.exe
set REP115_OUT=C:\Projects\rep115\repo\results\ecro_rep115
set REP114_OUT=C:\Projects\rep114\repo\results\ecro_rep114
set MPLCONFIGDIR=C:\Projects\rep115\mpl
cd /d C:\Projects\rep115\repo\experiments\ecro_rep115
set LOGF=%1
shift
C:\Projects\TransGI_Reproduction\.venv\Scripts\python.exe -B %1 %2 %3 %4 %5 %6 %7 %8 %9 > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
