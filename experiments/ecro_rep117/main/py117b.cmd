@echo off
rem WL117 wrapper for the second deployment tree C:\Projects\rep117\repo2 (Amendment 1 code; the first tree was in use by a running job)
rem py117.cmd LOGFILE script args...
set PYTHONUTF8=1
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
cd /d C:\Projects\rep117\repo2\experiments\ecro_rep117
set LOGF=%1
set ARGS=
shift
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
%PYPRE% C:\Users\dna10\rest_rt117_venv\Scripts\python.exe -B %ARGS% > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
