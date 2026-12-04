@echo off
rem WL117 Amendment QC wrapper: pyqc.cmd LOGFILE WORKDIR script args...  (current stack; no REP117 paths: runs either tree A or B)
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set RT117_MI_DIR=C:\Projects\ReST-GI\external\mi39_dyn101
set DYN101_MI_DIR=C:\Projects\ReST-GI\external\mi39_dyn101
set DYN101_MI_VERSION=3.9.1
set WL117_LR3_XML=C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml
set RT117_REP_STACK=new
set LOGF=%1
cd /d %2
set ARGS=
shift
shift
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
C:\Users\dna10\rest_rt117_venv\Scripts\python.exe -B %ARGS% > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
