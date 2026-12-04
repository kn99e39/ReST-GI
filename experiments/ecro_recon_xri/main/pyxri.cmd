@echo off
rem XRI validation wrapper on the Main host (current runtime: rest_rt117_venv, Mitsuba 3.9.1 / Dr.Jit 1.5.0).
rem   pyxri.cmd LOGFILE WORKDIR RUN script args...
rem Outputs: %XRI_OUTROOT%\RUN (set by the job; default C:\Projects\recon_xri\out). REP117_OUT / REP116A_OUT are fresh folders under it,
rem so no WL117 / WL116A evidence folder is ever written. Checkpoints: the manifest-verified XRI store.
if "%XRI_OUTROOT%"=="" set XRI_OUTROOT=C:\Projects\recon_xri\out
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set RT117_MI_DIR=C:\Projects\ReST-GI\external\mi39_dyn101
set DYN101_MI_DIR=C:\Projects\ReST-GI\external\mi39_dyn101
set DYN101_MI_VERSION=3.9.1
set RT117_REP_STACK=new
set WL117_LR3_XML=C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml
set REP115_LR3_XML=C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml
set XRI_ART=C:\Projects\restgi_artifacts\ecro_recon_xri
set RESTGI_RECON_STORE=%XRI_ART%\store
set REP114_OUT=%XRI_ART%\store\ecro_rep114
set REP115_OUT=%XRI_ART%\store\ecro_rep115
set REP116_OUT=%XRI_ART%\store\ecro_rep116
set XRI_OUT=%XRI_OUTROOT%\%3
set REP117_OUT=%XRI_OUTROOT%\%3\rep117
set REP116A_OUT=%XRI_OUTROOT%\%3\rep116a
set MPLCONFIGDIR=C:\Projects\recon_xri\mpl
if not exist %XRI_OUTROOT%\%3 mkdir %XRI_OUTROOT%\%3
set LOGF=%1
cd /d %2
shift
shift
shift
set ARGS=
:loop
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto loop
:run
C:\Users\dna10\rest_rt117_venv\Scripts\python.exe -B %ARGS% > %LOGF% 2>&1
echo EXIT %ERRORLEVEL% >> %LOGF%
