@echo off
rem WL116: start the three final training lanes once the new sealed references are done (at most three GPU processes)
set R=C:\Projects\rep116
:w1
if exist %R%\refs.status goto go
ping -n 31 127.0.0.1 >nul
goto w1
:go
powershell -NoProfile -ExecutionPolicy Bypass -File %R%\launch.ps1 -Cmd "%R%\job_lane116.cmd T T_LR3"
powershell -NoProfile -ExecutionPolicy Bypass -File %R%\launch.ps1 -Cmd "%R%\job_lane116.cmd G G_LR3"
powershell -NoProfile -ExecutionPolicy Bypass -File %R%\launch.ps1 -Cmd "%R%\job_lane116.cmd D D_LR3"
