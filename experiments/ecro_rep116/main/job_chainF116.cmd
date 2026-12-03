@echo off
rem WL116 post-training chain: both evaluations in parallel once all three lanes are done, then exclusive timing, then analysis
set R=C:\Projects\rep116
:w1
if not exist %R%\lane_T.status goto s1
if not exist %R%\lane_G.status goto s1
if not exist %R%\lane_D.status goto s1
goto e1
:s1
ping -n 61 127.0.0.1 >nul
goto w1
:e1
powershell -NoProfile -ExecutionPolicy Bypass -File %R%\launch.ps1 -Cmd "%R%\job_evalS116.cmd"
powershell -NoProfile -ExecutionPolicy Bypass -File %R%\launch.ps1 -Cmd "%R%\job_evalL116.cmd"
:w2
if not exist %R%\evalS.status goto s2
if not exist %R%\evalL.status goto s2
goto t1
:s2
ping -n 61 127.0.0.1 >nul
goto w2
:t1
call %R%\py116.cmd %R%\log_timing_sss.log timing_r116.py --scene sss
call %R%\pyl3_116.cmd %R%\log_timing_lr3.log timing_r116.py --scene lr3
echo DONE > %R%\timing.status
call %R%\py116.cmd %R%\log_analyze.log analyze_r116.py
call %R%\py116.cmd %R%\log_vis_sss.log vis_r116.py --scene sss
call %R%\pyl3_116.cmd %R%\log_vis_lr3.log vis_r116.py --scene lr3
call %R%\py116.cmd %R%\log_figs.log figs_r116.py C:\Projects\rep116\figs116
call %R%\py116.cmd %R%\log_package.log package_r116.py
echo DONE > %R%\final.status
