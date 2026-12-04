@echo off
rem WL117 analysis, reviewer images / figures and package (tree repo3), after the part-2 evidence job
set R=C:\Projects\rep117
:wait
if exist %R%\final2.status goto go
ping -n 31 127.0.0.1 >nul
goto wait
:go
call %R%\py117c.cmd %R%\log_k_analysis.log analyze_r117.py
call %R%\py117c.cmd %R%\log_k_vis_sss.log vis_r117.py --scene sss
call %R%\py117c.cmd %R%\log_k_vis_lr3.log vis_r117.py --scene lr3
call %R%\py117c.cmd %R%\log_k_figs.log figs_r117.py C:\Projects\rep117\repo\results\ecro_rep117\figs117
call %R%\py117c.cmd %R%\log_k_package.log package_r117.py
echo DONE > %R%\final3.status
