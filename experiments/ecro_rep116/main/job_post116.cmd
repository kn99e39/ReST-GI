@echo off
rem WL116 post-analysis rerun after the analyze timing-key read fix (analysis code only; no criterion change): analyze, figs, package
set R=C:\Projects\rep116
if exist %R%\log_analyze.log move /y %R%\log_analyze.log %R%\log_analyze_fail1.log
call %R%\py116.cmd %R%\log_analyze.log analyze_r116.py
call %R%\py116.cmd %R%\log_figs2.log figs_r116.py C:\Projects\rep116\figs116
call %R%\py116.cmd %R%\log_package2.log package_r116.py
echo DONE > %R%\post.status
