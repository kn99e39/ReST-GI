@echo off
rem WL116A analysis + figures rerun (analysis read fix: the timing JSON's 'checkpoints' entry has a 'T' key)
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_F_analyze2.log analyze_r116a.py
call %R%\py116a.cmd %R%\log_F_figs2.log figs_r116a.py C:\Projects\rep116a\figs116a
echo DONE > %R%\final2.status
