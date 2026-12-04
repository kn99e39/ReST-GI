@echo off
rem WL116A figures (layout fix) and evidence package
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_F_figs3.log figs_r116a.py C:\Projects\rep116a\figs116a
call %R%\py116a.cmd %R%\log_F_package.log package_r116a.py
echo DONE > %R%\package.status
