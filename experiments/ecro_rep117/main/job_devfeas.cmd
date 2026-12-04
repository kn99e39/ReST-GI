@echo off
rem WL117 development feasibility (never evidence)
set R=C:\Projects\rep117
call %R%\py117.cmd %R%\log_devfeas_sss.log devfeas_r117.py sss
call %R%\py117.cmd %R%\log_devfeas_lr3.log devfeas_r117.py lr3
echo DONE > %R%\devfeas.status
