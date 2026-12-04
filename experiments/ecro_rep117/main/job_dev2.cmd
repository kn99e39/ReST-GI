@echo off
set R=C:\Projects\rep117
call %R%\py117.cmd %R%\log_dev2_test_sss.log test_r117.py --scene sss
call %R%\py117.cmd %R%\log_dev2_test_lr3.log test_r117.py --scene lr3
echo DONE > %R%\dev2.status
