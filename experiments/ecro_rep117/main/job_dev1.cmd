@echo off
rem WL117 development run 1 (never evidence): historical dumps, then current-runtime native and execution tests
set R=C:\Projects\rep117
call %R%\pyh117.cmd %R%\log_dev1_hist_sss.log hist_r117.py --scene sss
call %R%\pyl3h117.cmd %R%\log_dev1_hist_lr3.log hist_r117.py --scene lr3
call %R%\py117.cmd %R%\log_dev1_test_sss.log test_r117.py --scene sss
call %R%\py117.cmd %R%\log_dev1_test_lr3.log test_r117.py --scene lr3
echo DONE > %R%\dev1.status
