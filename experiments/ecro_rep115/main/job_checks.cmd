@echo off
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_check.log train_r115.py check
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_stageC_sss.log stageC_r115.py
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_stageC_lr3.log stageC_lr3_r115.py
echo DONE > C:\Projects\rep115\checks.status
