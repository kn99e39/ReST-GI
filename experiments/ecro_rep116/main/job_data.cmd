@echo off
rem WL116 descriptor fields of the training / validation views (SSS and LR3 in parallel streams launched separately)
if "%1"=="sss" call C:\Projects\rep116\py116.cmd C:\Projects\rep116\log_data_sss.log data_r116.py --scene sss
if "%1"=="lr3" call C:\Projects\rep116\pyl3_116.cmd C:\Projects\rep116\log_data_lr3.log data_r116.py --scene lr3
echo DONE > C:\Projects\rep116\data_%1.status
