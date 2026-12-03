@echo off
rem WL116 development training (Stage E): job_devtrain.cmd ARM REALIZATION WRAPPER   (models -> results\ecro_rep116\models_dev)
set REP116_MODELS=models_dev
call C:\Projects\rep116\%3.cmd C:\Projects\rep116\log_dev_%1_r%2.log train_r116.py %1 %2
echo DONE > C:\Projects\rep116\dev_%1_r%2.status
