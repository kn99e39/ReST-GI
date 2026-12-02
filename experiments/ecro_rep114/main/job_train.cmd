@echo off
rem WL114 final training queue: job_train.cmd QUEUE ARM1 R1 ARM2 R2 ...  (sequential within a queue)
set Q=%1
shift
:loop
if "%1"=="" goto done
call C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\train_%1_r%2.log train_r114.py %1 %2
shift
shift
goto loop
:done
echo DONE > C:\Projects\rep114\logs\train_%Q%.status
