@echo off
rem WL116A Stage D development probe (amendment D1): development views only, existing checkpoints, no retraining
set R=C:\Projects\rep116a
if exist %R%\probeD.stopwatch del %R%\probeD.stopwatch
start "" /b cmd /c %R%\gpuwatch116a.cmd %R%\gpu_watch_probeD.txt %R%\probeD.stopwatch 30
call %R%\py116a.cmd %R%\log_D_probe_sss.log probeD_r116a.py --scene sss --reps 8
call %R%\pyl3_116a.cmd %R%\log_D_probe_lr3.log probeD_r116a.py --scene lr3 --reps 8
echo STOP > %R%\probeD.stopwatch
echo DONE > %R%\probeD.status
