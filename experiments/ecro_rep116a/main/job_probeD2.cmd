@echo off
rem WL116A Stage D diagnosis (amendment D2): the probe with feature / relation splits per candidate (development views only)
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_D_diag_sss.log probeD_r116a.py --scene sss --reps 8 --diag
call %R%\pyl3_116a.cmd %R%\log_D_diag_lr3.log probeD_r116a.py --scene lr3 --reps 8 --diag
echo DONE > %R%\probeD2.status
