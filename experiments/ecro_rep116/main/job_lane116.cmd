@echo off
rem WL116 final training lane: job_lane116.cmd SSS_ARM LR3_ARM   (realizations 0..5 each, in order; an existing final model is
rem skipped, never replaced). Started by job_chainT116.cmd after the protocol freeze and the references (VRAM budget).
set R=C:\Projects\rep116
set M=C:\Projects\rep116\repo\results\ecro_rep116\models
for %%K in (0 1 2 3 4 5) do (
  if not exist %M%\%1_r%%K.pt call %R%\py116.cmd %R%\log_train_%1_r%%K.log train_r116.py %1 %%K
)
for %%K in (0 1 2 3 4 5) do (
  if not exist %M%\%2_r%%K.pt call %R%\pyl3_116.cmd %R%\log_train_%2_r%%K.log train_r116.py %2 %%K
)
echo DONE > %R%\lane_%1.status
