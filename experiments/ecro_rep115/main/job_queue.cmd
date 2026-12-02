@echo off
rem WL115 final training queue: job_queue.cmd ARM  (realizations 0..5 in order; an existing final model is skipped, never replaced)
set ARM=%1
for %%K in (0 1 2 3 4 5) do (
  if not exist C:\Projects\rep115\repo\results\ecro_rep115\models\%ARM%_r%%K.pt (
    call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_train_%ARM%_r%%K.log train_r115.py %ARM% %%K
  )
)
echo DONE > C:\Projects\rep115\queue_%ARM%.status
