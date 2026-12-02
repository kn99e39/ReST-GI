@echo off
set REP115_MODELS=models_smoke
set REP115_EVAL=eval_smoke
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_smoke_U.log train_r115.py U 0 --iters 300
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_smoke_UL.log train_r115.py U_LR3 0 --iters 300
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_smoke_R3U.log train_r115.py R3U_LR3 0 --iters 300
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_smoke_eval.log eval_r115.py --sets sealed115 sealed --only X00 S00 --smoke
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_smoke_evallr3.log eval_lr3_r115.py --sets dev --only LD00 --smoke
echo DONE > C:\Projects\rep115\smoke.status
