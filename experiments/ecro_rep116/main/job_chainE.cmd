@echo off
rem WL116 Stage E chain: after the three SSS development trainings, development evaluation and analysis (no decisions)
set R=C:\Projects\rep116
:w1
if not exist %R%\dev_T_r0.status goto s1
if not exist %R%\dev_G_r0.status goto s1
if not exist %R%\dev_D_r0.status goto s1
goto go
:s1
ping -n 31 127.0.0.1 >nul
goto w1
:go
set REP116_MODELS=models_dev
call %R%\py116.cmd %R%\log_deveval_sss.log eval_r116.py --scene sss --set dev --spp 4 --reps 8 --out eval_dev
call %R%\py116.cmd %R%\log_devan_sss.log devan_r116.py --scene sss --eval eval_dev
echo DONE > %R%\deveval_sss.status
