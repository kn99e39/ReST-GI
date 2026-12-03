@echo off
rem WL116 Stage E validation of the refinement: after the refined T_r0 development training, development evaluation (refined T_r0,
rem G_r0 = G1_r0, first-candidate T1_r0 / D1_r0, U_r0..5) and analysis
set R=C:\Projects\rep116
:w1
if exist %R%\dev_T_r0.status goto go
ping -n 31 127.0.0.1 >nul
goto w1
:go
set REP116_MODELS=models_dev
call %R%\py116.cmd %R%\log_deveval2_sss.log eval_r116.py --scene sss --set dev --spp 4 --reps 8 --out eval_dev2
call %R%\py116.cmd %R%\log_devan2_sss.log devan_r116.py --scene sss --eval eval_dev2
echo DONE > %R%\deveval2_sss.status
