@echo off
rem WL117 pre-freeze smoke (dev overlay, dev seeds, reduced rounds; never evidence)
set R=C:\Projects\rep117
set O=C:\Projects\rep117\repo\results\ecro_rep117\smoke
if not exist %O% mkdir %O%
call %R%\py117.cmd %R%\log_smk_auth.log auth_r117.py
call %R%\py117.cmd %R%\log_smk_test_lr3.log test_r117.py --scene lr3
call %R%\py117.cmd %R%\log_smk_test_sss.log test_r117.py --scene sss
call %R%\py117.cmd %R%\log_smk_eval_sss.log eval_r117.py --scene sss --mode dev --set sealed116 --spp 4 --reps 2 --only Y00 --out smoke_eval
call %R%\py117.cmd %R%\log_smk_eval_lr3.log eval_r117.py --scene lr3 --mode dev --set final116 --spp 4 --reps 2 --only LG00 --refs hist --out smoke_eval
call %R%\py117.cmd %R%\log_smk_time_sss.log timing_r117.py --scene sss --rounds 3 --warm 1 --edit-rounds 2 --tag _smoke
call %R%\py117.cmd %R%\log_smk_time_lr3.log timing_r117.py --scene lr3 --rounds 3 --warm 1 --edit-rounds 2 --tag _smoke
call %R%\py117.cmd %R%\log_smk_main_lr3.log ..\ecro_rt117\test117_lr3.py %O%\main_test117_lr3.json --spp-hq 0
set RT117_REP_STACK=new
call %R%\py117.cmd %R%\log_smk_main_rep.log ..\ecro_rt117\bench117_rep.py %O%\main_bench117_rep.json --arms CAR1 --quick
echo DONE > %R%\smoke.status
