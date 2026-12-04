@echo off
rem WL117 final evidence chain (committed code deployed with deploy117.sh, no --dev overlay; protocol/rep117.json frozen)
set R=C:\Projects\rep117
set O=C:\Projects\rep117\repo\results\ecro_rep117
if not exist %O%\native_main mkdir %O%\native_main
call %R%\pyh117.cmd %R%\log_f_hist_sss.log hist_r117.py --scene sss
call %R%\pyl3h117.cmd %R%\log_f_hist_lr3.log hist_r117.py --scene lr3
call %R%\py117.cmd %R%\log_f_auth.log auth_r117.py
call %R%\py117.cmd %R%\log_f_main_lr3.log ..\ecro_rt117\test117_lr3.py %O%\native_main\main_test117_lr3.json --ref-eval C:\Projects\rep117\inputs\ecro_lr3_114c_eval --spp-hq 512
set RT117_REP_STACK=new
call %R%\py117.cmd %R%\log_f_main_rep.log ..\ecro_rt117\bench117_rep.py %O%\native_main\main_bench117_rep.json --arms CAR1 --quick
set RT117_REP_STACK=
call %R%\py117.cmd %R%\log_f_test_sss.log test_r117.py --scene sss
call %R%\py117.cmd %R%\log_f_test_lr3.log test_r117.py --scene lr3
call %R%\py117.cmd %R%\log_f_refs_lr3.log refs_r117.py --scene lr3
call %R%\py117.cmd %R%\log_f_refchk_sss.log refs_r117.py --scene sss
call %R%\py117.cmd %R%\log_f_refchk_lr3.log refs_r117.py --scene lr3 --check
call %R%\py117.cmd %R%\log_f_rep_sss.log eval_r117.py --scene sss --mode replay --set sealed116 --spp 4
call %R%\py117.cmd %R%\log_f_rep_lr3.log eval_r117.py --scene lr3 --mode replay --set final116 --spp 4
call %R%\py117.cmd %R%\log_f_ev_sss.log eval_r117.py --scene sss --mode fresh --set sealed116 --spp 1 2 4 6 8
call %R%\py117.cmd %R%\log_f_ev_sss_ed.log eval_r117.py --scene sss --mode fresh --set edited --spp 4
call %R%\py117.cmd %R%\log_f_ev_lr3.log eval_r117.py --scene lr3 --mode fresh --set final116 --spp 1 2 4 8
call %R%\py117.cmd %R%\log_f_time_sss.log timing_r117.py --scene sss --gate
call %R%\py117.cmd %R%\log_f_time_lr3.log timing_r117.py --scene lr3 --gate
call %R%\py117.cmd %R%\log_f_analysis.log analyze_r117.py
echo DONE > %R%\final.status
