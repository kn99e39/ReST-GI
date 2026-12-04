@echo off
rem WL117 final evidence, part 2 (Amendment 1 code): LR3 fresh evaluation, then the gated timing of both scenes
set R=C:\Projects\rep117
call %R%\py117.cmd %R%\log_h_ev_lr3.log eval_r117.py --scene lr3 --mode fresh --set final116 --spp 1 2 4 8
call %R%\py117.cmd %R%\log_h_time_sss.log timing_r117.py --scene sss --gate
call %R%\py117.cmd %R%\log_h_time_lr3.log timing_r117.py --scene lr3 --gate
echo DONE > %R%\final2.status
