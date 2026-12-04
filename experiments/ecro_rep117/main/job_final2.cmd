@echo off
rem WL117 final evidence, part 2 (Amendment 1 code, tree repo2): waits for the SSS fallback job (VRAM budget: one evidence job at a time),
rem then the LR3 fresh evaluation (resumes: finished items are skipped) and the gated timing of both scenes
set R=C:\Projects\rep117
:wait
if exist %R%\regen.status goto go
ping -n 31 127.0.0.1 >nul
goto wait
:go
call %R%\py117b.cmd %R%\log_h_ev_lr3b.log eval_r117.py --scene lr3 --mode fresh --set final116 --spp 1 2 4 8
call %R%\py117b.cmd %R%\log_h_time_sss.log timing_r117.py --scene sss --gate
call %R%\py117b.cmd %R%\log_h_time_lr3.log timing_r117.py --scene lr3 --gate
echo DONE > %R%\final2.status
