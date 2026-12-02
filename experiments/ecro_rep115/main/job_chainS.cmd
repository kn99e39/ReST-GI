@echo off
rem WL115 post-training chain S (Main-side, no decisions). Status-gated so that at most three GPU processes of this batch run
rem at once on the 16 GB card: the first sealed115 references run stalled (X01, 7 h) under VRAM oversubscription next to three
rem trainings and was stopped (X00 and aux_X01 complete; resumable). References once one U queue is done, then the
rem controlled-fixture evaluation (both shards, sequential) and CAR2 once both U queues are done.
set R=C:\Projects\rep115
:w1
if exist %R%\queue_U.status goto r1
if exist %R%\queue_U_LR3.status goto r1
ping -n 121 127.0.0.1 >nul
goto w1
:r1
call %R%\py115.cmd %R%\log_refs_sss3.log refs_r115.py
echo DONE > %R%\refs_sss.status
:w2
if not exist %R%\queue_U.status goto s2
if not exist %R%\queue_U_LR3.status goto s2
goto e2
:s2
ping -n 121 127.0.0.1 >nul
goto w2
:e2
call %R%\py115.cmd %R%\log_eval_sss_0.log eval_r115.py --shard 0 2
call %R%\py115.cmd %R%\log_eval_sss_1.log eval_r115.py --shard 1 2
call %R%\py115.cmd %R%\log_eval_car2.log eval_r115.py --car CAR2
echo DONE > %R%\evalS.status
