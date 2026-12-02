@echo off
rem WL115 post-training chain L (Main-side, no decisions): LR3 references (primary, 512 x 512, 1280 x 720; resumable) after the
rem sealed115 references and both U queues, then the LR3 evaluation once the R3U_LR3 queue is done.
set R=C:\Projects\rep115
:w1
if not exist %R%\refs_sss.status goto s1
if not exist %R%\queue_U.status goto s1
if not exist %R%\queue_U_LR3.status goto s1
goto r1
:s1
ping -n 121 127.0.0.1 >nul
goto w1
:r1
call %R%\pyl3.cmd %R%\log_lr3_refs2.log data_lr3_r115.py refs
call %R%\pyl3.cmd %R%\log_lr3_refs512.log data_lr3_r115.py refs --res 512 512
call %R%\pyl3.cmd %R%\log_lr3_refs720.log data_lr3_r115.py refs --res 1280 720
echo DONE > %R%\refsL.status
:w2
if exist %R%\queue_R3U_LR3.status goto e2
ping -n 121 127.0.0.1 >nul
goto w2
:e2
call %R%\pyl3.cmd %R%\log_eval_lr3.log eval_lr3_r115.py
call %R%\pyl3.cmd %R%\log_eval_lr3_512.log eval_lr3_r115.py --res 512 512
call %R%\pyl3.cmd %R%\log_eval_lr3_720.log eval_lr3_r115.py --res 1280 720
echo DONE > %R%\evalL.status
