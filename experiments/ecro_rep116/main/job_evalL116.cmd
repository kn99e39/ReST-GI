@echo off
rem WL116 LR3 evaluation (all final LR3 models; R3U anchors): decision final116, continuity (WL115 final, V0)
set R=C:\Projects\rep116
call %R%\pyl3_116.cmd %R%\log_eval_lr3_dec.log eval_r116.py --scene lr3 --set final116 --spp 1 2 4 8 --anchors
call %R%\pyl3_116.cmd %R%\log_eval_lr3_cont.log eval_r116.py --scene lr3 --set final hist --spp 4 --anchors
echo DONE > %R%\evalL.status
