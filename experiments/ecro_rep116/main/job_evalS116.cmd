@echo off
rem WL116 controlled-fixture evaluation (all final models; anchors): decision, continuity, edits, CAR2
set R=C:\Projects\rep116
call %R%\py116.cmd %R%\log_eval_sss_dec.log eval_r116.py --scene sss --set sealed116 --spp 1 2 4 6 8 --anchors
call %R%\py116.cmd %R%\log_eval_sss_cont.log eval_r116.py --scene sss --set sealed115 sealed dev --spp 4 --anchors
call %R%\py116.cmd %R%\log_eval_sss_edit.log eval_r116.py --scene sss --set edited --spp 1 4 --anchors
call %R%\py116.cmd %R%\log_eval_car2.log eval_r116.py --scene sss --car CAR2 --set sealed --only S00 S02 S04 S06 S08 S10 S12 --spp 1 4
echo DONE > %R%\evalS.status
