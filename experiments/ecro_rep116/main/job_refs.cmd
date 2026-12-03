@echo off
rem WL116 references of the new sealed views (SSS sealed116 then LR3 final116; resumable)
call C:\Projects\rep116\py116.cmd C:\Projects\rep116\log_refs_sss.log refs_r116.py --scene sss
call C:\Projects\rep116\pyl3_116.cmd C:\Projects\rep116\log_refs_lr3.log refs_r116.py --scene lr3
echo DONE > C:\Projects\rep116\refs.status
