@echo off
rem WL116 Stage B (development diagnostics, LR3): development views, then aggregation
call C:\Projects\rep116\pyl3_116.cmd C:\Projects\rep116\log_stageB_lr3.log stageB_lr3_r116.py %*
call C:\Projects\rep116\pyl3_116.cmd C:\Projects\rep116\log_stageB_lr3_agg.log stageB_r116.py --aggregate --scene lr3
echo DONE > C:\Projects\rep116\stageB_lr3.status
