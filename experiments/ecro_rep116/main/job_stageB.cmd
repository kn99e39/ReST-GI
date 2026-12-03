@echo off
rem WL116 Stage B (development diagnostics, controlled fixture): all development views, then aggregation
call C:\Projects\rep116\py116.cmd C:\Projects\rep116\log_stageB_sss.log stageB_r116.py %*
call C:\Projects\rep116\py116.cmd C:\Projects\rep116\log_stageB_sss_agg.log stageB_r116.py --aggregate
echo DONE > C:\Projects\rep116\stageB_sss.status
