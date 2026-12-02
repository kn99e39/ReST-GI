@echo off
rem WL115 controlled-fixture evaluation shard: job_eval_sss.cmd I N   (CAR1, every set; resumable)
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_eval_sss_%1.log eval_r115.py --shard %1 %2
echo DONE > C:\Projects\rep115\eval_sss_%1.status
