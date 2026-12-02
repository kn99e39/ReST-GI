@echo off
rem WL115 timing (exclusive GPU: run with nothing else of this batch running)
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_timing.log timing_r115.py
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_timing_lr3.log timing_lr3_r115.py
echo DONE > C:\Projects\rep115\timing.status
