@echo off
call C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\escalate.log escalate_r114.py S10 S13
call C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\eval_escalated.log eval_r114.py --car CAR1 --sets sealed --only S10 S13
call C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\analyze2.log analyze_r114.py
echo DONE > C:\Projects\rep114\logs\escalate.status
