@echo off
rem WL116 training-contract check (init / first batch identity against WL115 U_k); no weights saved
call C:\Projects\rep116\py116.cmd C:\Projects\rep116\log_check.log train_r116.py check
echo DONE > C:\Projects\rep116\check.status
