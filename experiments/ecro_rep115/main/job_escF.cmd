@echo off
rem WL115 after both escalations: keep the pre-escalation analysis and log, then analysis, figures and package again.
set R=C:\Projects\rep115
set O=%R%\repo\results\ecro_rep115
:w1
if not exist %R%\escS.status goto s1
if not exist %R%\escL.status goto s1
goto t1
:s1
ping -n 31 127.0.0.1 >nul
goto w1
:t1
if not exist %O%\analysis_pre_escalation xcopy /E /I /Q %O%\analysis %O%\analysis_pre_escalation >nul
copy /Y %R%\log_analyze.log %R%\log_analyze_pre_escalation.log >nul
if exist %R%\final.status move /Y %R%\final.status %R%\final_pre_escalation.status >nul
call %R%\job_final.cmd
