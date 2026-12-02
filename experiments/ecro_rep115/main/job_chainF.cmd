@echo off
rem WL115 post-evaluation chain F (Main-side, no decisions): exclusive timing once chains S and L are done (nothing else of this
rem batch runs), then analysis, figures and package. Reference escalation, if the analysis requires it, is run afterwards by hand.
set R=C:\Projects\rep115
:w1
if not exist %R%\evalS.status goto s1
if not exist %R%\evalL.status goto s1
goto t1
:s1
ping -n 121 127.0.0.1 >nul
goto w1
:t1
call %R%\job_timing.cmd
call %R%\job_final.cmd
