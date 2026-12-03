@echo off
rem WL116: references of the new sealed views once the development trainings are done (VRAM budget)
set R=C:\Projects\rep116
:w1
if not exist %R%\dev_T_r0.status goto s1
if not exist %R%\dev_G_r0.status goto s1
if not exist %R%\dev_D_r0.status goto s1
goto go
:s1
ping -n 31 127.0.0.1 >nul
goto w1
:go
call %R%\job_refs.cmd
