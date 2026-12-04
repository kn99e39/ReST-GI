@echo off
rem WL116A GPU watcher (no GPU library; nvidia-smi only): gpuwatch116a.cmd OUTFILE STOPFILE [SECONDS]
set W=%3
if "%W%"=="" set W=30
:loop
if exist %2 goto end
for /f "delims=" %%a in ('nvidia-smi --query-gpu^=timestamp^,memory.used^,utilization.gpu^,power.draw^,clocks.sm^,temperature.gpu --format^=csv^,noheader') do echo %%a>> %1
set /a N=%W%+1
ping -n %N% 127.0.0.1 >nul
goto loop
:end
echo STOPPED>> %1
