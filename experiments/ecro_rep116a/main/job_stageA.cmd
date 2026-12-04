@echo off
rem WL116A Stage A (official): authentication, WL116 timing replay, online cost attribution, Nsight Systems device attribution
set R=C:\Projects\rep116a
set NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe"
set NS=%NSYS% profile -t cuda,nvtx --cuda-graph-trace=node --gpu-metrics-devices=all --gpu-metrics-frequency=20000 -s none --cpuctxsw=none -f true
if not exist %R%\nsys mkdir %R%\nsys
if exist %R%\stageA.stopwatch del %R%\stageA.stopwatch
start "" /b cmd /c %R%\gpuwatch116a.cmd %R%\gpu_watch_stageA.txt %R%\stageA.stopwatch 30
rem 1. authentication (SSS three times: cross-process repeatability), LR3 once
call %R%\py116a.cmd %R%\log_A_auth_sss_1.log prof_r116a.py auth --scene sss --tag _1
call %R%\py116a.cmd %R%\log_A_auth_sss_2.log prof_r116a.py auth --scene sss --tag _2
call %R%\py116a.cmd %R%\log_A_auth_sss_3.log prof_r116a.py auth --scene sss --tag _3
call %R%\pyl3_116a.cmd %R%\log_A_auth_lr3.log prof_r116a.py auth --scene lr3
rem 2. the WL116 timing script, unchanged, today (historical-table reproduction); output redirected to rep116a
set REP116_OUT_OVERRIDE=C:\Projects\rep116a\repo\results\ecro_rep116a\wl116_replay
call %R%\py116a.cmd %R%\log_A_wl116timing_sss.log ..\ecro_rep116\timing_r116.py --scene sss
call %R%\pyl3_116a.cmd %R%\log_A_wl116timing_lr3.log ..\ecro_rep116\timing_r116.py --scene lr3
set REP116_OUT_OVERRIDE=
rem 3. online cost attribution (wall, eager phases, Dr.Jit kernel history, memory)
call %R%\py116a.cmd %R%\log_A_stages_sss.log prof_r116a.py stages --scene sss --rounds 30 --attrib-rounds 12
call %R%\pyl3_116a.cmd %R%\log_A_stages_lr3.log prof_r116a.py stages --scene lr3 --rounds 30 --attrib-rounds 12
rem 4. Nsight Systems: device busy time and GPU metrics per phase (attribution runs; their wall numbers are not used)
set PYPRE=%NS% -o %R%\nsys\A_stages_sss
call %R%\py116a.cmd %R%\log_A_nsys_sss.log prof_r116a.py stages --scene sss --rounds 3 --attrib-rounds 10 --tag _nsys
set PYPRE=%NS% -o %R%\nsys\A_stages_lr3
call %R%\pyl3_116a.cmd %R%\log_A_nsys_lr3.log prof_r116a.py stages --scene lr3 --rounds 3 --attrib-rounds 10 --tag _nsys
set PYPRE=%NS% -o %R%\nsys\A_recwork_sss_512x512
call %R%\py116a.cmd %R%\log_A_nsys_rw_sss.log recwork_r116a.py sss_512x512 --arms U T --n 20
for %%Q in (640x360 512x512 1280x720) do (
  set PYPRE=%NS% -o %R%\nsys\A_recwork_lr3_%%Q
  call %R%\pyl3_116a.cmd %R%\log_A_nsys_rw_lr3_%%Q.log recwork_r116a.py lr3_%%Q --arms U T --n 20
)
set PYPRE=
for %%F in (A_stages_sss A_stages_lr3 A_recwork_sss_512x512 A_recwork_lr3_640x360 A_recwork_lr3_512x512 A_recwork_lr3_1280x720) do (
  %NSYS% export --type sqlite -f true -o %R%\nsys\%%F.sqlite %R%\nsys\%%F.nsys-rep > %R%\log_A_export_%%F.log 2>&1
  call %R%\py116a.cmd %R%\log_A_parse_%%F.log nsys_r116a.py %R%\nsys\%%F.sqlite C:\Projects\rep116a\repo\results\ecro_rep116a\stageA\nsys_%%F.json
)
echo STOP > %R%\stageA.stopwatch
echo DONE > %R%\stageA.status
