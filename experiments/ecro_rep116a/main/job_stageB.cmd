@echo off
rem WL116A Stage B (exact execution): first-realization diagnosis record, synthetic equivalence, real-frame replay of every
rem WL116 decision item (all 18 TCK checkpoints), timing with the exact-execution operator, nsys GPU metrics of the new kernel
set R=C:\Projects\rep116a
set NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe"
set NS=%NSYS% profile -t cuda,nvtx --cuda-graph-trace=node --gpu-metrics-devices=all --gpu-metrics-frequency=20000 -s none --cpuctxsw=none -f true
if exist %R%\stageB.stopwatch del %R%\stageB.stopwatch
start "" /b cmd /c %R%\gpuwatch116a.cmd %R%\gpu_watch_stageB.txt %R%\stageB.stopwatch 30
call %R%\py116a.cmd %R%\log_B_devkern_sss.log devkern_r116a.py sss_512x512
call %R%\pyl3_116a.cmd %R%\log_B_devkern_lr3.log devkern_r116a.py lr3_640x360
call %R%\pyl3_116a.cmd %R%\log_B_devkern_lr3hd.log devkern_r116a.py lr3_1280x720
call %R%\py116a.cmd %R%\log_B_synth.log equiv_r116a.py synthetic
call %R%\py116a.cmd %R%\log_B_replay_sss.log equiv_r116a.py replay --scene sss --spp 1 2 4 6 8 --reps 8
call %R%\pyl3_116a.cmd %R%\log_B_replay_lr3.log equiv_r116a.py replay --scene lr3 --spp 1 2 4 8 --reps 8
call %R%\py116a.cmd %R%\log_B_stages_sss.log prof_r116a.py stages --scene sss --rounds 30 --attrib-rounds 12 --exec --tag _stageB
call %R%\pyl3_116a.cmd %R%\log_B_stages_lr3.log prof_r116a.py stages --scene lr3 --rounds 30 --attrib-rounds 12 --exec --tag _stageB
set PYPRE=%NS% -o %R%\nsys\B_recwork_sss_512x512
call %R%\py116a.cmd %R%\log_B_nsys_rw_sss.log recwork_r116a.py sss_512x512 --arms U T Tx --n 20
for %%Q in (640x360 512x512 1280x720) do (
  set PYPRE=%NS% -o %R%\nsys\B_recwork_lr3_%%Q
  call %R%\pyl3_116a.cmd %R%\log_B_nsys_rw_lr3_%%Q.log recwork_r116a.py lr3_%%Q --arms U T Tx --n 20
)
set PYPRE=
for %%F in (B_recwork_sss_512x512 B_recwork_lr3_640x360 B_recwork_lr3_512x512 B_recwork_lr3_1280x720) do (
  %NSYS% export --type sqlite -f true -o %R%\nsys\%%F.sqlite %R%\nsys\%%F.nsys-rep > %R%\log_B_export_%%F.log 2>&1
  call %R%\py116a.cmd %R%\log_B_parse_%%F.log nsys_r116a.py %R%\nsys\%%F.sqlite C:\Projects\rep116a\repo\results\ecro_rep116a\stageB\nsys_%%F.json
)
echo STOP > %R%\stageB.stopwatch
echo DONE > %R%\stageB.status
