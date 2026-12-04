@echo off
rem WL116A Stage C (exact acquisition) and the final timing of every generation (frozen definitions, protocol/rep116a.json):
rem first-realization record (devkern, Stage B record fix), acquisition equivalence (SSS CAR1 / CAR2, LR3), final timing,
rem and the nsys re-parse of Stage A / B exports with per-instance medians (CPU only)
set R=C:\Projects\rep116a
if exist %R%\stageC.stopwatch del %R%\stageC.stopwatch
start "" /b cmd /c %R%\gpuwatch116a.cmd %R%\gpu_watch_stageC.txt %R%\stageC.stopwatch 30
call %R%\py116a.cmd %R%\log_C_devkern_sss.log devkern_r116a.py sss_512x512
call %R%\pyl3_116a.cmd %R%\log_C_devkern_lr3.log devkern_r116a.py lr3_640x360
call %R%\pyl3_116a.cmd %R%\log_C_devkern_lr3hd.log devkern_r116a.py lr3_1280x720
call %R%\py116a.cmd %R%\log_C_acq_sss.log acqtest_r116a.py --scene sss --car CAR1
call %R%\py116a.cmd %R%\log_C_acq_sss_car2.log acqtest_r116a.py --scene sss --car CAR2
call %R%\pyl3_116a.cmd %R%\log_C_acq_lr3.log acqtest_r116a.py --scene lr3
call %R%\py116a.cmd %R%\log_C_timing_sss.log timing_r116a.py --scene sss --rounds 30 --warm 5
call %R%\pyl3_116a.cmd %R%\log_C_timing_lr3.log timing_r116a.py --scene lr3 --rounds 30 --warm 5
for %%F in (A_stages_sss A_stages_lr3 A_recwork_sss_512x512 A_recwork_lr3_640x360 A_recwork_lr3_512x512 A_recwork_lr3_1280x720) do (
  call %R%\py116a.cmd %R%\log_C_reparse_%%F.log nsys_r116a.py %R%\nsys\%%F.sqlite C:\Projects\rep116a\repo\results\ecro_rep116a\stageA\nsys_%%F.json
)
for %%F in (B_recwork_sss_512x512 B_recwork_lr3_640x360 B_recwork_lr3_512x512 B_recwork_lr3_1280x720) do (
  call %R%\py116a.cmd %R%\log_C_reparse_%%F.log nsys_r116a.py %R%\nsys\%%F.sqlite C:\Projects\rep116a\repo\results\ecro_rep116a\stageB\nsys_%%F.json
)
echo STOP > %R%\stageC.stopwatch
echo DONE > %R%\stageC.status
