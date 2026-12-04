@echo off
rem WL116A Stage A: re-run the nsys attribution parse on the exported sqlite files (CPU only; the first parse failed on a
rem numpy int64 JSON serialization, fixed in nsys_r116a.py)
set R=C:\Projects\rep116a
for %%F in (A_stages_sss A_stages_lr3 A_recwork_sss_512x512 A_recwork_lr3_640x360 A_recwork_lr3_512x512 A_recwork_lr3_1280x720) do (
  call %R%\py116a.cmd %R%\log_A_parse_%%F.log nsys_r116a.py %R%\nsys\%%F.sqlite C:\Projects\rep116a\repo\results\ecro_rep116a\stageA\nsys_%%F.json
)
echo DONE > %R%\parseA.status
