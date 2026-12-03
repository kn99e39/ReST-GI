@echo off
rem WL116 pre-declared reference escalation (once; blocks 32-63, same seed rule) for the views that failed qualification in the
rem first analysis (SSS sealed116 Y02 Y07 Y10 Y11; LR3 final116 LG00 LG02 LG03 LG04 LG05 LG06 LG11), then re-evaluation of those views,
rem analysis, LR3 visualization (LG00 / LG03 references changed), figures and package. First analysis kept as *_pre_escalation.
set R=C:\Projects\rep116
set O=C:\Projects\rep116\repo\results\ecro_rep116
copy /y %O%\analysis\analysis.json %O%\analysis\analysis_pre_escalation.json
copy /y %O%\analysis\verdict.json %O%\analysis\verdict_pre_escalation.json
call %R%\py116.cmd %R%\log_refs_esc_sss.log refs_r116.py --scene sss --escalate Y02 Y07 Y10 Y11
call %R%\pyl3_116.cmd %R%\log_refs_esc_lr3.log refs_r116.py --scene lr3 --escalate LG00 LG02 LG03 LG04 LG05 LG06 LG11
if not exist %O%\eval_pre_escalation\CAR1 mkdir %O%\eval_pre_escalation\CAR1
if not exist %O%\eval_pre_escalation\lr3 mkdir %O%\eval_pre_escalation\lr3
for %%t in (Y02 Y07 Y10 Y11) do move /y %O%\eval\CAR1\%%t_spp*.json %O%\eval_pre_escalation\CAR1\
for %%t in (LG00 LG02 LG03 LG04 LG05 LG06 LG11) do move /y %O%\eval\lr3\%%t_spp*.json %O%\eval_pre_escalation\lr3\
call %R%\py116.cmd %R%\log_eval_esc_sss.log eval_r116.py --scene sss --set sealed116 --only Y02 Y07 Y10 Y11 --spp 1 2 4 6 8 --anchors
call %R%\pyl3_116.cmd %R%\log_eval_esc_lr3.log eval_r116.py --scene lr3 --set final116 --only LG00 LG02 LG03 LG04 LG05 LG06 LG11 --spp 1 2 4 8 --anchors
call %R%\py116.cmd %R%\log_analyze_esc.log analyze_r116.py
call %R%\pyl3_116.cmd %R%\log_vis_lr3_esc.log vis_r116.py --scene lr3
call %R%\py116.cmd %R%\log_figs_esc.log figs_r116.py C:\Projects\rep116\figs116
call %R%\py116.cmd %R%\log_package_esc.log package_r116.py
echo DONE > %R%\esc.status
