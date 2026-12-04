@echo off
rem WL116A reviewer images, analysis with the frozen mapping, figures (descriptive steps after all evidence)
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_F_vis_sss.log vis_r116a.py --scene sss
call %R%\pyl3_116a.cmd %R%\log_F_vis_lr3.log vis_r116a.py --scene lr3
call %R%\py116a.cmd %R%\log_F_analyze.log analyze_r116a.py
call %R%\py116a.cmd %R%\log_F_figs.log figs_r116a.py C:\Projects\rep116a\figs116a
echo DONE > %R%\final.status
