@echo off
rem WL117 frozen precision escalation (protocol 'references.precision'): once per failing view, then those views' items re-evaluated
rem (the pre-escalation items are kept in *_pre_escalation), then analysis / figures / package
set R=C:\Projects\rep117
set O=C:\Projects\rep117\repo\results\ecro_rep117
call %R%\py117.cmd %R%\log_e_ext_sss.log refs_r117.py --scene sss --extend Y02 Y07 Y10 Y11
call %R%\py117.cmd %R%\log_e_ext_lr3.log refs_r117.py --scene lr3 --extend LG00 LG03
if not exist %O%\eval_fresh_regen_pre_escalation\CAR1 mkdir %O%\eval_fresh_regen_pre_escalation\CAR1
if not exist %O%\eval_fresh_pre_escalation\lr3 mkdir %O%\eval_fresh_pre_escalation\lr3
for %%V in (Y02 Y07 Y10 Y11) do move /y %O%\eval_fresh_regen\CAR1\%%V_spp*.json %O%\eval_fresh_regen_pre_escalation\CAR1\ >nul
for %%V in (LG00 LG03) do move /y %O%\eval_fresh\lr3\%%V_spp*.json %O%\eval_fresh_pre_escalation\lr3\ >nul
call %R%\py117.cmd %R%\log_e_ev_sss.log eval_r117.py --scene sss --mode fresh --set sealed116 --spp 1 2 4 6 8 --refs current --out eval_fresh_regen --only Y02 Y07 Y10 Y11
call %R%\py117.cmd %R%\log_e_ev_lr3.log eval_r117.py --scene lr3 --mode fresh --set final116 --spp 1 2 4 8 --only LG00 LG03
call %R%\py117.cmd %R%\log_e_analysis.log analyze_r117.py
call %R%\py117.cmd %R%\log_e_figs.log figs_r117.py C:\Projects\rep117\repo\results\ecro_rep117\figs117
call %R%\py117.cmd %R%\log_e_package.log package_r117.py
echo DONE > %R%\escal.status
