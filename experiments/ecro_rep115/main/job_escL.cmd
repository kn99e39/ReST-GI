@echo off
rem WL115 pre-declared reference escalation, LR3 primary resolution (once, precision only). The five non-qualifying final
rem views (LF03 LF04 LF06 LF07 LF10) get blocks 32-63 (same seed rule); their items are moved to eval\LR3_pre_escalation
rem (kept) and re-evaluated with unchanged sample seeds.
set R=C:\Projects\rep115
set E=%R%\repo\results\ecro_rep115\eval
if not exist %E%\LR3_pre_escalation mkdir %E%\LR3_pre_escalation
for %%T in (LF03 LF04 LF06 LF07 LF10) do move /Y %E%\LR3\%%T_spp*.json %E%\LR3_pre_escalation\ >nul
for %%T in (LF03 LF04 LF06 LF07 LF10) do if exist %E%\maps\LR3_%%T_spp*.npz move /Y %E%\maps\LR3_%%T_spp*.npz %E%\LR3_pre_escalation\ >nul
call %R%\pyl3.cmd %R%\log_esc_refs_lr3.log data_lr3_r115.py refs --blocks-from 32 --only LF03 LF04 LF06 LF07 LF10
call %R%\pyl3.cmd %R%\log_esc_eval_lr3.log eval_lr3_r115.py --only LF03 LF04 LF06 LF07 LF10
echo DONE > %R%\escL.status
