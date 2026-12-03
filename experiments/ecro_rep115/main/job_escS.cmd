@echo off
rem WL115 pre-declared reference escalation, controlled fixture (protocol "escalation": once, precision only). The four
rem non-qualifying sealed115 decision views (X01 X11 X12 X13) get blocks 32-63 (same seed rule); their items are moved to
rem eval\CAR1_pre_escalation (kept) and re-evaluated with unchanged sample seeds.
set R=C:\Projects\rep115
set E=%R%\repo\results\ecro_rep115\eval
if not exist %E%\CAR1_pre_escalation mkdir %E%\CAR1_pre_escalation
for %%T in (X01 X11 X12 X13) do move /Y %E%\CAR1\%%T_spp*.json %E%\CAR1_pre_escalation\ >nul
for %%T in (X01 X11 X12 X13) do if exist %E%\maps\CAR1_%%T_spp*.npz move /Y %E%\maps\CAR1_%%T_spp*.npz %E%\CAR1_pre_escalation\ >nul
call %R%\py115.cmd %R%\log_esc_refs_sss.log refs_r115.py --escalate X01 X11 X12 X13
call %R%\py115.cmd %R%\log_esc_eval_sss.log eval_r115.py --only X01 X11 X12 X13
echo DONE > %R%\escS.status
