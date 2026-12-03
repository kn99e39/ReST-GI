@echo off
rem WL115 escalation execution fix: py115.cmd / pyl3.cmd pass at most eight arguments after the script, so LF10 was dropped
rem from job_escL's reference call (its items were re-evaluated against the unchanged 32-block reference). LF10 now gets its
rem pre-declared blocks 32-63 (same seed rule); the unescalated re-evaluation is kept aside; LF10 is re-evaluated and the
rem analysis, figures and package are rerun.
set R=C:\Projects\rep115
set E=%R%\repo\results\ecro_rep115\eval
if not exist %E%\LR3_LF10_unescalated_reeval mkdir %E%\LR3_LF10_unescalated_reeval
move /Y %E%\LR3\LF10_spp*.json %E%\LR3_LF10_unescalated_reeval\ >nul
call %R%\pyl3.cmd %R%\log_esc_refs_lr3_LF10.log data_lr3_r115.py refs --blocks-from 32 --only LF10
call %R%\pyl3.cmd %R%\log_esc_eval_lr3_LF10.log eval_lr3_r115.py --only LF10
if exist %R%\final.status move /Y %R%\final.status %R%\final_esc_partial.status >nul
call %R%\job_final.cmd
