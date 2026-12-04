@echo off
rem WL117 Amendment 2: LR3 timing re-run (the fresh-sensor sizing variant in its own process), then analysis / figures / package
set R=C:\Projects\rep117
set T=C:\Projects\rep117\repo\results\ecro_rep117\timing
if exist %T%\timing_lr3.json move /y %T%\timing_lr3.json %T%\timing_lr3_contaminated_by_fresh_variant.json
if exist %T%\timing_lr3_attempt0.json move /y %T%\timing_lr3_attempt0.json %T%\timing_lr3_contaminated_by_fresh_variant_attempt0.json
call %R%\py117.cmd %R%\log_n_time_lr3.log timing_r117.py --scene lr3 --gate
call %R%\py117.cmd %R%\log_n_time_lr3_fresh.log timing_r117.py --scene lr3 --fresh-only --gate
call %R%\py117.cmd %R%\log_n_analysis.log analyze_r117.py
call %R%\py117.cmd %R%\log_n_figs.log figs_r117.py C:\Projects\rep117\repo\results\ecro_rep117\figs117
call %R%\py117.cmd %R%\log_n_package.log package_r117.py
echo DONE > %R%\final4.status
