@echo off
rem WL115 analysis, figures and package (after evaluation and timing)
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_analyze.log analyze_r115.py
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_figs.log figs_r115.py C:\Projects\rep115\figs115
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_package.log package_r115.py
echo DONE > C:\Projects\rep115\final.status
