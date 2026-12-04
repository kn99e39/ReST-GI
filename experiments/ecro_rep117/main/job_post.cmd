@echo off
rem WL117 post hoc LR3 RAW-overhead diagnostic (labeled), then the analysis / figures / package again (committed code, tree repo)
set R=C:\Projects\rep117
call %R%\py117.cmd %R%\log_m_rawdiag.log rawdiag_r117.py
call %R%\py117.cmd %R%\log_m_analysis.log analyze_r117.py
call %R%\py117.cmd %R%\log_m_figs.log figs_r117.py C:\Projects\rep117\repo\results\ecro_rep117\figs117
call %R%\py117.cmd %R%\log_m_package.log package_r117.py
echo DONE > %R%\post.status
