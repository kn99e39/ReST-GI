@echo off
rem WL117 per-candidate VRAM (one process per scene / resolution / mode), then analysis / figures / package
set R=C:\Projects\rep117
for %%M in (RAW U G T) do call %R%\py117.cmd %R%\log_v_sss_%%M.log vram_r117.py --scene sss --res 512x512 --mode %%M
for %%X in (640x360 512x512 1280x720) do for %%M in (RAW U G T) do call %R%\py117.cmd %R%\log_v_lr3_%%X_%%M.log vram_r117.py --scene lr3 --res %%X --mode %%M
call %R%\py117.cmd %R%\log_v_analysis.log analyze_r117.py
call %R%\py117.cmd %R%\log_v_figs.log figs_r117.py C:\Projects\rep117\repo\results\ecro_rep117\figs117
call %R%\py117.cmd %R%\log_v_package.log package_r117.py
echo DONE > %R%\vram.status
