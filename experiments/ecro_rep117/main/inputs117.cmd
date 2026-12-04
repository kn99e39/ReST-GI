@echo off
rem WL117: read-only inputs as directory junctions (no copy, never written): WL115's authenticated transport copies, the Main
rem working tree's LR3 dataset geometry (ecro_lr3_114a) and external/ (Mitsuba 3.9.1 build mi39_dyn101)
set S=C:\Projects\rep115\repo\results
set D=C:\Projects\rep117\repo\results
if not exist %D% mkdir %D%
for %%X in (ecro_material100 ecro_sr115 ecro_fd114 ecro_lr3_114c) do if not exist %D%\%%X mklink /J %D%\%%X %S%\%%X
if not exist %D%\ecro_lr3_114a mklink /J %D%\ecro_lr3_114a C:\Projects\ReST-GI\results\ecro_lr3_114a
if not exist C:\Projects\rep117\repo\external mklink /J C:\Projects\rep117\repo\external C:\Projects\ReST-GI\external
if not exist %D%\ecro_rep117 mkdir %D%\ecro_rep117
echo INPUTS_DONE
