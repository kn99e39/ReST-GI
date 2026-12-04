@echo off
rem WL116A: read-only transport inputs as directory junctions to WL115's authenticated copies (no copy, never written)
set S=C:\Projects\rep115\repo\results
set D=C:\Projects\rep116a\repo\results
if not exist %D% mkdir %D%
for %%X in (ecro_material100 ecro_sr115 ecro_fd114 ecro_lr3_114c) do if not exist %D%\%%X mklink /J %D%\%%X %S%\%%X
if not exist %D%\ecro_rep116a mkdir %D%\ecro_rep116a
echo INPUTS_DONE
