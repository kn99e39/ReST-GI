@echo off
rem WL115: one-time copy of the read-only transport inputs into C:\Projects\rep115\repo\results, from WL114's authenticated copies
rem (C:\Projects\rep114\repo\results, themselves copies of the Main checkout, sha256-checked in WL114 Stage A and again in WL115
rem Stage A). The LR3 dataset geometry, the WL114C stored tables / frames and the LR3 scene are read in place (read-only).
set S=C:\Projects\rep114\repo\results
set D=C:\Projects\rep115\repo\results
robocopy %S%\ecro_material100 %D%\ecro_material100 /E /NJH /NJS /NP
robocopy %S%\ecro_sr115 %D%\ecro_sr115 /E /NJH /NJS /NP
robocopy %S%\ecro_fd114 %D%\ecro_fd114 /E /NJH /NJS /NP
robocopy %S%\ecro_lr3_114c %D%\ecro_lr3_114c /E /NJH /NJS /NP
echo INPUTS_DONE
