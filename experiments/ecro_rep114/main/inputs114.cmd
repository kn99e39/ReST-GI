@echo off
rem WL114: one-time copy of the read-only inputs from the Main checkout (C:\Projects\ReST-GI, branch ecro_lr3_adapter) into
rem C:\Projects\rep114\repo\results. Only files the runtime reads are copied; Stage A authenticates them by sha256 against
rem experiments/ecro_rep113/upstream/manifest113.json. The source checkout is never written.
set S=C:\Projects\ReST-GI\results
set D=C:\Projects\rep114\repo\results
robocopy %S%\ecro_material100 %D%\ecro_material100 configs.json freeze_manifest.json input_mats86.npz /NJH /NJS /NP
robocopy %S%\ecro_sr115\primary\stageC\CAR1 %D%\ecro_sr115\primary\stageC\CAR1 /E /NJH /NJS /NP
robocopy %S%\ecro_sr115\primary\stageC\CAR2 %D%\ecro_sr115\primary\stageC\CAR2 /E /NJH /NJS /NP
robocopy %S%\ecro_fd114\primary\stageC\B1 %D%\ecro_fd114\primary\stageC\B1 /E /NJH /NJS /NP
robocopy %S%\ecro_fd114\primary\stageC\B2 %D%\ecro_fd114\primary\stageC\B2 /E /NJH /NJS /NP
robocopy %S%\ecro_sr115\primary\stageD %D%\ecro_sr115\primary\stageD table_*.npz table_*.npy stream_*_0.npz /NJH /NJS /NP
robocopy %S%\ecro_lr3_114c\server\VDEN %D%\ecro_lr3_114c\server\VDEN /E /NJH /NJS /NP
echo INPUTS_DONE
