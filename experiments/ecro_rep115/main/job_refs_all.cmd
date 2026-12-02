@echo off
rem WL115 references (resumable; completed views are skipped): SSS sealed115, LR3 primary, LR3 secondary resolutions
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_refs_sss2.log refs_r115.py
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_lr3_refs2.log data_lr3_r115.py refs
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_lr3_refs512.log data_lr3_r115.py refs --res 512 512
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_lr3_refs720.log data_lr3_r115.py refs --res 1280 720
echo DONE > C:\Projects\rep115\refs_all.status
