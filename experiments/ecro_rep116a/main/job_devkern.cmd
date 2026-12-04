@echo off
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_smoke_stages_sss.log prof_r116a.py stages --scene sss --rounds 2 --attrib-rounds 2 --warm 1 --tag _smoke
call %R%\pyl3_116a.cmd %R%\log_smoke_stages_lr3.log prof_r116a.py stages --scene lr3 --res 640x360 1280x720 --rounds 2 --attrib-rounds 2 --warm 1 --tag _smoke
call %R%\py116a.cmd %R%\log_devkern_sss.log devkern_r116a.py sss_512x512
call %R%\pyl3_116a.cmd %R%\log_devkern_lr3.log devkern_r116a.py lr3_640x360
call %R%\pyl3_116a.cmd %R%\log_devkern_lr3hd.log devkern_r116a.py lr3_1280x720
echo DONE > %R%\devkern.status
