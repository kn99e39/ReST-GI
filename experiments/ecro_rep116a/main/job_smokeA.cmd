@echo off
rem WL116A Stage A smoke (development only; never evidence): authentication + a few rounds of each component
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_smoke_auth_sss.log prof_r116a.py auth --scene sss
call %R%\py116a.cmd %R%\log_smoke_stages_sss.log prof_r116a.py stages --scene sss --rounds 2 --attrib-rounds 2 --warm 1 --tag _smoke
call %R%\pyl3_116a.cmd %R%\log_smoke_auth_lr3.log prof_r116a.py auth --scene lr3
call %R%\pyl3_116a.cmd %R%\log_smoke_stages_lr3.log prof_r116a.py stages --scene lr3 --res 640x360 --rounds 2 --attrib-rounds 2 --warm 1 --tag _smoke
echo DONE > %R%\smokeA.status
