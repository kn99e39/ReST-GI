@echo off
rem WL116A Stage A smoke 3 (development only): two-group wall timing, VRAM check at 1280 x 720
set R=C:\Projects\rep116a
call %R%\py116a.cmd %R%\log_smoke3_sss.log prof_r116a.py stages --scene sss --rounds 2 --attrib-rounds 2 --warm 1 --exec --tag _smoke3
call %R%\pyl3_116a.cmd %R%\log_smoke3_lr3.log prof_r116a.py stages --scene lr3 --res 1280x720 --rounds 2 --attrib-rounds 2 --warm 1 --exec --tag _smoke3
echo DONE > %R%\smokeA3.status
