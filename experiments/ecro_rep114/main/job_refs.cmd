@echo off
call C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\refs_car1.log refs_r114.py --car CAR1
call C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\refs_car2.log refs_r114.py --car CAR2
echo DONE > C:\Projects\rep114\logs\refs.status
