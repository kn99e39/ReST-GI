@echo off
rem WL115: CAR2 transfer items, then LR3 (primary resolution, then 512 x 512 and 1280 x 720)
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_eval_car2.log eval_r115.py --car CAR2
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_eval_lr3.log eval_lr3_r115.py
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_eval_lr3_512.log eval_lr3_r115.py --res 512 512
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_eval_lr3_720.log eval_lr3_r115.py --res 1280 720
echo DONE > C:\Projects\rep115\eval_rest.status
