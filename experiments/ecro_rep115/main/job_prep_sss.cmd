@echo off
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_views_sss.log views_r115.py sss
call C:\Projects\rep115\py115.cmd C:\Projects\rep115\log_data_sss.log data_r115.py
echo DONE > C:\Projects\rep115\prep_sss.status
