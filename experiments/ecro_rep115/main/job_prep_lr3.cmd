@echo off
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_views_lr3.log views_r115.py lr3
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_lr3_table.log data_lr3_r115.py table
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_lr3_data.log data_lr3_r115.py data
call C:\Projects\rep115\pyl3.cmd C:\Projects\rep115\log_lr3_refs.log data_lr3_r115.py refs
echo DONE > C:\Projects\rep115\prep_lr3.status
