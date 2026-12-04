@echo off
rem WL116A Stage A smoke 2 (development only): restructured stages, nsys and ncu tool checks
set R=C:\Projects\rep116a
set NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe"
set NCU="C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.0\ncu.bat"
if not exist %R%\nsys mkdir %R%\nsys
if not exist %R%\ncu mkdir %R%\ncu
call %R%\py116a.cmd %R%\log_smoke2_stages_sss.log prof_r116a.py stages --scene sss --rounds 2 --attrib-rounds 2 --warm 1 --exec --tag _smoke2
call %R%\pyl3_116a.cmd %R%\log_smoke2_stages_lr3.log prof_r116a.py stages --scene lr3 --res 640x360 1280x720 --rounds 2 --attrib-rounds 2 --warm 1 --exec --tag _smoke2
set PYPRE=%NSYS% profile -t cuda,nvtx --cuda-graph-trace=node -s none --cpuctxsw=none -f true -o %R%\nsys\smoke_sss
call %R%\py116a.cmd %R%\log_smoke2_nsys_sss.log prof_r116a.py stages --scene sss --rounds 1 --attrib-rounds 2 --warm 1 --tag _smoke2nsys
set PYPRE=
%NSYS% export --type sqlite -f true -o %R%\nsys\smoke_sss.sqlite %R%\nsys\smoke_sss.nsys-rep > %R%\log_smoke2_nsys_export.log 2>&1
call %R%\py116a.cmd %R%\log_smoke2_nsys_parse.log nsys_r116a.py %R%\nsys\smoke_sss.sqlite %R%\nsys\smoke_sss_parsed.json
set PYPRE=%NCU% --nvtx --nvtx-include "N:T/" --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum --csv --log-file %R%\ncu\smoke_sss.csv
call %R%\py116a.cmd %R%\log_smoke2_ncu.log ncu_r116a.py sss_512x512 --arms U T
set PYPRE=
echo DONE > %R%\smokeA2.status
