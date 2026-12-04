@echo off
rem XRI evidence chain on the Main host (protocol experiments\ecro_recon_xri\protocol\xri_validation.json, frozen in the code commit V).
rem Trees: C:\Projects\recon_xri\{A,C,D} (deploy_xri.sh). Strictly sequential, one GPU process at a time; before each GPU step the chain
rem waits while any other python.exe runs (a peer job). Each step's exit code goes to xri.status; the analysis runs last.
setlocal
set R=C:\Projects\recon_xri
set XRI_OUTROOT=%R%\out
set S=C:\Projects\restgi_artifacts\ecro_recon_xri
set T=%R%\tools
set V=%R%\C\experiments\ecro_recon_xri\validation
set MAN=%R%\C\experiments\ecro_recon_xri\checkpoints\recon_checkpoints_xri.json
set EV1=C:\Projects\rep117\repo\results\ecro_rep117\evidence_sha256.json
set EV2=C:\Projects\rep117\repo\results\ecro_rep117\amend_qc\evidence_sha256_qc.json
set REF=%S%\inputs\ecro_lr3_114c_eval
set ST=%R%\xri.status
set PY=%R%\pyxri.cmd
echo START %DATE% %TIME% > %ST%

call %PY% %R%\log_id_before.log %V% id_before v_identity_xri.py --tree A %R%\A %R%\blobs\blobs_A.json --tree C %R%\C %R%\blobs\blobs_C.json --tree D %R%\D %R%\blobs\blobs_D.json --artifacts %S% --manifest %MAN% --evidence %EV1% %EV2% --out %XRI_OUTROOT%\id_before\identity.json
echo id_before %ERRORLEVEL% %TIME% >> %ST%

for %%P in (A1_lr3:A:lr3 A2_lr3:A:lr3 C1_lr3:C:lr3 A1_sss:A:sss A2_sss:A:sss C1_sss:C:sss) do call :n1 %%P

call :gate
call %PY% %R%\log_n2_A_test.log %R%\A\experiments\ecro_rt117 n2_A test117_lr3.py %XRI_OUTROOT%\n2_A\main_test117_lr3.json --ref-eval %REF% --spp-hq 512
echo n2_A_test %TIME% >> %ST%
call :gate
call %PY% %R%\log_n2_A_bench.log %R%\A\experiments\ecro_rt117 n2_A bench117_rep.py %XRI_OUTROOT%\n2_A\main_bench117_rep.json --arms CAR1 --quick
echo n2_A_bench %TIME% >> %ST%
call :gate
call %PY% %R%\log_n2_C_test.log %R%\C\experiments\ecro_rt117 n2_C test117_lr3.py %XRI_OUTROOT%\n2_C\main_test117_lr3.json --ref-eval %REF% --spp-hq 512
echo n2_C_test %TIME% >> %ST%
call :gate
call %PY% %R%\log_n2_C_bench.log %R%\C\experiments\ecro_rt117 n2_C bench117_rep.py %XRI_OUTROOT%\n2_C\main_bench117_rep.json --arms CAR1 --quick
echo n2_C_bench %TIME% >> %ST%

for %%s in (sss lr3) do call :step n6_%%s %V% v_rawonly_xri.py --scene %%s
for %%s in (sss lr3) do call :step f_%%s %V% v_focused_xri.py --scene %%s

for %%P in (D_sss:D:sss D_lr3:D:lr3 C_sss:C:sss C_lr3:C:lr3) do call :r4 %%P

call :step r5a_C %R%\C\experiments\ecro_rep116a equiv_r116a.py synthetic --tag _xri
call :step r8_C %R%\C\experiments\ecro_rep117 devcam_r117.py

if not exist %XRI_OUTROOT%\replay_io mkdir %XRI_OUTROOT%\replay_io
for %%s in (sss lr3) do call :step rp_dump_%%s %V% v_replay_xri.py --root %R%\C --scene %%s --phase dump --io %XRI_OUTROOT%\replay_io --vis %S%\inputs\ecro_rep117\vis\vis_%%s.npz --out %XRI_OUTROOT%\rp_dump_%%s\replay_dump_%%s.json
for %%s in (sss lr3) do call :step rp_check_%%s %V% v_replay_xri.py --root %R%\D --scene %%s --phase check --io %XRI_OUTROOT%\replay_io --vis %S%\inputs\ecro_rep117\vis\vis_%%s.npz --out %XRI_OUTROOT%\rp_check_%%s\replay_check_%%s.json

rem timing last: its own exclusivity gate waits (up to 6 h) for an idle GPU; every other run is complete by then
call :gate
call %PY% %R%\log_t1_lr3.log %V% t1_lr3 v_rawqc_xri.py --scene lr3
echo t1_lr3 %TIME% >> %ST%
call :gate
call %PY% %R%\log_t2_sss.log %V% t2_sss v_rawqc_xri.py --scene sss
echo t2_sss %TIME% >> %ST%

call %PY% %R%\log_id_after.log %V% id_after v_identity_xri.py --tree A %R%\A %R%\blobs\blobs_A.json --tree C %R%\C %R%\blobs\blobs_C.json --tree D %R%\D %R%\blobs\blobs_D.json --artifacts %S% --manifest %MAN% --evidence %EV1% %EV2% --out %XRI_OUTROOT%\id_after\identity.json
echo id_after %TIME% >> %ST%
call %PY% %R%\log_analysis.log %V% analysis analyze_xri.py --root %XRI_OUTROOT% --blobs %R%\blobs
echo DONE %DATE% %TIME% >> %ST%
endlocal
exit /b 0

:gate
tasklist /FI "IMAGENAME eq python.exe" 2>nul | find /I "python.exe" >nul
if %ERRORLEVEL%==0 (
  echo WAIT_OTHER_PYTHON %TIME% >> %ST%
  ping -n 61 127.0.0.1 >nul
  goto gate
)
exit /b 0

:step
rem :step RUN WORKDIR script args...
call :gate
set RUN=%1
set WD=%2
shift
shift
set A_=
:steploop
if "%~1"=="" goto steprun
set A_=%A_% %1
shift
goto steploop
:steprun
call %PY% %R%\log_%RUN%.log %WD% %RUN% %A_%
echo %RUN% %TIME% >> %ST%
exit /b 0

:n1
rem :n1 RUN:TREE:SCENE  (upcmp_qc.py unchanged, standalone, from the tools folder)
for /f "tokens=1,2,3 delims=:" %%a in ("%1") do (
  call :gate
  call %PY% %R%\log_n1_%%a.log %T% n1_%%a upcmp_qc.py --root %R%\%%b --scene %%c --out %XRI_OUTROOT%\n1_%%a\up.npz --ref-eval %REF%
  echo n1_%%a %TIME% >> %ST%
)
exit /b 0

:r4
rem :r4 TAG:TREE:SCENE  (the qualified WL117 harness test_r117.py unchanged; REP117_OUT\native = copies of the store's hist inputs)
for /f "tokens=1,2,3 delims=:" %%a in ("%1") do (
  if not exist %XRI_OUTROOT%\r4_%%a\rep117\native mkdir %XRI_OUTROOT%\r4_%%a\rep117\native
  copy /Y %S%\inputs\ecro_rep117\native\*.npz %XRI_OUTROOT%\r4_%%a\rep117\native\ >nul
  call :gate
  call %PY% %R%\log_r4_%%a.log %R%\%%b\experiments\ecro_rep117 r4_%%a test_r117.py --scene %%c
  echo r4_%%a %TIME% >> %ST%
)
exit /b 0
