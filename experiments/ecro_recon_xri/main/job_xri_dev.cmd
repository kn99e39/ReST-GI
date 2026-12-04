@echo off
rem XRI development smoke (NEVER evidence): dev\C (working-tree overlay) and dev\D trees, outputs in C:\Projects\recon_xri\dev\out.
rem   job_xri_dev.cmd STEP...   steps: rawonly focused rawqc replay rest (n1 / n2 / r4 / r5a / r8 wiring on dev\C)
setlocal
set R=C:\Projects\recon_xri
set XRI_OUTROOT=%R%\dev\out
set S=C:\Projects\restgi_artifacts\ecro_recon_xri
set V=%R%\dev\C\experiments\ecro_recon_xri\validation
set PY=%R%\pyxri.cmd
set ST=%R%\dev\xri_dev.status
echo START %DATE% %TIME% > %ST%
:next
if "%~1"=="" goto done
set STEP=%1
shift
if "%STEP%"=="rawonly" (
  call %PY% %R%\dev\log_n6_sss.log %V% n6_sss v_rawonly_xri.py --scene sss
  call %PY% %R%\dev\log_n6_lr3.log %V% n6_lr3 v_rawonly_xri.py --scene lr3
)
if "%STEP%"=="focused" (
  call %PY% %R%\dev\log_f_sss.log %V% f_sss v_focused_xri.py --scene sss
  call %PY% %R%\dev\log_f_lr3.log %V% f_lr3 v_focused_xri.py --scene lr3
)
if "%STEP%"=="rawqc" (
  call %PY% %R%\dev\log_t_lr3.log %V% t_lr3 v_rawqc_xri.py --scene lr3 --dev
  call %PY% %R%\dev\log_t_sss.log %V% t_sss v_rawqc_xri.py --scene sss --dev
)
if "%STEP%"=="replay" (
  if not exist %XRI_OUTROOT%\replay_io mkdir %XRI_OUTROOT%\replay_io
  call %PY% %R%\dev\log_rp_dump_sss.log %V% rp_dump_sss v_replay_xri.py --root %R%\dev\C --scene sss --phase dump --io %XRI_OUTROOT%\replay_io --vis %S%\inputs\ecro_rep117\vis\vis_sss.npz --out %XRI_OUTROOT%\rp_dump_sss\replay_dump_sss.json
  call %PY% %R%\dev\log_rp_check_sss.log %V% rp_check_sss v_replay_xri.py --root %R%\dev\D --scene sss --phase check --io %XRI_OUTROOT%\replay_io --vis %S%\inputs\ecro_rep117\vis\vis_sss.npz --out %XRI_OUTROOT%\rp_check_sss\replay_check_sss.json
  call %PY% %R%\dev\log_rp_dump_lr3.log %V% rp_dump_lr3 v_replay_xri.py --root %R%\dev\C --scene lr3 --phase dump --io %XRI_OUTROOT%\replay_io --vis %S%\inputs\ecro_rep117\vis\vis_lr3.npz --out %XRI_OUTROOT%\rp_dump_lr3\replay_dump_lr3.json
  call %PY% %R%\dev\log_rp_check_lr3.log %V% rp_check_lr3 v_replay_xri.py --root %R%\dev\D --scene lr3 --phase check --io %XRI_OUTROOT%\replay_io --vis %S%\inputs\ecro_rep117\vis\vis_lr3.npz --out %XRI_OUTROOT%\rp_check_lr3\replay_check_lr3.json
)
if "%STEP%"=="rest" (
  call %PY% %R%\dev\log_n1_C1_lr3.log %R%\tools n1_C1_lr3 upcmp_qc.py --root %R%\dev\C --scene lr3 --out %XRI_OUTROOT%\n1_C1_lr3\up.npz --ref-eval %S%\inputs\ecro_lr3_114c_eval
  call %PY% %R%\dev\log_n1_C1_sss.log %R%\tools n1_C1_sss upcmp_qc.py --root %R%\dev\C --scene sss --out %XRI_OUTROOT%\n1_C1_sss\up.npz --ref-eval %S%\inputs\ecro_lr3_114c_eval
  call %PY% %R%\dev\log_n2_C_test.log %R%\dev\C\experiments\ecro_rt117 n2_C test117_lr3.py %XRI_OUTROOT%\n2_C\main_test117_lr3.json --ref-eval %S%\inputs\ecro_lr3_114c_eval --spp-hq 512
  call %PY% %R%\dev\log_n2_C_bench.log %R%\dev\C\experiments\ecro_rt117 n2_C bench117_rep.py %XRI_OUTROOT%\n2_C\main_bench117_rep.json --arms CAR1 --quick
  if not exist %XRI_OUTROOT%\r4_C_sss\rep117\native mkdir %XRI_OUTROOT%\r4_C_sss\rep117\native
  copy /Y %S%\inputs\ecro_rep117\native\*.npz %XRI_OUTROOT%\r4_C_sss\rep117\native\ >nul
  call %PY% %R%\dev\log_r4_C_sss.log %R%\dev\C\experiments\ecro_rep117 r4_C_sss test_r117.py --scene sss
  call %PY% %R%\dev\log_r5a_C.log %R%\dev\C\experiments\ecro_rep116a r5a_C equiv_r116a.py synthetic --tag _xri
  call %PY% %R%\dev\log_r8_C.log %R%\dev\C\experiments\ecro_rep117 r8_C devcam_r117.py
)
echo %STEP% done %TIME% >> %ST%
goto next
:done
echo DONE %DATE% %TIME% >> %ST%
endlocal
