@echo off
rem WL117 Amendment QC decision evidence (protocol/rep117_amendment_qc.json, committed): Task A (A = pristine d00221f2, B = imported),
rem Task A (C), Task B (one gated campaign), analysis. One GPU process at a time.
set R=C:\Projects\rep117
set Q=C:\Projects\rep117\repo\results\ecro_rep117\amend_qc
set AR=C:\Projects\rep117a\up
set BR=C:\Projects\rep117\repo
set T=C:\Projects\rep117a\tools
set REF=C:\Projects\rep117\inputs\ecro_lr3_114c_eval
if not exist %Q%\A mkdir %Q%\A
if not exist %Q%\B mkdir %Q%\B
call %R%\pyqc.cmd %R%\log_q_A_test.log %AR%\experiments\ecro_rt117 test117_lr3.py %Q%\A\main_test117_lr3.json --ref-eval %REF% --spp-hq 512
call %R%\pyqc.cmd %R%\log_q_A_bench.log %AR%\experiments\ecro_rt117 bench117_rep.py %Q%\A\main_bench117_rep.json --arms CAR1 --quick
call %R%\pyqc.cmd %R%\log_q_A1_lr3.log %T% upcmp_qc.py --root %AR% --scene lr3 --out %Q%\up_A1_lr3.npz
call %R%\pyqc.cmd %R%\log_q_A1_sss.log %T% upcmp_qc.py --root %AR% --scene sss --out %Q%\up_A1_sss.npz
call %R%\pyqc.cmd %R%\log_q_A2_lr3.log %T% upcmp_qc.py --root %AR% --scene lr3 --out %Q%\up_A2_lr3.npz
call %R%\pyqc.cmd %R%\log_q_A2_sss.log %T% upcmp_qc.py --root %AR% --scene sss --out %Q%\up_A2_sss.npz
call %R%\pyqc.cmd %R%\log_q_B_test.log %BR%\experiments\ecro_rt117 test117_lr3.py %Q%\B\main_test117_lr3.json --ref-eval %REF% --spp-hq 512
call %R%\pyqc.cmd %R%\log_q_B_bench.log %BR%\experiments\ecro_rt117 bench117_rep.py %Q%\B\main_bench117_rep.json --arms CAR1 --quick
call %R%\pyqc.cmd %R%\log_q_B1_lr3.log %T% upcmp_qc.py --root %BR% --scene lr3 --out %Q%\up_B1_lr3.npz
call %R%\pyqc.cmd %R%\log_q_B1_sss.log %T% upcmp_qc.py --root %BR% --scene sss --out %Q%\up_B1_sss.npz
call %R%\pyqc.cmd %R%\log_q_B2_lr3.log %T% upcmp_qc.py --root %BR% --scene lr3 --out %Q%\up_B2_lr3.npz
call %R%\pyqc.cmd %R%\log_q_B2_sss.log %T% upcmp_qc.py --root %BR% --scene sss --out %Q%\up_B2_sss.npz
call %R%\py117.cmd %R%\log_q_C.log amend_qc\upint_qc.py
call %R%\py117.cmd %R%\log_q_rawqc.log amend_qc\rawqc_qc.py
call %R%\py117.cmd %R%\log_q_analysis.log amend_qc\analyze_qc.py
echo DONE > %R%\qc.status
