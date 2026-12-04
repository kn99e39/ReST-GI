@echo off
rem WL117 Amendment QC development smoke (mechanics only, never evidence): Task B with 2 + 6 'dev' blocks, the C comparison and one
rem B-tree dump per scene into a dev folder
set R=C:\Projects\rep117
set QD=C:\Projects\rep117\repo\results\ecro_rep117\amend_qc_dev
if not exist %QD% mkdir %QD%
call %R%\py117.cmd %R%\log_qd_rawqc.log amend_qc\rawqc_qc.py --dev
call %R%\pyqc.cmd %R%\log_qd_lr3.log C:\Projects\rep117a\tools upcmp_qc.py --root C:\Projects\rep117\repo --scene lr3 --out %QD%\up_dev_lr3.npz
call %R%\pyqc.cmd %R%\log_qd_sss.log C:\Projects\rep117a\tools upcmp_qc.py --root C:\Projects\rep117\repo --scene sss --out %QD%\up_dev_sss.npz
echo DONE > %R%\qcdev.status
