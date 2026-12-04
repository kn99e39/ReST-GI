@echo off
rem WL117 frozen fallback (protocol 'references.sss_reuse_rule' failed at its identity check): current-runtime SSS T_ECRO for
rem sealed116 + edited, then the SSS decision evaluation against them (fresh WL117 'eval' seeds, same items as eval_fresh)
set R=C:\Projects\rep117
call %R%\py117.cmd %R%\log_g_regen_sss.log refs_r117.py --scene sss --regen
call %R%\py117.cmd %R%\log_g_ev_sss.log eval_r117.py --scene sss --mode fresh --set sealed116 --spp 1 2 4 6 8 --refs current --out eval_fresh_regen
call %R%\py117.cmd %R%\log_g_ev_sss_ed.log eval_r117.py --scene sss --mode fresh --set edited --spp 4 --refs current --out eval_fresh_regen
echo DONE > %R%\regen.status
