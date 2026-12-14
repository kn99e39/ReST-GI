# WL132 post hoc diagnostic: B6 (wl126d_stageD_all) cross-process variation

Labelled POST HOC (run 2026-12-15 ~00:50 KST, after the Stage B record). It does not change the frozen B6 / V1 decision.

Stage B record: results/int132/regress/wl126d_stageD_all.json (head 67bc609e) = REGRESSION, 129 / 152 checks.
Every failing check is a table whose in-process rerun is deterministic (max_abs_rerun 0) while its difference to the stored
WL126D table is 1.5e-8 to 3.6e-7 absolute (stored max 0.9-2.2; relative ~1e-7). The frozen rule (opaque130.py:258-259) is
"bitwise or max|d| <= 4 x max(rerun, 1e-9)", so a nonzero difference with a zero in-process rerun fails.

Diagnostic: experiments/ecro_int132/regress132_auth126d.py run1.json / run2.json E2_T1_fix, two separate processes, same
legacy stack (RTX 5080, Mitsuba 3.5.1, torch 2.8.0+cu128), D01_LOOP_RECORD=0.

Observation: the same 7 tables fail in all three processes (Stage B, run1, run2), and for some of them the difference to the
stored table changes between processes (O_SS_sender_to_exact/1268101: 1.19e-7, 1.19e-7, 3.58e-7; D4_FF_native/1268101:
1.8e-12, 9.3e-10, 1.8e-12). Upstream inputs therefore vary between processes, and the in-process rerun does not capture that
variation. Interpretation (not tested further): cross-process nondeterminism at float32 rounding level, not a code change.
The E2_T0 views pass in every process.
