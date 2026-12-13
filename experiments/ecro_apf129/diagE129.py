"""WL129 execution diagnostic (not evidence): run Module E on one case with per-step progress logging, optional Dr.Jit debug
mode and optionally reduced precision, to locate a failing step.

  python diagE129.py OUT CASE [--debug] [--Q n] [--R n] [--S n] [--kd n] [--fields k]
"""
import argparse
import time

import common129 as CM
import moduleE129 as ME

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('case')
ap.add_argument('--debug', action='store_true')
ap.add_argument('--Q', type=int); ap.add_argument('--R', type=int); ap.add_argument('--S', type=int); ap.add_argument('--kd', type=int)
ap.add_argument('--spots', type=int)
a = ap.parse_args()

if a.debug:
    ME.dr.set_flag(ME.dr.JitFlag.Debug, True)
pe = ME.PROTO['moduleE']
for k, v in (('Q', a.Q), ('R_ref', a.R), ('S_proj', a.S), ('kappa_dense', a.kd), ('n_spots', a.spots)):
    if v is not None:
        pe[k] = v
T0 = time.perf_counter()


class LoudTimer(CM.Timer):
    def __call__(self, name):
        inner = super().__call__(name)

        class _C:
            def __enter__(self):
                print(f'[{time.perf_counter() - T0:8.1f}s] START {name}', flush=True)
                inner.__enter__()

            def __exit__(self, *e):
                inner.__exit__(*e)
                print(f'[{time.perf_counter() - T0:8.1f}s] END   {name}', flush=True)
        return _C()


ME.CM.Timer = LoudTimer
print('moduleE params', {k: pe[k] for k in ('Q', 'R_ref', 'S_proj', 'kappa_dense', 'n_spots')}, 'debug', a.debug, flush=True)
rep = ME.run(a.out, a.case, tag='diag')
print('timing', rep['timing_s'], flush=True)
print('DIAG_DONE', flush=True)
