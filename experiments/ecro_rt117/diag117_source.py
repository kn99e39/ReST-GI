"""WL117 dev diagnostic: process-to-process reproducibility of the LR3 source encoding (eager pt114a.source, unchanged statements).
  python diag117_source.py OUT_NPZ      (stack from env117; RT117_MI_SYSTEM=1 -> the interpreter's Mitsuba)
Saves the source of this process (computed twice in-process) for a pairwise comparison across processes / stacks."""
import os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402

rt = R.LR3(str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'), 'B1')
s = rt.ctx.source(rt.L)
s2 = rt.ctx.source(rt.L)
np.savez(sys.argv[1], s=s, same_process_equal=np.array(np.array_equal(s, s2)), mitsuba=np.array(R.mi.__version__))
print('saved', sys.argv[1], 'same-process equal', np.array_equal(s, s2), float(s.sum()), flush=True)
os._exit(0)
