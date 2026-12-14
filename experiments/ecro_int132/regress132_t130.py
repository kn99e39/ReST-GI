"""WL132 regression helper: the WL130 Stage A focused test step, replayed unchanged (legacy stack, subprocess of regress132.py).

Executes exactly stage130.stage_a lines 103-105 (experiments/ecro_mch130/stage130.py):
    nets = {r: L.train(r, pa['test_net_seed'] + r, 1 << 16, 1 << 13, 1500, M=32)[0] for r in (False, True)}
    rep['tests'] = T.run_all(nets)
with pa = protocol130.json stageA. The tests130.py CLI would train the interface nets with seeds 4242 / 4243 instead, which is not the
recorded primary configuration (results/mch130/stageA/stageA.json, 192 / 192). No tolerance is set here: every pass flag is
tests130 / tests128's own. Nothing under results/mch130 is written (MCH130_DEV must be unset: protocol130.json is read).
  python regress132_t130.py OUT.json
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MCH = HERE.parent / 'ecro_mch130'
sys.path.insert(0, str(MCH))
if os.environ.get('MCH130_DEV') == '1':
    raise SystemExit('MCH130_DEV=1 would replace protocol130.json by a development protocol')

import torch  # noqa: E402
import common130 as CM  # noqa: E402  (memory cap from MCH130_GPU_MEM_FRACTION, as WL130)
import learn130 as L  # noqa: E402
import tests130 as T  # noqa: E402


def main(out):
    t0 = time.time()
    pr = CM.protocol()
    pa = pr['stageA']
    torch.cuda.reset_peak_memory_stats()
    nets = {r: L.train(r, pa['test_net_seed'] + r, 1 << 16, 1 << 13, 1500, M=32)[0] for r in (False, True)}
    t1 = time.time()
    rep = T.run_all(nets)
    rep['regress132'] = {
        'replays': 'experiments/ecro_mch130/stage130.py stage_a lines 103-105 (test_net_seed + r)',
        'test_net_seed': pa['test_net_seed'], 'protocol_sha256': CM.sha_file(CM.PROTOCOL),
        'memory_fraction': os.environ.get('OPT128_GPU_MEM_FRACTION'), 'train_seconds': t1 - t0, 'tests_seconds': time.time() - t1,
        'peak_torch_bytes': torch.cuda.max_memory_allocated(), 'env': CM.env()}
    CM.jd(rep, out)
    print(rep['n_pass'], '/', rep['n'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    sys.stdout.flush()
    os._exit(0)                      # Dr.Jit 0.4.6 shutdown precaution (as the WL130 scripts)
