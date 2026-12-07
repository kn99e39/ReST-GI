"""WL118B: initial-gain split of the seeded initial ECRO (train114c seed 10202) between its two paths, BMW27 vs LR3.

single a / t2 and global b / th = summed initial prediction / summed target of each path over the first n training items (BMW
targets x k of the k-only calibration, LR3 k = 1, i.e. the historical LR3 run), plus each path's share of the target and of the
prediction. No training.

    python gains118b.py <bmw_data_root> <bmw_k> <lr3_data_root> <out.json> [n_items]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118b as W  # noqa: E402

T, M, DEV = W.T, W.M, W.DEV


def gains(root, k, n):
    W.K[0] = k
    torch.manual_seed(W.SEED); np.random.seed(W.SEED)
    gs, rows = T.geostate(Path(root)); gin = T.input_state(gs)
    m = M.ECRO().to(DEV); m.mat_states = rows
    A = B = T2 = TH = 0.0
    with torch.no_grad():
        f = m.factors(gin)
        for p in sorted((Path(root) / 'train').glob('g*.npz'))[:n]:
            s, t2, th = W.LazyItem(p, 'F').tensors()
            A += float(m.apply(f, gs, s, use_global=False).double().sum()); B += float(m.apply(f, gs, s, use_single=False).double().sum())
            T2 += float(t2.double().sum()); TH += float(th.double().sum())
    del m, f
    torch.cuda.empty_cache()
    return {'k': k, 'n_items': n, 'single_pred_over_target': A / T2, 'global_pred_over_target': B / TH,
            'global_share_of_target': TH / (T2 + TH), 'global_share_of_prediction': B / (A + B), 'A': A, 'B': B, 'T2': T2, 'TH': TH}


def main(bmw_root, bmw_k, lr3_root, out, n=12):
    res = {'bmw': gains(bmw_root, float(bmw_k), int(n)), 'lr3': gains(lr3_root, 1.0, int(n))}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
