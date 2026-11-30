"""XDT Stage B analysis: oracle readout (ECRO table interface) vs the true HIGH (R1 camera events >= 3), per ROI.
  python analyzeB_xdt.py RESULTS_ROOT
Metrics per (fixture, variant, table): ROI-mean relative bias of the REACH readout vs the true REACH HIGH; 8 x 8-pixel block relative RMSE
(blocks with >= 50 % ROI pixels) and its noise floor from the two seeds (true HIGH seed 3 vs seed 4, block RMSE / sqrt 2); the
UNREACH (light-side delta) HIGH share; rigid displacement: stale (diel table) vs rebuilt (moved table) readout of the moved geometry.
Adequacy (protocol): readout block relative RMSE <= max(5 %, 2 x noise floor).
"""
import json, sys
from pathlib import Path
import numpy as np

R = Path(sys.argv[1]); Bd = R / 'B'; A = R / 'A'


def rois(fix, var):
    mv = 'moved' if var == 'moved' else 'diel'   # opaque shares the diel geometry
    z = np.load(A / f'mask_{fix}_{mv}_256.npz'); cls, p = z['cls'], z['p']; off = 0.15 if var == 'moved' else 0.0
    return {'object': cls == 0, 'receiver': (cls == 1) & (np.hypot(p[..., 0] - off, p[..., 2]) < 0.45), 'floor_all': cls == 1}


def blocks(img, roi, k=8):
    H = img.shape[0] // k
    im = img.sum(-1).reshape(H, k, H, k).mean((1, 3)); rm = roi.reshape(H, k, H, k).mean((1, 3))
    return im, rm >= 0.5


def load(fix, var, tab, s):
    p = Bd / f'readout_{fix}_{var}_with_{tab}_spp512_s{s}.npz'
    return np.load(p) if p.exists() else None


out = {}
for fix, var, tab in (('B', 'opaque', 'B_opaque_coarse_s1'), ('B', 'diel', 'B_diel_coarse_s1'), ('B', 'diel', 'B_diel_fine_s1'), ('C', 'diel', 'C_diel_coarse_s1'), ('C', 'diel', 'C_diel_fine_s1'),
                      ('C', 'moved', 'C_diel_coarse_s1'), ('C', 'moved', 'C_moved_coarse_s1')):
    z = [load(fix, var, tab, s) for s in (3, 4)]
    if z[0] is None or z[1] is None:
        continue
    rd = (z[0]['reach'][..., :3] + z[1]['reach'][..., :3]) / 2; tr = (z[0]['reach'][..., 3:] + z[1]['reach'][..., 3:]) / 2
    tu = (z[0]['unreach'][..., 3:] + z[1]['unreach'][..., 3:]) / 2
    e = {'miss_fraction_at_x2': float((z[0]['miss'] + z[1]['miss']) / 2)}
    for k, roi in rois(fix, var).items():
        if roi.sum() < 50:
            continue
        mt = tr[roi].sum(-1).mean(); mr = rd[roi].sum(-1).mean()
        br, ok = blocks(rd, roi); bt, _ = blocks(tr, roi); b3, _ = blocks(z[0]['reach'][..., 3:], roi); b4, _ = blocks(z[1]['reach'][..., 3:], roi)
        denom = max(bt[ok].mean(), 1e-30)
        rmse = float(np.sqrt(((br - bt)[ok] ** 2).mean()) / denom); noise = float(np.sqrt(((b3 - b4)[ok] ** 2).mean()) / np.sqrt(2) / 2 / denom)
        e[k] = {'true_HIGH_reach_mean': float(mt), 'readout_mean': float(mr), 'bias_rel': float((mr - mt) / max(mt, 1e-30)),
                'block_rel_rmse': rmse, 'noise_floor': noise, 'adequate': bool(rmse <= max(0.05, 2 * noise)),
                'unreach_HIGH_over_reach_HIGH': float(tu[roi].sum(-1).mean() / max(mt, 1e-30)), 'blocks': int(ok.sum())}
    out[f'{fix}_{var}_with_{tab}'] = e
json.dump(out, open(R / 'stageB_metrics.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
