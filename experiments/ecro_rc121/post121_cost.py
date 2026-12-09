"""WL121 post-run descriptive cost measurement (no decision reads it): wall time of the evaluation path the evidence used for C (footprint
generation + Monte-Carlo splat into the evaluation histogram + 1 cm disk field) and for G (bin + sparse apply + paint + field), practical
source, fixture light, one construction (A), run alone on the GPU; median of 5 synchronised repeats.
  python post121_cost.py <out json>"""
import json, sys, time
import numpy as np
import torch
import eval121 as E, layout121 as LY, rep121 as R, jobs121 as J
from geom121 import DEV


def timed(fn, rep=5):
    ts = []
    out = None
    for _ in range(rep):
        torch.cuda.synchronize(); t0 = time.time(); out = fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    return float(np.median(ts)), out


def main(path):
    b = J.scaled(1.0)
    res = {}
    light = E.lights('fixture')[0]
    for obj in ('S', 'LZ', 'O'):
        body = E.body_of(obj); shape, c, kind, levels, prim = E.OBJECTS[obj]
        lay = LY.ObjectLayout(shape, c, prim); layE = LY.ObjectLayout(shape, c, levels[0])
        con = R.construct(body, lay, b['M'][prim], E.seed121('cons', f'{obj}/{prim}/A', 0), levels=(8,))
        rt = R.RelTable(con['C'][R.KMIX], lay.NCELL)
        g8 = J.compact(con['G'][8]); del con
        src = R.source_practical(layE, light, E.seed121('src', f'{obj}/fixture', 0))
        t_fp, fp = timed(lambda: R.footprints_C(rt, lay, src))
        t_sp, h = timed(lambda: R.splat(*fp, b['NFP_P'], 1))
        t_fd, _ = timed(lambda: R.field(h))
        t_g, hg = timed(lambda: J.apply_G32(g8, R.bin_source(lay, src), 8))
        t_gf, _ = timed(lambda: R.field(hg))
        res[obj] = {'C_footprints_s': t_fp, 'C_splat_s': t_sp, 'C_field_s': t_fd, 'n_footprints': int(fp[0].numel()),
                    'splat_samples': int(fp[0].numel()) * b['NFP_P'], 'G8_apply_paint_s': t_g, 'G8_field_s': t_gf,
                    'eval_hist_bins': int(h.numel())}
        print(obj, res[obj], flush=True)
        del rt, g8, fp, h, hg
        torch.cuda.empty_cache()
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
