"""WL117 T2 attribution (dev diagnostic): relation-ray recomputation vs the stored WL114A geometry.npz rays.

  python diag117_relation.py OUT_JSON          (stack from env117: RT117_MI_SYSTEM=1 -> the interpreter's Mitsuba, e.g. 3.6.4)
Compares on THIS machine / stack: eager pt114a.state_rays vs geometry.npz; frozen runtime relation (if available) vs eager; and
characterises the mismatching rays (hit -> miss / miss -> hit / different patch / same patch different bin, adjacency of patches).
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402
import env117 as E  # noqa: E402


def classify(h0, d0, h1, d1):
    m = (h0 != h1) | ((h0 >= 0) & (d0 != d1))
    return {'mismatch_frac': float(m.mean()), 'n': int(m.sum()),
            'hit_to_miss': int(((h0 >= 0) & (h1 < 0)).sum()), 'miss_to_hit': int(((h0 < 0) & (h1 >= 0)).sum()),
            'patch_changed': int(((h0 >= 0) & (h1 >= 0) & (h0 != h1)).sum()), 'bin_changed_same_patch': int(((h0 >= 0) & (h0 == h1) & (d0 != d1)).sum())}


def main():
    out = {'versions': E.versions()}
    rt = R.LR3(sys.argv[2] if len(sys.argv) > 2 else str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'),
               'B1' if not E.HAS_FREEZE else 'B2')
    hn, dn = rt.npz['hit'].astype(np.int64), rt.npz['dbin'].astype(np.int64)
    he, de, _ = rt.ctx.state_rays()
    he, de = he.astype(np.int64), de.astype(np.int64)
    out['eager_vs_npz'] = classify(hn, dn, he, de)
    if E.HAS_FREEZE:
        hf, df = rt.relation_full()
        hf, df = hf.view(-1).cpu().numpy(), df.view(-1).cpu().numpy()
        out['frozen_vs_eager'] = classify(he, de, hf, df)
        out['frozen_vs_npz'] = classify(hn, dn, hf, df)
        he2, de2, _ = rt.ctx.state_rays()
        out['eager_repeat_vs_eager'] = classify(he, de, he2.astype(np.int64), de2.astype(np.int64))
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
    import os
    sys.stdout.flush(); os._exit(0)
