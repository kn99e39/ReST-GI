"""WL119B development check (not evidence): exact reproduction of the WL119A camera decomposition by tracer_b.camera_b with the current
code, at the WL119A dec seeds (seed_of_wl119a('dec', fix, cam, 0)), 64^2 pixels, 64 spp (two 32-spp launches, so the per-launch random
streams are exercised), fixtures S and R at V0 (smooth and rough). Every WL119A bucket is compared with its tracer_b counterpart
(mapping of dev_b1.py); the WL119A integrity check of Stage A relies on this identity.
    python dev_repro_b.py OUT.json"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import tracer_b as TB  # noqa: E402
import tracer_d01 as T0  # noqa: E402
import stageA_b as SA  # noqa: E402


def bucket_map():
    m = {0: TB.B_TOTAL, 1: TB.B_EMITVIS}
    for r in range(3):
        for fam in range(2):
            for ev in range(3):
                m[2 + r * 6 + fam * 3 + ev] = TB.B_RULE + r * 6 + fam * 3 + ev
    for ev in range(3):
        m[20 + ev] = TB.B_BCOV + ev; m[23 + ev] = TB.B_DMED + ev
    for r in range(3):
        for c in range(3):
            m[26 + r * 3 + c] = TB.B_ADDR + r * 3 + c
    return m


out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
res, spp = 64, 64
R = {'res': res, 'spp': spp, 'launch_spp': 32, 'cases': {}}
mapA = bucket_map(); names = TB.bucket_names()
for fix in ('S', 'R'):
    t0 = time.time()
    seed = SA.seed_of_wl119a('dec', fix, 'V0', 0)
    decA = T0.Ctx(C.FIXTURES[fix], 'V0', res).camera(spp, seed)
    ob = TB.Ctx(CB.FIX[fix], 'V0', res, root=str(out.parent)).camera_b(spp, seed)
    decB = ob['dec']
    rel = {names[b]: float(abs(decA[..., a, :].sum() - decB[..., b, :].sum()) / max(abs(decA[..., a, :].sum()), 1e-12)) for a, b in mapA.items()}
    pix = float(max(np.abs(decA[..., a, :] - decB[..., b, :]).max() for a, b in mapA.items()))
    R['cases'][f'{fix}_V0'] = {'seed': int(seed), 'n_launch': int(ob['n_launch']), 'repro_max_rel': max(rel.values()), 'repro_pix_max_abs': pix,
                               'worst_bucket': max(rel, key=rel.get), 'exact': bool(pix == 0.0), 's': round(time.time() - t0, 1)}
    print(fix, R['cases'][f'{fix}_V0'], flush=True)
R['all_exact'] = all(v['exact'] for v in R['cases'].values())
out.write_text(json.dumps(R, indent=1))
print(json.dumps({'all_exact': R['all_exact']}), flush=True)
