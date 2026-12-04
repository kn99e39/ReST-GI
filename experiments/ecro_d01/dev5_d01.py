"""Development check (not evidence): is the SPR / coarse sphere source-power ratio of dev4 (1.059) source-point sampling noise?
Sphere and rect source power (area-weighted patch irradiance summed over bins / channels) of fixture S for the coarse and SPR layouts:
(1) the frozen recipe (PSRC 16 points per patch, seed 1301); (2) 8 replicas with other point seeds; (3) PSRC 1024 as the converged value."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_d01 as C  # noqa: E402
import tracer_d01 as T  # noqa: E402

_rng = np.random.default_rng
def powers(ctx, cfg, psrc, seed_off):
    C.PSRC = psrc
    T.np.random.default_rng = lambda s: _rng(s + seed_off)
    try:
        s = ctx.source(cfg['lights'])
    finally:
        T.np.random.default_rng = _rng; C.PSRC = 16
    L = ctx.L; w = s.sum((1, 2)) * L.PAREA
    return float(w[L.NRECT:].sum()), float(w[:L.NRECT].sum())

cfg0 = C.FIXTURES['S']; cfg1 = json.loads(json.dumps(cfg0)); cfg1['layout'] = 'spr'
ctx0 = T.Ctx(cfg0, 'V0', 32); ctx1 = T.Ctx(cfg1, 'V0', 32)
out = {}
for name, ctx, cfg in (('coarse', ctx0, cfg0), ('spr', ctx1, cfg1)):
    f = [powers(ctx, cfg, 16, k) for k in range(9)]
    ref = powers(ctx, cfg, 1024, 0)
    sph = np.array([x[0] for x in f]) / ref[0]; rec = np.array([x[1] for x in f]) / ref[1]
    out[name] = {'frozen_seed_sphere_over_converged': float(sph[0]), 'replica_sphere_over_converged_mean': float(sph[1:].mean()),
                 'replica_sphere_over_converged_sd': float(sph[1:].std(ddof=1)), 'frozen_seed_rects_over_converged': float(rec[0]),
                 'replica_rects_over_converged_sd': float(rec[1:].std(ddof=1)), 'converged_sphere': ref[0], 'converged_rects': ref[1]}
out['converged_sphere_spr_over_coarse'] = out['spr']['converged_sphere'] / out['coarse']['converged_sphere']
out['converged_rects_spr_over_coarse'] = out['spr']['converged_rects'] / out['coarse']['converged_rects']
print(json.dumps(out, indent=1))
