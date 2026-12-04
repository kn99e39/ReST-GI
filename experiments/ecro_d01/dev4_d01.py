"""Development check (not evidence): SPR layout (32 x 16 sphere patches). (1) coarse-layout regression: state rays of fixture S equal a stored run
(argv[1] = state_S.npz from before the SPR change); (2) SPR round trip: points sampled on every patch with patch_point, hit by a ray
cast from 1 cm above along the normal, locate back to the same patch id; (3) SPR state rays: every hit id within range; (4) source power."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_d01 as C  # noqa: E402
import tracer_d01 as T  # noqa: E402
import mitsuba as mi  # noqa: E402
import drjit as dr  # noqa: E402

out = {}
z = np.load(sys.argv[1])
ctx = T.Ctx(C.FIXTURES['S'], 'V0', 32)
hit, dbin, cz = ctx.state_rays()
out['coarse_state_identical'] = bool((hit == z['hit']).all() and (dbin == z['dbin']).all() and np.array_equal(cz, z['cz']))
cfg = json.loads(json.dumps(C.FIXTURES['S'])); cfg['layout'] = 'spr'
cx = T.Ctx(cfg, 'V0', 32)
L = cx.L
n = L.N * 64
rng = np.random.default_rng(0)
pid = np.repeat(np.arange(L.N), 64)
a, b = rng.random(n).astype(np.float32), rng.random(n).astype(np.float32)
p, nn = cx.patch_point(T.U(pid.astype(np.uint32)), T.F(a), T.F(b))
ray = mi.Ray3f(p + nn * 0.01, -nn)
si = cx.scene.ray_intersect(ray)
q, _, _ = cx.locate(si, nn)
q = np.asarray(q)
ok = np.asarray(si.is_valid())
out['spr_N'] = int(L.N); out['spr_sphere'] = [int(L.SNPHI), int(L.SNZ)]
out['spr_roundtrip_match'] = float((q[ok] == pid[ok]).mean()); out['spr_roundtrip_valid'] = float(ok.mean())
h2, d2, c2 = cx.state_rays()
out['spr_state_hit_range_ok'] = bool(((h2 >= -1) & (h2 < L.N)).all())
out['spr_state_hit_frac'] = float((h2 >= 0).mean()); out['coarse_state_hit_frac'] = float((hit >= 0).mean())
s = cx.source(cfg['lights'])
s0 = ctx.source(C.FIXTURES['S']['lights'])
# total source power on the stationary rects (area-weighted irradiance) must agree between layouts
out['source_power_ratio_spr_over_coarse_sphere'] = float((s[L.NRECT:].sum((1, 2)) * L.PAREA[L.NRECT:]).sum() / (s0[576:].sum((1, 2)) * ctx.L.PAREA[576:]).sum())
out['source_power_ratio_spr_over_coarse_rects'] = float((s[:L.NRECT].sum((1, 2)) * L.PAREA[:L.NRECT]).sum() / (s0[:576].sum((1, 2)) * ctx.L.PAREA[:576]).sum())
print(json.dumps(out))
