"""WL123 development (geometry only, no transport): through_focal / focal / receiver ROI pixel counts of the held-out lens workloads."""
import sys, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import jobs123 as J, tracer123 as T, common_b as CB, common_d01 as C
root = Path(sys.argv[1])
print('VTLL(FIX) == VTL:', J.view_cam(J.wl_cfg(root, 'LZ'), 'VTLL'), CB.CAMERAS['VTL'])
for li in range(128, 160):
    cfg = J.wl_cfg(root, f'L{li}')
    ctx = T.Ctx(cfg, J.view_cam(cfg, 'VTLL'), 256, root=J.lens_dir(root))
    cls, P = ctx.masks(); th = ctx.through_floor()
    R = CB.rois(cls, P, cfg, th)
    k = CB.object_caustic_centre(cfg)
    print(li, 'focal pt', np.round(k, 2), {r: int(R[r].sum()) for r in ('through_focal', 'focal', 'object')})
