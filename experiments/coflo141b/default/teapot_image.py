"""teapot_image.py OUT: frame 16 of the moving Dining Room as it is (no Reconstructor), 64 samples: with the generator, with 16 orders composed, and with the first two events alone; the teapot's part beside the reference."""
import sys, os
import default as D                                                      # first
import numpy as np, torch
from frame import to, N
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
room, r = D.made("default"); kept = F.coflo_total; y = np.load(os.environ["COFLO153_REFERENCE"])["frame_1"].astype(float); out = {}
s = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
parts = dict(teapot=(slice(278, 298), slice(214, 236)), jug=(slice(258, 296), slice(244, 272)), cups=(slice(284, 304), slice(148, 172)), table_things=(slice(256, 306), slice(145, 355)), all=(slice(0, N), slice(0, N)))
for name, total in (("generator", kept), ("orders", lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=16, **how)), ("two events", lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=2, **how))):
    F.coflo_total = total; torch.cuda.empty_cache()
    for k in (15, 16): to(room, k, 48), r.update()
    x = r.image(64, 1000, reconstructor=None)[0].cpu().numpy().reshape(N, N, 3).astype(float); out[name] = x.astype(np.float32)
    print(f"{name:10s}", {p: f"light x {x[c].mean() / y[c].mean():.3f}, squared error {1e3 * ((s(x) - s(y))[c] ** 2).mean():.3f}" for p, c in parts.items()}, flush=True)
np.savez_compressed(sys.argv[1], **out); sys.stdout.flush(); D.dining.end()
