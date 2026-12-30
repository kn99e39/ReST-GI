"""fans.py OUT: frame 16 as it is (no Reconstructor), 32 samples, with the generator: the last coupling with and without ``seen`` (how the light of a link lies over a curved receiver); and 16 composed orders with ``seen`` in their last coupling."""
import sys, os
import default as D                                                      # first
import numpy as np, torch
from frame import to, N
from coflo.transport import compose as K
room, r = D.made("default"); couple = K._couple; y = np.load(os.environ["COFLO153_REFERENCE"])["frame_1"].astype(float); out = {}
s = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
parts = dict(teapot=(slice(278, 298), slice(214, 236)), jug=(slice(258, 296), slice(244, 272)), all=(slice(0, N), slice(0, N))); print("relation keeps fans:", bool(getattr(r.coupling, "fans", False)))
for name, on in (("with", True), ("without", False), ("with again", True)):
    K._couple = couple if on else (lambda *a, seen=False, **k: couple(*a, seen=False, **k)); torch.cuda.empty_cache()
    for k in (15, 16): to(room, k, 48), r.update()
    x = r.image(32, 1000, reconstructor=None)[0].cpu().numpy().reshape(N, N, 3).astype(float); out[name] = x.astype(np.float32)
    print(f"{name:10s}", {p: f"light x {x[c].mean() / y[c].mean():.3f}, squared error {1e3 * ((s(x) - s(y))[c] ** 2).mean():.2f}" for p, c in parts.items()}, flush=True)
np.savez_compressed(sys.argv[1], **out); sys.stdout.flush(); D.dining.end()
