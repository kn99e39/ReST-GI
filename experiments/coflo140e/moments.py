"""moments.py WHICH OUT.npz none|orders|GENERATOR.pt: worklog 140E, second stage: the ship at frames 0, 16 and 32 of the comparison's motion, one after the other in one renderer (as they come in a film, with all that it keeps), 640 x 360, 256 samples a
pixel, no Reconstructor, against path tracing (32,768 samples; SHIPS_REFS: their folder). none: without a learned state; orders: every order composed (16). Errors in blocks of 8 x 8 pixels (relative L2) and of the shown image (dB)."""
from ships import *                                                     # noqa: F401,F403  (first)
from coflo.rendering import first_hit as F
from coflo.training import global_training as GT
from coflo.transport import compose as K

which, out, way = sys.argv[1:4]; at = os.environ.get("SHIPS_REFS", "C:/Projects/NRC_Scenes/Scenes/runs") + "/reference_"; ref = lambda f: np.load(at + ("spaceship" if which == "original" else {"pillars": "pillars", "floor": "pillarsfloor"}[which] + f"_{f}") + ".npz")[f"frame_{f}"].astype(np.float64)
s = Three(which).compile(); d = s.canopy(); s.stand(FRAME0, mitsuba=True); shown = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); pics = {}
if way == "orders": F.coflo_total = lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=16, **how)
r = s.renderer(None if way in ("none", "orders") else GT.load(way)[0].cuda().eval().requires_grad_(False), medium=d, reconstructor=None); torch.cuda.empty_cache()
for f in (0, 16, 32):
    y = ref(f); H, W, _ = y.shape; rise, turn = path_of(f); s.stand([0., .3 * rise, 0., 30. * turn])
    for _ in range(3): r.update()
    x = np.mean([r.image(64, 1000 + 7 * k)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for k in range(4)], 0); pics[f"image_{f}"] = x.astype(np.float32); pics[f"reference_{f}"] = y.astype(np.float32); b = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
    print(f"{which} {Path(way).stem:18s} frame {f:2d}: light {x.sum() / y.sum():.4f}, blocks {100 * np.linalg.norm(b(x) - b(y)) / np.linalg.norm(b(y)):.2f} %, shown {-10 * np.log10(((shown(x) - shown(y)) ** 2).mean()):.2f} dB", flush=True)
np.savez_compressed(out, **pics); sys.stdout.flush(); os._exit(0)
