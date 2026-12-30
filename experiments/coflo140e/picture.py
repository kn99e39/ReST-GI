"""picture.py WHICH OUT.npz [GENERATOR.pt [ORDERS.npz]]: worklog 140E, first stage: the ship at frame 0, 640 x 360, 256 samples a pixel, no Reconstructor: without a learned state, with the generator, and with every order composed (16), against path tracing
(32,768 samples). Errors in blocks of 8 x 8 pixels (relative L2) and of the shown image (dB), on the ship's part of the picture and on all of it. ORDERS.npz: a file of an earlier run
without a generator, whose pictures without a learned state and with every order are taken over: only the generator's is drawn then (all three ways one after the other do not fit into 12 GB in the pillar scenes)."""
from ships import *                                                     # noqa: F401,F403  (first)
from coflo.rendering import first_hit as F
from coflo.training import global_training as GT
from coflo.transport import compose as K

which, out = sys.argv[1], sys.argv[2]; at = "C:/Projects/NRC_Scenes/Scenes/runs/reference_"; y = np.load(at + {"original": "spaceship", "pillars": "pillars_0", "floor": "pillarsfloor_0"}[which] + ".npz")["frame_0"].astype(np.float64)
s = Three(which).compile(); d = s.canopy(); s.stand(FRAME0, mitsuba=True); total, pics = F.coflo_total, {}; H, W, _ = y.shape; shown = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
ways = [("no learned light", None, total)] + ([("generator", GT.load(sys.argv[3])[0].cuda().eval().requires_grad_(False), total)] if len(sys.argv) > 3 else []) + [("every order", None, lambda *a, generator=None, geometry=None, **how: K.explicit_total(*a, orders=16, **how))]
if len(sys.argv) > 4: kept = np.load(sys.argv[4]); pics.update({k: kept[k] for k in kept.files if k != "reference"}); ways = ways[1:2]
for name, model, how in ways:
    F.coflo_total = how; r = s.renderer(model, medium=d, reconstructor=None); torch.cuda.empty_cache()
    for _ in range(3): r.update()
    x = np.mean([r.image(64, 1000 + 7 * k)[0].cpu().numpy().reshape(H, W, 3).astype(np.float64) for k in range(4)], 0); pics[name] = x.astype(np.float32); b = lambda v: v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3)); m = slice(4, 41), slice(16, 66)
    print(f"{which} {name:17s} light {x.sum() / y.sum():.4f}, blocks {100 * np.linalg.norm(b(x) - b(y)) / np.linalg.norm(b(y)):.2f} %, in the middle {100 * np.linalg.norm((b(x) - b(y))[m]) / np.linalg.norm(b(y)[m]):.2f} %, shown {-10 * np.log10(((shown(x) - shown(y)) ** 2).mean()):.2f} dB", flush=True)
    del r
np.savez_compressed(out, reference=y.astype(np.float32), **pics); sys.stdout.flush(); os._exit(0)
