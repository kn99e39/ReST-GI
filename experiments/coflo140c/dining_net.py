"""dining_net.py OUT LABEL=FILE ..: the moving Dining Room at frames 0, 16 and 32 with 4 samples as it is shown by default, that is through the scene's Reconstructor, whose network was trained on views with the present kind of
generator: PSNR, error and SSIM against the path-traced references, eight seeds of the camera; beside it the same without the network."""
import gc, json, sys
from types import SimpleNamespace
from pathlib import Path
import frame                                                            # first
import dining
import generators as G
import run
import numpy as np
import torch
sys.path.append(str(Path(__file__).resolve().parents[1] / "coflo158"))
import measures as M                                                    # noqa: E402
from coflo.transport.kept_factors import KeptFactors
from coflo.transport.split_states import PRICE

room = dining.Room(frame.N, frame.N, .8, None, log=lambda s: None).compile()
r = room.renderer(G.GlobalGenerator(octaves=10, by_place=True).cuda().eval(), links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1), rays=16, price=PRICE, sky=dict(suns=4, first=8), clusters=True, reconstructor="auto")
print("network:", type(r.reconstructor).__name__, r.unreconstructed, flush=True); r.factors, car, motions = None, room.carrier, {}
names, sur = [s.shape_id for s in car.specs], car.patch_surface[:car.NP].long()
for i, (shapes, *_) in enumerate(dining.moves()):
    for n in shapes: motions[n] = motions.get(n, ()) + (i,)
G.bodies({str(m): torch.isin(sur, torch.tensor([names.index(n) for n in motions if motions[n] == m], device=sur.device)).cuda() for m in sorted(set(motions.values()))})
r.coupling.update(); g = r.coupling.patch_geometry(*r.local); rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone()); del g
z, N, out = np.load("C:/Projects/ReST-GI/results/state_numbers/reference.npz"), frame.N, {}
for spec in sys.argv[2:]:
    label, path = spec.split("=", 1); r.factors = r.state = None; gc.collect(); torch.cuda.empty_cache(); m = G.load(path)[0].requires_grad_(False)
    r.factors = KeptFactors(m, r.states, .1) if getattr(m, "kind", "plain") == "plain" else run.runtime(m, r, rest); rows = {True: [], None: []}
    for j, k in enumerate((0, 16, 32)):
        room.place(frame.path_of((k - 1) % 48, 48)); r.update(); room.place(frame.path_of(k, 48)); r.update(); y = z[f"frame_{j}"].astype(np.float64).reshape(N, N, 3)
        for net in rows: rows[net].append([M.measures(r.image(4, 2000 + s, reconstructor=net)[0].cpu().numpy().reshape(N, N, 3).astype(np.float64), y) for s in range(8)])
    out[label] = {str(net): [{q: float(np.mean([v[q] for v in f])) for q in ("psnr", "error", "ssim")} for f in v] for net, v in rows.items()}
    for net, v in out[label].items(): print(label, "network" if net == "True" else "as it is", " | ".join(f"frame {k}: {x['psnr']:.2f} dB, {x['error']:.5f}, {x['ssim']:.4f}" for k, x in zip((0, 16, 32), v)), "| mean %.2f dB, %.5f, %.4f" % tuple(np.mean([x[q] for x in v]) for q in ("psnr", "error", "ssim")), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1); dining.end()
