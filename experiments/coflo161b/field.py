"""field.py NAME: the light that the floor's middle (12.2 m) sends, as a build with every order holds it (state and map of the sky), on a grid of 2.5 cm; the mean of 6 builds with other random numbers: into <name>/field.npz"""
import os, sys
sys.path[:0] = ["C:/Projects/ReST-GI/results/coflo162"]
import three_in as T, torch, numpy as np
from coflo.rendering import first_hit as F
from coflo.transport import compose as K
def every(*a, generator=None, geometry=None, **k): return K.explicit_total(*a, orders=16, **k)
name = sys.argv[1]; s = T.Three(name).compile(); d = s.canopy(); s.place(T.S.path_of(0), mitsuba=True); F.coflo_total = every; r = s.renderer(None, medium=d, chains=dict(count=1 << 20), reconstructor=None)
G, W = 488, 12.2; u = (torch.arange(G, device="cuda", dtype=torch.float32) + .5) / G * W - W / 2; x = torch.stack((u.repeat_interleave(G), torch.full((G * G,), .1, device="cuda"), u.repeat(G)), 1).contiguous(); down = torch.tensor([[0., -1., 0.]], device="cuda").expand_as(x).contiguous()
state = sky = 0; n = 6
for k in range(n):
    r.seed = 11 + 7 * k; s.place(T.S.path_of(1)); r.update(); s.place(T.S.path_of(0)); r.update(); r.update()
    patch, bins, q, _, hit = r.tracer.addressed(x, down); ok = (patch >= 0) & (hit[:, 0] == s.carrier.index["Backdrop_In"])
    L = torch.zeros((G * G, 3), dtype=torch.float64, device="cuda"); up = torch.zeros_like(bins); L[ok] = r.state.radiance(patch[ok].long(), up[ok].long(), q[ok].double()).double(); state = state + L / n
    E = r.points.sky.read(patch.clamp_min(0).to(torch.int32).contiguous(), q[:, :2].float().contiguous()); sky = sky + E.double() * ok[:, None] / n
np.savez_compressed(T.O / name / "field.npz", state=state.view(G, G, 3).cpu().numpy().astype(np.float32), sky=sky.view(G, G, 3).cpu().numpy().astype(np.float32), ok=ok.view(G, G).cpu().numpy()); print(name, "state %.4f sky %.4f" % (float(state.mean()), float(sky.mean())), "on the floor", float(ok.double().mean())); sys.stdout.flush(); os._exit(0)
