"""learned.py: frame 16 of the moving Dining Room, the learned light S E of several weights against the composed S (e_3 + .. + e_6), with the inputs as the trainings had them (light of the sky asked for every patch) and as the renderer has them (maps of the sky)."""
import sys, os
import default as D                                                      # first
import numpy as np, torch
import dining, teach
from frame import to
from types import SimpleNamespace
from coflo.training import global_training as GT
W = dict(s.split("=", 1) for s in sys.argv[1].split(";")); models = {k: GT.load(p)[0].cuda().eval().requires_grad_(False) for k, p in W.items()}
room = dining.Room(512, 512, .8, None, log=lambda s: None).compile(); car = room.carrier; kept = {}
for name, how in (("no maps of the sky", dict(sky=None)), ("as the renderer", {})):
    room.adapter.catch_up()
    r = room.renderer(None, rays=16, reconstructor=None, **how); to(room, 15, 48), r.coupling.update()
    if name == "as the renderer":
        for k in (15, 16): to(room, k, 48), r.update()
    to(room, 16, 48); r.coupling.update(); g = r.coupling.patch_geometry(*r.local)
    with torch.no_grad():
        s = r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None); m = s.moments.view(car.NP, car.NB, 5, 3).float().clone(); kept[name] = (g.F.clone(), g.x.clone(), m)
        E = teach.taught(r, s, 8, keep=False); y = teach.fluxes(r.states.respond(E))[0].double(); print(f"{name}: source light {float(m[:, :, 0].sum()):.2f}, composed S E* {float(y.sum()):.3f}", flush=True)
        for k, model in models.items():
            x = torch.cat([v for _, v in GT.predict_bins(model, SimpleNamespace(geo=g, spatial=room.spatial, layout=None, boundary=None, moments=m), room.operators)]).double(); a, b = x.sum(1), y.sum(1)
            print(f"   {k:10s} learned / composed {float(x.sum() / y.sum()):.3f}, off by patch {100 * float((a - b).norm() / b.norm()):.1f} %", flush=True)
    del r, s, E, y; torch.cuda.empty_cache()
a, b = kept.values(); print("form factors differ %.3f %%, sums of the rows %.4f / %.4f; features %.2e; moments differ %.1f %% (flux %.1f, first moments %.1f)" % (100 * float((a[0] - b[0]).norm() / a[0].norm()), float(a[0].sum(1).mean()), float(b[0].sum(1).mean()), float((a[1] - b[1]).abs().max()), 100 * float((a[2] - b[2]).norm() / a[2].norm()), 100 * float((a[2] - b[2])[:, :, 0].norm() / a[2][:, :, 0].norm()), 100 * float((a[2] - b[2])[:, :, 1:].norm() / a[2][:, :, 1:].norm())))
sys.stdout.flush(); dining.end()
