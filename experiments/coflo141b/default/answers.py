"""answers.py: the light of the training's answers S E* (depth 8: b_3 .. b_6) by the mended teach.py, against the orders composed with a new incident state each, at two placements."""
import sys, torch, dining, teach
from coflo.transport import split_states as _
room = dining.Room(256, 256, .8, None, log=lambda s: None).compile(); r = room.renderer(None, clusters=True, rays=16, reconstructor=None); P = teach.Placements(room, r, 8, 2, 1500); L = lambda x: teach.fluxes(x)[0].double()
for k in range(2):
    with torch.no_grad():
        g, m, total = P.states(P.v[k]); y = L(r.states.respond(total)); s = r.points.add(r.adapter, r.states.incident(moments=True), 0); b = []
        for n in range(1, 7): out = r.states.respond(s); b.append(L(out)); s = r.coupling.apply(out)
        z = sum(b[2:]); print(f"placement {k}: answer {float(y.sum()):.3f}, orders 3 to 6 {float(z.sum()):.3f} {[round(float(x.sum()), 2) for x in b]}, off by patch {100 * float((y.sum(1) - z.sum(1)).norm() / z.sum(1).norm()):.2f} %", flush=True)
sys.stdout.flush(); dining.end()
