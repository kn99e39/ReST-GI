"""orders_lost.py: where teach.taught loses the light of the higher orders: every order's outgoing light as it composes them (one incident state written over, by the runtime's respond / apply), and with a new incident state an order."""
import sys, os
import default as D                                                      # first
import torch, dining, teach
from frame import to
room = dining.Room(512, 512, .8, None, log=lambda s: None).compile(); r = room.renderer(None, rays=16, reconstructor=None, sky=None); to(room, 16, 48); r.coupling.update(); L = lambda x: round(float(teach.fluxes(x)[0].double().sum()), 3)
source = lambda **k: r.points.add(r.adapter, r.states.incident(**k), r.seed, None)
with torch.no_grad():
    for name, keeps, over in (("as taught: s with moments, written over", True, True), ("s without moments, written over", False, True), ("a new state an order", True, False)):
        s = source(**(dict(moments=True) if keeps else {})); row = []
        for k in range(1, 8):
            out = r.states.respond(s); row.append(L(out)); s = r.coupling.apply(out, s, over=True) or s if over else r.coupling.apply(out)
        print(f"{name}: light of b_1 ..", row, flush=True)
    print(type(s).__name__, [k for k in vars(s)][:24]); s = source(moments=True); print("fields that the source state brings:", {k: (type(v).__name__ if v is not None else None) for k, v in vars(s).items() if k not in ("carrier", "split")})
sys.stdout.flush(); dining.end()
