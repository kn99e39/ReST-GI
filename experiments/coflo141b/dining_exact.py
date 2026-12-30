"""dining_exact.py OUT: the moving Dining Room at frames 0, 16 and 32 on the carrier of with_carrier.py: every order by repeated coupling (compose.explicit_total, 16 orders, no generator), against path tracing."""
import os, sys
import frame                                                            # first
import dining
from coflo.rendering import first_hit as F
from coflo.transport.compose import explicit_total
from coflo.transport.split_states import PRICE
F.coflo_total = lambda *a, generator=None, geometry=None, **how: explicit_total(*a, orders=16, **how)
room = dining.Room(frame.N, frame.N, .8, None, log=lambda s: None).compile()
r = room.renderer(None, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1), rays=16, price=PRICE, sky=dict(suns=4, first=8), clusters=True, reconstructor=None)
room.place(frame.path_of(0, 48)), r.update(); frame.made = lambda exact: (room, r); print("==", room.carrier.NP, "patches", flush=True); frame.quality(f"{sys.argv[1]}_orders.npz", f"{sys.argv[1]}_orders.json", False)
sys.stdout.flush(); os._exit(0)
