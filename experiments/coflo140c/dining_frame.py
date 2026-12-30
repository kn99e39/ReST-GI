"""dining_frame.py OUT [--time] [--quality] LABEL=FILE ..: the moving Dining Room by experiments/coflo152/frame.py (its frames, references, samples and errors), with generators of the trial in the learned one's place. One scene, one after the other.
OUT_<label>.json, OUT_<label>.npz (pictures), OUT_time_<label>.json. Path: experiments/coflo152, coflo150, coflo150a, coflo154, coflo140c."""

import gc
import sys
from types import SimpleNamespace

import frame                                                            # first (experiments/coflo152: sets the scene's module up)
import dining
import generators as G
import run
import torch
from coflo.transport.kept_factors import KeptFactors
from coflo.transport.split_states import PRICE

a = [x for x in sys.argv[2:] if not x.startswith("--")]
room = dining.Room(frame.N, frame.N, .8, None, log=lambda s: None).compile()
r = room.renderer(G.GlobalGenerator(octaves=10, by_place=True).cuda().eval(), links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1), rays=16, price=PRICE, sky=dict(suns=4, first=8), clusters=True, reconstructor=None)
r.factors = None
car, motions = room.carrier, {}
names, sur = [s.shape_id for s in car.specs], car.patch_surface[:car.NP].long()
for i, (shapes, *_) in enumerate(dining.moves()):
    for n in shapes:
        motions[n] = motions.get(n, ()) + (i,)
G.bodies({str(m): torch.isin(sur, torch.tensor([names.index(n) for n in motions if motions[n] == m], device=sur.device)).cuda() for m in sorted(set(motions.values()))})
r.coupling.update()                                                     # the scene as it was loaded: what the labels are
g = r.coupling.patch_geometry(*r.local)
rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone())
del g
for spec in a:
    label, path = spec.split("=", 1)
    r.factors = r.state = None
    gc.collect(), torch.cuda.empty_cache()
    m = None if path == "nothing" else G.load(path)[0].requires_grad_(False)
    r.factors = run.Nothing(r.states) if m is None else KeptFactors(m, r.states, .1) if getattr(m, "kind", "plain") == "plain" else run.runtime(m, r, rest)
    room.place(frame.path_of(0, 48)), r.update()
    frame.made = lambda exact: (room, r)
    print("==", label, flush=True)
    if "--quality" in sys.argv:
        frame.quality(f"{sys.argv[1]}_{label}.npz", f"{sys.argv[1]}_{label}.json", False)
    if "--time" in sys.argv:
        frame.times(f"{sys.argv[1]}_time_{label}.json", False)
        print("factors made again in the last frame", r.factors.renewed, flush=True)
dining.end()
