"""chains_check.py: the delta chains of the Dining Room with start points drawn from the patches' triangles against those of the charts' maps: arrivals, flux by number of events, flux per receiving patch (against the
noise between two seeds of the former way), time of a trace."""
import sys
import time

import dining                                                           # first
import torch
from coflo.transport.compose import GLOBAL_CHAIN
from coflo.transport.delta_chains import DeltaChains

room = dining.Room(512, 512, .8, log=lambda s: None)
car, wait = room.carrier, torch.cuda.synchronize


def traced(seed, pieces):
    chains = DeltaChains(room.adapter, car, events=GLOBAL_CHAIN, seed=seed)
    if not pieces:
        chains._piece_tables = None                                     # the charts' maps, as before
    for _ in range(2):
        wait(); t = time.perf_counter(); chains.trace(); wait(); t = time.perf_counter() - t
    per = chains._onto.double().sum((2, 3))                             # [2 (one event, more), NP]
    receiving = int((per.sum(0) > 0).sum())
    return dict(ms=1e3 * t, arrivals=chains.arrivals, one=chains.flux(1).tolist(), all=chains.flux().tolist(), per=per, receiving=receiving)


l2 = lambda x, y: float((x - y).norm() / y.norm())
old, other, new, again = traced(3, False), traced(4, False), traced(3, True), traced(4, True)
for name, r in (("charts' maps, seed 3", old), ("charts' maps, seed 4", other), ("triangles, seed 3", new), ("triangles, seed 4", again)):
    print(f"{name}: {r['ms']:.0f} ms, arrivals {r['arrivals']:,}, receiving patches {r['receiving']}, flux of one event {[round(v, 5) for v in r['one']]}, of all {[round(v, 5) for v in r['all']]}")
print("flux per receiving patch, relative L2: between two seeds of the charts' maps %.4f; of the triangles %.4f; triangles against charts' maps %.4f (seed 3), %.4f (means of both seeds)"
      % (l2(old["per"], other["per"]), l2(new["per"], again["per"]), l2(new["per"], old["per"]), l2(new["per"] + again["per"], old["per"] + other["per"])))
sys.stdout.flush()
dining.end()
