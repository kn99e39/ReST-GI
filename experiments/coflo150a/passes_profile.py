"""passes_profile.py: where the two passes that go through Dr.Jit spend their time in a frame of the moving Dining Room: the recorded kernels, and the carrier's address of hits on meshes (torch)."""
import collections
import sys
import time

import dining                                                           # first
import torch
from coflo.geometry.surfaces import SurfaceCarrier
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.delta_chains import DeltaChains
from coflo.transport.direct_source import DirectSource
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of

wait, acc, stack = torch.cuda.synchronize, collections.defaultdict(lambda: [0, 0., 0]), []


def wrap(owner, name):
    f = getattr(owner, name)

    def g(*a, **kw):
        wait(); t = time.perf_counter(); stack.append(0.)
        try:
            return f(*a, **kw)
        finally:
            wait(); d = time.perf_counter() - t; inner = stack.pop()
            if stack:
                stack[-1] += d
            x = acc[f"{owner.__name__}.{name}"]
            x[0] += 1; x[1] += d - inner; x[2] += d
    setattr(owner, name, g)


room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1), reconstructor=None)


def frame(k):
    room.place(path_of(k, 40)); R.update(); wait(); R.image(1, k); wait()


for k in range(4):
    frame(k)
for owner, names in ((SurfaceCarrier, ("address", "rays")), (TransportCamera, ("trace_first", "_loop_pass", "_chain_light_open", "_addresses", "read", "_flush")),
                     (DeltaChains, ("trace", "_pass", "_allocate", "_reconstruct", "_keep", "_points", "incident")), (DirectSource, ("add",))):
    for name in names:
        if hasattr(owner, name):
            wrap(owner, name)
N = 6
for k in range(4, 4 + N):
    frame(k)
print("ms a frame: own time / with what it calls; calls a frame")
for name, (n, own, whole) in sorted(acc.items(), key=lambda x: -x[1][2]):
    print(f"  {name:36s} {1e3 * own / N:8.1f} {1e3 * whole / N:8.1f}   {n / N:.1f}")
rec = R.chains.records
print("chain arrivals kept:", len(rec["patch"]), "of", R.chains.count, "start points; arrivals in all", R.chains.arrivals)
sys.stdout.flush()
dining.end()
