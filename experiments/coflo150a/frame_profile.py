"""frame_profile.py [frames=N] [small=0.04] [links={..}]: one frame of the moving Dining Room taken apart: every named step and every kernel awaited (so the sum is more than a frame that runs freely); ms a frame, own time and with what a step calls."""
import collections
import json
import sys
import time

import dining                                                           # first
import torch
import coflo.geometry.surfaces as GS
import coflo.physical.ray_kernel as RK
import coflo.physical.shapes as SH
import coflo.rendering.transport_camera as TC
import coflo.transport.coupling_kernel as CK
import coflo.transport.delta_chains as DC
import coflo.transport.direct_source as DS
import coflo.transport.exposure as EX
import coflo.transport.kept_factors as KF
import coflo.transport.link_coupling as LC
import coflo.transport.links_kernels as LK
import coflo.transport.lobes as L
import coflo.transport.split_states as SS
from coflo.physical.cuda_kernel import Kernel
from coflo.transport.generator import GlobalGenerator
from profile_moving import path_of

P = dict(frames=6, small=None, links=dict(eps=2., max_level=4, vis_level=0, r0=0, eps_r=4., max_r=1), **{k: json.loads(v) for k, v in (s.split("=", 1) for s in sys.argv[1:])})
wait, acc, stack = torch.cuda.synchronize, collections.defaultdict(lambda: [0, 0., 0.]), []


def timed(f, name):
    def g(*a, **kw):
        wait(); t = time.perf_counter(); stack.append(0.)
        try:
            return f(*a, **kw)
        finally:
            wait(); d = time.perf_counter() - t; inner = stack.pop()
            if stack:
                stack[-1] += d
            x = acc[name]
            x[0] += 1; x[1] += d - inner; x[2] += d
    return g


room = dining.Room(512, 512, .8, log=lambda s: None).compile()
torch.manual_seed(1)
R = room.renderer(GlobalGenerator().to("cuda").eval(), links=P["links"], small=P["small"], reconstructor=None)


def frame(k):
    room.place(path_of(k, 40)); R.update(); wait(); R.image(1, k); wait()


for k in range(4):
    frame(k)
WRAP = ((dining.Room, ("place",)), (LC.LinkCoupling, ("update", "patch_geometry", "apply", "form_factors")), (LK.KernelLinkRelation, ("update", "_renew", "_pose", "_covers", "_finish", "_roots")), (EX.Exposure, ("update", "asked", "sample", "_on_meshes")),
        (SH.Shapes, ("follow",)), (RK.Group, ("place",)), (GS.SurfaceCarrier, ("rays", "address", "locate", "chart_density")), (DS.DirectSource, ("add", "_lay", "_arriving")),
        (SS.SplitResponse, ("respond", "global_incident")), (SS.SplitReadout, ("respond",)), (SS.SplitReadField, ("assemble", "expose", "radiance")), (SS.SplitField, ("take", "landing")), (SS.Modes, ("directed", "flat")),
        (CK.SplitCoupling, ("_tables", "_lobes", "apply")), (KF.KeptFactors, ("follow", "incident", "_make")), (L.Columns, ("table", "encode", "add", "arranged")), (L.Mirror, ("arranged", "rest", "table")), (L.Weigh, ("__call__",)),
        (DC.DeltaChains, ("trace", "_pass", "_allocate", "_reconstruct", "_keep", "_points", "incident", "_landings")), (TC.TransportCamera, ("trace_first", "_loop_pass", "_chain_light_open", "read")))
for owner, names in WRAP:
    for name in names:
        if name in owner.__dict__:
            setattr(owner, name, timed(owner.__dict__[name], f"{owner.__name__}.{name}"))
calls = {Kernel: Kernel.__call__, RK.RayKernel: RK.RayKernel.__call__}
for cls, call in calls.items():
    def launch(self, lanes, *a, call=call, kind="rays" if cls is RK.RayKernel else "kernel"):
        return timed(call, f"{kind} {self.name}")(self, lanes, *a)
    cls.__call__ = launch
N = int(P["frames"])
t0 = time.perf_counter()
for k in range(4, 4 + N):
    frame(k)
print(f"{1e3 * (time.perf_counter() - t0) / N:.0f} ms a frame with every step awaited; {room.carrier.NP} patches, {len(R.coupling.rel.row):,} entries")
print("ms a frame: own / with what it calls; calls a frame")
for name, (n, own, whole) in sorted(acc.items(), key=lambda x: -x[1][2]):
    if 1e3 * whole / N >= .3:
        print(f"  {name:38s} {1e3 * own / N:8.1f} {1e3 * whole / N:8.1f}   {n / N:6.1f}")
sys.stdout.flush()
dining.end()
