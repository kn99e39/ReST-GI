"""camera_cost.py: what the camera's kernel costs on the Spaceship by its parts: 4 samples a pixel with and without the light samples, the chains' light, the sky's map, records and the ways through glass (settings of the
launch alone; events around the launch), and rays a lane that nothing is done with."""
import sys, time
from ship import *                                                      # noqa: F401,F403
from coflo.physical import cuda_kernel, ray_kernel
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d); r.update(); s.place(path_of(11)); r.update(); held = []
was = ray_kernel.RayKernel.__call__


def call(self, lanes, *args):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2)); a.record(); out = was(self, lanes, *args); b.record(); held.append((self.name, lanes, a, b))
    return out


ray_kernel.RayKernel.__call__ = call


def ms(name, **settings):
    held.clear(); times = []
    for k in range(6):
        r.image(4, 50 + k, **settings); torch.cuda.synchronize()
    for n, lanes, a, b in held:
        if n == "first_hit": times.append(a.elapsed_time(b))
    print(f"{name:40s} {np.median(times):6.2f} ms", flush=True)


ms("as it is")
sky = r.points.sky; many = sky.suns
for k in (2, 1): sky.suns = k; ms(f"{k} directions to the emitters")
sky.suns = many
for k in (4, 2, 1, 0): ms(f"{k} events more at most", max_delta=k)
ms("no lobe is followed", min_lobe=0.)
say("end"); os._exit(0)
