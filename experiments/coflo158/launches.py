"""launches.py [glass] [frames]: what every kernel of a frame of the Spaceship costs on the device (events around each launch), and where the frame's time goes by stages."""
import sys, time
from collections import defaultdict
from ship import *                                                      # noqa: F401,F403
from coflo.physical import cuda_kernel, ray_kernel
glass = "glass" in sys.argv; s = Ship(glass).compile(); domains = s.canopy() if glass else None; s.place(path_of(0), mitsuba=True)
r = s.renderer(None, medium=domains, chains=dict(count=1 << 20)); r.update(); r.image(4, 1); held = []


def timed(cls):
    was = cls.__call__

    def call(self, lanes, *args):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record(); out = was(self, lanes, *args); b.record(); held.append((self.name, lanes, a, b))
        return out
    cls.__call__ = call


for k in range(1, 70):
    s.place(path_of(k % 48)); r.update(view=dict(spp=4, seed=k)); r.image(4, k)
timed(cuda_kernel.Kernel); timed(ray_kernel.RayKernel); total = defaultdict(lambda: [0, 0, 0.]); N = 6
torch.cuda.synchronize(); t = time.perf_counter()
for k in range(9, 9 + N):
    s.place(path_of(k)); sec = r.update(view=dict(spp=4, seed=k)); r.image(4, k)
torch.cuda.synchronize(); whole = 1e3 * (time.perf_counter() - t) / N
for name, lanes, a, b in held:
    x = total[name]; x[0] += 1; x[1] += lanes; x[2] += a.elapsed_time(b)
print(f"frame {whole:.1f} ms (with the events), kernels {sum(x[2] for x in total.values()) / N:.1f} ms", {q: round(1e3 * v, 1) for q, v in sec.items()})
for name, (n, lanes, ms) in sorted(total.items(), key=lambda x: -x[1][2])[:45]: print(f"{name:20s} {ms / N:7.2f} ms  {n / N:6.1f} launches  {lanes / N / 1e6:9.3f} M lanes")
say("end"); os._exit(0)
