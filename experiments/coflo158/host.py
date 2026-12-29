"""host.py: where the host's time of a frame of the Spaceship goes (cProfile over 40 frames, which makes the calls dearer than they are), and the time of a frame with and without the camera's rays sent off early (update(view=))."""
import cProfile, pstats, sys, time
from ship import *                                                      # noqa: F401,F403
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); r.update()
for k in range(70): s.place(path_of(k % 48)); r.update(); r.image(4, k)


def frames(n, early):
    out = []
    for k in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); s.place(path_of(k % 48)); a = time.perf_counter(); r.update(view=dict(spp=4, seed=k) if early else None); b = time.perf_counter(); r.image(4, k); torch.cuda.synchronize(); c = time.perf_counter()
        out.append((1e3 * (c - t), 1e3 * (a - t), 1e3 * (b - a), 1e3 * (c - b)))
    return np.median(np.array(out), 0).round(2)


from coflo.transport.cluster_relation import ClusterRelation; again, was = [], ClusterRelation._move
ClusterRelation._move = lambda self: (again.append([(k, self._told[k]) for k in range(5)]), was(self))[1]
for early in (False, True, False, True): print("rays early" if early else "as it is  ", "frame, place, update, image:", *frames(30, early), flush=True)
print("updates of the relation made anew for want of room:", len(again), again[:4], flush=True)
p = cProfile.Profile(); p.enable(); frames(40, True); p.disable()
for key in ("tottime", "cumulative"): pstats.Stats(p).sort_stats(key).print_stats(38)
os._exit(0)
