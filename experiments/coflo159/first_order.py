"""first_order.py: the light that Lego's yellow parts send after one scattering inside (n = 1), from the state (kernel, patches and all) beside the physical walk through the medium (TransportCamera, medium_excursion), at the pixels that see them first.
256 x 256, few samples a launch (this PC's display card)."""
import faulthandler, sys; faulthandler.dump_traceback_later(100, exit=True)
from lego import *                                                      # noqa: F401,F403
from coflo.rendering import first_hit as F
from coflo.rendering.transport_camera import TransportCamera
s = Lego(256).compile(); parts = [s.medium(), *s.glass()]; s.place(path_of(0), mitsuba=True); r = s.renderer(None, parts, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); was = F.coflo_total


def alone(*a, **how):
    """The composition's state without what it holds (the renderer adds the order n = 1 of the medium behind it)."""
    R, t = was(*a, **how); R.flat.zero_(); R._pool.zero_(); R._head.zero_(); return R, t


F.coflo_total = alone; r.update(); H = sum(r.image(16, 90 + k)[1]["H"] for k in range(4)) / 4; F.coflo_total = was; say("state")
cam = r._camera(r._view(1, 1, middle=True), r.chains); cam.trace_first(); view = r._view(4, 7); view["reconstructor"] = object(); from coflo.rendering.kernel_camera import KernelCamera
c = KernelCamera(s.adapter, s.carrier, 1, 3, scene=r.tracer, material=r._material(), chains=r.chains, middle=True, shots=True); c.trace_first(); yellow = r.tracer.shape_ids.index("yellow"); on = (c.shots["key"] == yellow).view(256, 256)
s.place(path_of(0), mitsuba=True); L, spent, took = 0, 0, []
while spent < 24 and time.time() - T0 < 80:
    t = time.time(); base = TransportCamera(s.adapter, s.carrier, 1, 500 + spent, batch=1, medium_excursion=True, connect=True).trace()[0]; torch.cuda.synchronize(); took.append(time.time() - t); L = L + base["L1"]; spent += 1
L = L / spent; say(f"{spent} physical samples, {1e3 * np.median(took):.0f} ms each"); x, y = (v.view(256, 256, 3) * on[..., None] for v in (H, L)); b = lambda v: v.view(16, 16, 16, 16, 3).mean((1, 3))
print("yellow pixels", int(on.sum()), "| light n = 1, state / physical, by colour", (100 * x.sum((0, 1)) / y.sum((0, 1))).tolist(), "| blocks off", float((b(x) - b(y)).norm() / b(y).norm()), flush=True)
np.savez("C:/Projects/ReST-GI/results/lego/first_order.npz", state=x.cpu().numpy(), physical=y.cpu().numpy(), on=on.cpu().numpy()); os._exit(0)
