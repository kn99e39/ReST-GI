"""nodes.py: why the light that Lego's yellow parts send after one scattering (n = 1) is too little where it is seen. The exits of physical walks through the medium, laid on the state's 5 x 5 nodes a patch and sent off with the kernel's directions,
beside the kernel's own positions, both read by the camera against the physical image of first_order.py: what is missing in both is the state's resolution (or its directions), what differs is the kernel."""
import faulthandler, sys; faulthandler.dump_traceback_later(105, exit=True)
from lego import *                                                      # noqa: F401,F403
from coflo.physical.interop import index_torch, rng, to_dr3, to_torch3, to_torch_rgb
from coflo.physical.tracing import medium_walk, trace_light
from coflo.rendering import first_hit as F
from coflo.transport.medium import hat2
s = Lego(256).compile(); car = s.carrier; s.place(path_of(0), mitsuba=True); k = s.spec["yellow"]; mine = torch.nonzero(car.patch_surface == k)[:, 0]; row = torch.full((car.NP,), -1, dtype=torch.long, device="cuda"); row[mine] = torch.arange(len(mine), device="cuda")
y, n, turn = torch.zeros((len(mine) * 25, 3), dtype=torch.float64, device="cuda"), 8, [0]


def on_inc(order, inc):
    on = inc.front & (inc.surface == k)
    if order != 1 or not bool(on.any()): return
    p, w, f, turn[0] = inc.point[on], inc.toward[on], inc.flux[on].double(), turn[0] + 1
    exits = {"measure": False}; q, d, b, scattered = medium_walk(s.adapter, to_dr3(p, mi.Point3f), to_dr3(-w), rng(len(p), 900 + turn[0]), mi.Bool(True), exits)
    f = f * to_torch_rgb(b); q, d, prim = to_torch3(q), to_torch3(d), index_torch(exits["prim"]); g = (f.sum(1) > 0) & scattered.torch().bool()
    patch, _, c, _ = car.address(torch.full((int(g.sum()),), k, dtype=torch.long, device="cuda"), q[g], d[g], prim[g]); at, share = hat2(c[:, :2], 5)
    y.index_add_(0, (row[patch][:, None] * 25 + at).reshape(-1), (share[..., None] * f[g][:, None]).reshape(-1, 3))


for j in range(n): trace_light(s.adapter, 1 << 19, 1, 777 + j, on_inc, None)
y /= n; say("physical exits on the nodes: flux", y.sum(0).tolist())
parts = [s.medium(), *s.glass()]; r = s.renderer(None, parts, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); was, m, mode = F.coflo_total, parts[0], ["kernel"]


def alone(*a, emit_q=None, **how):
    def q_(q):
        z = q.of(m.form)
        if mode[0] == "physical": z.zero_(); m.program.sent(z.numel() // 3, torch.cat((y.float(), torch.zeros((len(y), 1), device="cuda")), 1).contiguous(), m.spread, m.form.leaving, 25, z)
        return emit_q(q)
    R, t = was(*a, emit_q=q_, **how); R.flat.zero_(); R._pool.zero_(); R._head.zero_(); return R, t


F.coflo_total = alone; z = np.load("C:/Projects/ReST-GI/results/lego/first_order.npz"); on, Y = torch.tensor(z["on"], device="cuda"), torch.tensor(z["physical"], device="cuda"); out = {}; b = lambda v: v.view(16, 16, 16, 16, 3).mean((1, 3))
for mode[0] in ("kernel", "physical"):
    r.update(); x = sum(r.image(16, 90 + j)[1]["H"] for j in range(4)).view(256, 256, 3) / 4 * on[..., None]; out[mode[0]] = x.cpu().numpy()
    print(f"positions by the {mode[0]:9s}: seen light / physical image, by colour {[round(100 * v, 1) for v in (x.sum((0, 1)) / Y.sum((0, 1))).tolist()]} %, blocks off {100 * float((b(x) - b(Y)).norm() / b(Y).norm()):.1f} %", flush=True)
np.savez("C:/Projects/ReST-GI/results/lego/nodes.npz", physical=z["physical"], **{"by_" + a: v for a, v in out.items()}); os._exit(0)
