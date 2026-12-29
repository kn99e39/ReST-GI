"""orders.py [orders ..]: the Lego scene with the light of so many scatterings by repeated coupling (explicit_total) in place of a generator: what the state is worth when no order is missing. Images of 32 samples at the frames of the reference point."""
import faulthandler, sys; faulthandler.dump_traceback_later(100)
from lego import *                                                      # noqa: F401,F403
from coflo.rendering import first_hit as F
from coflo.transport.compose import explicit_total
s = Lego().compile(); parts = [s.medium(), *s.glass()]; s.place(path_of(0), mitsuba=True); r = s.renderer(None, parts, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); r.update(); say("first update")
was, y, out = F.coflo_total, references(), {}
shown = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
for orders in [int(v) for v in sys.argv[1:]] or [2, 4, 8, 16]:
    def total(*a, generator=None, geometry=None, **how): return explicit_total(*a, orders=orders, **how)
    F.coflo_total = total if orders > 2 else was; rows = []
    for k in y:
        s.place(path_of(k)); r.update(); x = (sum(r.image(4, 50 + j)[0] for j in range(8)) / 8).cpu().numpy().reshape(512, 512, 3); on = y[k].sum(-1) > 1e-6; e = shown(x) - shown(y[k]); out[f"{orders}_{k}"] = x.astype(np.float32)
        rows.append((100 * x.mean() / y[k].mean(), *(100 * x.mean((0, 1)) / y[k].mean((0, 1))), -10 * np.log10((e[on] ** 2).mean())))
    m = np.mean(rows, 0); print(f"orders to {orders:2d}: light {m[0]:.1f} %, by colour {m[1:4].round(1)}, on the model {m[4]:.2f} dB", flush=True)
out.update({f"frame_{k}": out[f"{orders}_{k}"] for k in y}); np.savez("C:/Projects/ReST-GI/results/lego/orders.npz", **out); say("end"); os._exit(0)
