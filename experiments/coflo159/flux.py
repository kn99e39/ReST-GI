"""flux.py: patch by patch the light that arrives from the lamp (s) and what is sent on from it (q) in the Lego scene: traced (packets from the lamp, the physical walk in the medium) beside the renderer's states; sums by surface"""
import faulthandler, sys; faulthandler.dump_traceback_later(105, exit=True)
from lego import *                                                      # noqa: F401,F403
from coflo.rendering import first_hit as F
from coflo.training.targets import probe_states
s = Lego(256).compile(); car = s.carrier; s.place(path_of(0), mitsuba=True)


class PatchFlux:
    def __init__(self): self.values = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda")
    def add(self, patch, bins, q, flux): self.values.index_add_(0, patch, flux.double())
    def divide_(self, v): self.values /= v; return self


traced, t, n = dict(s=PatchFlux(), q=PatchFlux()), time.time(), 6
probe_states(s.adapter, car, traced, 1, 1 << 19, n, 4242); say(f"traced {n} x 2^19 packets in {time.time() - t:.0f} s")
parts = [s.medium(), *s.glass()]; r = s.renderer(None, parts, chains=dict(count=1 << 20)); torch.cuda.empty_cache(); was, got = F.coflo_total, {}; m, split = parts[0], r.states.split


def of_medium(x, form, leaving):
    """The flux of the medium's numbers [patches, numbers, rows, 3]."""
    if leaving: c = form.flux().double()
    else: one = torch.ones((len(form.E), 1), dtype=torch.float64, device="cuda"); c = torch.linalg.lstsq(form.E.double(), one).solution[:, 0]
    return torch.einsum("r,prsc->pc", c, x.double())


def spy(*a, source=None, emit_q=None, **how):
    def src(adapter, incident, unread):
        out = source(adapter, incident, unread); f = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda"); f[split.flat_patches] = incident.flat.view(len(split.flat_patches), -1, 3).double().sum(1); f[m.patches] = of_medium(incident.of(m.form), m.form, False); got["s"] = f; return out
    src.own = getattr(source, "own", False)
    def q_(q):
        f = torch.zeros((car.NP, 3), dtype=torch.float64, device="cuda"); f[split.flat_patches] = q.flat.view(len(split.flat_patches), -1, 3).double().sum(1); f[m.patches] = of_medium(q.of(m.form), m.form, True); got["q"] = f; return emit_q(q)
    return was(*a, source=src, emit_q=q_, **how)


F.coflo_total = spy; r.update(); say("state")
for name, k in s.spec.items():
    on = car.patch_surface == k; row = []
    for w in ("s", "q"):
        a, b = got[w][on], traced[w].values[on]; row.append(f"{w}: " + " ".join(f"{100 * float(x):6.1f}" for x in (a.sum(0) / b.sum(0).clamp_min(1e-12))) + f" % (off by patch {100 * float((a - b).abs().sum() / b.sum().clamp_min(1e-12)):5.1f} %)")
    print(f"{name:14s} {'  '.join(row)}   traced s {float(traced['s'].values[on].sum()):.3f}", flush=True)
torch.save(dict(ours={k: v.cpu() for k, v in got.items()}, traced={k: v.values.cpu() for k, v in traced.items()}, surface=car.patch_surface.cpu(), area=car.patch_area.cpu()), "C:/Projects/ReST-GI/results/lego/flux.pt"); os._exit(0)
