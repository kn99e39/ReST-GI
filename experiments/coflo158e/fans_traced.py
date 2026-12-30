"""traced.py OUT: frame 16 of the Dining Room, the last coupling of the frame (the one that is looked at): the light that it brings onto the 4 x 4 cells of the patches of the teapot, the jug, .. : of links alone (near), of clusters (far),
as if it lay evenly; beside the same outgoing state gathered by rays from these cells (4,096 a cell, by cosine)."""
import sys, os
import default as D                                                      # first
import numpy as np, torch
from frame import to
from coflo.transport import compose as K, coupling_kernel as CK
from coflo.transport.links import Elements
room, r = D.made("default"); car = room.carrier; couple = K._couple; kept = {}
NAMES = ("Ceramic_0005", "Ceramic_0006", "Ceramic_0003"); M = 1024; gen = torch.Generator("cuda").manual_seed(5)
names = [s.shape_id for s in car.specs]; of = car.patch_surface[:car.NP].cpu().numpy(); P = car.NP
def rays_of(p, m=M):
    pr = car.bin_projected.double(); cum = torch.cumsum(pr, 0) / pr.sum(); p = torch.as_tensor(p, device="cuda"); n = len(p); size = 16 * m
    u = torch.rand((n * size, 5), generator=gen, device="cuda", dtype=torch.float64); c = torch.arange(16, device="cuda").repeat_interleave(m).repeat(n); pp = p.repeat_interleave(size)
    b = torch.searchsorted(cum, (torch.arange(m, device="cuda").repeat(16 * n) + u[:, 4]) / m).clamp_max(car.NB - 1)
    q = torch.stack(((c // 4 + u[:, 0]) / 4, (c % 4 + u[:, 1]) / 4, u[:, 2], u[:, 3]), 1); w = car.chart_density(pp, q) * car.patch_area[pp] / 16 * pr.sum() / m
    x, k, d = car.rays(pp, b, q); hit, bb, qq, cos, _ = r.tracer.addressed((x + 1e-4 * k).float(), d.float()); return pp * 16 + c, w, hit, bb, qq
def spy(adapter, carrier, outgoing, *a, seen=False, **k):
    if not seen: return couple(adapter, carrier, outgoing, *a, seen=False, **k)
    if kept.get("on"):
        chosen = np.nonzero(np.isin(of, [names.index(n) for n in NAMES if n in names]))[0]; cell, w, hit, bb, qq = rays_of(chosen)
        CK.PEEK = dict(asks=(hit.int().contiguous(), bb.int().contiguous(), qq.float().contiguous()))
    x = couple(adapter, carrier, outgoing, *a, seen=True, **k)
    if kept.get("on"):
        kept["peek"] = CK.PEEK; kept["T"] = torch.zeros((P * 16, 3), device="cuda", dtype=torch.float64).index_add_(0, cell, CK.PEEK["L"].double() * w[:, None]).view(P, 16, 3); print("rays left to charts %.4f" % float((hit == -2).float().mean()))
    CK.PEEK = None
    return x
K._couple = spy
to(room, 15, 48), r.update(); kept["on"] = True; to(room, 16, 48), r.update(); K._couple = couple
peek = kept["peek"]
kernel = r.coupling._kernel; split = kernel.split; rel = r.coupling.rel; slots = split.slots.cpu().numpy(); wholes = len(split.full_patches); print("levels", kernel._tables(rel, r.coupling._exposed(), kernel._overlooked, True)[0]["many"])
res = {}
share = (Elements._profiles(car, 2)[2][:, :, None] / 4).expand(P, 4, 4).reshape(P, 16) if rel.tab.profile is not None else torch.full((P, 16), 1 / 16., device="cuda", dtype=torch.float64)
bare = rel.bare.view(P, 16) if rel.bare is not None else torch.ones(P, 16, device="cuda")
def ours(p):
    s = slots[p]
    def cells(x, k): t = x[-1 - s - wholes, k] if s < 0 else x[s]; return t.double()
    near, both = [(q[0] if s < 0 else q[1]) for q in (peek["near"], peek["all"])]
    n, a = cells(near, 0), cells(both, 0); e = cells(both, 1) if s < 0 else None
    return n[5:21], a[5:21], a[:5], (e if e is not None else None)
for name in ("Ceramic_0005", "Ceramic_0006", "Ceramic_0003"):
    if name not in names: continue
    on = np.nonzero(of == names.index(name))[0]; T = [(kept['T'][p], 0.) for p in on]; rows = []
    for p, (t, lost) in zip(on, T):
        n, a, coarse, e = ours(p); y = lambda v: float(v.sum()); b = bare[p].double(); rows.append((p, y(t), y(t * b[:, None]), y(n), y(a), y(a) + y(coarse) if e is None else y(e), float(car.patch_area[p]), float(b.mean()), lost))
        s = share[p]; f = lambda v: (v.sum(1) / s.clamp_min(1e-9)); X, Y = f(t), f(a); res[f"{name}_{p}"] = np.stack([f(t).cpu().numpy(), f(n).cpu().numpy(), f(a).cpu().numpy(), b.cpu().numpy(), s.cpu().numpy()])
        rows[-1] += (float((X * Y).sum() / (X.norm() * Y.norm()).clamp_min(1e-30)), slots[p] < 0, bool(rel.bends[p]))
    k = np.array(rows, float); print(f"{name}: {len(on)} patches; light traced {k[:, 1].sum():.5f} (uncovered part {k[:, 2].sum():.5f}), near links {k[:, 3].sum():.5f}, near and far {k[:, 4].sum():.5f}, counted evenly {k[:, 5].sum():.5f}")
    for q in k[np.argsort(-k[:, 1])][:10]: print("   patch %d area %.5f bare %.2f lobed %d bends %d | traced %.5f (uncovered %.5f) near %.5f all %.5f even %.5f | likeness of the cells %.3f, rays left to charts %.3f" % (q[0], q[6], q[7], q[10], q[11], q[1], q[2], q[3], q[4], q[5], q[9], q[8]))
np.savez_compressed(sys.argv[1], **res); sys.stdout.flush(); D.dining.end()
