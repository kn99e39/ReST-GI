"""same.py ship|dining [NET]: what of the two outgoing states of a frame (q, and q + G) is the same as a frame before: to the bit, and within what the shown image cannot tell: half a step of 8 bits, 1 / 510 of sRGB, is at least
1 / (510 x 12.92) = 1.52e-4 in radiance (white at 1); what is sent is compared with what was sent last by that patch. With the links and entries that hang on it"""
import os, sys
what = sys.argv[1]
if what == "ship":
    sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo158"]
    import ship as S, torch, numpy as np
    s = S.Ship(True).compile(); d = s.canopy(); s.place(S.path_of(0), mitsuba=True); r = s.renderer(s.learned(), medium=d, chains=dict(count=1 << 20), reconstructor=sys.argv[2]); r.update(); put = lambda k: s.place(S.path_of(k % 48))
else:
    sys.path[:0] = ["C:/Projects/ReST-GI_wt150b/experiments/coflo155a"]
    import default as D, torch, numpy as np
    from frame import to
    room, r = D.made("default"); put = lambda k: to(room, k % 48, 48)
from coflo.transport.split_states import flat_radiance
split, car, c = r.states.split, r.carrier, r.coupling; P, NB = int(car.NP), int(car.NB); flat, lobed = split.flat_patches, split.lobed_patches; EPS = [1 / (510 * 12.92), 1 / 510 / 4, 1 / 510]
per = flat_radiance(car, flat, 5).view(len(flat), 25, 1); area = car.patch_area[:P].float()
got, apply = [], c.apply
def spy(out, *a, **k):
    f = (out.flat * per).clone(); L = torch.zeros((len(lobed), 3), device="cuda"); bits = torch.zeros(len(lobed), device="cuda", dtype=torch.float64)
    for part, z in zip(split.parts, out.held):
        sends = part.op.leaves().float()                                    # [3, numbers]: flux that a unit of a number sends
        at = torch.as_tensor(part.at, device="cuda"); L.index_add_(0, at, torch.einsum("cn,pnsc->pc", sends, z) if sends.dim() == 2 else z.sum((1, 2))); bits.index_add_(0, at, (z.double() * 1.0000001).sum((1, 2, 3)))
    got.append((f, L / area[lobed][:, None] / np.pi, bits, None if out.unlit is None else out.unlit.clone())); return apply(out, *a, **k)
c.apply = spy
def frame(k): got.clear(); put(k); r.update(view=dict(spp=4, seed=0)); r.image(4, 0); return [x for x in got]
c.apply = apply
for k in range(80): put(k); r.update(view=dict(spp=4, seed=0)); r.image(4, 0)
c.apply = spy; before = frame(32); n = len(before); sent = [[list(x) for x in before] for _ in EPS]; tot = {}
rel = c.rel
for k in range(33, 49):
    now = frame(k)
    for i, (x, y) in enumerate(zip(before, now)):
        same = torch.zeros(P, dtype=torch.bool, device="cuda"); same[flat] = (x[0] == y[0]).all((1, 2)); same[lobed] = x[2] == y[2]; dark = torch.zeros_like(same); dark[flat] = (y[0] == 0).all((1, 2)); dark[lobed] = y[2] == 0
        entries = rel.data[:rel.count]; whom, of = torch.div(entries[:, 0].long(), NB, rounding_mode="floor"), torch.div(entries[:, 1].long(), NB, rounding_mode="floor"); ok = (whom < P) & (of < P)
        links = rel.links[:rel.held]; nodes = rel.clusters.tree; 
        row_patch = rel.clusters.patch_of_row; row_node = torch.repeat_interleave(torch.arange(rel.clusters.N, device="cuda"), torch.as_tensor(nodes.size, device="cuda").long())
        def shares(changed):
            node = torch.zeros(rel.clusters.N, dtype=torch.bool, device="cuda").index_put_((row_node[changed[row_patch]],), torch.tensor(True, device="cuda"))
            stood = links[:rel.stood]; return [float(changed.float().mean()), float(changed[of[ok]].float().mean()), float(node[stood[:, 1].long()].float().mean()) if len(stood) else 0.]
        rows = {"dark": [float(dark.float().mean()), 0, 0], "not the same to the bit": shares(~same)}
        for e, kept in zip(EPS, sent):
            far = torch.zeros(P, device="cuda"); far[flat] = (y[0] - kept[i][0]).abs().amax((1, 2)); far[lobed] = (y[1] - kept[i][1]).abs().amax(1); ch = far > e
            f = ch[flat]; l = ch[lobed]; kept[i][0] = torch.where(f[:, None, None], y[0], kept[i][0]); kept[i][1] = torch.where(l[:, None], y[1], kept[i][1]); rows[f"more than {e:.2e}"] = shares(ch)
        for name, v in rows.items(): tot.setdefault((i, name), []).append(v)
    before = now
print("patches", P, "links", rel.held, "stood", rel.stood, "entries", rel.count, "couplings a frame", n); print("coupling, what: shares of the patches, of the entries by their sender, of the standing links whose sender (cluster) holds one")
for (i, name), v in tot.items(): print(f"  {i + 1} {name:26s}", np.round(np.mean(v, 0), 3).tolist())
sys.stdout.flush(); os._exit(0)
