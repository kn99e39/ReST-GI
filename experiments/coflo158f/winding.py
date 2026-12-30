"""winding.py SCENE: every point that the new rule covers and the old one does not (the exposure without KernelScene.closed): whether it lies in a closed mesh, by the winding number (the solid angles of all its triangles, over 4 pi); and points left
bare that lie in one"""
import os, sys, math
which = sys.argv[1]
if which == "dining":
    import default as D, torch
    from frame import to
    room, r = D.made("default"); to(room, 0, 48); room.adapter.catch_up(); a, c = room.adapter, room.carrier
else:
    sys.path[:0] = ["C:/Projects/ReST-GI/results/spaceship/three"]
    import three as T, torch, mitsuba as mi
    S = T.scenes
    if which == "lr3":
        P = S.protocol(S.ROOT / "experiments/coflo140/atlas_lr3.json"); w = torch.load("C:/Projects/ReST-GI/results/coflo140d/kept/lr3/lr3_carrier.pt", map_location="cpu", weights_only=False)["what"]
        P.update(out="C:/Projects/ReST-GI/results/coflo140d/kept/lr3", surface_budget=None, sizes=dict(zip(w["shapes"], w["sizes"]))); a = S.adapter(P, mi); c = S.kept_carrier(P, a, lambda: sys.exit("no carrier"))
    else: s = T.Three(which); s.place(T.S.path_of(0), mitsuba=True); a, c = s.adapter, s.carrier
from coflo.physical.scene_kernel import KernelScene
from coflo.transport import exposure as E
k = KernelScene(a, c); G = 48; take = E.ShapeCover.take
new = E.scene_exposure(a, c, scene=k)
def without(self, scene):
    take(self, scene)
    if scene is not None: self.bodies.set(closed=None)
E.ShapeCover.take = without; old = E.scene_exposure(a, c, scene=k); E.ShapeCover.take = take
def bare(ex):
    e = torch.ones((c.NP, G * G), dtype=torch.bool, device="cuda"); e[ex.code == -2] = False; e[ex.partial] = ex.e.flatten(1).bool(); return e
eo, en = bare(old), bare(new); gen = torch.Generator(device="cuda").manual_seed(1); more, less = eo & ~en, ~eo & en
print(which, "points newly covered", int(more.sum()), "on", int(more.any(1).sum()), "patches; newly bare", int(less.sum()))
u = (torch.arange(G, device="cuda", dtype=torch.float64) + .5) / G
def points(mask, n):
    at = torch.nonzero(mask); at = at[torch.randperm(len(at), generator=gen, device="cuda")[:n]]; p, i = at.T
    q = torch.stack((u[i // G], u[i % G], torch.full_like(u[i % G], .5), torch.full_like(u[i % G], .5)), 1); x, nrm, _ = c.rays(p, torch.zeros_like(p), q); return p, x + 1e-3 * torch.sqrt(c.patch_area[p])[:, None] * nrm
X, face, owner = k.parts.positions.double(), k.parts.members["face"].view(-1, 3).long(), k.parts.members["owner"].view(-1).long(); pose = k.pose.double(); X_ = torch.einsum("fij,fvj->fvi", pose[owner][:, :, :3], X[face]) + pose[owner][:, None, :, 3]
closed, own = k.closed, k.surface.long()
def inside(p, x):
    out = torch.zeros(len(x), dtype=torch.bool, device="cuda")
    for s in torch.nonzero(closed)[:, 0].tolist():
        t = X_[owner == s]; lo, hi = t.amin((0, 1)), t.amax((0, 1)); on = torch.nonzero(((x > lo) & (x < hi)).all(1) & (own[s] != c.patch_surface[p]))[:, 0]
        for some in on.split(max(1, (1 << 24) // len(t))) if len(on) else ():
            v = t[None] - x[some, None, None]; l = v.norm(dim=3); A, B, C = v.unbind(2); det = (A * torch.linalg.cross(B, C)).sum(2)
            den = l.prod(2) + (A * B).sum(2) * l[:, :, 2] + (B * C).sum(2) * l[:, :, 0] + (C * A).sum(2) * l[:, :, 1]; out[some] |= (torch.atan2(det, den).sum(1) / (2 * math.pi)).abs() > .5
    return out
n = 4000
if more.any(): p, x = points(more, n); ok = inside(p, x); print(which, f"of {len(x)} newly covered points {float(ok.double().mean()):.4f} lie in a closed mesh")
p, x = points(en, 3 * n); left = inside(p, x); names = [s.shape_id for s in c.specs]; from collections import Counter
print(which, f"of {len(x)} points left bare {float(left.double().mean()):.4f} lie in one:", Counter(names[i] for i in c.patch_surface[p[left]].tolist()).most_common(6)); p, x = points(eo, 3 * n); left = inside(p, x); print(which, f"by the old rule {float(left.double().mean()):.4f} of the bare ones did"); sys.stdout.flush(); os._exit(0)
