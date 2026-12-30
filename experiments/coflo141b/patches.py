"""patches.py CARRIER SHAPE PATCH..: size, exposure to its chart and neighbours of single patches of a mesh."""
import sys
import coflo, torch, numpy as np                                        # noqa: F401
c = torch.load(sys.argv[1], map_location="cuda", weights_only=False)["carrier"]; ch = c.mesh_chart(sys.argv[2]); h2 = ch.patch_size ** 2; first = int(torch.nonzero(c.patch_surface == c.index[sys.argv[2]])[0])
for g in map(int, sys.argv[3:]):
    p = int(ch.p_off[g]); q = torch.arange(p, p + int(ch.p_cnt[g]), device="cuda"); X = ch.t_lift[q].reshape(-1, 3); n = ch.t_geo[q]; print(g, "patch of the scene", first + g, "area %.5f of the nominal one" % float(ch.patch_area[g] / h2), "pieces", len(q), "extent", (X.max(0).values - X.min(0).values).cpu().numpy().round(4), "kind", int(ch.p_kind[g]), "normals spread %.0f deg" % float(torch.rad2deg(torch.arccos((n @ torch.nn.functional.normalize(n.mean(0), dim=0)).clamp(-1, 1))).max()))
a = ch.patch_area / h2; print("smallest patches of this mesh", a.sort().values[:8].cpu().numpy().round(6), "| of all", (c.patch_area[: c.NP] / h2).sort().values[:8].cpu().numpy())
