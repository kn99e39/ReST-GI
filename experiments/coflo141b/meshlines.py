"""meshlines.py CARRIER.pt OUT.json: where the patches of a kept partition follow the triangles of the mesh: over smooth surface (no crease), the length of the lines between charts that runs along edges of the given mesh and the length
that cuts through triangles; for the first which of the two exceptions of the atlas is the cause (line_piece: a smooth piece of surface below so many patch areas is not cut; line_edge: triangles with an edge longer than so many patches)."""
import json, math, os, sys, time
import numpy as np, torch
pass
from coflo.geometry import atlas as A
rows, t0 = [], time.time()
if os.path.isdir(sys.argv[1]):                                          # a folder of spec_<k>.pkl and chart_<k>.pt (experiments/coflo159/charts.py)
    import glob, pickle
    from types import SimpleNamespace
    ks = sorted(int(os.path.basename(f)[6:-3]) for f in glob.glob(sys.argv[1] + "/chart_*.pt")); specs = [pickle.load(open(f"{sys.argv[1]}/spec_{k}.pkl", "rb"))[0] for k in ks]
    car = SimpleNamespace(specs=specs, index={s.shape_id: k for k, s in zip(ks, specs)}, _charts=type("Charts", (), {"get": staticmethod(lambda k, *a: (torch.load(f"{sys.argv[1]}/chart_{k}.pt", map_location="cpu", weights_only=False),))}))
else:
    d = torch.load(sys.argv[1], map_location="cpu", weights_only=False); car = d["carrier"] if isinstance(d, dict) else d; del d
for spec in car.specs:
    ch = (car._charts.get(car.index[spec.shape_id]) or [None])[0]
    if not isinstance(ch, A.AtlasChart): rows.append(dict(name=spec.shape_id, kind=spec.kind)); continue
    o, h = ch.options, ch.patch_size; m = spec.mesh; X = np.asarray(m.vertices, np.float64).reshape(-1, 3); F = np.asarray(m.faces, np.int64).reshape(-1, 3)
    N = None if m.normals is None else np.asarray(m.normals, np.float64).reshape(-1, 3); UV = None if getattr(m, "uv", None) is None else np.asarray(m.uv, np.float64).reshape(-1, 2)
    top = A.topology(X, F, N, UV, o); T = len(F)
    e1, e2, phys = top["e_t1"], top["e_t2"], top["e_physical"]; joined = ~phys
    piece = A.components(T, e1[joined], e2[joined]); area = np.where(top["good"], top["area"], 0.); small = np.bincount(piece, area, T)[piece] < 1. * h * h
    P = top["X"][top["F"]] if "X" in top else X[F]; long = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1) > 1. * h
    pair = {}                                                                     # smooth edges of the given mesh
    a, b = np.minimum(e1[joined], e2[joined]), np.maximum(e1[joined], e2[joined]); smooth = np.unique(a.astype(np.int64) * T + b)
    x, src, tc = ch.tri_x.numpy(), ch.tri_source.numpy(), ch.tri_chart.numpy(); size = np.ptp(X, 0).max() + 1e-30          # the split triangles
    v = np.round(x.reshape(-1, 3) / (size * 1e-7)).astype(np.int64); _, vid = np.unique(v, axis=0, return_inverse=True); vid = vid.reshape(-1, 3)
    i, j = np.concatenate([vid[:, k] for k in range(3)]), np.concatenate([vid[:, (k + 1) % 3] for k in range(3)]); tri = np.tile(np.arange(len(x)), 3); ln = np.concatenate([np.linalg.norm(x[:, k] - x[:, (k + 1) % 3], axis=1) for k in range(3)])
    key = np.minimum(i, j).astype(np.int64) * (vid.max() + 1) + np.maximum(i, j); q = np.argsort(key, kind="stable"); same = np.nonzero(key[q][1:] == key[q][:-1])[0]; s, t, w = tri[q[same]], tri[q[same + 1]], ln[q[same]]
    on = (tc[s] != tc[t]) & (tc[s] >= 0) & (tc[t] >= 0); s, t, w = s[on], t[on], w[on]; inside = src[s] == src[t]
    along = ~inside & np.isin(np.minimum(src[s], src[t]).astype(np.int64) * T + np.maximum(src[s], src[t]), smooth); u1, u2 = src[s], src[t]
    # how the lines run: at a vertex where two pieces of line meet and nothing else, the angle by which the line turns; jagged: the length of the pieces of line beside a turn of more than 30 degrees
    line = along | inside; E = np.stack((i[q[same]], j[q[same]]), 1)[on][line]; jag = np.zeros(line.sum(), bool); turns = 0
    if len(E):
        C = np.zeros((vid.max() + 1, 3)); C[vid.reshape(-1)] = x.reshape(-1, 3); ends = np.concatenate((E[:, 0], E[:, 1])); far = np.concatenate((E[:, 1], E[:, 0])); num = np.tile(np.arange(len(E)), 2); z = np.argsort(ends, kind="stable"); at, first, cnt = np.unique(ends[z], return_index=True, return_counts=True)
        two = cnt == 2; f = first[two]; A1, A2 = z[f], z[f + 1]; d1, d2 = C[far[A1]] - C[at[two]], C[far[A2]] - C[at[two]]; cosine = -(d1 * d2).sum(1) / np.maximum(np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-300); sharp = cosine < math.cos(math.radians(30.)); turns = int(sharp.sum()); jag[num[A1[sharp]]] = True; jag[num[A2[sharp]]] = True
    jagged = float(w[line][jag].sum()); jag_small = float(w[line][jag & (small[src[s[line]]] | small[src[t[line]]])].sum())
    by_piece = along & (small[u1] | small[u2]); by_edge = along & ~by_piece & (long[u1] | long[u2]); pc = ch.p_chart.numpy(); touched = np.unique(np.concatenate((tc[s[along]], tc[t[along]]))) if along.any() else np.zeros(0, int); on_patch = np.isin(pc, touched)
    rows.append(dict(name=spec.shape_id, kind="mesh", triangles=T, patches=int(ch.NP), patch_size=h, area=float(area.sum()), inside=float(w[inside].sum()), along=float(w[along].sum()), by_piece=float(w[by_piece].sum()), by_edge=float(w[by_edge].sum()), other=float(w[along & ~by_piece & ~by_edge].sum()),
                     area_small=float(area[small].sum()), area_long=float(area[long & ~small].sum()), patches_touched=int(on_patch.sum()), patches_piece=int(np.isin(pc, np.unique(np.concatenate((tc[s[by_piece]], tc[t[by_piece]])))).sum()) if by_piece.any() else 0, area_piece_patches=float(ch.patch_area.numpy()[:len(pc)][np.isin(pc, np.unique(np.concatenate((tc[s[by_piece]], tc[t[by_piece]]))))].sum()) if by_piece.any() else 0., charts=int(ch.charts), jagged=jagged, jag_small=jag_small, turns=turns))
tot = {k: sum(r.get(k, 0) for r in rows) for k in ("inside", "along", "by_piece", "by_edge", "other", "patches", "patches_touched", "area", "area_small", "area_long", "jagged", "jag_small", "turns")}
print("totals", {k: round(v, 3) for k, v in tot.items()}, f"{time.time() - t0:.0f} s")
for r in sorted(rows, key=lambda r: -r.get("jagged", 0))[:12]:
    if r.get("jagged", 0) > 0: print(f"{r['name']:22s} jagged {r['jagged']:.2f} of {r['along'] + r['inside']:.2f} in {r['turns']} turns | {r['triangles']:7d} triangles {r['patches']:4d} patches of {r['patch_size']:.3f} | lines between charts on smooth surface: along mesh edges {r['along']:.3f} (small piece {r['by_piece']:.3f}, long edge {r['by_edge']:.3f}, other {r['other']:.3f}), through triangles {r['inside']:.3f} | patches beside them {r['patches_touched']}")
json.dump(dict(rows=rows, total=tot), open(sys.argv[2], "w"), indent=1)
