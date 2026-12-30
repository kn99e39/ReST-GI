import torch, sys
O = "C:/Projects/ReST-GI/results/spaceship/three/foot/inputs/"
for w in sys.argv[1:]:
    a, b = (torch.load(O + f"{w}_{k}.pt", weights_only=False) for k in ("old", "new")); e0, e1 = a["exposed"], b["exposed"]; d = (a["F"] - b["F"]).norm(dim=1) / a["F"].norm(dim=1).clamp_min(1e-9); n = len(e0); on = (e1 - e0).abs() > 1e-3; f = d > .005
    names = [a["names"][i] for i in a["surface"][on | (d > .05)].unique().tolist()]
    print(f"{w}: {n} patches; covered part another one on {int(on.sum())} (mean change {float((e1 - e0)[on].abs().mean()) if on.any() else 0:.3f}); form factors by more than .5 % on {int(f.sum())}, by more than 5 % on {int((d > .05).sum())}, mean change there {float(d[f].mean()) if f.any() else 0:.3f}; all of F: {float((a['F'] - b['F']).norm() / a['F'].norm()):.4f}; row sums {float(a['F'].sum(1).mean()):.4f} -> {float(b['F'].sum(1).mean()):.4f}; surfaces: {names[:12]}{' ..' if len(names) > 12 else ''} ({len(names)})")
