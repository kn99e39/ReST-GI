"""same_light_parts.py SCENE: where the light of the surfaces differs between the two partitions, against the noise of the tracing (the two halves of each record), placements 0..7 together."""
import os, sys, torch
B = os.path.expanduser("~/rest_coflo140/dev"); s = sys.argv[1]; K = {"old": f"{B}/at154", "new": f"{B}/at160b"}
car = {k: torch.load(f"{p}/kept/{s}/{s}_carrier.pt", map_location="cpu", weights_only=False)["carrier"] for k, p in K.items()}; of = {k: c.patch_surface[:c.NP].long().cpu() for k, c in car.items()}; n = len(car["old"].specs); names = [x.shape_id for x in car["old"].specs]
S = {k: [] for k in K}
for i in range(8):
    for k, p in K.items():
        b = torch.load(f"{p}/light/{s}/held/{i:05d}.pt", map_location="cpu", weights_only=False)["bins"].double().sum(2); S[k].append(torch.stack([torch.zeros(n, 3, dtype=torch.float64).index_add_(0, of[k], x) for x in b]))
S = {k: torch.stack(v) for k, v in S.items()}                                     # [8, 2 halves, surfaces, 3]
m = {k: v.mean(1) for k, v in S.items()}; tot = m["old"].norm(dim=(1, 2)); L = lambda x: (x.norm(dim=(1, 2)) / tot * 100).numpy().round(3)
print("new - old", L(m["new"] - m["old"])); print("noise of a mean of two halves", L((S["old"][:, 0] - S["old"][:, 1]) / 2)); print("the same half by half", [L(S["new"][:, h] - S["old"][:, h]) for h in (0, 1)])
d = (m["new"] - m["old"]).norm(dim=2); w = d.pow(2).sum(0); o = w.argsort(descending=True)[:8]
for j in o: j = int(j); print(names[j], "part of the squared difference %.0f %%" % float(100 * w[j] / w.sum()), "light old %.4g" % float(m["old"][:, j].sum(1).mean()), "new/old", (m["new"][:, j].sum(1) / m["old"][:, j].sum(1)).numpy().round(4), "patches", int((of["old"] == j).sum()), int((of["new"] == j).sum()))
print("total new/old", (m["new"].sum((1, 2)) / m["old"].sum((1, 2))).numpy().round(5))
