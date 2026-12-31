"""shelf.py GENERATOR.pt [MM]: worklog 140D, asked by the session of worklog 163: the back of LR3's shelf (WhitePaint_0001) lies in the plane of the wall. Does the generator hold where the shelf stands some millimetres before the wall? Its inputs and its light
at rest and with the shelf shifted, each against light traced at that very place (two halves), for all patches, the shelf and the walls."""
from train import *                                                     # noqa: F403  (first)

f, mm = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.; s = Scene("lr3").compile(); s.place({}); fast = Inputs(s); model = GT.load(f)[0]; car = s.carrier; sur = car.patch_surface[:car.NP]; name = "WhitePaint_0001"
on = {"all": torch.ones(car.NP, dtype=torch.bool, device="cuda"), "shelf": sur == s.names.index(name), "walls": sur == s.names.index("Walls"), "vase on it": s.objects["vase"]}
box = next(x for x in s.adapter.mitsuba_scene.shapes() if x.id() == name).bbox(); print("shelf z", np.array(box.min).ravel()[2], "to", np.array(box.max).ravel()[2], "| patches", {k: int(v.sum()) for k, v in on.items()}, flush=True); got = {}
for where, z in (("at rest", 0.), ("shifted", -mm / 1000)):
    M = np.eye(4); M[2, 3] = z; s.adapter.place(car, {name: M}, mitsuba=True); g, m = fast.inputs(); F, x = g.F.clone(), g.x.clone(); open_ = x[:, -1] if x.shape[1] > 9 else None
    halves = [trace(s, 9_100_000 + 77 * h, 6) for h in (0, 1)]; bins, places = (sum(h[k] for h in halves) / 2 for k in (0, 1))
    rec = PlacementRecord(g, s.spatial, m.moments.view(car.NP, car.NB, 5, 3).float(), bins, places, FLOOR, {}); light = torch.cat([v for _, v in GT.predict_bins(model, rec, s.operators)]).double().sum(1); A, B = (h[0].double().sum(1) for h in halves); got[where] = F, x, light, (A + B) / 2
    print(where, {k: f"{100 * math.sqrt(max(float(((light - A)[i] * (light - B)[i]).sum()), 0) / float((A * B)[i].sum())):.2f} % off, light {float(light[i].sum() / ((A + B) / 2)[i].sum()):.4f}" for k, i in on.items()}, flush=True)
(F0, x0, l0, t0), (F1, x1, l1, t1) = got.values(); off = lambda a, b: 100 * float((a.double() - b.double()).norm() / a.double().norm()); rows = (F1 - F0).norm(dim=1) / F0.norm(dim=1).clamp_min(1e-12)
print(f"between the two: form factors {off(F0, F1):.2f} % (rows of more than .5 %: {int((rows > .005).sum())}, of more than 5 %: {int((rows > .05).sum())} of {car.NP}), features {off(x0[:, 9:], x1[:, 9:]):.3f} %, generated light", {k: f"{off(l0[i], l1[i]):.3f} %" for k, i in on.items()}, "| traced light", {k: f"{off(t0[i], t1[i]):.3f} %" for k, i in on.items()}, flush=True)
sys.stdout.flush(); os._exit(0)
