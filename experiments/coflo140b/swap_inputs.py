"""swap_inputs.py SCENE OUT.json LABEL=FILE[:140a] ..: which input of a generator makes its light at rest another one in the fast path than in 140A. The inputs of 140A (positions and frames by the carrier, form
factors by 4,096 rays a patch, moments of the source light by packets) and those of the fast path (relation, points) are put together in turn; error of the light S E per patch against the traced light, by the
summed responses of the training (global_training.predict_bins), without states."""

from placements import *                                                # noqa: F403  (first)

from coflo.transport.generator import PatchGeometry
from moved import DATA, off


class Moments:
    """The five bin moments of the packets put on it (an incident state's hats give linear functions back)."""

    def __init__(self, carrier):
        self.carrier, self.values = carrier, torch.zeros((carrier.NP * carrier.NB, 5, 3), dtype=torch.float64, device="cuda")

    def add(self, patch, bins, q, flux):
        w = torch.cat((torch.ones_like(q[:, :1]), q.clamp(0, 1)), 1).double()
        self.values.index_add_(0, patch * self.carrier.NB + bins, w[:, :, None] * flux.double()[:, None])

    def divide_(self, v):
        self.values /= v


@torch.no_grad()
def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    scene = Scene(name).compile()
    car, P = scene.carrier, scene.P
    old = torch.load(DATA / f"{name}_inputs.pt", map_location="cuda", weights_only=False)
    truth = torch.as_tensor(np.load(DATA / f"{name}.npz")["rest_traced"], device="cuda")
    kept = torch.load(Path(os.environ["COFLO140B_140A"]) / name / f"{name}_fractions.pt", map_location="cuda", weights_only=False)["fractions"]
    s = probe_states(scene.adapter, car, {"s": Moments(car)}, P["depth"], P["packets"], 8, 990003)["s"].values.view(car.NP, car.NB, 5, 3).float()
    traced = PatchGeometry(car, *kept, old["response"], old["frame"])
    kept, traced.F = None, traced.F.cpu()                               # (1.3 GB in BMW27: on the device only while it is asked)
    model0, _ = GT.load(sys.argv[3].split("=", 1)[1].removesuffix(":140a"))
    fast = Lean(scene, model0, old["response"], old["frame"], small=.04 if name == "bmw27" else None)
    g, m = fast.inputs()
    fast.r.coupling._tables.pop("geometry", None)
    m, g.F = m.moments.view(car.NP, car.NB, 5, 3).float(), g.F.cpu()
    del fast
    GT.release_device_memory()
    ways = dict(old=dict(x=traced.x, bin_world=traced.bin_world, F=traced.F, moments=s), new=dict(x=g.x, bin_world=g.bin_world, F=g.F, moments=m))
    # what a row of 4,096 rays is off by from the true one, in the mean: half the sum of the mean deviations of its entries, sqrt(2 / pi) times their standard deviation
    noise = .5 * torch.cat([(2 / math.pi * a * (1 - a) / P["relation_rays"]).clamp_min(0).sqrt().sum(1) for a in traced.F.split(2048)])
    apart = .5 * torch.cat([(a - b).abs().sum(1) for a, b in zip(g.F.split(2048), traced.F.split(2048))])
    facts = dict(position=float((g.x[:, :3] - traced.x[:, :3]).norm(dim=1).max() * old["frame"][1]), position_median=float((g.x[:, :3] - traced.x[:, :3]).norm(dim=1).median() * old["frame"][1]),
                 normal=float((g.x[:, 3:6] - traced.x[:, 3:6]).norm(dim=1).max()), tangent=float((g.x[:, 6:9] - traced.x[:, 6:9]).norm(dim=1).max()), area=float((g.x[:, 9] - traced.x[:, 9]).abs().max()),
                 open_share=float((g.x[:, -1] - traced.x[:, -1]).abs().max()), open_share_median=float((g.x[:, -1] - traced.x[:, -1]).abs().median()), F_row_median=float(apart.median()), F_row_99=float(apart.quantile(.99)), F_row_max=float(apart.max()), F_row_expected_of_the_rays_noise=float(noise.median()), moments=float((ways["new"]["moments"] - s).norm() / s.norm()))
    say("fast path against 140A at rest", facts)
    results = dict(scene=name, inputs_differ=facts, generators={})
    names, on = ("x", "bin_world", "F", "moments"), torch.ones(car.NP, dtype=torch.bool, device="cuda")
    for spec in sys.argv[3:]:
        label, path = spec.split("=", 1)
        model, _ = GT.load(path.removesuffix(":140a"))
        rows = {}

        def ask(which, more=None):
            v = {k: ways["new" if k in which else "old"][k] for k in names}
            if more:
                v["x"] = more(v["x"])
            geo = PatchGeometry.from_dict(dict(x=v["x"], bin_world=v["bin_world"], bin_local=g.bin_local, F=v["F"]))
            record = PlacementRecord(geo, scene.spatial, v["moments"], *(torch.zeros((car.NP, n, 3), device="cuda") for n in (car.NB, 25)), FLOOR, {})
            light = torch.cat([y for _, y in GT.predict_bins(model, record, scene.operators)]).sum(1)
            return off(light, truth, on)
        rows["all of 140A"] = ask(())
        for k in names:
            rows[f"of 140A, but {k} of the fast path"] = ask((k,))
        rows["all of the fast path"] = ask(names)
        for k in names:
            rows[f"of the fast path, but {k} of 140A"] = ask([n for n in names if n != k])
        only = lambda cols: (lambda x: torch.cat([(g if c in cols else traced).x[:, c:c + 1] for c in range(x.shape[1])], 1))
        for part, cols in dict(position=range(3), normal=range(3, 6), tangent=range(6, 9), area=[9], open_share=[g.x.shape[1] - 1]).items():
            rows[f"of 140A, but the {part} of the fast path"] = ask((), only(list(cols)))
        results["generators"][label] = rows
        for k, v in rows.items():
            print(f"{label}: {100 * v:6.1f} %  {k}", flush=True)
        out.write_text(json.dumps(results, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
    print("OK", flush=True)
    os._exit(0)
