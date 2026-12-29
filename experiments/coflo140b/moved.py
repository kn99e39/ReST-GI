"""moved.py SCENE OUT.json [--small X] [--tests NAME;NAME|all] --generators LABEL=FILE[:140a] ...

What the learned light does in the fast path (fast.py) when an object moves. For every generator and every test of moves.json, from the scene at rest: with the factors that KeptFactors keeps, with all factors
made anew, and (a diagnosis) with the position octaves read where the patches stood; the light that S E sends from every patch, against the light traced by packets at the same pose (two halves, so that their noise
is not counted; COFLO140B_TRACED/<scene>.npz: "<test>|traced"). Geometry, form factors and source light are those of the renderer; S E is summed as in the training (placements.Factors). --states: also by the
renderer's own states and KeptFactors, to see that both say the same (LR3: BMW27's states do not fit beside each other). A generator file with ":140a" reads the response features and the frame it was trained with
(COFLO140B_TRACED/<scene>_inputs.pt), the others those of the renderer.

Patches: object: those that moved. around: standing patches of which more than 2 % of what they see (form factors) is something else than at rest."""

import argparse
import gc

from placements import *                                                # noqa: F403  (first)

DATA = Path(os.environ["COFLO140B_TRACED"])


def off(x, y, on):
    """Relative L2 of the flux per patch of x [P, 3] against two independent halves y [2, P, 3], free of the noise of y."""
    if not bool(on.any()):
        return None
    x, y = x[on].double(), y[:, on].double()
    return math.sqrt(max(float(((x - y[0]) * (x - y[1])).sum()), 0.) / max(float((y[0] * y[1]).sum()), 1e-300))


def off_two(x, y, on):
    """off() of two halves against two halves, free of the noise of both."""
    if not bool(on.any()):
        return None
    x, y = x[:, on].double(), y[:, on].double()
    return math.sqrt(max(float(((x[0] - y[0]) * (x[1] - y[1])).sum()), 0.) / max(float((y[0] * y[1]).sum()), 1e-300))


class Held:
    """A generator whose position octaves are read at the positions of another geometry (a diagnosis: is it the octaves?)."""

    def __init__(self, model, rest):
        self.model = model
        self.angle = rest.x[:, :3, None] * (math.pi * 2. ** torch.arange(model.octaves, device="cuda"))

    def __enter__(self):
        self.model.features = lambda g: torch.cat([g.x, self.angle.sin().flatten(1), self.angle.cos().flatten(1)], 1)
        return self.model

    def __exit__(self, *a):
        del self.model.__dict__["features"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("out")
    ap.add_argument("--small", type=float, default=None)
    ap.add_argument("--tests", default="all")
    ap.add_argument("--states", action="store_true")
    ap.add_argument("--generators", nargs="+", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = Scene(a.scene).compile()
    traced = dict(np.load(DATA / f"{a.scene}.npz"))
    if (DATA / f"{a.scene}_more.npz").is_file():
        traced.update(np.load(DATA / f"{a.scene}_more.npz"))
    old = torch.load(DATA / f"{a.scene}_inputs.pt", map_location="cuda", weights_only=False)
    same = float((old["area"].double() / scene.carrier.patch_area.double() - 1).abs().max()) if len(old["area"]) == scene.carrier.NP else None
    assert same is not None and same < 1e-9 and [str(n) for n in old["names"]] == scene.names, f"another partition than that of the traced light ({same})"
    truth = lambda n: torch.as_tensor(traced["rest_traced" if n == "rest" else f"{n}|traced"], device="cuda")
    tests = [t["name"] for t in MOVES[a.scene]["tests"] if f"{t['name']}|traced" in traced] if a.tests == "all" else [n for n in a.tests.split(";") if n]
    results, keep, fast, everywhere = dict(scene=a.scene, small=a.small, generators={}), {}, None, torch.ones(scene.carrier.NP, dtype=torch.bool, device="cuda")
    models = {}
    for spec in a.generators:
        label, path = spec.split("=", 1)
        path, kind = (path[:-5], "140a") if path.endswith(":140a") else (path, "own")
        model, meta = GT.load(path)
        models[label] = dict(model=model.requires_grad_(False), kind=kind, local=(old["response"], old["frame"]) if kind == "140a" else (scene.features, scene.frame),
                             told=dict(file=str(path), inputs=kind, trained_on=meta.get("placements"), config=model.config, tests={}))
    first = next(iter(models.values()))
    t = time.time()
    scene.place({})
    fast = (Fast if a.states else Lean)(scene, first["model"], *first["local"], small=a.small)
    results["renderer"] = dict(fast.facts, seconds=time.time() - t)
    say("renderer", results["renderer"])

    def inputs(local):
        fast.r.local = local
        return fast.inputs()
    for label, g in models.items():
        model, local, rows = g["model"], g["local"], g["told"]["tests"]
        scene.place({})
        rest, s = inputs(local)
        F0, y0 = rest.F.cpu(), truth("rest")
        light0 = Factors(model).light(scene, rest, s.moments).sum(1)
        rest, s = SimpleNamespace(x=rest.x), None                       # (its form factors, 1.3 GB in BMW27, are on the host)
        fast.r.coupling._tables.pop("geometry", None)
        rows["rest"] = dict(error=dict(all=off(light0, y0, everywhere)), light=float(light0.sum() / y0.mean(0).sum()))
        keep[f"{label}|rest"] = light0.cpu().numpy()
        say(label, "at rest", rows["rest"])
        for name in tests:
            moves, on = scene.test(name)
            scene.place({})
            back, s0 = inputs(local)
            factors = Factors(model).follow(back)                       # all factors anew at rest: every test starts from there
            by_states = None
            if a.states:
                by_states = fast.factors(model)
                by_states.incident(back, s0)
            back = s0 = None
            fast.r.coupling._tables.pop("geometry", None)
            scene.place(moves)
            geometry, s = inputs(local)
            y = truth(name)
            seen = torch.cat([(geometry.F[p] - F0[p.cpu()].cuda()).abs().sum(1) / 2 for p in torch.arange(scene.carrier.NP, device="cuda").split(2048)])
            near = ~on & (seen > .02)
            sets = dict(all=everywhere, object=on, around=near)
            arms = dict(kept=factors.light(scene, geometry, s.moments).sum(1))
            gone = factors.renewed
            arms["new"] = Factors(model).light(scene, geometry, s.moments).sum(1)
            if model.octaves:
                with Held(model, rest):
                    arms["octaves held"] = Factors(model).light(scene, geometry, s.moments).sum(1)
            arms["as at rest"] = light0
            if by_states is not None:
                arms["kept, by the states"] = fast.generated(by_states, (geometry, s))[0].sum(1)
                del by_states
            rows[name] = dict(patches={k: int(v.sum()) for k, v in sets.items()}, traced_changes={k: off_two(y0, y, v) for k, v in sets.items()}, renewed={k: int((gone & v).sum()) for k, v in sets.items()},
                              error={k: {q: off(x, y, v) for q, v in sets.items()} for k, x in arms.items()},
                              light={k: {q: float(x[v].sum() / y[:, v].mean(0).sum()) if bool(v.any()) else None for q, v in sets.items()} for k, x in arms.items()})
            keep.update({f"{label}|{name}|{k}": x.cpu().numpy() for k, x in arms.items() if k != "as at rest"})
            keep[f"{name}|around"] = near.cpu().numpy()
            say(label, "|", name, "| object", {k: round(100 * v["object"], 1) for k, v in rows[name]["error"].items()}, "all", {k: round(100 * v["all"], 1) for k, v in rows[name]["error"].items()}, "| made again on it",
                rows[name]["renewed"]["object"], "of", rows[name]["patches"]["object"])
            del arms, geometry, factors, s
            fast.r.coupling._tables.pop("geometry", None)
            gc.collect()
            torch.cuda.empty_cache()
        results["generators"][label] = g["told"]
        results["memory_gb"] = torch.cuda.max_memory_reserved() / 1e9
        out.write_text(json.dumps(results, indent=1), encoding="utf8")
        np.savez_compressed(out.with_suffix(".npz"), surface=scene.carrier.patch_surface.cpu().numpy(), **keep)
    say("OK")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                                                         # (Dr.Jit can hang at exit)
