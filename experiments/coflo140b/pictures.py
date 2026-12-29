"""pictures.py SCENE FOLDER OUT.json NAME;NAME.. [--small X] [--spp N] LABEL=FILE[:140a] ..: first-hit images of the fast path, the scene at rest and with an object moved, as a frame would come: from rest, then the move.
Two halves of N samples a pixel, by their parts (EMIT, L1, H). The label "none" (no file) has no learned state: the composition then ends with the explicit third bounce. The errors against the path-traced pictures of
COFLO140B_REFS (references.py): of the whole image, free of noise, in blocks of 8 x 8 pixels (experiments/ecro_d01b/stats_b.py, as in 140A), and of the box around the moved object."""

import argparse
import gc

from placements import *                                                # noqa: F403  (first)

sys.path.insert(0, str(ROOT / "experiments" / "ecro_d01b"))
import stats_b as SB                                                    # noqa: E402

REFS = Path(os.environ["COFLO140B_REFS"])
named = lambda *a: "_".join(a).replace(" ", "_").replace("%", "percent").replace(",", "")


class Frugal:
    """The generator as it is, for a card on which the states of BMW27 do not fit beside each other: the tokens are made first and the form factors (1.3 GB, and the relation's copy for the next build) let go; and the
    source state, of which nothing but the moments is read any more, before the learned state is made. The numbers of the build are the same."""

    start = "s"

    def __init__(self, model, renderer):
        self.model, self.r, self.token = model, renderer, None

    def ahead(self, geometry):
        with torch.no_grad():
            self.token = self.model.tokens(geometry)
        geometry.F, self.r.coupling.rel._blank = None, None
        self.r.coupling._tables.pop("geometry", None)
        return self

    def incident(self, geometry, source, into=None):
        moments, model = SimpleNamespace(moments=source.moments), self.model
        spent(source)
        torch.cuda.empty_cache()
        model.__dict__["tokens"] = lambda g: self.token
        try:
            return self.r.states.global_incident(model, geometry, moments, into=into)
        finally:
            del model.__dict__["tokens"]


def spent(state):
    """Lets go what a split state holds but for its bin moments."""
    for name in ("_values", "_held", "flat", "full"):
        if name in state.__dict__:
            state.__dict__[name] = None


def frugal(renderer):
    """The renderer lets go of the source state as soon as it has been answered (q = S s): nobody reads it after that but the generator, its moments."""
    respond = renderer.states.respond

    def answered(incident, out=None):
        y = respond(incident, out)
        if out is None and incident.moments is not None:
            spent(incident)
        return y
    renderer.states.respond = answered


def aside(renderer):
    """What a build and its image leave behind is let go before the next one."""
    renderer.state, renderer._drawn = None, None
    renderer.coupling._tables.pop("geometry", None)
    if hasattr(renderer.coupling.rel, "_blank"):
        renderer.coupling.rel._blank = None
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("views")
    ap.add_argument("generators", nargs="+")
    ap.add_argument("--small", type=float, default=None)
    ap.add_argument("--spp", type=int, default=64)
    a = ap.parse_args()
    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    scene, fast, rows = Scene(a.scene).compile(), None, []
    old = torch.load(Path(os.environ["COFLO140B_TRACED"]) / f"{a.scene}_inputs.pt", map_location="cuda", weights_only=False)
    W, H = scene.adapter.resolution
    for spec in sorted(a.generators, key=lambda s: s == "none"):        # (the renderer is made with a generator)
        label, path = spec.split("=", 1) if spec != "none" else ("none", None)
        if path is not None:
            own = not path.endswith(":140a")
            model, _ = GT.load(path.removesuffix(":140a"))
            model.requires_grad_(False)
            local = (scene.features, scene.frame) if own else (old["response"], old["frame"])
            if fast is None:
                scene.place({})
                fast = Fast(scene, model, *local, small=a.small, factors=None)
                if a.small is not None:                                 # (BMW27)
                    frugal(fast.r)
                say("renderer", fast.facts)
            fast.r.local = local
        fast.use(Nothing(fast.r.states) if path is None else Frugal(model, fast.r))      # (all factors anew: kept ones take 4 GB more in BMW27)
        for name in a.views.split(";"):
            moves, _ = scene.test(name)
            aside(fast.r)
            say("before", name)
            scene.place(moves)
            torch.cuda.synchronize()
            t = time.time()
            stages = fast.r.update()
            torch.cuda.synchronize()
            seconds = dict(build=time.time() - t, **{k: float(v) for k, v in stages.items()})
            halves = []
            for h in (0, 1):
                _, parts = fast.r.image(a.spp, 77000 + h)
                halves.append({k: parts[k].float().cpu().numpy().reshape(H, W, 3) for k in ("EMIT", "L1", "H")})
            del parts
            image = {k: np.stack([x[k] for x in halves]) for k in halves[0]}
            np.savez_compressed(folder / f"{named(a.scene, name, label)}.npz", **image)
            row = dict(view=name, generator=label, spp=a.spp, seconds=seconds)
            ref = REFS / f"{named(a.scene, name)}.npz"
            if ref.is_file():
                z = np.load(ref)
                y, on, x = z["R0"].sum(1), z["surface"], image["L1"] + image["H"]
                st = SB.debiased(x[0], y[0], x[1], y[1], on)
                row.update(error=float(st["eps"]), standard_error=float(st["se"]), light=float(SB.lum(x.mean(0))[on].sum() / SB.lum(y.mean(0))[on].sum()))
            rows.append(row)
            say(label, name, {k: v for k, v in row.items() if k in ("error", "standard_error", "light")}, "build", round(1000 * seconds["build"]), "ms")
            Path(a.out).write_text(json.dumps(dict(scene=a.scene, small=a.small, renderer=fast.facts, memory_gb=torch.cuda.max_memory_reserved() / 1e9, rows=rows), indent=1), encoding="utf8")
    say("OK")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
