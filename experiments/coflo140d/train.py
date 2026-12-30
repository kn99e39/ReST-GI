"""train.py SCENE FOLDER OUT --set many|rest --count N --seed S [--host-gb G] [--with key=value ..]: worklog 140D: the present Global generator of a mesh scene (LR3, BMW27) on traced light, with the inputs that the present renderer gives it:
its links between clusters of patches, wider ones to the surfaces whose states nobody looks at (worklog 158E). Settings and records are those of worklog 140B. Scene, lean renderer and records: experiments/coflo140c."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo140c"))
from placements import *                                                # noqa: E402, F403  (first)

from coflo.transport.delta_chains import chain_surfaces                 # noqa: E402

DEFAULTS = dict(steps=6000, steps_per_record=4, lr=1e-3, lr_final=1e-5, warmup=300, clip=10., bright=.95, turns=8, octaves=10, by_place=True, check_every=1000, held=8, price=PRICE)


class Inputs(Lean):
    """Lean (coflo140c/scene.py) with the relation as FirstHitRenderer makes it where it reads chains: the surfaces of the chains get wide links."""

    def __init__(self, scene, price=PRICE):
        unseen = chain_surfaces(scene.adapter, scene.carrier)
        self.scene, self.r = scene, FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, GlobalGenerator().to("cuda").eval(), (scene.features, scene.frame), clusters=dict(unseen=unseen), price=math.inf, sky=None,
                                                    reconstructor=None, lobes=lobes_of(scene, price), curved=False, chains=False)
        self.facts = dict(patches=int(scene.carrier.NP), on_kernels=self.r.tracer is not None, untraced=self.r.untraced, price=price, chain_surfaces=int(unseen.sum()))
        gc.collect(); torch.cuda.empty_cache()

    @torch.no_grad()
    def inputs(self):
        """(PatchGeometry, SimpleNamespace(moments)) at the present poses, as a build of the renderer makes them. The form factors lie in a table of the relation's own that the next call writes over."""
        r = self.r; r._follow(); r.coupling.update()
        return r.coupling.patch_geometry(*r.local), SimpleNamespace(moments=r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None).moments)


@torch.no_grad()
def errors(model, records, scene):
    """The generated light S E at the held placements against the traced one (two halves, free of their noise): flux per patch, of all patches and of the objects; and the total."""
    objects, rows = torch.stack(list(scene.objects.values())).any(0), []
    for i in range(len(records)):
        record = records.load(i, 0)
        x, y = torch.cat([v for _, v in GT.predict_bins(model, record, scene.operators)]).double().sum(1), records.light(i)["bins"].cuda().double().sum(2)
        off = lambda on: math.sqrt(max(float(((x - y[0])[on] * (x - y[1])[on]).sum()), 0.) / float((y[0] * y[1])[on].sum()))
        rows.append(dict(all=off(torch.ones_like(objects)), objects=off(objects), light=float(x.sum() / y.mean(0).sum())))
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("folder"); ap.add_argument("out"); ap.add_argument("--set", default="many", choices=("many", "rest")); ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--host-gb", type=float, default=0); ap.add_argument("--with", dest="more", nargs="*", default=[]); a = ap.parse_args()
    P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.more)}); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = open(out / "train.log", "a", encoding="utf8")

    def tell(**e):
        line = json.dumps({k: float(f"{v:.5g}") if isinstance(v, float) else v for k, v in e.items()}); print(line, flush=True); log.write(line + "\n"); log.flush()
    scene = Scene(a.scene).compile(); scene.place({}); torch.manual_seed(a.seed); model = GlobalGenerator(octaves=P["octaves"], by_place=P["by_place"]).to("cuda"); fast = Inputs(scene, P["price"])
    records, held = Records(fast, a.folder, a.set, a.count, keep=a.host_gb), Records(fast, a.folder, "held", P["held"], keep=2); model.scale_ready.fill_(True); first = records.load(0, 0)
    with torch.no_grad(): got = sum(float(v.double().sum()) for _, v in GT.predict_bins(model, first, scene.operators))
    model.log_scale.data.add_(math.log(float(first.bins()[0].double().sum()) / got)); del first
    settings = dict(P, scene=a.scene, set=a.set, count=a.count, seed=a.seed, floor=FLOOR, renderer=fast.facts, commit=(ROOT / "COMMIT").read_text(encoding="utf8").strip() if (ROOT / "COMMIT").exists() else None)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf8"); curve, begin = [], time.time()

    def check(m, step):
        m.eval(); mean, rows = errors(m, held, scene); curve.append(dict(step=step, **mean)); tell(event="check", step=step, seconds=time.time() - begin, memory_gb=torch.cuda.max_memory_reserved() / 1e9, **mean)
        (out / "held.json").write_text(json.dumps(dict(curve=curve, last=rows), indent=1), encoding="utf8"); m.train()
    check(model, 0)
    history = GT.train(model, records, scene.operators, steps=P["steps"], seed=a.seed, chunk=0, steps_per_record=P["steps_per_record"], lr=P["lr"], lr_final=P["lr_final"], warmup=P["warmup"], clip=P["clip"],
                       normaliser="prediction", every_patch=True, places=True, by_light=True, shares=(P["bright"], P["turns"]), checkpoint=out / "last.ckpt", checkpoint_every=P["check_every"], on_checkpoint=check,
                       log=lambda e: tell(event="step", **{k: e[k] for k in ("step", "loss", "grad_norm", "load_seconds", "seconds")}), resume=(out / "last.ckpt").exists())
    model.eval(); GT.save(model, out / "generator.pt", dict(settings=settings, placements=0 if a.set == "rest" else a.count, frame=scene.frame, patches=int(scene.carrier.NP), held=curve[-1]))
    tell(event="done", seconds=time.time() - begin, steps=len(history), memory_gb=torch.cuda.max_memory_reserved() / 1e9)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
