"""train_kind.py: train.py of worklog 140B with --kind plain|labelled|carried (generators.py), on the present relation (Lean, quick=False). SCENE FOLDER OUT --set many|rest --count N --seed S: trains the Global generator that WL150 to 154 use (ten position octaves, places, no sight) on the
placements of a set. The settings are those of WL150 (experiments/coflo150/train.py), which are those of 140A but for the visits: four steps a record. ``rest`` is the control: every record is the scene as it was
loaded, with other packets. Follows the error on placements that no training sees (held), the moved objects apart."""

import argparse

from placements import *                                                # noqa: F403  (first)

import generators as G

DEFAULTS = dict(steps=6000, steps_per_record=4, lr=1e-3, lr_final=1e-5, warmup=300, clip=10., bright=.95, turns=8, octaves=10, by_place=True, check_every=1000, held=8)


SEEN = {}


class Open:
    """The records without the light of closed patches (less than half bare): a generator with closed=False is not asked about them."""

    def __init__(self, records, least=.5):
        self.records, self.least = records, least

    def __len__(self):
        return len(self.records)

    def load(self, index, visit, device="cuda"):
        r = self.records.load(index, visit, device)
        on = (r.geo.bare > self.least).float()[:, None, None]
        return PlacementRecord(r.geo, r.spatial, r.moments, r.bins()[0] * on, r.places()[0] * on, r.info["floor"], r.info)


@torch.no_grad()
def errors(model, records, scene):
    """The generated light S E at the held placements against the traced one (two halves, free of their noise): flux per patch, of all patches and of the objects; and the total."""
    objects = torch.stack(list(scene.objects.values())).any(0)
    seen = SEEN[scene.name] = SEEN[scene.name] if scene.name in SEEN else torch.as_tensor(np.bincount(np.maximum(np.load(Path(__file__).parent / "data" / "seen" / f"partition_{scene.name}.npz")["rest|patch"].reshape(-1), 0), minlength=len(objects)) > 0, device="cuda")
    rows = []
    for i in range(len(records)):
        record = records.load(i, 0)
        x = torch.cat([v for _, v in GT.predict_bins(model, record, scene.operators)]).double().sum(1)
        y = records.light(i)["bins"].cuda().double().sum(2)
        off = lambda on: math.sqrt(max(float(((x - y[0])[on] * (x - y[1])[on]).sum()), 0.) / float((y[0] * y[1])[on].sum()))
        rows.append(dict(all=off(torch.ones_like(objects)), objects=off(objects), seen=off(seen), open=off(record.geo.bare > .5), light=float(x.sum() / y.mean(0).sum())))
        del record
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("--set", default="many", choices=("many", "rest", "wide"))
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--small", type=float, default=None)
    ap.add_argument("--kind", default="plain", choices=tuple(G.KINDS))
    ap.add_argument("--config", default="{}", help="more of the generator (JSON)")
    ap.add_argument("--host-gb", type=float, default=0)
    ap.add_argument("--with", dest="more", nargs="*", default=[], help="key=value (JSON) in place of single settings")
    a = ap.parse_args()
    P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.more)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a", encoding="utf8")

    def tell(**e):
        line = json.dumps({k: float(f"{v:.5g}") if isinstance(v, float) else v for k, v in e.items()})
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    scene = Scene(a.scene).compile()
    scene.place({})
    G.bodies(scene.objects)
    torch.manual_seed(a.seed)
    model = G.make(a.kind, octaves=P["octaves"], by_place=P["by_place"], **{k: scene.carrier.NP if k == "own_of" else int(G.BODY.max()) + 1 if k == "sees" else v for k, v in json.loads(a.config).items()}).to("cuda")
    fast = Lean(scene, model, small=a.small, quick=False)
    rest, inputs = fast.inputs()[0], fast.inputs
    rest = SimpleNamespace(x=rest.x.clone(), bin_world=rest.bin_world.clone())
    area = scene.carrier.patch_area[:scene.carrier.NP].float().cuda()

    def labelled():
        g, s = G.inputs_with(fast) if getattr(model, "follow", False) else inputs()
        G.label(g, rest, area, G.bare_share(fast.r.coupling.exposure, len(area)))
        return g, s
    fast.inputs = labelled
    records, held = Records(fast, a.folder, a.set, a.count, keep=a.host_gb), Records(fast, a.folder, "wide_held" if a.set == "wide" else "held", P["held"], keep=2)
    model.scale_ready.fill_(True)
    first = records.load(0, 0)
    with torch.no_grad():
        got = sum(float(v.double().sum()) for _, v in GT.predict_bins(model, first, scene.operators))
    model.log_scale.data.add_(math.log(float(first.bins()[0].double().sum()) / got))
    del first
    if a.kind == "relay_body":
        model.gain.data.sub_(2.3)                                       # the light within the bodies begins at about a tenth
    settings = dict(P, kind=a.kind, config=model.config, scene=a.scene, set=a.set, count=a.count, seed=a.seed, small=a.small, floor=FLOOR, renderer=fast.facts, commit=(ROOT / "COMMIT").read_text(encoding="utf8").strip() if (ROOT / "COMMIT").exists() else None)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf8")
    curve, begin = [], time.time()

    def check(m, step):
        m.eval()
        mean, rows = errors(m, held, scene)
        curve.append(dict(step=step, **mean))
        tell(event="check", step=step, seconds=time.time() - begin, memory_gb=torch.cuda.max_memory_reserved() / 1e9, **mean)
        (out / "held.json").write_text(json.dumps(dict(curve=curve, last=rows), indent=1), encoding="utf8")
        m.train()
    check(model, 0)
    history = GT.train(model, records if getattr(model, "whole", False) else Open(records, .02) if a.kind.startswith("relay_") or a.kind == "relay" else records if getattr(model, "closed", True) else Open(records), scene.operators, steps=P["steps"], seed=a.seed, chunk=0, steps_per_record=P["steps_per_record"], lr=P["lr"], lr_final=P["lr_final"], warmup=P["warmup"], clip=P["clip"],
                       normaliser="prediction", every_patch=True, places=True, by_light=True, shares=(P["bright"], P["turns"]), checkpoint=out / "last.ckpt", checkpoint_every=P["check_every"], on_checkpoint=check,
                       log=lambda e: tell(event="step", **{k: e[k] for k in ("step", "loss", "grad_norm", "load_seconds", "seconds") if k in e}), resume=(out / "last.ckpt").exists())
    model.eval()
    GT.save(model, out / "generator.pt", dict(settings=settings, placements=0 if a.set == "rest" else a.count, frame=scene.frame, patches=int(scene.carrier.NP), held=curve[-1]))
    tell(event="done", seconds=time.time() - begin, steps=len(history), memory_gb=torch.cuda.max_memory_reserved() / 1e9)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
