"""train.py WHICH FOLDER OUT --set rest|many --count N --seed S [--with key=value ..]: worklog 140E: the present Global generator of a Spaceship scene (its canopy in the transport) on the light that light.py left in FOLDER/WHICH/SET. rest: one
placement, the ship at frame 0, every record with packets of its own (first stage); many: placements over the whole range (second stage). Inputs: those of the present renderer. Settings of worklogs 140B and 140C. After train_ship.py of 140C."""
import argparse, json, time

from ships import *                                                     # noqa: F401,F403  (first)
from coflo.training import global_training as GT
from coflo.transport.generator import GlobalGenerator

FLOOR = .05
DEFAULTS = dict(steps=6000, steps_per_record=4, lr=1e-3, lr_final=1e-5, warmup=300, clip=10., bright=.95, turns=8, octaves=10, by_place=True, check_every=1000, held=8)


class ShipRecord(GT.Record):
    """What train(every_patch=True, places=True, chunk=0) asks of a record."""

    def __init__(self, geometry, spatial, moments, bins, places, border, info, floor=FLOOR):
        self.geo, self.spatial, self.moments, self.info, self.layout, self.path = geometry, spatial, moments, dict(info, floor=floor), None, None; NB = bins.shape[1]
        self.boundary = dict(patches=border, target=torch.empty(1, device="cuda").expand(len(border), NB, 49 * 49, 3)); on = torch.zeros(len(bins), dtype=torch.bool, device="cuda"); on[border] = True
        nodes, total = torch.where(on, 49., 25.)[:, None, None], bins.sum(1, keepdim=True)                      # (surface patches are compared at 5 x 5 places, the canopy's boundary, where E itself is, at 7 x 7)
        mean = torch.where(on[:, None, None], total[on].mean(0, keepdim=True), total[~on].mean(0, keepdim=True)) * floor; entry = lambda x, n: (x, total / n + mean / n, mean / n)
        self._sums = (*entry(bins, float(NB)), *entry(places, nodes)); self.den, self.base = self._sums[1], self._sums[2]

    def pool(self, pools, configuration, sample): """Every record brings packets of its own."""


class Records:
    def __init__(self, ship, r, folder, what, count):
        self.ship, self.r, self.folder, self.what, self.count, self.still = ship, r, Path(folder) / ship.which / what, what, count, None; self.border = torch.nonzero(ship.clear[:ship.carrier.NP])[:, 0]
        missing = [i for i in range(count) if not (self.folder / f"{i}.pt").is_file()]
        if missing: raise SystemExit(f"{len(missing)} of {count} records of {what} are not traced")

    def __len__(self): return self.count

    @torch.no_grad()
    def inputs(self, v):
        """(PatchGeometry, source moments) where the ship stands, as a build of the renderer makes them; kept while it stands still (rest)."""
        if self.still is not None and self.still[0] == v: return self.still[1:]
        ship, r, car = self.ship, self.r, self.ship.carrier; ship.stand(v); r._follow(); r.coupling.update()
        geo = r.coupling.patch_geometry(ship.features, ship.frame); m = r.points.add(r.adapter, r.states.incident(moments=True), 0, None if r.chains is None else None).moments.view(car.NP, car.NB, 5, 3).float().clone()
        if self.what.startswith("rest"): self.still = v, geo, m
        return geo, m

    def load(self, index, visit=0, device="cuda"):
        d = torch.load(self.folder / f"{index}.pt", map_location="cuda", weights_only=False); geo, moments = self.inputs(d["v"]); bins, places = d["bins"] * d["unit"], d["places"] * d["unit"]; halves = bins if bins.dim() == 4 else None
        out = ShipRecord(geo, self.ship.spatial, moments, *((x.mean(0) if halves is not None else x) for x in (bins, places)), self.border, dict(v=d["v"])); out.halves = halves; return out


@torch.no_grad()
def errors(model, records, ship, chain):
    """Relative L2 error, free of the packets' noise, of the light per patch of S E (of E on the canopy's boundary) on the held records, and the light over the traced one. read: patches of the ship whose states the camera reads."""
    car = ship.carrier; sur = car.patch_surface[:car.NP].long(); border, named = ship.clear[:car.NP], lambda f: torch.tensor([f(x.shape_id) for x in car.specs], device="cuda")[sur]; moves, pillar, rows = named(lambda n: n in ship.moving), named(lambda n: n.startswith("Pillar_")), []
    for i in range(len(records)):
        record = records.load(i); x = torch.cat([v for v, _ in (y for _, y in GT.predict_bins(model, record, ship.operators, places=True))]).double().sum(1); A, B = record.halves.double().sum(2)
        off = lambda on: math.sqrt(max(float(((x - A)[on] * (x - B)[on]).sum()), 0.) / float((A[on] * B[on]).sum())) if bool(on.any()) else 0.
        rows.append(dict(all=off(~border), read=off(moves & ~border & ~chain[sur]), chain=off(moves & ~border & chain[sur]), stand=off(~moves & ~pillar), pillars=off(pillar), canopy=off(border), light=float(x[~border].sum() / ((A + B) / 2)[~border].sum())))
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("which", choices=tuple(FILES)); ap.add_argument("folder"); ap.add_argument("out"); ap.add_argument("--set", default="rest", choices=("rest", "many")); ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--with", dest="more", nargs="*", default=[]); a = ap.parse_args(); P = dict(DEFAULTS, **{k: json.loads(v) for k, v in (s.split("=", 1) for s in a.more)})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); log = open(out / "train.log", "a", encoding="utf8")

    def tell(**e):
        line = json.dumps({k: float(f"{v:.5g}") if isinstance(v, float) else v for k, v in e.items()}); print(line, flush=True); log.write(line + "\n"); log.flush()
    ship, r, depth = opened(a.which); car = ship.carrier; chain = torch.zeros(len(car.specs), dtype=torch.bool, device="cuda") if r.chains is None else r.chains.surfaces.bool().cuda()
    records, held = Records(ship, r, a.folder, a.set, a.count), Records(ship, r, a.folder, "rest_held" if a.set == "rest" else "held", 1 if a.set == "rest" else P["held"]); torch.manual_seed(a.seed)
    model = GlobalGenerator(octaves=P["octaves"], by_place=P["by_place"]).to("cuda"); model.scale_ready.fill_(True); one = records.load(0)
    with torch.no_grad(): got = sum(float(v.double().sum()) for _, v in GT.predict_bins(model, one, ship.operators))
    model.log_scale.data.add_(math.log(float(one.bins()[0].double().sum()) / got)); code = R / "COMMIT"
    settings = dict(P, scene=a.which, set=a.set, count=a.count, seed=a.seed, depth=depth, floor=FLOOR, commit=code.read_text().strip() if code.is_file() else None, light=str(a.folder), placements_from=SEEDS); (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf8"); curve, begin = [], time.time()

    def check(m, step):
        m.eval(); mean, rows = errors(m, held, ship, chain); curve.append(dict(step=step, **mean)); tell(event="check", step=step, seconds=time.time() - begin, memory_gb=torch.cuda.max_memory_reserved() / 1e9, **mean)
        (out / "held.json").write_text(json.dumps(dict(curve=curve, last=rows), indent=1), encoding="utf8"); m.train()
    check(model, 0)
    history = GT.train(model, records, ship.operators, steps=P["steps"], seed=a.seed + 3, chunk=0, steps_per_record=P["steps_per_record"], lr=P["lr"], lr_final=P["lr_final"], warmup=P["warmup"], clip=P["clip"], normaliser="prediction", every_patch=True, places=True,
                       by_light=True, shares=(P["bright"], P["turns"]), checkpoint=out / "last.ckpt", checkpoint_every=P["check_every"], on_checkpoint=check, log=lambda e: tell(event="step", **{k: e[k] for k in ("step", "loss", "grad_norm", "load_seconds", "seconds") if k in e}), resume=(out / "last.ckpt").exists())
    model.eval(); GT.save(model, out / "generator.pt", dict(settings=settings, placements=1 if a.set == "rest" else a.count, frame=ship.frame, patches=int(car.NP), held=curve[-1])); tell(event="done", seconds=time.time() - begin, steps=len(history), memory_gb=torch.cuda.max_memory_reserved() / 1e9)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
