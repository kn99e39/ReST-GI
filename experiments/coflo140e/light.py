"""light.py WHICH FOLDER SET COUNT HALVES [LANE LANES]: worklog 140E: the light of the records 0 .. COUNT - 1 of a set (ships.drawn) of a Spaceship scene, into FOLDER/WHICH/SET/<index>.pt; files that are there stay.

Traced in two parts that add up, each with packets of equal light (worklog 140C): (near) the packets whose first ray passes the ball around the ship, drawn by launching many times as many and keeping those that pass it; (rest) all others, among
them what comes to the ship by way of floor and pillars. No light is left out or counted twice. LIGHT_REST: traces of the others a record (default 1).
LIGHT_CLAIM=1: any number of these programs work on one set, each on the next record that nobody has (<index>.claim holds the number of the process; that of one that is gone does not count).
LIGHT_HOLD=file: ends before the next record while this file is there."""
import time

from ships import *                                                     # noqa: F401,F403  (first)
from coflo.physical import tracing
from coflo.physical.tracing import Packets, to_torch3, to_torch_rgb
from coflo.training.targets import probe_states

LAUNCH = tracing.emit                                                   # (adapter, count, gen) -> Packets of the scene's emitters


def ball(ship, v, reach):
    dx, rise, dz, _ = v
    return torch.tensor(ship.middle + np.array([dx, rise, dz]), dtype=torch.float32, device="cuda"), reach


def part(near, centre, radius, times, seed):
    """A launch in the place of tracing.emit."""
    turn = [int(seed) * 1009 + 17]

    def launch(adapter, count, gen):
        o, d, f = [], [], []
        for _ in range(times):
            p = LAUNCH(adapter, count, gen)
            a, b, c = to_torch3(p.origin).float(), to_torch3(p.direction).float(), to_torch_rgb(p.flux).float()
            to = centre - a
            along = (to * b).sum(1).clamp_min(0)
            on = ((to - along[:, None] * b).norm(dim=1) < radius) == near
            on &= c.sum(1) > 0
            a, b, c = a[on], b[on], c[on] / times
            many = count // times                                       # of equal light, as tracing.even_out makes them (else the lamps, most of whose packets pass, fill the card)
            if len(c) > many:
                expected = (c.double() / c.double().sum(0).clamp_min(1e-30)).mean(1) * many
                edge = torch.floor(torch.cumsum(expected, 0) + torch.rand(1, dtype=torch.float64, generator=torch.Generator().manual_seed(turn[0])).item())
                turn[0] += 1
                copies = torch.diff(torch.cummax(edge, 0).values, prepend=edge.new_zeros(1)).long()
                lanes = torch.repeat_interleave(torch.arange(len(copies), device="cuda"), copies)
                a, b, c = a[lanes], b[lanes], c[lanes] / expected[lanes, None].float()
            o.append(a); d.append(b); f.append(c)
        o, d, f = (torch.cat(x) for x in (o, d, f))
        make = lambda kind, x: kind(*[mi.Float(x[:, k].contiguous()) for k in range(3)])
        return Packets(make(mi.Point3f, o), make(mi.Vector3f, d), make(mi.Color3f, f))
    return launch


class Tally:
    """The flux of the packets per patch and direction bin, and at the n x n place nodes of a patch by their hats (experiments/coflo140b/placements.py)."""

    def __init__(self, carrier, nodes=5):
        self.carrier, self.nodes = carrier, nodes
        self.bins, self.places = (torch.zeros((carrier.NP * k, 3), dtype=torch.float64, device="cuda") for k in (carrier.NB, nodes * nodes))

    def add(self, patch, bins, q, flux):
        flux, n = flux.double(), self.nodes
        self.bins.index_add_(0, patch * self.carrier.NB + bins, flux)
        x = q[:, :2].double().clamp(0, 1) * (n - 1)
        low = x.floor().clamp(max=n - 2)
        up, low = x - low, low.long()
        for i in (0, 1):
            for j in (0, 1):
                self.places.index_add_(0, (patch * n + low[:, 0] + i) * n + low[:, 1] + j, flux * ((up[:, 0] if i else 1 - up[:, 0]) * (up[:, 1] if j else 1 - up[:, 1]))[:, None])

    def divide_(self, value):
        self.bins /= value
        self.places /= value


@torch.no_grad()
def traced(ship, v, depth, seed, near=(24, 2), rest=1, reach=4., count=1 << 21, log=None):
    """(bins [NP, NB, 3], places [NP, 49, 3]) of e_3 .. e_(depth-2) where the ship stands: after the response on the surfaces, before it on the canopy's boundary. near: (launches gone through for one of the packets that pass
    the ball, such traces); rest: traces of the others."""
    car, border = ship.carrier, ship.clear[:ship.carrier.NP]
    glass, out = torch.unique(car.patch_surface[:car.NP][border].long()), []
    for k, (is_near, times, launches) in enumerate(((True, near[0], near[1]), (False, 1, rest))):
        tracing.emit = part(is_near, *ball(ship, v, reach), times, seed + 50 * k)
        t, f = time.time(), {"Yg": Tally(car), "Eg": Tally(car, 7)}
        try:
            probe_states(ship.adapter, car, f, depth, count, launches, seed + 100 * k, population=count, only={"Eg": glass})
        finally:
            tracing.emit = LAUNCH
        b = torch.where(border[:, None, None], f["Eg"].bins.view(car.NP, car.NB, 3), f["Yg"].bins.view(car.NP, car.NB, 3))
        p = torch.zeros((car.NP, 49, 3), dtype=torch.float64, device="cuda")
        p[:, :25] = f["Yg"].places.view(car.NP, 25, 3)
        p[border] = f["Eg"].places.view(car.NP, 49, 3)[border]
        out.append((b, p))
        if log is not None:
            log.append((time.time() - t, b))
    return out[0][0] + out[1][0], out[0][1] + out[1][1]


def claimed(folder, i):
    """Whether record i is this process's to trace now."""
    claim = folder / f"{i}.claim"
    if (folder / f"{i}.pt").is_file(): return False
    for _ in range(2):
        try:
            with open(claim, "x") as f: f.write(str(os.getpid()))
            return not (folder / f"{i}.pt").is_file()
        except FileExistsError:
            try: who = claim.read_text()
            except FileNotFoundError: continue
            if not who or Path(f"/proc/{who}").exists(): return False
            claim.unlink(missing_ok=True)
    return False


def main():
    which, folder, what, count, halves = sys.argv[1], Path(sys.argv[2]) / sys.argv[1] / sys.argv[3], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); lane, lanes = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 1)
    folder.mkdir(parents=True, exist_ok=True); near, rest = (24, 1) if halves == 1 else (24, 6), int(os.environ.get("LIGHT_REST", 1)) * (1 if halves == 1 else 3); s, beat = Three(which), os.environ.get("BEAT")
    s.stand(FRAME0, mitsuba=True); depth, begin, todo = int(s.P["depth"]), time.time(), [i for i in range(lane, count, lanes) if not (folder / f"{i}.pt").is_file()]
    share, n = os.environ.get("LIGHT_CLAIM") == "1", -1
    for i in todo:
        if os.environ.get("LIGHT_HOLD") and Path(os.environ["LIGHT_HOLD"]).exists(): break
        if share and not claimed(folder, i): continue
        n += 1; v = drawn(what, i); s.stand(v, mitsuba=True)
        got = [traced(s, v, depth, SEEDS[what] * 1_000_000 + 1000 * i + 500 * h, near=near, rest=rest, reach=3.) for h in range(halves)]; bins, places = (torch.stack(x) if halves > 1 else x[0] for x in zip(*got)); unit = float(bins.max())
        if not math.isfinite(unit) or unit <= 0: raise SystemExit(f"record {i}: light {unit}")
        tmp = folder / f"{i}.{os.getpid()}.tmp"; torch.save(dict(v=v, depth=depth, unit=unit, bins=(bins / unit).float().cpu(), places=(places / unit).float().cpu(), traced=True), tmp); tmp.replace(folder / f"{i}.pt"); (folder / f"{i}.claim").unlink(missing_ok=True)
        if beat: Path(beat).touch()
        if halves > 1:
            sur = s.carrier.patch_surface[:s.carrier.NP].long(); on = torch.tensor([x.shape_id in s.moving for x in s.carrier.specs], device="cuda")[sur] & ~s.clear[:s.carrier.NP]; a, b = bins.sum(2)
            say(f"record {i}: noise of the mean of two halves, light per patch: ship {50 * float((a - b)[on].norm() / ((a + b) / 2)[on].norm()):.1f} %, all {50 * float((a - b).norm() / ((a + b) / 2).norm()):.1f} %, light {float(bins.mean(0).sum()):.4g}")
        if n in (0, 9) or n % 100 == 99: say(f"{n + 1} done here, record {i} of {count}, {(time.time() - begin) / (n + 1):.2f} s each")


if __name__ == "__main__":
    main(); print("OK", flush=True); os._exit(0)
