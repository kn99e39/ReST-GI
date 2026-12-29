"""placements.py: where the objects of a scene stand in the training records, the light traced there, and the record that global_training.train asks for.

    drawn(scene, what, index)       {group: (shift, turn)}: placement ``index`` of a set, drawn once and for all from moves.json's ranges
                                    many: the training records; held: placements that no training sees; rest: always the scene as it was loaded
    trace(scene, seed, launches)    (flux per direction bin [NP, NB, 3], per place [NP, 25, 3]) of b_3 + .. + b_(D-2) where the scene stands now, by packets (targets.probe_states, as in 140A)
    Records(fast, folder, ..)       the record source: the inputs as the fast path gives them at the placement, the light from the folder"""

from fast import *                                                      # noqa: F403  (first)

from coflo.training.targets import probe_states

SEEDS = dict(many=(1401, 3_000_000), rest=(0, 5_000_000), held=(1402, 7_000_000))      # of the placements, of the packets
APART = 64                                                              # seeds of the packets from record to record
FLOOR = .05


def drawn(scene, what, index):
    if what == "rest":
        return {}
    gen = np.random.default_rng([SEEDS[what][0], index])
    out = {}
    for g, d in MOVES[scene]["ranges"].items():
        u = gen.random(4)
        at = lambda k, axis: float(d[axis][0] + u[k] * (d[axis][1] - d[axis][0])) if axis in d else 0.
        out[g] = [at(0, "x"), at(1, "y"), at(2, "z")], at(3, "turn")
    return out


class Tally:
    """An outgoing state as the training looks at it: the flux of the packets per patch and direction bin, and at the 5 x 5 place nodes of a patch by their hats."""

    def __init__(self, carrier, nodes=5):
        self.carrier, self.nodes = carrier, nodes
        self.bins = torch.zeros((carrier.NP * carrier.NB, 3), dtype=torch.float64, device="cuda")
        self.places = torch.zeros((carrier.NP * nodes * nodes, 3), dtype=torch.float64, device="cuda")

    def add(self, patch, bins, q, flux):
        flux, n = flux.double(), self.nodes
        self.bins.index_add_(0, patch * self.carrier.NB + bins, flux)
        x = q[:, :2].double().clamp(0, 1) * (n - 1)
        low = x.floor().clamp(max=n - 2)
        up, low = x - low, low.long()
        for i in (0, 1):
            for j in (0, 1):
                w = (up[:, 0] if i else 1 - up[:, 0]) * (up[:, 1] if j else 1 - up[:, 1])
                self.places.index_add_(0, (patch * n + low[:, 0] + i) * n + low[:, 1] + j, flux * w[:, None])

    def divide_(self, value):
        self.bins /= value
        self.places /= value


@torch.no_grad()
def trace(scene, seed, launches):
    car, P = scene.carrier, scene.P
    t = probe_states(scene.adapter, car, {"Yg": Tally(car)}, P["depth"], P["packets"], launches, seed, population=P["training"]["population"])["Yg"]
    return t.bins.view(car.NP, car.NB, 3).float(), t.places.view(car.NP, -1, 3).float()


class PlacementRecord(GT.Record):
    """What train(every_patch=True, places=True, chunk=0) asks of a record (as experiments/coflo150/teach.py)."""

    def __init__(self, geometry, spatial, moments, bins, places, floor, info):
        self.geo, self.spatial, self.moments, self.info = geometry, spatial, moments, dict(info, floor=floor)
        self.layout = self.boundary = self.path = None
        rest = lambda x: floor * x.mean((0, 1), keepdim=True).expand(len(x), 1, 3)
        entry = lambda x: (x, x.mean(1, keepdim=True) + rest(x), rest(x))
        self._sums = (*entry(bins), *entry(places))
        self.den, self.base = self._sums[1], self._sums[2]

    def pool(self, pools, configuration, sample):
        """Every record brings packets of its own, and most a placement of their own: no mean is taken over them."""


class Factors:
    """The factors of a generator without sight as KeptFactors keeps them from build to build (coflo/transport/kept_factors.py: c and a of a patch are made again where its token is further than ``tolerance`` from
    the one they were made from, or its frame has turned by more; Q and P always), without the states: for the light S E by the summed responses of the training, which takes a few GB in BMW27 in place of twenty."""

    def __init__(self, model, tolerance=.1):
        if model.sight:
            raise ValueError("what a patch sees is an input of its own: not here, and not in KeptFactors")
        self.model, self.tolerance, self.token, self.renewed = model, tolerance, None, None

    @torch.no_grad()
    def follow(self, geometry):
        token, axes, world = self.model.tokens(geometry), geometry.x[:, 3:9], geometry.bin_world
        if self.token is None:
            gone = torch.ones(len(token), dtype=torch.bool, device=token.device)
            self.token, self.axes, self.world = token.clone(), axes.clone(), world.clone()
        else:
            change = torch.linalg.vector_norm(token - self.token, dim=1) / torch.linalg.vector_norm(self.token, dim=1)
            turn = torch.linalg.vector_norm((axes - self.axes).view(len(axes), 2, 3), dim=2).amax(1)
            gone = torch.maximum(change, turn) > self.tolerance
            self.token[gone], self.axes[gone], self.world[gone] = token[gone], axes[gone], world[gone]
        self.now, self.renewed = token, gone
        return self

    @torch.no_grad()
    def light(self, scene, geometry, moments):
        """[NP, NB, 3]: the flux per direction bin of S E at this geometry, for source moments [NP, NB, 5, 3]."""
        self.follow(geometry)
        car, m = scene.carrier, self.model
        made = SimpleNamespace(P=geometry.P, NB=geometry.NB, bin_local=geometry.bin_local, bin_world=self.world)
        z = m.receiver_latent(self.now, m.sender_latent(self.token, made, moments.view(car.NP, car.NB, 5, 3).float()))
        of = SimpleNamespace(modes=m.modes, R_out=m.R_out, s=m.s, a=m.a, coefficients=lambda t, g, z, patches: m.coefficients(self.token, made, z, patches))
        response = GT.bin_response(SimpleNamespace(geo=geometry, spatial=scene.spatial, layout=None, boundary=None), scene.operators)
        modes = response.modes(of)
        return torch.cat([response.flux(of, None, geometry, z, k, modes) for k in range(len(response.parts))])


def path_of(folder, what, index):
    return Path(folder) / what / f"{index:05d}.pt"


class Records:
    def __init__(self, fast, folder, what, count, floor=FLOOR, keep=0):
        """count: records 0 .. count - 1 of the set. keep: how many gigabytes of traced light stay in the host's memory."""
        self.fast, self.folder, self.what, self.count, self.floor, self.room, self.held = fast, folder, what, int(count), float(floor), keep * 1e9, {}
        missing = [i for i in range(self.count) if not path_of(folder, what, i).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} of {self.count} records of {what} are not traced: {missing[:5]}")

    def __len__(self):
        return self.count

    def light(self, index):
        if index in self.held:
            return self.held[index]
        d = torch.load(path_of(self.folder, self.what, index), map_location="cpu", weights_only=False)
        size = sum(x.numel() * 4 for x in (d["bins"], d["places"]))
        if self.room >= size:
            self.held[index], self.room = d, self.room - size
        return d

    @torch.no_grad()
    def load(self, index, visit, device="cuda"):
        scene, car = self.fast.scene, self.fast.scene.carrier
        moves = drawn(scene.name, self.what, index)
        scene.place(moves, mitsuba=False)
        geometry, s = self.fast.inputs()
        d = self.light(index)
        pick = lambda x: (x if x.dim() == 3 else x.mean(0)).to(device)         # (a held placement has two halves)
        return PlacementRecord(geometry, scene.spatial, s.moments.view(car.NP, car.NB, 5, 3).float(), pick(d["bins"]), pick(d["places"]), self.floor, dict(index=index, what=self.what, moves=moves))
