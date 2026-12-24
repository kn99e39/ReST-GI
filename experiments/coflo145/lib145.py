"""WL145 harness library: the WL142 room at random object placements, records for training and evaluation, and the arms.

Import after nothing else of Mitsuba (lib142 sets the variant)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "coflo142")]
import lib142 as L                                                              # noqa: E402
from lib142 import S, np, torch, rotation                                       # noqa: E402
from coflo.training import global_training as GT                                # noqa: E402
from coflo.training.targets import probe_states                                 # noqa: E402
from coflo.transport.coupling import source_state                               # noqa: E402
from coflo.transport.field import FunctionalField                               # noqa: E402
from coflo.transport.generator import GlobalGenerator, PatchGeometry, bin_moment_basis      # noqa: E402
from coflo.transport.operator import response_rows                              # noqa: E402
from coflo.transport.persistent_generator import LocalGeometry, PersistentGenerator, Relation, SenderEndpoints    # noqa: E402
from coflo.transport.records import CouplingRecords                             # noqa: E402
from coflo.transport.relations import form_factors                              # noqa: E402

FRAME = ((0.0, 0.0, 1.2), 1.5)
DEPTH, PER_ADDRESS, RECORD_SEED = 8, 64, 145007
OPEN = 26                                              # column of the open fraction in the canonical patch features
SCALE = float(1 << 20)                                 # the state moments of this room are near 1e-6: stored times SCALE in float16


def placement(rng):
    """A random pose of both objects inside the room, not touching the walls or each other."""
    def turn():
        a = rng.normal(size=3)
        return rotation(tuple(a / np.linalg.norm(a)), float(rng.uniform(0, np.pi)))
    while True:
        s = np.array([rng.uniform(-.95, .95), rng.uniform(-.95, .95), rng.uniform(.53, 1.7)])
        if rng.random() < .5:                          # the cube near the floor, turned about z
            c, R = np.array([rng.uniform(-.95, .95), rng.uniform(-.95, .95), .36]), rotation((0, 0, 1), float(rng.uniform(0, np.pi / 2)))
        else:
            c, R = np.array([rng.uniform(-.85, .85), rng.uniform(-.85, .85), rng.uniform(.63, 1.7)]), turn()
        if np.linalg.norm(s - c) > .5 + .62:
            return dict(sphere=S.pose(turn(), s), cube=S.pose(R, c))


def add_placements(prefix, count, seed):
    rng = np.random.default_rng(seed)
    names = [f"{prefix}{i:03d}" for i in range(count)]
    for n in names:
        L.POSES[n] = placement(rng)
    return names


class Room:
    """The parts of the fixture that no pose changes: compiled response, patch features and the records' senders."""

    def __init__(self, arm="P"):
        self.arm = arm
        self.fx = L.fixture(arm, "rest")
        car = self.fx.carrier
        self.response = GT.patch_response_features(car, self.fx.group_scale, self.fx.ops)
        self.local = LocalGeometry(car, self.response)
        self.records = CouplingRecords(car, PER_ADDRESS, RECORD_SEED)
        self.sender = SenderEndpoints(self.records)
        self.spatial = self.fx.spatial

    def inputs(self, pose, seed, source):
        """(fixture, host record without a target) of one pose."""
        fx = L.fixture(self.arm, pose)
        car = fx.carrier
        F, open_fraction = form_factors(fx.adapter, car, 4096, seed + 1)
        geo = PatchGeometry(car, F, open_fraction, self.response, FRAME)
        self.records.build(fx.adapter, car)
        s = source_state(fx.adapter, car, FunctionalField(car, 7, 7), source[0], source[1], seed + 3)
        moments = torch.einsum("rn,pbnc->pbrc", bin_moment_basis(7, 7, car.device), s.values.view(car.NP, car.NB, -1, 3).float())
        d = dict(geometry=geo.to_dict(), moments=moments.cpu(), patch=self.records.patch.to(torch.int16).cpu(),
                 bin=self.records.bin.cpu(), q=self.records.q[:, :2].to(torch.float16).cpu(), pose=pose)
        return fx, d

    def target(self, fx, seed, source):
        """Yg = b_3 + ... + b_(D - 2) by light tracing, [P, NB, 3025, 3]."""
        car = fx.carrier
        y = probe_states(fx.adapter, car, {"Yg": FunctionalField(car, 5, 11)}, DEPTH, source[0], source[1], seed + 4)["Yg"]
        return y.values.view(car.NP, car.NB, -1, 3)


class Unit:
    """One placement on the device, with the inputs of every arm."""

    def __init__(self, room, d):
        self.geo = PatchGeometry.from_dict(d["geometry"])
        self.blind = PatchGeometry.from_dict(d["geometry"])
        self.blind.x[:, OPEN] = 0.                      # arm Z: nothing but the patch's own pose
        self.moments = d["moments"].to("cuda")
        self.local, self.relation = room.local, Relation(room.sender, d["patch"], d["bin"], d["q"])
        self.target = d["target"].to("cuda") if "target" in d else None      # times SCALE
        if self.target is not None:
            t = self.target.float()
            self.den = t.mean(dim=(1, 2), keepdim=True) + .05 * t.mean(dim=(0, 1, 2), keepdim=True)


def model(arm):
    if arm == "A":
        return GlobalGenerator()
    if arm == "Z":
        return GlobalGenerator(rounds=0)
    return PersistentGenerator(rounds=DEPTH - 4)


def incident(arm, net, u, patches):
    """The incident Global state of some patches [n, NB, 2401, 3]."""
    if arm == "L":
        return net(u.local, u.relation, u.moments, patches)
    return net(u.geo if arm == "A" else u.blind, u.moments, patches)


def respond(room, e, patches):
    n = len(patches)
    return response_rows(e.view(n, 64, 49, 49, 3), patches, room.fx.ops, room.spatial).reshape(n, 64, -1, 3)


def loss(arm, net, room, u, patches):
    pred = SCALE * respond(room, incident(arm, net, u, patches), patches)
    return (((pred - u.target[patches].float()) / u.den[patches].clamp_min(1e-30)) ** 2).mean()


@torch.no_grad()
def outgoing(arm, net, room, u, chunk=48):
    """S E of every patch [P, NB, 3025, 3]."""
    P = room.local.P
    return torch.cat([respond(room, incident(arm, net, u, p), p) for p in torch.arange(P, device="cuda").split(chunk)])
