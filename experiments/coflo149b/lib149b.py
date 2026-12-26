"""WL149B, common parts: the canonical state build taken apart (experiments/coflo149/lib149.py) on the states of WL148B, and what of its parts an edit leaves as it is.

``Build`` holds every quantity of one pose. ``inputs_kept`` tells for every patch, from the inputs alone and without any tolerance, on which patches a step has nothing new to
work on: the light at the source points, the entries of the link relation, the start points of the chains. ``change`` compares two states patch by patch."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo149"))
import lib149                                                   # noqa: E402
from lib149 import *                                            # noqa: E402,F401,F403

from coflo.transport.coupling_kernel import entry_rows          # noqa: E402
from coflo.transport.kept_factors import KeptFactors            # noqa: E402

NODES = dict(s=INCIDENT, q=OUTGOING, E1=INCIDENT, c=INCIDENT, E=INCIDENT, I=INCIDENT, G=OUTGOING, J=INCIDENT)


class Room(lib149.Room):
    def field(self, values, nodes):
        return SplitField(self.split, *nodes, values=values)

    def squares(self, values, nodes):
        """[NP] (float64): the sum of the squares of a state's values on every patch; for a lobe those of its numbers, which are L2 coordinates of the radiance."""
        sp, x, out = self.split, self.field(values, nodes), torch.zeros(int(self.car.NP), dtype=torch.float64, device=values.device)
        each = lambda v: v.reshape(len(v), -1).double().square().sum(1)
        if len(x.flat):
            out[sp.flat_patches] = each(x.flat)
        if x.full is not None:
            out[sp.full_patches] = each(x.full.values.view(len(sp.full_patches), -1))
        for part, z in zip(sp.parts, x.held):
            if part.op.numbers > 1:                             # (the flux beside a lobe is no other light)
                for first in range(0, len(z), 64):
                    out.index_add_(0, part.patches[first:first + 64], each(z[first:first + 64]))
        return out

    def read_squares(self, values):
        r, out = self.read, torch.zeros(int(self.car.NP), dtype=torch.float64, device=values.device)
        a = len(r.flat_rows) * r.S ** 2
        out.index_add_(0, r.flat_patch, values[:a].view(len(r.flat_rows), -1).double().square().sum(1))
        rows = r.row_patch[r.full_rows]
        v = values[a:].view(len(rows), r.per * 3)
        for first in range(0, len(rows), 64):
            out.index_add_(0, rows[first:first + 64], v[first:first + 64].double().square().sum(1))
        return out

    def change(self, name, a, b):
        """[NP]: the relative L2 change of a quantity on every patch; nan where it is zero at both poses."""
        f = self.read_squares if name == "R" else lambda v: self.squares(v, NODES[name])
        size = torch.maximum(f(a), f(b))
        return torch.where(size > 0, (f(b - a) / size.clamp_min(1e-300)).sqrt(), float("nan"))

    def mix(self, a, b, keep, nodes):
        """The state b with the rows of a on the patches ``keep`` ([NP] bool)."""
        out = b.clone()
        x, y, sp = self.field(a, nodes), self.field(out, nodes), self.split
        y.flat[keep[sp.flat_patches]] = x.flat[keep[sp.flat_patches]]
        if y.full is not None:
            on = keep[sp.full_patches]
            n = len(on)
            y.full.values.view(n, -1)[on] = x.full.values.view(n, -1)[on]
        for part, u, v in zip(sp.parts, x.held, y.held):
            on = keep[part.patches]
            v[on] = u[on]
        return out

    def mix_read(self, a, b, keep):
        r, out = self.read, b.clone()
        n = len(r.flat_rows) * r.S ** 2
        for first, last, rows, per in ((0, n, r.flat_patch, r.S ** 2), (n, len(b), r.row_patch[r.full_rows], r.per)):
            on = torch.nonzero(keep[rows])[:, 0]
            x, y = a[first:last].view(len(rows), per, 3), out[first:last].view(len(rows), per, 3)
            for k in on.split(64):
                y[k] = x[k]
        return out

    # -------------------------------------------------------------------------------------------- the build
    def read_state(self, J):
        """R from J, exposed and assembled as the build leaves it."""
        incident, chain = self.field(J.clone(), INCIDENT), self.chain
        chain.add_read(incident)
        through = "read" if self.b._through() and CP._splits(self.medium) else None
        R = CP._respond(incident, None, None, self.medium, self.fx, self.settings.launches, self.settings.packets, 57, None, self.read, part=through, skip=chain.skip, states=self.states)
        if self.link.exposure is not None:
            R.expose(self.link.exposure)
        return R.assemble(reconstruct=self.b.scene.reconstruct, **(dict(poles=True) if self.b.scene.pole_join else {})).values

    def lit(self):
        """The light that arrives at the source points, asked as the source state asks it (DirectSource.add): [(patches or None for all, flux, bin and place of the direction
        [patches, rays x 6])], one part for every spot or kind of patch."""
        S = self.b._source_points()
        rest, fine = (None, ()) if len(self.fx.spots) or S.rays == 1 else S._kinds(self.split, self.chain.rows)
        asked = ([(rest, 1)] if rest is None or len(rest) else []) + [(some, S.rays) for some in fine]
        n = lambda some: int(self.car.NP) if some is None else len(some)
        return [(some, torch.stack([x.float() for x in part], 1).view(n(some), -1)) for some, rays in asked for part in S._arriving(self.fx, 0, some, rays)]


class Build:
    """All quantities of the present pose, by the canonical steps. received: the light of the chain patches at another pose, to give every start point of the chains the place it had."""

    def __init__(self, r, factors, received=None):
        s = r.source()
        self.s, self.lit, self.received = s.values, r.lit(), s.received
        with r.chain.off(s):
            q = r.S(s, seen=False, skip=r.chain.skip)
        self.q, self.dark = q.values, q.dark
        self.E1 = r.C(q).values
        self.renewed = factors.follow(r.geometry()).renewed
        self.E = factors.incident(r.geometry(), s).values
        self.lanes, chains = None, r.states.incident()
        if r.chain.on:
            own = type(r.chains)._reconstruct

            def tapped(arrivals, patch, seed):
                g = arrivals._given
                self.lanes = dict(patch=g["patch"].clone(), rest=torch.stack([g[k].float() for k in ("bin", "u", "v", "zz", "pp", "red", "green", "blue")], 1))
                return own(r.chains, arrivals, patch, seed)
            r.chains._reconstruct = tapped
            r.chains.trace(received=s.received if received is None else received)
            del r.chains._reconstruct
            r.chain.add(chains)
        self.c = chains.values
        self.I = self.E1 + self.c + self.E
        self.G = r.S(r.field(self.I, INCIDENT), seen=False, out=r.field(self.q.clone(), OUTGOING)).values
        self.J = r.C(r.field(self.G, OUTGOING), unread=r.chain.unread).values
        self.R = r.read_state(self.J)
        self.token = factors.model.tokens(r.geometry())
        self.entries = entry_rows(r.link.rel).clone()


def marks(entries, NB):
    """[entries] int64: a number for every entry that depends on all of its twelve."""
    odd = torch.tensor([(0x9E3779B97F4A7C15 * (2 * k + 1) ^ (0xC2B2AE3D27D4EB4F * (k + 3))) & ((1 << 63) - 1) | 1 for k in range(12)], dtype=torch.long, device=entries.device)
    h = torch.zeros(len(entries), dtype=torch.long, device=entries.device)
    for k in range(12):
        h = (h ^ (entries[:, k].long() * odd[k])) * odd[(k + 5) % 12]
        h = h ^ (h >> 29)
    return h


def inputs_kept(r, a, b):
    """What each step has to do again if it works on changed inputs only: patches ([NP] bool) whose inputs are the same to the last bit, and shares of the entries and start points."""
    NP, NB, dev = int(r.car.NP), int(r.car.NB), "cuda"
    light = torch.ones(NP, dtype=torch.bool, device=dev)                                             # the light at all points of the patch
    for (some, x), (_, y) in zip(a.lit, b.lit):
        light[slice(None) if some is None else some.long()] &= (x == y).all(1)
    kept = dict(source=light)
    x, y = marks(a.entries, NB), marks(b.entries, NB)
    both = torch.isin(y, x)                                                                          # entries of the new relation that the old one had
    rp, sp = torch.div(b.entries[:, 0], NB, rounding_mode="floor").long(), torch.div(b.entries[:, 1], NB, rounding_mode="floor").long()
    old_rp = torch.div(a.entries[:, 0], NB, rounding_mode="floor").long()
    within = (rp < NP) & (sp < NP)
    lost = torch.zeros(NP + 1, dtype=torch.long, device=dev).index_add_(0, old_rp.clamp_max(NP), (~torch.isin(x, y)).long())[:NP]
    fresh = torch.zeros(NP + 1, dtype=torch.long, device=dev).index_add_(0, rp.clamp_max(NP), (~both).long())[:NP]
    q_same = light if a.dark is None else light | a.dark
    stale = torch.zeros(NP + 1, dtype=torch.long, device=dev).index_add_(0, rp.clamp_max(NP), (both & within & ~q_same[sp.clamp_max(NP - 1)]).long())[:NP]
    kept["links"], kept["E1"] = (lost + fresh) == 0, (lost + fresh + stale) == 0
    n = len(b.entries)
    out = dict(patches=kept, entries=dict(changed=float((~both).float().mean()), lost=float((~torch.isin(x, y)).sum()) / n, changed_sender=float((both & within & ~q_same[sp.clamp_max(NP - 1)]).float().mean())))
    if a.lanes is not None:
        same = (a.lanes["patch"] == b.lanes["patch"]) & ((a.lanes["patch"] >= NP) | (a.lanes["rest"] == b.lanes["rest"]).all(1))
        near = (a.lanes["patch"] == b.lanes["patch"]) & ((a.lanes["patch"] >= NP) | ((a.lanes["rest"] - b.lanes["rest"]).abs() <= 1e-4 * b.lanes["rest"].abs().clamp_min(1e-3)).all(1))
        out["chains"] = dict(same=float(same.float().mean()), same_to_1e4=float(near.float().mean()), arrive=float((b.lanes["patch"] < NP).float().mean()))
    out["sender"], out["entry_same"] = sp, both & within
    return out
