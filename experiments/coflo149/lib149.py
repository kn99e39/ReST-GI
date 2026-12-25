"""WL149, common parts: the canonical state build of a Playground scene taken apart into its states, so that two poses can be
compared patch by patch, and the learned Global state against the one the same operators give explicitly.

Everything is made by the canonical code (coflo_playground.backend_coflo, coflo.transport): the relation, the responses, the
source, the chains, the generator. This file only keeps what a build throws away. ``Room.compose`` repeats the steps of
coflo.transport.compose.coflo_total and is checked against the backend's own build (``Room.check``).

Quantities (coflo.transport.compose): s source, q = S s, E1 = C q, E learned incident Global state, c chains,
I = E1 + c + E, G = q + S I, J = C G, R the read state. The explicit counterpart of E is e_3 + .. + e_(D - 2) of
e_1 = s, e_(k + 1) = C S e_k, D the depth the generator was trained for (coflo.training.targets, "Eg").
"""

import json
import os
import sys
from pathlib import Path

import coflo                                                    # noqa: F401  (before the scene: its library changes the search path)
import numpy as np
import torch

from coflo.physical.stages import Stages
from coflo.transport import compose as CP
from coflo.transport.split_states import INCIDENT, OUTGOING, SplitField
from coflo_playground.backend_coflo import CofloBackend, ZeroOnPatches
from coflo_playground.engine import PRESETS, Settings

ROOT = Path(__file__).resolve().parents[2]
QUIET = lambda *_: None


class Room:
    def __init__(self, scene, resolution=256):
        torch.set_grad_enabled(False)
        self.scene, self.b = scene, CofloBackend(scene, resolution, readout="first")
        self.settings = Settings(resolution=resolution, **PRESETS["draft"])
        self.car, self.fx = self.b.scene.car, self.b.scene.fx
        self.kept = self.b._surfaces(self.settings)
        self.states, self.read, self.medium = self.kept["states"], self.kept["read"], self.kept["medium"]
        self.split = self.states.split
        gen, comp = self.b.comp["generator"], self.b.comp
        self.depth = None if gen is None else int(comp["generator_meta"]["depth"])
        self.frame = comp["frame"]
        self.zero = self.b.scene.glass_patches() if comp.get("boundary_net") is not None else None
        self.gen = gen if self.zero is None or gen is None else ZeroOnPatches(gen, self.zero)
        self.net = gen
        self.stand()

    # -------------------------------------------------------------------------------------------- poses
    def stand(self, config=None):
        """Puts the scene to a configuration and brings what belongs to the poses up to date: relation, covers, chains."""
        if config is not None:
            self.b.apply_scene(config)
        rel = getattr(self.b.link, "rel", None)
        if rel is not None:                                     # what the relation's update reports is kept
            f, seen = type(rel).update.__get__(rel), []
            rel.update = lambda *a, **k: (seen.append(f(*a, **k)), seen[-1])[1]
        self.link = self.b._link_coupling(Stages(), QUIET)
        self.report = seen[-1] if rel is not None and seen else None
        self.chains = self.b._delta_chains()
        self.chain = CP._Chains(self.chains, self.car, self.medium, self.gen is not None, self.read)
        return self.report

    def moved(self, before):
        """[NP] bool: patches of the surfaces whose pose differs from ``before`` (poses())."""
        now = self.poses()
        on = torch.tensor([not torch.equal(a, b) for a, b in zip(before, now)], device=self.car.device)
        return on[self.car.patch_surface]

    def poses(self):
        return [w[0].clone() for w in self.car.world]

    # -------------------------------------------------------------------------------------------- steps of the composition
    def S(self, x, out=None, **kw):
        return CP._respond(x, None, None, self.medium, self.fx, self.settings.launches, self.settings.packets, 57, None, states=self.states, out=out, **kw)

    def C(self, x, into=None, over=False, unread=None):
        return self.link.apply(x, *(() if into is None else (into,)), **({} if not over else dict(over=True)), unread=unread)

    def geometry(self):
        return self.link.patch_geometry(self.kept["features"], self.frame)

    def source(self, whole=False):
        """s with its moments. whole: with the light on the chain surfaces at the resolution of other full patches."""
        s = self.states.incident(moments=True)
        return self.b._source_points().add(self.fx, s, 0, None if whole else self.chain.rows)

    def learned(self, geometry, source, model=None):
        return self.states.global_incident(self.gen if model is None else model, geometry, source)

    def compose(self, s, E=None, each=QUIET):
        """The steps of coflo_total from s and E (None: without a Global state). each(name, field) sees every state as it is made;
        a field is changed by the next step. Returns R as the build leaves it: exposed, assembled."""
        chain, through = self.chain, "read" if self.b._through() and CP._splits(self.medium) else None
        states, unread = self.states, self.chain.unread
        with chain.off(s):
            q = self.S(s, seen=False, skip=chain.skip, sparse=True)
        each("q", q)
        received = s.received
        incident = None if E is None else SplitField(self.split, *INCIDENT, values=E.values.clone())
        E1 = None
        if E is not None:
            E1 = self.C(q)
            each("E1", E1)
            incident.values.add_(E1.values)
            del E1
        else:
            incident = self.C(q)
            each("E1", incident)
        chain.trace(received)
        if E is not None:
            chain.add(incident)
            each("I", incident)
            self.S(incident, seen=False, out=q)
            each("G", q)
            self.C(q, incident, over=True, unread=unread)
            each("J", incident)
        del q
        chain.add_read(incident)
        R = CP._respond(incident, None, None, self.medium, self.fx, self.settings.launches, self.settings.packets, 57, None, self.read, part=through,
                        skip=chain.skip, states=states)
        if self.link.exposure is not None:
            R.expose(self.link.exposure)
        R.assemble(reconstruct=self.b.scene.reconstruct, **(dict(poles=True) if self.b.scene.pole_join else {}))
        each("R", R)
        return R

    def explicit(self, s, first=3, last=None):
        """e_first + .. + e_last, each order from the one before it by the same C and S (the control arm)."""
        last = self.depth - 2 if last is None else last
        x, total = s, None
        for k in range(2, last + 1):
            b = self.S(x, seen=False)
            x = self.C(b)
            del b
            if k >= first:
                if total is None:
                    total = SplitField(self.split, *INCIDENT, values=x.values.clone())
                else:
                    total.values.add_(x.values)
        if self.zero is not None:                               # the learned state is zero there by its training
            self.clear(total, self.zero)
        return total

    def clear(self, field, patches):
        sp = self.split
        if len(field.flat):
            field.flat[patches[sp.flat_patches]] = 0
        if field.full is not None:
            field.full.values.view(len(sp.full_patches), -1, 3)[patches[sp.full_patches]] = 0

    # -------------------------------------------------------------------------------------------- images
    def hold(self, R):
        """R becomes the backend's resident state, for image()."""
        self.b.T_dev, self.b.read = R.values, self.read
        self.read.carrier, self.read.group_scale = self.b.scene.car, self.b.scene.group_scale()

    def image(self, spp=64, seed=1000):
        """(direct, state) of the resident state, as results/coflo148a/edited.py takes them."""
        b, low, high = self.b, 0, 0
        if not getattr(self, "_warm", False):                   # the first frame of a process runs depth by depth and draws other numbers in the glass
            b.trace(16, seed)
            self._warm = True
        n = spp // 16
        for k in range(0, spp, 16):
            sample, _ = b.trace(16, seed + k, sequence=(seed, k))
            direct, state, _ = b.shade(sample)
            state = np.asarray(state)
            low, high = low + np.asarray(direct) / n, high + (state.sum(0) if state.ndim == 4 else state) / n
        return low, high

    # -------------------------------------------------------------------------------------------- comparison
    def per_patch(self, values, nodes):
        """[NP] sums of |values| of a split state (values [rows, 3])."""
        sp, a = self.split, self.split.sizes(*nodes)[0]
        out = torch.zeros(int(self.car.NP), dtype=torch.float64, device=values.device)
        if len(sp.flat_patches):
            out[sp.flat_patches] = values[:a].abs().view(len(sp.flat_patches), -1).sum(1).double()
        if len(sp.full_patches):
            out[sp.full_patches] = values[a:].abs().view(len(sp.full_patches), -1).sum(1).double()
        return out

    def per_row(self, values):
        """As per_patch for a read state: sums over the rows of a patch."""
        r = self.read
        a = len(r.flat_rows) * r.S ** 2
        out = torch.zeros(int(self.car.NP), dtype=torch.float64, device=values.device)
        out.index_add_(0, r.flat_patch, values[:a].abs().view(len(r.flat_rows), -1).sum(1).double())
        if len(r.full_rows):
            out.index_add_(0, r.row_patch[r.full_rows], values[a:].abs().view(len(r.full_rows), -1).sum(1).double())
        return out

    def sums(self, name, values):
        return self.per_row(values) if name == "R" else self.per_patch(values, OUTGOING if name in ("q", "G", "SE") else INCIDENT)


class Tokens(torch.nn.Module):
    """The generator with tokens given from outside: every factor of a patch is a function of its token and its world bin
    directions, so mixing tokens is keeping some patches' factors and making others."""

    def __init__(self, model, tokens, sender=None):
        """sender: other tokens for the sender's factors (c, Q); default: the same."""
        super().__init__()
        self.__dict__["g"], self.given, self.sender = model, tokens, tokens if sender is None else sender

    def __getattr__(self, name):
        if name in ("g", "given", "sender"):
            return self.__dict__[name]
        return getattr(self.__dict__["g"], name)

    def tokens(self, geo):
        return self.given

    def sender_latent(self, t, geo, moments):
        return self.g.sender_latent(self.sender, geo, moments)

    def receiver_latent(self, t, u):
        P, c = t.shape[0], self.g
        Q = torch.nn.functional.softplus(c.head_Q(self.sender)).view(P, 3, c.RHO, c.K)
        Pm = torch.nn.functional.softplus(c.head_P(t)).view(P, 3, c.K, c.RHO)
        return torch.einsum("pckr,cr->pck", Pm, torch.einsum("pcrk,pck->cr", Q, u))


def recursion(model, x, F, means=None, keep=None):
    """GlobalGenerator.tokens with all rounds kept: ([h0, .., hL], [g1, .., gL]). means: round means to use in place of the present
    ones. keep: (mask [NP], tokens of every round): on these patches the tokens are taken as they were, and the messages and means
    are formed with them."""
    t = model.inp(x)
    if keep is not None:
        t = torch.where(keep[0][:, None], keep[1][0], t)
    hs, gs = [t], []
    for l in range(model.rounds):
        m = F @ model.msg[l](t)
        g = model.glb[l](t).mean(0, keepdim=True) if means is None else means[l]
        gs.append(g)
        t = t + model.upd[l](torch.cat([t, m, g.expand_as(t)], 1))
        if keep is not None:
            t = torch.where(keep[0][:, None], keep[1][l + 1], t)
        hs.append(t)
    return hs, gs


def edits(room, names=None, sizes=(.02, .1, .4), turns=(15., 60.)):
    """Edits of the scene from its present configuration: [(label, configuration)]. Every movable object along the first admissible
    direction for each size, and every object that can turn."""
    base = room.b.config()
    out = []
    for name in base if names is None else names:
        light = name.startswith("light")
        for size in sizes:
            for ax, sign in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
                trial = {k: dict(v, pos=list(v["pos"])) for k, v in base.items()}
                trial[name]["pos"][ax] += sign * size
                if room.b.validate(trial)[0]:
                    out.append((f"{name} {'xyz'[ax]}{sign * size:+.2f}", trial))
                    break
        if not light and "yaw" in base[name] and not name.startswith(("sphere", "object")):
            for turn in turns:
                for sign in (1, -1):
                    trial = {k: dict(v, pos=list(v["pos"])) for k, v in base.items()}
                    trial[name]["yaw"] += sign * turn
                    if room.b.validate(trial)[0]:
                        out.append((f"{name} turn{sign * turn:+.0f}", trial))
                        break
    return out


def drawn(room, count, seed, lights=True, start=None, moves=(.02, .5), turns=(5, 90), chained=False):
    """``count`` random edits from ``seed``, each from the configuration ``start`` (default: the scene's present one), or, ``chained``, from the
    one before it: [(label, name, size, configuration)]. The scene's movable objects take turns; an edit is a move over the floor by 2 to 50 cm
    (log-uniform) in a random direction, or, for an object that can turn, every other time a turn of 5 to 90 degrees. Lights only move."""
    rng = np.random.default_rng([seed, sum(map(ord, room.scene))])
    base = room.b.config() if start is None else start
    names = [n for n in base if lights or not n.startswith("light")]
    out, turned = [], {n: False for n in names}
    for e in range(count):
        if chained and out:
            base = out[-1][3]
        name = names[e % len(names)]
        can = not name.startswith(("light", "sphere", "object")) and "yaw" in base[name]
        turn = can and turned[name]
        turned[name] = not turned[name]
        for _ in range(2000):
            trial = {k: dict(v, pos=list(v["pos"])) for k, v in base.items()}
            if turn:
                size = float(np.exp(rng.uniform(np.log(turns[0]), np.log(turns[1])))) * (1 if rng.random() < .5 else -1)
                trial[name]["yaw"] += size
                label = f"{name} turn {size:+.0f} deg"
            else:
                size, way = float(np.exp(rng.uniform(np.log(moves[0]), np.log(moves[1])))), rng.uniform(0, 2 * np.pi)
                trial[name]["pos"][0] += size * np.cos(way)
                trial[name]["pos"][1] += size * np.sin(way)
                label = f"{name} move {100 * size:.0f} cm"
            if room.b.validate(trial)[0]:
                out.append((label, name, size, trial))
                break
        else:
            raise RuntimeError(f"no admissible edit of {name}")
    return out


def finish(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(data, open(path, "w"), indent=1, default=float)
    sys.stdout.flush()
    os._exit(0)                                                 # Dr.Jit's teardown on Windows
