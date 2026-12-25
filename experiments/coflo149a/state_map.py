"""state_map.py scene edits seed out.json: what an edit changes in every quantity of a state build, patch by patch, and why the states have to be composed again.

For every random edit from the start pose, over the patches that stand still:
1. the share of patches on which a quantity is the same to the last bit, within 1e-5, and within 1, 3 and 10 % (relative L1 over the patch's values):
     links       the share of its link entries that hold (a patch counts as the same if all do)
     s, q        light straight from the sources, and what it is sent on as
     E1          the light of q through the links
     token       the generator's token; the factors are functions of it
     E           the learned incident Global state, with the factors as coflo.transport.kept_factors keeps them
     I, G, J, R  the light that the responses take, what they send, the light of all states, the state the camera reads
2. where the change of I comes from: from E1 and the chains (changed links and sources), from E through the common latent alone (the factors of the patch
   as they were), from E through the patch's own factors alone (the latent as it was); and for comparison the change of the explicit composition of the
   orders that E stands for.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo149"))
from lib149 import *                                            # noqa: E402,F401,F403

from coflo.transport.kept_factors import KeptFactors            # noqa: E402

BOUNDS = (0., 1e-5, .01, .03, .1)


class Build:
    """The states of one pose, by the canonical steps, with the kept factors of ``factors``."""

    def __init__(self, r, factors):
        s = r.source()
        self.s = s.values
        with r.chain.off(s):
            q = r.S(s, seen=False, skip=r.chain.skip, sparse=True)
        self.q = q.values
        self.E1 = r.C(q).values
        geometry = r.geometry()
        E = factors.incident(geometry, s)
        self.E = E.values
        chains = r.states.incident()
        r.chain.trace(s.received)
        r.chain.add(chains)
        self.c = chains.values
        own = lambda v, nodes: SplitField(r.split, *nodes, values=v)
        self.I = self.E1 + self.c + self.E
        G = r.S(own(self.I, INCIDENT), seen=False, out=own(self.q.clone(), OUTGOING))
        self.G = G.values
        J = r.C(G, unread=r.chain.unread)
        self.J = J.values.clone()
        r.chain.add_read(J)
        through = "read" if r.b._through() and CP._splits(r.medium) else None
        self.R = CP._respond(J, None, None, r.medium, r.fx, r.settings.launches, r.settings.packets, 57, None, r.read, part=through, skip=r.chain.skip, states=r.states).values
        self.token = r.net.tokens(geometry)
        self.moments = s.moments.view(factors.P, factors.NB, 5, 3).float().permute(0, 3, 1, 2).reshape(factors.P, 3, -1, 1)


def latent(k, moments):
    """g of the kept factors for these source moments."""
    return torch.matmul(k.Q, torch.matmul(k.c, moments)).sum(0, keepdim=True)


def state(k, g):
    """E of the kept factors from a latent g."""
    z = torch.matmul(k.receive, g)
    E = SplitField.unset(k.split, INCIDENT)
    flat, full = k.split.flat_patches, k.split.full_patches
    E.flat.copy_(torch.matmul(torch.matmul(k.flat, z[flat])[..., 0], k.along).mT)
    for first in range(0, len(full), k.chunk):
        rows = slice(first, first + k.chunk)
        coef = torch.matmul(k.full[rows], z[full[rows]][:, None])[..., 0]
        E.full.values.view(len(full), k.NB, -1, 3)[rows] = torch.einsum("pbcr,rn->pbnc", coef, k.modes)
    return E.values


def copy_of(k):
    out = object.__new__(KeptFactors)
    out.__dict__.update({n: v.clone() if torch.is_tensor(v) else v for n, v in k.__dict__.items()})
    return out


if __name__ == "__main__":
    scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    r = Room(scene)
    P, car = int(r.car.NP), r.car
    unread = r.chain.unread if r.chain.on else torch.zeros(P, dtype=torch.bool, device="cuda")
    zero = torch.zeros_like(unread) if r.zero is None else r.zero
    nodes = dict(s=INCIDENT, q=OUTGOING, E1=INCIDENT, E=INCIDENT, I=INCIDENT, G=OUTGOING, J=INCIDENT)
    sums = lambda name, v: r.per_row(v) if name == "R" else r.per_patch(v, nodes[name])
    first = KeptFactors(r.gen, r.states)
    old, start, before = Build(r, first), r.b.config(), r.poses()
    explicit0 = r.explicit(r.source(whole=True)).values
    g0 = latent(first, old.moments)
    result = dict(scene=scene, seed=seed, patches=P, full=len(r.split.full_patches), edits=[])

    def shares(change, on):
        c = change[on]
        return {("same" if b == 0 else str(b)): float((c <= b).float().mean()) for b in BOUNDS} | dict(median=float(c.double().median()))

    for label, name, amount, config in drawn(r, count, seed, start=start):
        r.stand(start)
        rel = r.link.rel
        report = r.stand(config)
        k = copy_of(first)
        new = Build(r, k)
        on = ~r.moved(before) & ~unread
        row = dict(label=label, object=name, amount=amount, links_kept=report["entries_kept"] / report["entries"], standing=int(on.sum()), renewed=k.renewed / P, same={}, cause={})
        for n in ("s", "q", "E1", "E", "I", "G", "J", "R"):
            a, b = getattr(old, n), getattr(new, n)
            size = sums(n, b)
            here = on & ((sums(n, a) + size) > 0) if n in ("s", "q") else on & (size > 0) & (~zero if n == "E" else on)
            row["same"][n] = shares(sums(n, b - a) / size.clamp_min(1e-300), here) | dict(patches=int(here.sum()))
        row["same"]["token"] = shares(torch.linalg.vector_norm(new.token - old.token, dim=1) / torch.linalg.vector_norm(old.token, dim=1), on)
        # the causes, each as a change of I relative to I
        size = sums("I", new.I)
        g1 = latent(k, new.moments)
        parts = dict(links=(new.E1 + new.c) - (old.E1 + old.c), latent=state(first, g1) - state(first, g0), factors=state(k, g0) - state(first, g0))
        parts["Global"] = new.E - old.E
        x = r.explicit(r.source(whole=True)).values
        parts["Global, explicit"] = x - explicit0
        for n, v in parts.items():
            row["cause"][n] = shares(sums("I", v) / size.clamp_min(1e-300), on & (size > 0) & ~zero)
        # how much of the change of E on the patches with kept factors is a common factor: E' = scale x E, one scale a colour
        A, B = old.E.view(-1, 3).double(), new.E.view(-1, 3).double()
        scale = (A * B).sum(0) / (A * A).sum(0).clamp_min(1e-300)
        row["common_scale"] = scale.tolist()
        row["Global_change"] = float((B - A).abs().sum() / B.abs().sum())
        row["Global_change_without_the_common_scale"] = float((B - A * scale).abs().sum() / B.abs().sum())
        del A, B, x, parts
        result["edits"].append(row)
        f = lambda n: "/".join(f"{100 * row['same'][n][b]:.0f}" for b in ("same", "1e-05", "0.01", "0.03"))
        c = lambda n: f"{100 * row['cause'][n]['median']:.2f} ({100 * row['cause'][n]['0.01']:.0f})"
        print(f"{scene} {label:22s} links kept {row['links_kept']:.2f} made again {row['renewed']:.3f} | same bits/1e-5/1 %/3 % of the patches: " + " ".join(f"{n} {f(n)}" for n in row["same"])
              + " | change of I, median % (patches within 1 %): " + " ".join(f"{n} {c(n)}" for n in row["cause"]) + f" | E changes by {100 * row['Global_change']:.2f} %, beside a common factor {100 * row['Global_change_without_the_common_scale']:.2f} %", flush=True)
    finish(out, result)
