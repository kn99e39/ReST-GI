"""parts.py scene edits seed out.json: what of a state build an edit leaves as it is, and what a recomposition of the changed part alone would come to.

Random single edits from the start pose (lib149.drawn). The state of the start pose is known in full; the one of the edited pose is computed in full as the control, with the same source
points, the same random numbers and the same place for every start point of the chains.

1. inputs      The share of the patches, entries and start points for which a step has the same inputs as before, to the last bit: what an exact selective update need not touch.
2. quantities  The relative change of every quantity on every patch (L2): shares of the patches within 1e-5, 0.1 %, 0.3 %, 1 % and 3 %, and of the light on them.
3. tolerance   For a tolerance t, patches whose outgoing light G changes by no more than t keep the old one: J' = C G' with G' so mixed, then R'. What share of the patches and entries
               still has to be worked on, and what J' and R' are off by. The change is taken from the control, so no rule could choose better at patch level: a bound for what tolerance can give.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib149b import *                                           # noqa: E402,F401,F403

BOUNDS = (1e-5, .001, .003, .01, .03)
TOLERANCES = (.001, .003, .01, .03, .1)

if __name__ == "__main__":
    scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    r = Room(scene)
    P = int(r.car.NP)
    unread = r.chain.unread if r.chain.on else torch.zeros(P, dtype=torch.bool, device="cuda")
    first = KeptFactors(r.gen, r.states)
    old, start, before = Build(r, first), r.b.config(), r.poses()
    result = dict(scene=scene, seed=seed, patches=P, lobed=len(r.split.lobed_patches), full=len(r.split.full_patches), entries=len(old.entries), edits=[])
    flux = lambda v, nodes: r.squares(v, nodes).sqrt()

    def off(name, a, b):
        """Relative L2 distance of two states over all patches, and of the worst patch that has at least a hundredth of the mean."""
        f = r.read_squares if name == "R" else lambda v: r.squares(v, NODES[name])
        d, n = f(a - b), f(b)
        lit = n > 1e-4 * n[n > 0].mean()
        return dict(all=float((d.sum() / n.sum()).sqrt()), worst=float((d[lit] / n[lit]).max().sqrt()))

    for label, name, amount, config in drawn(r, count, seed, start=start):
        r.stand(start)
        report = r.stand(config)
        k = object.__new__(KeptFactors)
        k.__dict__.update({n: v.clone() if torch.is_tensor(v) else v for n, v in first.__dict__.items()})
        new = Build(r, k, old.received)
        moved = r.moved(before)
        kept = inputs_kept(r, old, new)
        row = dict(label=label, object=name, amount=amount, moved=float(moved.float().mean()), renewed=k.renewed / P, links_kept=report["entries_kept"] / report["entries"],
                   inputs=dict(patches={n: float(v.float().mean()) for n, v in kept["patches"].items()}, entries=kept["entries"], chains=kept.get("chains")), change={}, tolerance={})
        for n in ("s", "q", "E1", "c", "E", "I", "G", "J", "R"):
            d = r.change(n, getattr(old, n), getattr(new, n))
            on = ~torch.isnan(d)
            if not bool(on.any()):
                continue
            size = r.read_squares(new.R) if n == "R" else r.squares(getattr(new, n), NODES[n])
            row["change"][n] = dict(patches=int(on.sum()), median=float(d[on].median()), within={str(b): float((d[on] <= b).float().mean()) for b in BOUNDS},
                                    light_within={str(b): float(size[on][d[on] <= b].sqrt().sum() / size[on].sqrt().sum()) for b in BOUNDS})
        if len(r.split.full_patches):                                                               # what a medium or glass takes in on its boundary
            for n in ("s", "I", "J"):
                d = torch.nan_to_num(r.change(n, getattr(old, n), getattr(new, n)))[r.split.full_patches]
                row.setdefault("boundary", {})[n] = {str(b): float((d > b).float().mean()) for b in BOUNDS}
        change = torch.nan_to_num(r.change("G", old.G, new.G))
        for t in TOLERANCES:
            keep = change <= t
            G = r.mix(old.G, new.G, keep, OUTGOING)
            J = r.C(r.field(G, OUTGOING), unread=r.chain.unread).values
            touched = ~kept["entry_same"] | ~keep[kept["sender"].clamp_max(P - 1)]                    # entries that are new, or whose sender has changed
            row["tolerance"][str(t)] = dict(patches=float((~keep).float().mean()), entries=float(touched.float().mean()), J=off("J", J, new.J), R=off("R", r.read_state(J), new.R))
        result["edits"].append(row)
        i, w = row["inputs"], lambda n, b: f"{100 * row['change'][n]['within'][b]:.0f}" if n in row["change"] else "-"
        print(f"{scene} {label:22s} same inputs, % of the patches: " + " ".join(f"{n} {100 * v:.0f}" for n, v in i["patches"].items()) + f" | entries changed {100 * i['entries']['changed']:.0f} %, sender changed {100 * i['entries']['changed_sender']:.0f} %"
              + ("" if i["chains"] is None else f" | start points same {100 * i['chains']['same']:.0f} % ({100 * i['chains']['same_to_1e4']:.0f} to 1e-4)") + " | patches within 1e-5 / 0.1 % / 1 %: "
              + " ".join(f"{n} {w(n, '1e-05')}/{w(n, '0.001')}/{w(n, '0.01')}" for n in ("s", "q", "E1", "c", "E", "I", "G", "J", "R")) + " | G kept within t: "
              + " ".join(f"{t}: patches {100 * v['patches']:.0f} entries {100 * v['entries']:.0f} J {100 * v['J']['all']:.3f} R {100 * v['R']['all']:.3f}" for t, v in row["tolerance"].items()), flush=True)
        del new, G, J
    finish(out, result)
