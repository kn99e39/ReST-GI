"""validity.py scene edits seed out.json: which factor of which patch has to be made again after an edit, and how that is found out best.

For random edits from the start pose, the learned incident Global state E with all factors new against E with some of them kept from the start pose, at the
present source:

1. by factor      Only one kind of factor kept on all patches (c, Q, P, a), and all but one kind.
2. by criterion   A share of the patches is made again, those with the largest value of a criterion:
     raw          distance of the token from the one of the making, over its length (coflo.transport.kept_factors)
     weighted     the same distance in the metric of what the factors make of a change of the token: M = mean over patches and outputs of J^T J, J the
                  derivative of a patch's coefficients of E by its token, estimated once at the start pose from random projections
     oracle       what the patch's own E is really off by when its factors P, a are kept
   each with all four factors kept, and with P and Q (one per patch, cheap) made anew everywhere and only c and a (one per direction bin) kept.
3. moved patches  The patches of the moved object: token change, what their E is off by if their factors are carried along, and how far the explicit operator's
                  row changes there in the patch's own frame, against the patches that stand still.

Deviations: of E over all patches, flux (difference of the patch fluxes) and L2 of the coefficients in the metric of the modes, relative; the largest single patch.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo149"))
from lib149 import *                                            # noqa: E402,F401,F403

import torch.nn.functional as Fn                                # noqa: E402

SHARES = (.02, .05, .1, .2, .4)
PROBES = 4


class Factors:
    """c, Q, P, a of the generator on all patches for given tokens and geometry; ``coefficients`` puts E's mode coefficients together from any mix of two sets."""

    def __init__(self, net, t, geo):
        P = geo.P
        chunks = torch.arange(P, device="cuda").split(256)
        self.t = t
        self.Q = Fn.softplus(net.head_Q(t)).view(P, 3, net.RHO, net.K)
        self.P = Fn.softplus(net.head_P(t)).view(P, 3, net.K, net.RHO)
        self.c = torch.cat([Fn.softplus(net.head_c(net._tb(t, geo, p))).view(len(p), geo.NB, 3, net.K, 5) for p in chunks])
        self.a = torch.cat([Fn.softplus(net.head_a(net._tb(t, geo, p))).view(len(p), geo.NB, 3, net.R_out, net.K) for p in chunks])


def pick(new, old, keep, name):
    """The factor ``name``: the old one on the patches ``keep`` ([NP] bool), the new one elsewhere."""
    a, b = getattr(new, name), getattr(old, name)
    return torch.where(keep.view(-1, *[1] * (a.dim() - 1)), b, a)


def coefficients(net, F, moments, zero):
    u = torch.einsum("pbckr,pbrc->pck", F["c"], moments)
    g = torch.einsum("pcrk,pck->cr", F["Q"], u)
    z = torch.einsum("pckr,cr->pck", F["P"], g)
    out = torch.einsum("pbcrk,pck->pbcr", F["a"], z) * torch.exp(net.log_scale)
    return out if zero is None else out * (~zero).view(-1, 1, 1, 1)


def deviation(x, ref, gram):
    """Flux and L2 deviation over the patches, and of the single patches (those with at least a thousandth of the mean flux)."""
    fx, fr = x.sum((1, 3)), ref.sum((1, 3))
    d = x - ref
    n2 = lambda v: torch.einsum("pbcr,rs,pbcs->p", v, gram, v).clamp_min(0)
    each, size = n2(d), n2(ref)
    lit = fr.sum(1) > 1e-3 * fr.sum(1).mean()
    own = (each / size.clamp_min(1e-300)).sqrt()
    return dict(flux=float((fx - fr).abs().sum() / fr.sum()), l2=float((each.sum() / size.sum()).sqrt()), q99=float(torch.quantile(own[lit], .99)), max=float(own[lit].max())), own * lit


def metric(net, t, geo, gram, g, zero, draws=6, seed=1):
    """M [token, token]: the mean of J^T J over the patches, J: derivative of a patch's coefficients of E by its token at the latent g, in the metric of the modes and
    relative to the patch's own coefficients. One random projection of the outputs a draw and patch."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    root = torch.linalg.cholesky(gram + 1e-9 * gram.diagonal().mean() * torch.eye(len(gram), device="cuda"))
    M = torch.zeros((t.shape[1], t.shape[1]), device="cuda")
    n = 0
    for p in torch.arange(geo.P, device="cuda").split(128):
        if zero is not None:
            p = p[~zero[p]]
        if not len(p):
            continue
        for _ in range(draws):
            with torch.enable_grad():
                x = t[p].detach().requires_grad_(True)
                full = t.detach().clone().index_put((p,), x)
                Pm = Fn.softplus(net.head_P(x)).view(len(p), 3, net.K, net.RHO)
                a = Fn.softplus(net.head_a(net._tb(full, geo, p))).view(len(p), geo.NB, 3, net.R_out, net.K)
                y = torch.einsum("pbcrk,pckq,cq->pbcr", a, Pm, g) @ root                              # L2 in the modes' metric
                size = y.detach().square().sum((1, 2, 3)).sqrt()
                v = torch.randn(y.shape, device="cuda", generator=gen)
                (G,) = torch.autograd.grad(((y * v).sum((1, 2, 3)) / size).sum(), x)
            M += G.T @ G
            n += len(p)
    return M / n


if __name__ == "__main__":
    scene, count, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    r = Room(scene)
    net, NP, car, sp = r.net, int(r.car.NP), r.car, r.split
    zero = r.zero
    modes = net.modes().detach()
    gram = modes @ modes.T
    geo0 = r.geometry()
    t0 = net.tokens(geo0)
    f0 = Factors(net, t0, geo0)
    NAMES = ("c", "Q", "P", "a")
    mom = lambda s: s.moments.view(NP, car.NB, 5, 3).float()
    m0 = mom(r.source())
    lat0 = torch.einsum("pcrk,pck->cr", f0.Q, torch.einsum("pbckr,pbrc->pck", f0.c, m0))
    M = metric(net, t0, geo0, gram, lat0, zero)
    size_raw, size_w = torch.linalg.vector_norm(t0, dim=1), None
    start, before = r.b.config(), r.poses()
    probes = []
    rng = np.random.default_rng([seed, 5])
    while len(probes) < PROBES:
        trial = {k: dict(v, pos=list(v["pos"])) for k, v in start.items()}
        for name in (n for n in start if n.startswith("light")):
            trial[name]["pos"] = [p + float(d) for p, d in zip(start[name]["pos"], rng.uniform(-.6, .6, 3) * (1, 1, .5))]
        if r.b.validate(trial)[0]:
            r.stand(trial)
            probes.append(r.source())
    r.stand(start)
    unread = r.chain.unread if r.chain.on else torch.zeros(NP, dtype=torch.bool, device="cuda")

    def look(field):
        """[NP, 49 + 64, 3] marginals of an incident state over direction and over place."""
        n = INCIDENT[0] ** 2
        got = torch.zeros((NP, n + car.NB, 3), dtype=torch.float32, device="cuda")
        if len(sp.flat_patches):
            got[sp.flat_patches, :n] = field.flat
        if field.full is not None:
            v = field.full.values.view(len(sp.full_patches), car.NB, n, -1, 3)
            for first in range(0, len(v), 64):
                at, part = sp.full_patches[first:first + 64], v[first:first + 64].sum(3)
                got[at, :n], got[at, n:] = part.sum(1), part.sum(2)
        return got

    x0 = [look(r.explicit(p)) for p in probes]
    result = dict(scene=scene, seed=seed, patches=NP, rows=[])
    for label, name, amount, config in drawn(r, count, seed, start=start, lights=False):
        r.stand(start)
        r.stand(config)
        geo1 = r.geometry()
        t1 = net.tokens(geo1)
        f1 = Factors(net, t1, geo1)
        m1 = mom(r.source())
        moved = r.moved(before)
        everything, nothing = torch.ones(NP, dtype=torch.bool, device="cuda"), torch.zeros(NP, dtype=torch.bool, device="cuda")
        mix = lambda keep: coefficients(net, {n: pick(f1, f0, keep[n], n) for n in NAMES}, m1, zero)
        E1 = mix({n: nothing for n in NAMES})
        row = dict(label=label, object=name, amount=amount, moved=float(moved.float().mean()), by_factor={}, by_criterion={})
        for n in NAMES:
            row["by_factor"][f"only {n} kept"] = deviation(mix({k: everything if k == n else nothing for k in NAMES}), E1, gram)[0]
        row["by_factor"]["all kept"] = deviation(mix({k: everything for k in NAMES}), E1, gram)[0]
        row["by_factor"]["c, a kept"] = deviation(mix({k: everything if k in "ca" else nothing for k in NAMES}), E1, gram)[0]
        d = t1 - t0
        raw = torch.linalg.vector_norm(d, dim=1) / size_raw
        weighted = torch.einsum("pi,ij,pj->p", d, M, d).clamp_min(0).sqrt()
        # what the patch's own E is really off by, with the latent of all new factors
        _, true_all = deviation(mix({k: everything if k in "Pa" else nothing for k in NAMES}), E1, gram)
        _, true_a = deviation(mix({k: everything if k == "a" else nothing for k in NAMES}), E1, gram)
        stands = ~moved & (E1.sum((1, 2, 3)) > 0)
        rank = lambda v: torch.argsort(torch.argsort(v)).double()
        corr = lambda a, b, on: float(torch.corrcoef(torch.stack((rank(a[on]), rank(b[on]))))[0, 1])
        row["agreement"] = {k: dict(standing=corr(v, true_all, stands), standing_a=corr(v, true_a, stands)) for k, v in dict(raw=raw, weighted=weighted).items()}
        for crit, v in dict(raw=raw, weighted=weighted, oracle=true_all).items():
            v = torch.where(moved, torch.full_like(v, float("inf")), v)                                # moved patches first, as in the shipped rule
            order = torch.argsort(v, descending=True)
            for share in SHARES:
                keep = everything.clone()
                keep[order[:max(int(round(share * NP)), int(moved.sum()))]] = False
                for kind, kept in (("all four", NAMES), ("c, a", "ca")):
                    row["by_criterion"][f"{crit} | {kind} | {share}"] = dict(deviation(mix({k: keep if k in kept else nothing for k in NAMES}), E1, gram)[0], renewed=float((~keep).float().mean()))
        # the shipped rule at its tolerance
        keep = ~moved & (raw <= .1)
        for kind, kept in (("all four", NAMES), ("c, a", "ca")):
            row["by_criterion"][f"shipped | {kind}"] = dict(deviation(mix({k: keep if k in kept else nothing for k in NAMES}), E1, gram)[0], renewed=float((~keep).float().mean()))
        # moved patches: carried along
        own = moved & (E1.sum((1, 2, 3)) > 0)
        med = lambda v, on: float(v[on].double().median()) if bool(on.any()) else None
        dx, sx = torch.zeros(NP, dtype=torch.float64, device="cuda"), torch.zeros(NP, dtype=torch.float64, device="cuda")
        for k, p in enumerate(probes):
            e = look(r.explicit(p))
            dx += (e - x0[k]).view(NP, -1).square().sum(1).double()
            sx += e.view(NP, -1).square().sum(1).double()
        physics = (dx / sx.clamp_min(1e-300)).sqrt()
        on = own & (sx > 0)
        row["moved_patches"] = dict(count=int(own.sum()), token=med(raw, own), weighted=med(weighted, own), kept_off=med(true_all, own), physics=med(physics, on),
                                    kept_all=deviation(mix({k: moved if k in "Pa" else nothing for k in NAMES}), E1, gram)[0])
        row["standing_patches"] = dict(token=med(raw, stands), weighted=med(weighted, stands), kept_off=med(true_all, stands), physics=med(physics, stands & (sx > 0) & ~unread))
        result["rows"].append(row)
        q = row["by_criterion"]
        s = lambda k: f"{100 * q[k]['flux']:.3f}/{100 * q[k]['l2']:.2f}/{100 * q[k]['max']:.0f}"
        three = lambda kind: " ".join("-" if row[kind][k] is None else f"{k} {row[kind][k]:.4f}" for k in ("token", "kept_off", "physics"))
        print(f"{scene} {label:20s} by factor (flux %): " + " ".join(f"{k} {100 * v['flux']:.2f}" for k, v in row["by_factor"].items())
              + f" | shipped renewed {q['shipped | all four']['renewed']:.3f}: all four {s('shipped | all four')} c, a {s('shipped | c, a')}"
              + " | at 10 %: " + " ".join(f"{c} {s(f'{c} | all four | 0.1')} ; c,a {s(f'{c} | c, a | 0.1')}" for c in ("raw", "weighted", "oracle"))
              + f" | agreement raw {row['agreement']['raw']['standing']:.2f} weighted {row['agreement']['weighted']['standing']:.2f}"
              + f" | moved: {three('moved_patches')}; standing: {three('standing_patches')}", flush=True)
    finish(out, result)
