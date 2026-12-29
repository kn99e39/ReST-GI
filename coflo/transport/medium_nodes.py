"""Scattered medium response in the carrier's own coordinates: exit position nodes learned per entry position node.

In thin or finely shaped media light leaves close to where it enters, and which patch coordinates are "close" depends
on the chart of every patch. AtomScatterKernel sees positions in space only and has to learn all charts; here the
correspondence itself is the parameter set, fitted to physical walks of the asset (maximum likelihood of a categorical
model is the weighted frequency). The response factorises as

    M_scat(k, a -> l, b, u) = A(k) G(patch of k, a) P(l | k) Q(b | l) W(u | patch of l, b)

    k, l  position nodes (patch, hat node) of entry (7 x 7) and exit (5 x 5);  a, b  direction bins;  u  in-bin nodes

per colour channel. What it leaves out: the dependence of the exit position and direction on the entry direction, and
of the exit direction on the entry position, given the exit position. Applying it to a state is a matrix product, so
the response has no sampling noise. Rows follow the asset under rigid edits, as the carrier's patches do.
"""

from pathlib import Path

import torch

from ..physical.cuda_kernel import Program
from ..physical.interop import index_torch, release_device_memory, to_torch3
from .lobes import node_shares
from .medium import AtomMediumOperator, hat2
from .medium_factor import Scattered, _by_frequency, across

S_IN, S_OUT, ANG = 7, 5, 11
DT = torch.float64


class NodeScatterKernel(torch.nn.Module):
    def __init__(self, patches, nb):
        super().__init__()
        self.config = dict(patches=patches, nb=nb)
        K, L, z = patches * S_IN ** 2, patches * S_OUT ** 2, torch.zeros
        self.register_buffer("albedo", z(K, 3))
        self.register_buffer("direction", z(patches, nb, 3))
        self.register_buffer("row", z(K + 1, dtype=torch.long))         # P in compressed rows, values per channel
        self.register_buffer("column", z(0, dtype=torch.long))
        self.register_buffer("value", z(0, 3))
        self.register_buffer("exit_bin", z(L, nb, 3))
        self.register_buffer("exit_node", z(patches, nb, ANG ** 2, 3))

    def _load_from_state_dict(self, state, prefix, *a, **k):
        for name in ("column", "value"):
            setattr(self, name, state[prefix + name].clone())
        super()._load_from_state_dict(state, prefix, *a, **k)

    def positions(self, x):
        """Entry node totals [K, 3] -> exit node totals [L, 3]."""
        K, L = self.albedo.shape[0], self.exit_bin.shape[0]
        return torch.stack([torch.mv(torch.sparse_csr_tensor(self.row, self.column, self.value[:, c], (K, L)).to_sparse_coo().t(),
                                     x[:, c]) for c in range(3)], 1)


def _merge(key, value):
    """Sorted distinct keys and the sums of their values."""
    key, back = torch.unique(key, return_inverse=True)
    return key, torch.zeros(len(key), 3, device=value.device).index_add_(0, back, value)


def fit_nodes(walks, patches, nb, batches, *, prior=20., device="cuda", log=None):
    """walks(i) -> dict of coflo.training.medium_training.atom_walks with the entry (local patch, bin, coordinates) in
    ``entry``. prior: weight, in walks, of the patch's mean exit direction (exit nodes) and of a uniform in-bin
    distribution, for exits that few walks reach."""
    K, L = patches * S_IN ** 2, patches * S_OUT ** 2
    z = lambda *s: torch.zeros(s, device=device)
    seen, got, pseen, pgot = z(K), z(K, 3), z(patches, nb), z(patches, nb, 3)
    Q, W, total = z(L * nb, 3), z(patches * nb * ANG ** 2, 3), 0
    pair, P = torch.zeros(0, dtype=torch.long, device=device), z(0, 3)      # (entry, exit) node pairs that occurred: K x L is too many
    for i in range(batches):
        d = walks(i)
        (jp, jb, jq), r, T = d["entry"], d["rows"], d["target"]
        ki, kw = hat2(jq[:, :2], S_IN)
        ki, kw = ki + jp[:, None] * S_IN ** 2, kw.float()
        seen.index_add_(0, ki.reshape(-1), kw.reshape(-1))
        got.index_add_(0, ki.reshape(-1), (kw[..., None] * T[:, None]).reshape(-1, 3))
        cell = jp * nb + jb
        pseen.view(-1).index_add_(0, cell, torch.ones_like(cell, dtype=torch.float32))
        pgot.view(-1, 3).index_add_(0, cell, T)
        T, ki, kw = T[r], ki[r], kw[r]
        li, lw = hat2(d["q"][:, :2], S_OUT)
        li, lw = li + d["j"][:, None] * S_OUT ** 2, lw.float()
        for a in range(4):
            new = _merge((ki[:, a, None] * L + li).reshape(-1), ((kw[:, a, None] * lw)[..., None] * T[:, None]).reshape(-1, 3))
            pair, P = _merge(torch.cat([pair, new[0]]), torch.cat([P, new[1]]))
        Q.index_add_(0, (li * nb + d["bin"][:, None]).reshape(-1), (lw[..., None] * T[:, None]).reshape(-1, 3))
        ui, uw = hat2(d["q"][:, 2:], ANG)
        W.index_add_(0, ((d["j"] * nb + d["bin"])[:, None] * ANG ** 2 + ui).reshape(-1), (uw.float()[..., None] * T[:, None]).reshape(-1, 3))
        total += len(jp)
        if log is not None:
            log(dict(batch=i, walks=total))
        del d
    k = NodeScatterKernel(patches, nb).to(device)
    k.albedo = got / seen.clamp_min(1e-6)[:, None]
    mean = pgot.sum(1) / pseen.sum(1).clamp_min(1)[:, None]
    unit = mean.mean(0)                                                 # throughput of one mean walk
    k.direction = (pgot + prior * mean[:, None]) / (pseen + prior)[..., None] / mean.clamp_min(1e-12)[:, None]
    keep = P.sum(1) > 0
    pair, P = pair[keep], P[keep]
    row = pair // L
    k.row = torch.cat([torch.zeros(1, dtype=torch.long, device=device), torch.cumsum(torch.bincount(row, minlength=K), 0)])
    k.column, k.value = pair % L, P / z(K, 3).index_add_(0, row, P).clamp_min(1e-30)[row]
    del P
    Q = Q.view(L, nb, 3)
    patch_bins = Q.view(patches, -1, nb, 3).sum(1)
    patch_bins = patch_bins / patch_bins.sum(1, keepdim=True).clamp_min(1e-30)
    Q = Q + prior * unit * patch_bins.repeat_interleave(S_OUT ** 2, 0)
    k.exit_bin = Q / Q.sum(1, keepdim=True).clamp_min(1e-30)
    edge = torch.ones(ANG, device=device)
    edge[[0, -1]] = .5
    flat = (edge[:, None] * edge).reshape(-1) / (ANG - 1) ** 2
    W = W.view(patches, nb, -1, 3) + prior * unit * flat[:, None]
    k.exit_node = W / W.sum(2, keepdim=True)
    return k


class NodeMediumOperator(AtomMediumOperator):
    """M = M_scat (the node kernel, a matrix product) + M_ball (sampled atoms, as in AtomMediumOperator)."""

    @torch.no_grad()
    def __call__(self, incident, out, *, adapter, launches, packets, seed, terms=("scattered", "ballistic"), exits=None):
        view, rows, lattice = incident.rows(self.patches)
        o, rows_out, lattice_out = out.rows(self.patches)
        assert lattice.sizes[0] == S_IN and lattice_out.sizes == (S_OUT, S_OUT, ANG, ANG)
        car, NB, k, n = self.car, self.car.NB, self.kernel, len(self.patches)
        v = view.view(len(view), NB, S_IN ** 2, -1, 3)
        if "scattered" in terms:
            x = torch.zeros(n, S_IN ** 2, 3, device=car.device)
            for s in range(0, n, 32):
                m = v[rows[s:s + 32]].float().sum(3)            # [p, NB, node, 3]
                x[s:s + 32] = (m * k.direction[s:s + 32, :, None]).sum(1)
            y = k.positions(x.view(-1, 3) * k.albedo).view(n, S_OUT ** 2, 1, 3)
            o = o.view(len(o), NB, S_OUT ** 2, ANG ** 2, 3)
            q = (y * k.exit_bin.view(n, S_OUT ** 2, NB, 3)).permute(0, 2, 1, 3)
            for s in range(0, n, 32):
                o.index_add_(0, rows_out[s:s + 32], (q[s:s + 32, :, :, None] * k.exit_node[s:s + 32, :, None]).to(o.dtype))
        if "ballistic" in terms:
            local = incident.compact(self.patches)
            gen = torch.Generator(device=car.device).manual_seed(int(seed))
            for _ in range(launches):
                patch, bins, q, flux = local.draw(packets, gen)
                if len(patch) == 0:
                    break
                patch = self.patches[patch]
                point, _, w = car.rays(patch, bins, q)
                self._ballistic(adapter, patch, bins, q, flux, point, w, out, launches)
        release_device_memory()
        return out


class CompiledNodes:
    """The node kernel's response on split states: M_scat as products of matrices, from numbers to numbers, with nothing drawn at random (as CompiledMedium for media that its lattice holds).

    What the kernel asks of the light that arrives at a node of a patch is one number a colour, the flux weighted by the direction of arrival (``direction`` of that patch); what it sends from a node is one number
    a colour, spread over the directions by the exits of that node. Both weights are nearly the same everywhere, so a state holds few numbers at a node: the light's parts along the directions in which the
    weights of all patches differ most, coming in and going out. In between stands the matrix P of the positions.

    faint: the entries of P, the smallest first, that hold this share of a node's light are left out, and the rest makes up for them.

    Light that crosses the medium without a collision (``crossing``: how much of an even light) keeps its direction. A camera follows it itself (``continued``), and the state that it reads leaves it out. Among the
    surfaces it is a second matrix between the same nodes, from where rays enter to where they leave: it comes out where it does, but with the directions of what is scattered there. (To hold it by direction, as
    CompiledMedium does, takes 1.4 MB a patch in every state.) With less than ``through`` of it the medium is taken for one that nobody can look through."""

    interface = "state"

    def __init__(self, operator, adapter, *, directions=.02, most=(8, 24), faint=.01, through=2e-3, seed=1):
        k, car = operator.kernel, operator.car
        self.operator, self.car, self.spec, self.patches = operator, car, operator.spec, operator.patches
        crossing = self._crossing(adapter, seed)
        self.continued = ("ballistic",) if self.crossing > through else ()
        self.response_options = operator.response_options if self.continued else lambda **_: {}
        P, NB, dev = len(self.patches), car.NB, car.device
        # ------------------------------------------------ the numbers of the light that arrives: direction [P, NB, 3] = sum over r of tell [P, r, 3] V [NB, r]
        rows = k.direction.permute(0, 2, 1).reshape(-1, NB).to(DT)
        size, V = torch.linalg.eigh(rows.T @ rows)
        V = V[:, (size > directions ** 2 * size[-1])][:, -most[0]:].flip(1)
        self.tell = (rows @ V).view(P, 3, -1).transpose(1, 2).float().contiguous()                          # [P, numbers, 3]
        arriving = V.repeat_interleave(S_IN ** 2, 0)                                                        # every direction node of a bin counts alike
        # ------------------------------------------------ those of the light that leaves: exit_bin x exit_node, in the L2 norm of radiance
        m_out = node_shares(car.nz, car.nphi, ANG, dev)
        root = m_out.view(car.nz, 1, -1).expand(-1, car.nphi, -1).reshape(-1).sqrt()                        # [NB A^2]
        N, bins = NB * ANG ** 2, k.exit_bin.view(P, S_OUT ** 2, NB, 3)

        def sent(p, c):
            """[25 len(p), NB A^2]: what a unit of a node sends into the direction nodes, over the root of their measure."""
            return ((bins[p, :, :, c, None] * k.exit_node[p, :, :, c][:, None]).reshape(-1, N).to(DT) / root)
        some = torch.arange(P, device=dev).split(64)
        gram = torch.zeros((N, N), dtype=torch.float32, device=dev)
        for p in some:
            for c in range(3):
                x = sent(p, c).float()
                gram.addmm_(x.T, x)
        size, D = torch.linalg.eigh(gram)
        del gram
        keep = min(most[1], int((size > directions ** 2 * size[-1]).sum()))
        D, size = D[:, -keep:].flip(1).to(DT), size[-keep:].flip(0).to(DT)
        table, frequency, partner, tell = _by_frequency(D, torch.diag(size.clamp_min(0).sqrt()), m_out, car.nz, car.nphi, directions)
        self.form = Scattered(car.nz, car.nphi, arriving, table, frequency, partner, m_out)
        self.forms = (self.form,)
        self.spread = torch.cat([torch.stack([(sent(p, c) @ D) @ tell.T for c in range(3)], -1).float() for p in some]).view(P, S_OUT ** 2, -1, 3).transpose(1, 2).contiguous()       # [P, leaving, 25, 3]
        # what the few numbers send in all is what the node sends
        whole = (self.spread * self.form.flux().float().view(1, -1, 1, 1)).sum(1, keepdim=True)
        self.spread /= whole.clamp_min(.5)
        # ------------------------------------------------ the positions, by the node that light leaves from
        K, L, n = P * S_IN ** 2, P * S_OUT ** 2, k.row[1:] - k.row[:-1]
        row, weight = torch.repeat_interleave(torch.arange(K, device=dev), n), k.value.mean(1)
        order = torch.argsort(weight)
        order = order[torch.argsort(row[order], stable=True)]                                               # node after node, the faintest entries first
        run = torch.cumsum(weight[order].to(DT), 0)
        first = k.row[:-1][row[order]]
        behind = run - torch.where(first > 0, run[(first - 1).clamp_min(0)], torch.zeros_like(run))
        kept = order[behind > faint * torch.zeros(K, dtype=DT, device=dev).index_add_(0, row, weight.to(DT))[row[order]]]
        del order, run, first, behind
        a, l, v = row[kept], k.column[kept], k.value[kept]
        v = v / torch.zeros((K, 3), device=dev).index_add_(0, a, v).clamp_min(1e-30)[a] * k.albedo[a]       # (of a node's light as much leaves as before)
        self.scattered, self.straight = self._by_exit(a * L + l, v, K, L), self._by_exit(*crossing, K, L)
        self.entries = len(self.scattered[1]), len(self.straight[1])
        self.program = Program(Path(__file__).with_suffix(".cu"))

    @staticmethod
    def _by_exit(key, value, K, L):
        """Entries (entry node x L + exit node, value [.., 3]) in the order in which the kernel sums them up: (the first one of every exit node [L + 1], their entry nodes, their values [.., 4])."""
        a, l = key // L, key % L
        by = torch.argsort(l * K + a)
        first = torch.cat((torch.zeros(1, dtype=torch.long, device=key.device), torch.cumsum(torch.bincount(l, minlength=L), 0)))
        return first.to(torch.int32).contiguous(), a[by].to(torch.int32).contiguous(), torch.cat((value[by], torch.zeros((len(by), 1), device=key.device)), 1).float().contiguous()

    def _crossing(self, adapter, seed, rays=1024):
        """Light that comes to the other side without a collision, of an even illumination, ``rays`` from every patch: (entry node x exit nodes + exit node, the share [.., 3] of the entry node's light), and in
        ``crossing`` the share of all light, the mean of the colours."""
        car, dev, P = self.car, self.car.device, len(self.patches)
        gen, sigma = torch.Generator(device=dev).manual_seed(int(seed)), torch.as_tensor(self.operator.sigma, dtype=DT, device=dev)
        L, key, value, row = P * S_OUT ** 2, [], [], torch.full((car.NP,), -1, dtype=torch.long, device=dev)
        row[self.patches], seen, light, whole = torch.arange(P, device=dev), torch.zeros(P * S_IN ** 2, device=dev), 0., 0.
        for some in torch.arange(P, device=dev).split(max(1, (1 << 20) // rays)):
            at = some.repeat_interleave(rays)
            bins = torch.multinomial(car.bin_projected.float(), len(at), replacement=True, generator=gen)
            q = torch.rand((len(at), 4), dtype=DT, generator=gen, device=dev)
            point, _, w = car.rays(self.patches[at], bins, q)
            si, length = across(self, adapter, point, -w)
            node, share = hat2(q[:, :2], S_IN)
            node = node + at[:, None] * S_IN ** 2
            seen.index_add_(0, node.reshape(-1), share.float().reshape(-1))
            T = torch.exp(-sigma * length[:, None]).expand(-1, 3) * (length > 0)[:, None]
            area = car.patch_area[self.patches[at]].to(DT)
            light, whole = light + float((T.mean(1) * area).sum()), whole + float(area.sum())
            on = torch.nonzero(T.amax(1) > 1e-4)[:, 0]
            if len(on):
                patch, _, leaves, _ = car.address(torch.full_like(on, self.spec), to_torch3(si.p)[on], -w[on], index_torch(si.prim_index)[on] if car.specs[self.spec].kind == "mesh" else None)
                to, part = hat2(leaves[:, :2], S_OUT)
                to = to + row[patch][:, None] * S_OUT ** 2
                new = _merge((node[on][:, :, None] * L + to[:, None]).reshape(-1), ((share[on][:, :, None] * part[:, None])[..., None] * T[on][:, None, None]).reshape(-1, 3).float())
                key.append(new[0]), value.append(new[1])
        self.crossing = light / whole
        key, value = _merge(torch.cat(key), torch.cat(value)) if key else (torch.zeros(0, dtype=torch.long, device=dev), torch.zeros((0, 3), device=dev))
        return key, value / seen.clamp_min(1e-6)[key // L][:, None]

    def nbytes(self):
        return sum(x.numel() * x.element_size() for x in (self.tell, self.spread, *self.scattered, *self.straight))

    def respond(self, incident, out, *, terms=("scattered", "ballistic"), **_):
        """out += the response to incident, on two split states that hold this medium's numbers."""
        light, to = incident.of(self.form), out.of(self.form)                                               # [P, numbers, 49, 3], [P, leaving, 25, 3]
        x = torch.empty((len(light) * S_IN ** 2, 4), dtype=torch.float32, device=light.device)
        self.program.taken(len(x), light, self.tell, self.form.numbers, S_IN ** 2, x)
        y = torch.empty((len(light) * S_OUT ** 2, 4), dtype=torch.float32, device=light.device)
        parts = [m for m, term in ((self.scattered, "scattered"), (self.straight, "ballistic")) if term in terms]
        for k, (first, source, value) in enumerate(parts):
            self.program.moved(len(y), first, source, value, x, k, y)
        self.program.sent(to.numel() // 3, y, self.spread, self.form.leaving, S_OUT ** 2, to)
        return out
