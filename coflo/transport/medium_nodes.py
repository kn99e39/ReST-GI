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

import torch

from ..physical.interop import release_device_memory
from .medium import AtomMediumOperator, hat2

S_IN, S_OUT, ANG = 7, 5, 11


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
