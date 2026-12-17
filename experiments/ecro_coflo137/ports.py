"""WL125B incident moments and WL126D outgoing radiance on the D01 carrier."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for folder in ("ecro_int132", "ecro_dft126d"):
    sys.path.insert(0, str(HERE.parent / folder))

import optical_132 as O
import learn126d as L

DEVICE = O.DEV
NB = 64
K = 441
DT = torch.float64


def tensor(x, dtype=DT):
    return torch.as_tensor(x, device=DEVICE, dtype=dtype)


class Carrier:
    def __init__(self, backend):
        self.backend = backend
        self.room = O.RoomIndex(backend, backend.chart(O.CORE.SCALAR, grid=2))
        self.n = backend.N
        self.area = self.room.area
        self.rho = self.room.rho[self.room.rect]

    def coordinates(self, pid, position, direction):
        """Direction points away from the endpoint, including at an incident port."""
        r = self.room
        u, v = r.chart.uv(pid, position)
        z = (direction * r.PN[pid]).sum(1)
        phi = (torch.atan2((direction * r.PB[pid]).sum(1),
                          (direction * r.PT[pid]).sum(1)) / (2 * np.pi) + .5).clamp(0, 1 - 1e-9)
        iz = (z.clamp(0, 1 - 1e-9) * 4).long()
        ip = (phi * 16).long()
        return iz * 16 + ip, torch.stack((u, v, z, phi), 1)

    def zeros(self):
        return torch.zeros((self.n * NB * K, 3), dtype=DT, device=DEVICE)

    def deposit(self, state, pid, position, direction, weighted_irradiance):
        """Deposit patch-area-normalized flux. Only the producer owns cos and PDF factors."""
        if not len(pid):
            return
        bn, p = self.coordinates(pid, position, direction)
        cs = torch.stack((p[:, 0], p[:, 1], 4 * p[:, 2] - bn // 16, 16 * p[:, 3] - bn % 16), 1)
        index, weights = L.W.SB.features(cs)
        address = (pid * NB + bn)[:, None] * K + index
        state.index_add_(0, address.flatten(), (weights[..., None] * weighted_irradiance[:, None]).reshape(-1, 3))

    def sample(self, state, pid, position, direction, chunk=32768):
        result = torch.empty((len(pid), 3), dtype=DT, device=DEVICE)
        for start in range(0, len(pid), chunk):
            s = slice(start, start + chunk)
            bn, q = self.coordinates(pid[s], position[s], direction[s])
            idx, w = L.local_stencil(q, bn, L.LOCAL441)
            address = (pid[s] * NB + bn)[:, None] * K + idx
            result[s] = (state[address].to(DT) * w[..., None]).sum(1)
        return result

    def surface(self, pid, u, v):
        return self.origin[pid] + u[:, None] * self.axis_u[pid] + v[:, None] * self.axis_v[pid]

    def bind_surface(self):
        layout = self.backend.L
        self.origin = tensor(layout.PO[:self.n])
        self.axis_u = tensor(layout.PE1[:self.n])
        self.axis_v = tensor(layout.PE2[:self.n])
        return self


def sender():
    """One shared, unit-reflectance FF operator for D01's congruent Lambert patches."""
    def nodes(n):
        a, b = np.meshgrid(np.linspace(-.125, .125, n), np.linspace(-.125, .125, n), indexing="ij")
        k = n * n
        w = np.ones(n)
        w[[0, -1]] = .5
        w /= w.sum()
        xyz = lambda a: np.broadcast_to(np.array(a), (k, 3))
        return dict(pos=np.stack((a.ravel(), b.ravel(), np.zeros(k)), 1),
                    t=xyz([1., 0., 0.]), b=xyz([0., 1., 0.]), n=xyz([0., 0., 1.]),
                    nrm=xyz([0., 0., 1.]), pid=np.zeros(k, int), mass=np.log(np.outer(w, w).ravel()))
    return L.Sender(dict(src_f=nodes(7), out_f=nodes(3)), "FF").to(DEVICE)


def ordered_inputs(state):
    return state.reshape(-1, NB, 49, 9, 3).permute(0, 2, 1, 3, 4).reshape(-1, 49, NB * 9, 3)


class FrozenResponse:
    def __init__(self, carrier, model):
        self.carrier = carrier
        with torch.no_grad():
            self.spatial, self.angular = model.kernels()

    @torch.no_grad()
    def __call__(self, incident, chunk=32):
        n = self.carrier.n
        out = torch.empty((n, NB, 9, 49, 3), dtype=torch.float32, device=DEVICE)
        for start in range(0, n, chunk):
            s = slice(start, min(start + chunk, n))
            x = ordered_inputs(incident.reshape(n, -1, 3)[s]).float()
            y = torch.einsum("oir,bijc->borjc", self.spatial, x)
            b = torch.einsum("borjc,jkrc->bokc", y, self.angular)
            out[s] = b.reshape(-1, 9, NB, 49, 3).permute(0, 2, 1, 3, 4) * self.carrier.rho[s, None, None, None].float()
        return out.reshape(-1, 3)


class LambertMomentControl:
    """Physical diffuse action on positively reconstructed moments, with the same output hats."""

    def __init__(self, carrier):
        self.carrier = carrier
        nodes = torch.linspace(0, 1, 7, dtype=DT, device=DEVICE)
        hat = (1 - 2 * (nodes[:, None] - nodes[::3][None]).abs()).clamp_min(0)
        self.project = torch.kron(hat, hat)
        self.mass = tensor([1, 2, 1, 2, 4, 2, 1, 2, 1]) / 16

    def irradiance(self, incident):
        c = self.carrier
        moment = incident.reshape(c.n, NB, 49, 9, 3).sum((1, 3))
        return torch.einsum("nsc,st->ntc", moment, self.project) / self.mass[None, :, None]

    def __call__(self, incident):
        c = self.carrier
        radiance = self.irradiance(incident) * c.rho[:, None, :] / np.pi
        return radiance[:, None, :, None].expand(-1, NB, -1, 49, -1).float().reshape(-1, 3)


def angular_mean_flux(state, carrier):
    """Analytical cosine integral of the positive output hats on a planar rectangle."""
    q = np.linspace(0, 1, 7)
    mapped = q[q >= .5]
    gram = []
    xg, wg = np.polynomial.legendre.leggauss(2)
    for ring in range(4):
        knots = mapped if ring == 0 else q
        mass = np.zeros(7)
        for lo, hi in zip(knots[:-1], knots[1:]):
            p = (hi + lo + (hi - lo) * xg) / 2
            z = (p - .5) / 2 if ring == 0 else (p + ring) / 4
            jac = .5 if ring == 0 else .25
            hats = np.maximum(1 - abs(p[:, None] - q[None]) * 6, 0)
            mass += np.einsum("q,qa->a", wg * z * jac * (hi - lo) / 2, hats)
        gram.append(mass)
    az = np.ones(7) / 6
    az[[0, -1]] *= .5
    moment = np.outer(np.repeat(gram, 16, axis=0).ravel(), az).reshape(NB, 49) * (2 * np.pi / 16)
    s = tensor(np.outer([.25, .5, .25], [.25, .5, .25]).ravel())
    return torch.einsum("nbsac,ba,s,n->c", state.reshape(carrier.n, NB, 9, 49, 3).double(),
                        tensor(moment), s, carrier.area)
