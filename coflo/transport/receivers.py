"""Exterior flight to the room and camera-independent flux maps.

Receiver maps preserve the WL130 family, order and boundary histogram layouts.
They carry flux per bin. Irradiance divides by the receiver bin area.
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..geometry.optical_room import FACE_SIZE, external_hit
from ..geometry.ports import NB

DT = torch.float64
HB_R = 0.03125 / 4
FACE_NB = tuple((int(round(su / HB_R)), int(round(sv / HB_R))) for su, sv in FACE_SIZE)
FACE_OFF = tuple(int(x) for x in np.cumsum([0] + [nu * nv for nu, nv in FACE_NB])[:-1])
NBIN = sum(nu * nv for nu, nv in FACE_NB)
NFAM = 4
NORD = 9
F3 = 4
NC3 = sum((nu // F3) * (nv // F3) for nu, nv in FACE_NB)


def bin_index(face, u, v):
    idx = torch.full_like(face, -1)
    for fc in range(5):
        nu, nv = FACE_NB[fc]
        m = face == fc
        iu = torch.floor(u / HB_R).long(); iv = torch.floor(v / HB_R).long()
        ok = m & (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
        idx = torch.where(ok, FACE_OFF[fc] + iv * nu + iu, idx)
    return idx


def coarse_lut(device):
    lut = torch.empty(NBIN, dtype=torch.long, device=device)
    off = 0
    for fc in range(5):
        nu, nv = FACE_NB[fc]
        iv, iu = torch.meshgrid(torch.arange(nv, device=device), torch.arange(nu, device=device), indexing='ij')
        lut[FACE_OFF[fc]:FACE_OFF[fc] + nu * nv] = (off + (iv // F3) * (nu // F3) + iu // F3).reshape(-1)
        off += (nu // F3) * (nv // F3)
    return lut, off


@dataclass
class ReceiverMaps:
    """Flux by path family, coarse receiver order and exterior port order."""

    families: torch.Tensor
    orders: torch.Tensor
    boundary: torch.Tensor

    @classmethod
    def empty(cls, scene, halves):
        z = lambda *shape: torch.zeros(*shape, dtype=DT, device=scene.device)
        return cls(z(halves, NFAM + 1, NBIN, 3),
                   z(halves, NORD, NC3, 3),
                   z(halves, NORD, scene.ports.NP * NB, 3))

    def accumulate(self, scene, half, lut, batch):
        atoms = batch.atoms
        if atoms.position.shape[0] == 0:
            return
        order = min(batch.order, NORD - 1)
        family = min(batch.order, NFAM - 1)
        p, w, flux = atoms.position, atoms.direction, atoms.flux
        pid, bn, _, _ = scene.ports.coords(p, atoms.face, w, +1)
        self.boundary[half, order].index_add_(0, pid * NB + bn, flux)
        ow, ww = scene.rigid.to_world_p(p), scene.rigid.to_world_d(w)
        face, u, v, _ = external_hit(ow, ww, scene.centres, scene.radius)
        idx = bin_index(face, u, v)
        hit = idx >= 0
        self.families[half, family].index_add_(0, idx[hit], flux[hit])
        if batch.internal_tir is not None:
            tir = hit & batch.internal_tir
            self.families[half, NFAM].index_add_(0, idx[tir], flux[tir])
        self.orders[half, order].index_add_(0, lut[idx[hit]], flux[hit])

    def float32_irradiance(self):
        """WL130B map handoff: round flux first, then convert irradiance to float32."""
        m = self.families.float().cpu().double()
        return (m[:, :NFAM].sum(1) / HB_R ** 2).float(), (m[:, 0] / HB_R ** 2).float()
