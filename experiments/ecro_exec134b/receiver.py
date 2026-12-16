"""Replaceable exterior-query interface with device-side receiver addressing."""

import torch

from runtime import O


class ReceiverAddress:
    def __init__(self, scene, query=None):
        self.flight = query if query is not None else O.K.S.G.room_hit
        self.metadata = torch.tensor([(nu, nv, off) for (nu, nv), off in zip(O.K.S.FACE_NB, O.K.S.FACE_OFF)],
                                     dtype=torch.long, device=scene.pl.dom.sigma_a.device)
        self.bin_size = O.K.S.HB_R
        self.emitters = {tuple(lt["pos"]): O.K.O.t3(lt["pos"]) for lt in scene.lights}

    def address(self, face, u, v):
        count = len(self.metadata)
        valid = (face >= 0) & (face < count)
        width, height, start = self.metadata[face.clamp(0, count - 1)].unbind(1)
        iu = torch.floor(u / self.bin_size).long()
        iv = torch.floor(v / self.bin_size).long()
        covered = valid & (iu >= 0) & (iu < width) & (iv >= 0) & (iv < height)
        return torch.where(covered, start + iv * width + iu, -1)

    def query(self, origin, direction, emitter):
        centre = tuple(emitter["pos"])
        if centre not in self.emitters:
            self.emitters[centre] = O.K.O.t3(centre)
        face, u, v, t = self.flight(origin, direction, self.emitters[centre])
        return face, u, v, t, self.address(face, u, v)

    @property
    def bytes(self):
        return self.metadata.numel() * self.metadata.element_size() + sum(
            t.numel() * t.element_size() for t in self.emitters.values())
