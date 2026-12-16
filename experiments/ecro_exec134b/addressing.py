"""Current-query, descriptor-indexed boundary and receiver addressing.

The descriptor adapts the historical parameterizations. The same row-wise
evaluation consumes planar/collapsed and curved descriptors in one batch.
No query result, geometry hit, or deposit payload survives a sink call.
"""

import math

import torch

from runtime import O, digest


RECT_GRID, CONSTANT_PATCH, SPHERICAL_BAND, CURVED_CAP = range(4)


def vdot(x, y):
    return (x[:, 0] * y[:, 0] + x[:, 1] * y[:, 1]) + x[:, 2] * y[:, 2]


class BoundaryAddress:
    """Bind object-local parameterization and direction-bin metadata."""

    def __init__(self, ports):
        self.ports = ports
        self.rings = O.K.P.NZ
        self.azimuths = O.K.P.NPHI
        dev = ports.dom.sigma_a.device
        dt = ports.dom.sigma_a.dtype
        zero = torch.zeros(3, device=dev, dtype=dt)
        ints, data, tangents = [], [], []
        indexed_planes = getattr(ports.dom, "A", None)
        plane_row = 0
        for base, face, (solid, parameter, radius) in zip(ports.base, ports.faces, ports.dom.cons):
            # The historical cap/rim backend evaluates planar normals from A.
            if solid == "plane" and indexed_planes is not None:
                parameter = indexed_planes[plane_row]
                plane_row += 1
            u_count, v_count = face.nu, face.nv
            origin, edge_u, edge_v = zero, zero, zero
            inverse_u, inverse_v = 1.0, 1.0
            direction_sign, cap_range = 1.0, 1.0
            if face.kind in ("tri", "rect") and face.npatch == 1:
                kind = CONSTANT_PATCH
            elif face.kind == "rect":
                kind = RECT_GRID
                origin, edge_u, edge_v = (face.k[k] for k in ("O", "E1", "E2"))
                # Torch CUDA division by a CPU scalar uses reciprocal multiplication.
                inverse_u = 1.0 / float(edge_u @ edge_u)
                inverse_v = 1.0 / float(edge_v @ edge_v)
            elif face.kind == "sphere":
                kind = SPHERICAL_BAND
                radius = face.k["r"]
            elif face.kind == "cap":
                from lens_b import COS_TMAX

                kind = CURVED_CAP
                origin, direction_sign, cap_range = face.c, face.sgn, 1 - COS_TMAX
            else:
                raise ValueError(f"Unbound port parameterization: {face.kind} with {face.npatch} patches")
            ints.append((kind, base, u_count, v_count, solid == "ball"))
            inverse_radius = 1.0 / radius if solid == "ball" else 1.0
            data.append(torch.cat((origin, edge_u, edge_v, parameter,
                                   zero.new_tensor([inverse_u, inverse_v, inverse_radius, direction_sign, 1.0 / cap_range]))))
            index = torch.arange(face.npatch, device=dev)
            tangents.append(face.ref_tangent(zero.expand(face.npatch, -1), index))
        if len(ints) != len(ports.faces) or not ints:
            raise ValueError("The boundary descriptor requires a face-to-constraint correspondence.")
        self.metadata = torch.tensor(ints, device=dev, dtype=torch.long)
        self.parameters = torch.stack(data)
        self.tangent = torch.cat(tangents)
        self.identity = digest([self.metadata, self.parameters, self.tangent, [self.rings, self.azimuths]])
        self.bytes = sum(t.numel() * t.element_size() for t in (self.metadata, self.parameters, self.tangent))

    def frame(self, position, face):
        valid = (face >= 0) & (face < len(self.metadata))
        safe = face.clamp(0, len(self.metadata) - 1)
        ints, FP = self.metadata[safe], self.parameters[safe]
        kind, base, du, dv, ball = ints.unbind(1)
        origin, edge_u, edge_v, normal_param = FP[:, :3], FP[:, 3:6], FP[:, 6:9], FP[:, 9:12]
        inverse_u, inverse_v, inverse_radius, sign, inverse_cap_range = FP[:, 12:].unbind(1)

        q = position - origin
        radial = q * inverse_radius[:, None]
        curved_u = (torch.atan2(radial[:, 2], radial[:, 0]) + math.pi) / (2 * math.pi)
        y = radial[:, 1]
        cap_v = ((1 - (sign * y).clamp(-1, 1)) * inverse_cap_range).clamp(0, 1)
        band_v = (y.clamp(-1, 1) + 1) / 2
        u = torch.where(kind == RECT_GRID, vdot(q, edge_u) * inverse_u, curved_u)
        v = torch.where(kind == RECT_GRID, vdot(q, edge_v) * inverse_v,
                        torch.where(kind == CURVED_CAP, cap_v, band_v))
        u, v = u.clamp(0, 1 - 1e-12) * du, v.clamp(0, 1 - 1e-12) * dv
        iu, iv = u.floor().long(), v.floor().long()
        patch = torch.where(kind == CONSTANT_PATCH, base, base + iu + du * iv)
        t0 = self.tangent[patch.clamp(min=0, max=len(self.tangent) - 1)]
        normal = O.K.O.normalize(torch.where(ball[:, None] != 0, position - normal_param, normal_param))
        tangent = O.K.O.normalize(t0 - normal * O.K.O.dot(t0, normal)[:, None])
        bitangent = torch.cross(normal, tangent, dim=-1)
        return patch, tangent, bitangent, normal, valid, (u - iu, v - iv, kind != CONSTANT_PATCH)

    def address(self, position, face, direction, side):
        patch, tangent, bitangent, normal, valid, _ = self.frame(position, face)
        angular = self.angular(direction, tangent, bitangent, normal, side)
        return torch.where(valid, patch, -1), torch.where(valid, angular, -1)

    def angular(self, direction, tangent, bitangent, normal, side):
        z = (side * O.K.O.dot(direction, normal)).clamp(0, 1)
        x = O.K.O.dot(direction, tangent)
        y = side * O.K.O.dot(direction, bitangent)
        phi = (torch.atan2(y, x) + math.pi) / (2 * math.pi)
        ring = (z * self.rings).floor().clamp(0, self.rings - 1).long()
        sector = (phi * self.azimuths).floor().clamp(0, self.azimuths - 1).long()
        return ring * self.azimuths + sector
