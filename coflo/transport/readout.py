"""Camera readout of outgoing functional states: the assembled (conforming) lumped reconstruction (WL139D fix D).

Each address (patch, direction bin) carries its own hat lattice, so the nodes on the edges of an address are one-sided
hats. The plain lumped evaluator (FunctionalField.radiance) divides an edge moment by the one-sided node volume. That
is biased by the first derivative (about -h f'/3 on each side) and independent of the neighbour, so the read
radiance steps at every patch and bin edge (WL139D: 2 % patch steps for a smooth analytic field).

The assembled readout treats the nodes that lie on a shared edge (same surface point and same local direction on both
sides) as one degree of freedom, as a conforming finite-element space does. Their moments are summed and spread back in
proportion to the node measures, so the lumped evaluator returns (m_a + m_b) / (V_a + V_b) on both sides. The two
one-sided hats form a full hat: second-order accurate, continuous by construction, total flux conserved, no matrix
inverse, and no change to interior nodes (the reconstruction keeps the lattice's own resolution).

Shared edges come from the carrier's parameterisation alone:
- spatial: neighbouring patches of one face grid (u wraps on a sphere face). Never across faces, so creases between
  faces stay discontinuous. Grid edges that collapse to a point (the sphere's poles) are left as they are: there the
  local frame rotates with the azimuth and the angular nodes of neighbouring patches do not correspond. The patches
  of a mesh surface (coflo.geometry.mesh) are left as they are spatially: their neighbours are not a grid;
- angular: neighbouring direction bins of one address (sectors wrap in phi; ring edges are weighted by the rings'
  projected solid angles). The surface normal (where every sector meets) and the horizon are left as they are.
Frames are a function of the surface point on these faces, so a shared edge has the same local direction on both
sides.

Only camera readout uses this. Transport operators keep consuming the moments themselves.
"""

import torch


def assemble_values(values, carrier, sizes, patches=None, chunk=256):
    """In place on the moments of an outgoing state: values [n_patches * NB * per, 3] for all carrier patches, or for
    the given patches (sorted, whole faces; faces only partly present are left as they are). Returns values."""
    ns0, ns1, na0, na1 = sizes
    NB, NA = carrier.NB, na0 * na1
    n_rows = carrier.NP if patches is None else len(patches)
    v = values.view(n_rows, NB, ns0, ns1, NA, 3)
    if patches is None:
        first = {f: carrier.face_base[f] for f in range(len(carrier._faces))}
    else:
        index = {int(p): k for k, p in enumerate(patches.tolist())}
        first = {}
        for f in range(len(carrier._faces)):
            b0, b1 = carrier.face_base[f], carrier.face_base[f + 1]
            k0 = index.get(b0)
            if k0 is not None and all(index.get(p) == k0 + p - b0 for p in range(b0, b1)):
                first[f] = k0
    for f, k0 in first.items():
        _i, kind, _o, _eu, _ev, nu, nv = carrier._faces[f]
        if kind == "mesh":              # the patches of a mesh chart are not a grid: no shared edges are known
            continue
        face = v[k0:k0 + nu * nv].view(nv, nu, NB, ns0, ns1, NA, 3)   # equal patch areas within a face
        if nu > 1:
            left, right = face[:, :, :, ns0 - 1], face[:, :, :, 0]
            ia = torch.arange(nu if kind == "sphere" else nu - 1, device=values.device)
            ib = (ia + 1) % nu
            s = (left[:, ia] + right[:, ib]) * 0.5
            left[:, ia] = s
            right[:, ib] = s
            del s
        if nv > 1:
            top, bottom = face[:, :, :, :, ns1 - 1], face[:, :, :, :, 0]
            s = (top[:-1] + bottom[1:]) * 0.5
            top[:-1] = s
            bottom[1:] = s
            del s
    a = values.view(n_rows, carrier.nz, carrier.nphi, ns0 * ns1, na0, na1, 3)
    om = torch.tensor([2 * r + 1 for r in range(carrier.nz)], dtype=values.dtype, device=values.device)
    w = (om[:-1] / (om[:-1] + om[1:])).view(1, -1, 1, 1, 1, 1)       # ring projected solid angles
    for p0 in range(0, n_rows, chunk):
        blk = a[p0:p0 + chunk]
        left, right = blk[..., na1 - 1, :], blk[..., 0, :]                # sectors wrap in phi
        s = (left + right.roll(-1, dims=2)) * 0.5
        left.copy_(s)
        right.copy_(s.roll(1, dims=2))
        del s
        if carrier.nz > 1:
            top, bottom = blk[:, :, :, :, na0 - 1], blk[:, :, :, :, 0]
            s = top[:, :-1] + bottom[:, 1:]
            top[:, :-1] = s * w
            bottom[:, 1:] = s * (1 - w)
            del s
    return values


def assembled(field):
    """The field with its moments replaced in place by the assembled readout moments (returns the same object)."""
    assemble_values(field.values, field.carrier, field.lattice.sizes)
    return field
