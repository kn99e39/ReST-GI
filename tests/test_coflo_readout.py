"""Assembled (conforming) lumped readout, coflo.transport.readout (WL139D fix D)."""
import numpy as np
import torch

from coflo.transport.readout import assemble_values

SIZES = (5, 5, 11, 11)


class _Carrier:
    """The parts of SurfaceCarrier the readout uses: face grids, direction bins."""

    def __init__(self, faces, nz=4, nphi=16):
        self._faces = [(0, kind, None, None, None, nu, nv) for kind, nu, nv in faces]
        self.face_base = [0]
        for _, nu, nv in faces:
            self.face_base.append(self.face_base[-1] + nu * nv)
        self.NP, self.nz, self.nphi, self.NB = self.face_base[-1], nz, nphi, nz * nphi


def _hat_moments(n, g, x=np.linspace(0, 1, 4001)):
    h = 1 / (n - 1)
    return np.array([np.trapz(g(x) * np.clip(1 - np.abs(x - i * h) / h, 0, None), x) for i in range(n)])


def _smooth_sphere_field(nu=12, nv=6, nz=4, nphi=16):
    fu = lambda U: 1 + 0.5 * np.sin(2 * np.pi * U) + 0.3 * np.cos(4 * np.pi * U)
    fv = lambda V: 1 + V + 0.6 * V * V
    fz = lambda Z: 0.5 + np.exp(-2 * Z)
    fp = lambda P: 1 + 0.4 * np.cos(2 * np.pi * P)
    Mu = np.stack([_hat_moments(5, lambda t, i=i: fu((i + t) / nu)) for i in range(nu)])
    Mv = np.stack([_hat_moments(5, lambda t, j=j: fv((j + t) / nv)) for j in range(nv)])
    # ring r spans z^2 in [r^2, (r+1)^2] / nz^2; the q-space density is f times the ring's projected solid angle
    Mz = np.stack([_hat_moments(11, lambda t, r=r: fz((r * r + t * (2 * r + 1)) / nz ** 2) * (2 * r + 1))
                   for r in range(nz)])
    Mp = np.stack([_hat_moments(11, lambda t, k=k: fp((k + t) / nphi)) for k in range(nphi)])
    m = np.einsum("ja,ib,rc,kd->jirkbacd", Mv, Mu, Mz, Mp).reshape(nv * nu, nz * nphi, *SIZES)
    T = lambda U, V, Z, P, Om: np.einsum("ja,ib,rc,kd->jirkbacd", fv(V), fu(U), fz(Z) * Om, fp(P))
    U = (np.arange(nu)[:, None] + np.arange(5) / 4) / nu
    V = (np.arange(nv)[:, None] + np.arange(5) / 4) / nv
    Z = (np.arange(nz)[:, None] ** 2 + np.arange(11) / 10 * (2 * np.arange(nz)[:, None] + 1)) / nz ** 2
    P = (np.arange(nphi)[:, None] + np.arange(11) / 10) / nphi
    truth = T(U, V, Z, P, (2 * np.arange(nz) + 1)[:, None])
    return torch.tensor(np.repeat(m.reshape(-1, 1), 3, 1)), truth


def _edge_errors(values, truth, nu=12, nv=6, nz=4, nphi=16):
    w5, w11 = np.array([.5, 1, 1, 1, .5]), np.ones(11)
    w11[0] = w11[-1] = .5
    vol = np.einsum("a,b,c,d->abcd", w5, w5, w11, w11)
    d = values[:, 0].numpy().reshape(nv, nu, nz, nphi, *SIZES) / vol
    c = np.median(d[..., 2, 2, 5, 5] / truth[..., 2, 2, 5, 5])
    r = d / (c * truth) - 1
    edge = np.zeros_like(r, bool)
    edge[..., 0, :, :, :] = edge[..., -1, :, :, :] = edge[..., :, 0, :, :] = edge[..., :, -1, :, :] = True
    edge[..., :, :, 0, :] = edge[..., :, :, -1, :] = edge[..., :, :, :, 0] = edge[..., :, :, :, -1] = True
    shared = edge.copy()
    shared[0, :, :, :, :, 0] = False                  # sphere poles (v edges of the first / last row)
    shared[-1, :, :, :, :, -1] = False
    shared[:, :, -1, :, :, :, -1, :] = False          # the surface normal (outer edge of the last ring)
    shared[:, :, 0, :, :, :, 0, :] = False            # the horizon
    return np.abs(r[shared]).max(), np.abs(r[~edge]).max()


def test_assembled_readout_is_second_order_at_shared_edges_and_conserves_flux():
    car = _Carrier([("sphere", 12, 6)])
    values, truth = _smooth_sphere_field()
    total = values.sum().item()
    edge_before, interior = _edge_errors(values, truth)
    assemble_values(values, car, SIZES)
    edge_after, interior_after = _edge_errors(values, truth)
    assert edge_before > 0.1                          # one-sided hats: first-order bias at every edge
    assert edge_after < 1.2 * interior                # assembled: the interior (second-order) error level
    assert interior_after == interior                 # interior nodes untouched
    assert abs(values.sum().item() / total - 1) < 1e-12


def test_assembly_is_idempotent_and_linear():
    car = _Carrier([("sphere", 4, 2), ("rect", 3, 2)], nz=2, nphi=4)
    g = torch.Generator().manual_seed(3)
    a = torch.rand(car.NP * car.NB * 3025, 3, generator=g, dtype=torch.float64)
    b = torch.rand(car.NP * car.NB * 3025, 3, generator=g, dtype=torch.float64)
    A, B, AB = assemble_values(a.clone(), car, SIZES), assemble_values(b.clone(), car, SIZES), \
        assemble_values((2 * a + b).clone(), car, SIZES)
    assert torch.allclose(assemble_values(A.clone(), car, SIZES), A)
    assert torch.allclose(AB, 2 * A + B)


def test_faces_are_not_joined_and_rect_faces_do_not_wrap():
    car = _Carrier([("rect", 2, 1), ("rect", 2, 1)], nz=1, nphi=1)
    v = torch.zeros(car.NP * car.NB * 3025, 3, dtype=torch.float64)
    x = v.view(car.NP, car.NB, 5, 5, 121, 3)
    x[0, :, 0, 2, 60] = 1.0                           # left edge of face 0, patch 0 (no left neighbour, no wrap)
    x[1, :, 4, 2, 60] = 1.0                           # right edge of face 0, patch 1: face 1 is not its neighbour
    assemble_values(v, car, SIZES)
    assert bool((x[0, :, 0, 2, 60] == 1).all()) and bool((x[1, :, 4, 2, 60] == 1).all())
    assert x[2:].abs().sum().item() == 0.0


def test_row_subset_equals_full_field_on_whole_faces():
    car = _Carrier([("rect", 3, 2), ("sphere", 4, 2)], nz=2, nphi=4)
    g = torch.Generator().manual_seed(5)
    full = torch.rand(car.NP * car.NB * 3025, 3, generator=g, dtype=torch.float64)
    patches = torch.arange(car.face_base[1], car.face_base[2])
    rows = full.view(car.NP, -1, 3)[patches].reshape(-1, 3).clone()
    assemble_values(full, car, SIZES)
    assemble_values(rows, car, SIZES, patches=patches)
    assert torch.allclose(rows, full.view(car.NP, -1, 3)[patches].reshape(-1, 3))


def test_surface_normal_is_one_direction_for_every_sector():
    car = _Carrier([("rect", 2, 1)], nz=2, nphi=4)
    g = torch.Generator().manual_seed(7)
    v = torch.rand(car.NP * car.NB * 3025, 3, generator=g, dtype=torch.float64)
    total = v.sum().item()
    assemble_values(v, car, SIZES)
    w = torch.ones(11, dtype=torch.float64)
    w[0] = w[-1] = .5
    at_normal = v.view(car.NP, 2, 4, 25, 11, 11, 3)[:, 1, :, :, 10] / w[:, None]       # [patch, sector, spatial, pp, 3]
    assert torch.allclose(at_normal, at_normal[:, :1, :, :1].expand_as(at_normal))
    assert abs(v.sum().item() / total - 1) < 1e-12


def _world_direction_field(nv):
    """A sphere carrier and the moments of a state whose radiance depends on the world direction alone."""
    import math
    from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
    from coflo.transport.field import FunctionalField
    eye = tuple(float(x) for x in torch.eye(4).reshape(-1))
    car = SurfaceCarrier([SurfaceSpec("s", "sphere", eye, math.pi / nv + 1e-6)], device="cpu")
    f = FunctionalField(car, 5, 11)
    per, cells = f.lattice.per, car.NP * car.NB
    q = f.lattice.node_coordinates(device="cpu")
    q[:, 1] = q[:, 1].clamp(1e-13, 1 - 1e-13)              # the frame at a pole is its limit along the meridian
    patch = torch.arange(car.NP).repeat_interleave(car.NB * per)
    bins = torch.arange(car.NB).repeat_interleave(per).repeat(car.NP)
    _, _, w = car.rays(patch, bins, q.repeat(cells, 1))
    d0, d1 = torch.tensor([.3, .8, -.52], dtype=torch.float64), torch.tensor([-.6, .1, .79], dtype=torch.float64)
    radiance = 1 + .5 * (w @ d0) + .3 * (w @ d1) ** 2
    measure = (car.patch_area[:, None] * car.bin_projected[None]).reshape(-1, 1).double()
    unit = (f._node_volume.double()[None] * measure)[..., None]                    # moments of unit radiance
    return car, (radiance.view(cells, per, 1) * unit).repeat(1, 1, 3), unit


def test_sphere_pole_edge_is_one_function_of_the_world_direction():
    for nv, tolerance in ((5, 1e-5), (6, 5e-4)):            # the turn between nodes is 4 and 3 1/3 lattice nodes
        car, true, unit = _world_direction_field(nv)
        v = true.clone().reshape(-1, 3)
        assemble_values(v, car, SIZES, poles=True)
        assert float((v.view_as(true) / true - 1).abs().max()) < tolerance         # a consistent state stays
        torch.manual_seed(1)
        noisy = (true * (1 + .3 * torch.rand_like(true))).reshape(-1, 3)
        apart = assemble_values(noisy.clone(), car, SIZES).view_as(true)           # the default leaves the poles
        total = noisy.sum().item()
        assemble_values(noisy, car, SIZES, poles=True)
        assert abs(noisy.sum().item() / total - 1) < 1e-12
        assert torch.allclose(assemble_values(noisy.clone(), car, SIZES, poles=True), noisy, rtol=0, atol=1e-12)
        rows = noisy.view(nv, 2 * nv, 64, 5, 5, 121, 3)
        assert torch.equal(rows[:, :, :, :, 1:4], apart.view_as(rows)[:, :, :, :, 1:4])   # only the pole edges change
        assert not torch.allclose(rows[0, :, :, :, 0], apart.view_as(rows)[0, :, :, :, 0])
        radiance = (noisy.view_as(true) / unit).view(nv, 2 * nv, 4, 16, 5, 5, 11, 11, 3)
        for row in (radiance[0, :, 3, :, :, 0, 10], radiance[-1, :, 3, :, :, 4, 10]):  # the normal, at both poles
            assert float((row.amax((0, 1, 2, 3)) - row.amin((0, 1, 2, 3))).max()) < 1e-9
