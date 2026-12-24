"""WL141 representation harness: a known smooth radiance field on a carrier, without transport or Monte Carlo noise.

A radiance field f(x, w) (object frame of the surface, so it is rigid-invariant) is projected onto the outgoing hat
lattice by deterministic quadrature and read back with the carrier's readouts. Everything goes through the public
carrier interface (rays / locate / address, patch_area, bin_projected) and through FunctionalField, so the same code
measures the primitive carrier and any mesh carrier.

  project(carrier, f, ...)            FunctionalField holding the moments of f
  interior_error(field, f, ...)       relative error at area x projected-solid-angle uniform samples (with positions)
  edge_jumps(field, f, ...)           jump of the read radiance across patch edges (truth jump removed)
"""

import math

import torch

from coflo.transport.field import FunctionalField
from coflo.transport.readout import assemble_values

DT = torch.float64
OUT = (5, 11)                      # outgoing lattice of canonical CoFLO: 5 x 5 spatial, 11 x 11 angular nodes


def smooth_field(x, w):
    """Smooth positive radiance with spatial, directional and joint variation. x, w in the surface's object frame,
    x scaled so the object has unit size. Returns [n, 3]."""
    e1 = torch.tensor([0.36, 0.80, 0.48], dtype=DT, device=x.device)
    e2 = torch.tensor([-0.60, 0.00, 0.80], dtype=DT, device=x.device)
    e3 = torch.tensor([0.64, -0.60, 0.48], dtype=DT, device=x.device)
    a = x @ e1
    base = 1.0 + 0.25 * torch.sin(2.2 * a + 0.4) + 0.15 * (x @ e2) + 0.20 * (w @ e3) + 0.10 * (x @ e3) * (w @ e2)   # >= 0.3
    return torch.stack((base, 1.0 + 0.5 * (base - 1.0), 0.8 + 0.3 * (w @ e1) ** 2), -1)


def smooth_field_b(x, w):
    """Second smooth positive radiance (other frequency, phase and axes than smooth_field; >= 0.5). Same contract."""
    e1 = torch.tensor([0.00, 0.60, -0.80], dtype=DT, device=x.device)
    e2 = torch.tensor([0.80, 0.36, 0.48], dtype=DT, device=x.device)
    e3 = torch.tensor([0.60, -0.48, -0.64], dtype=DT, device=x.device)
    base = (1.0 + 0.20 * torch.sin(3.1 * (x @ e1) + 1.0) + 0.12 * torch.cos(1.9 * (x @ e2)) * (w @ e3)
            + 0.15 * ((w @ e1) ** 2 - 1 / 3) + 0.10 * (x @ e3))
    return torch.stack((base, 1.0 + 0.6 * (base - 1.0), 0.9 + 0.2 * (w @ e2) * (x @ e1)), -1)


class Frame:
    """World <-> object-frame evaluation of the field for one carrier surface (the field moves with the surface).

    The object frame is the frame of the surface's own data at its real size: for a mesh, its vertices under the
    stretch of the pose (no rotation, no translation), whatever frame the carrier keeps its partition in; for an
    analytic primitive, the unit shape (its size is in ``scale``)."""

    def __init__(self, carrier, surface, scale):
        self.car, self.s, self.scale = carrier, surface, scale

    def _matrix(self):
        m, _ = self.car._matrices[self.s]
        if self.s in getattr(self.car, "_charts", {}):      # mesh: world = rigid part of the pose applied to stretch * vertex
            from coflo.geometry.surfaces import _stretch
            m = m @ torch.linalg.inv(_stretch(m).to(m.device))
        return m

    def __call__(self, f, p, w):
        x, d = self.local(p, w)
        return f(x / self.scale, d)

    def local(self, p, w=None):
        """World points (and directions) in the object frame (unscaled)."""
        inv = torch.linalg.inv(self._matrix())
        x = p @ inv[:3, :3].T + inv[:3, 3]
        if w is None:
            return x
        d = w @ inv[:3, :3].T
        return x, d / torch.linalg.norm(d, dim=-1, keepdim=True)

    def world(self, x, w=None):
        m = self._matrix()
        p = x @ m[:3, :3].T + m[:3, 3]
        if w is None:
            return p
        d = w @ m[:3, :3].T
        return p, d / torch.linalg.norm(d, dim=-1, keepdim=True)


def density(carrier, patch, q):
    """Area density of the chart relative to uniform (1 for charts that are uniform in area)."""
    fn = getattr(carrier, "chart_density", None)
    return torch.ones(len(patch), dtype=DT, device=patch.device) if fn is None else fn(patch, q)


def uniform_q(carrier, patch, q):
    """Chart coordinates of area-uniform unit-square draws (identity for charts that are uniform in area)."""
    fn = getattr(carrier, "uniform_q", None)
    return q if fn is None else fn(patch, q)


def project(carrier, frame, f, patches=None, grid=(8, 8, 20, 20), chunk=2, dtype=DT, check=True):
    """Moments of f on the outgoing lattice by midpoint quadrature in the chart coordinates of every address.

    The grid has two points per lattice interval on every axis (the midpoint rule is then exact for the hats times a
    linear function). Surface points and frames are computed once per spatial grid point; directions follow the
    carrier's bin convention (checked against carrier.rays on a subset)."""
    field = FunctionalField(carrier, *OUT, dtype=dtype)
    dev = carrier.device
    patches = torch.arange(carrier.NP, device=dev) if patches is None else patches
    ns, na = grid[0] * grid[1], grid[2] * grid[3]
    ax = [(torch.arange(n, dtype=DT, device=dev) + .5) / n for n in grid]
    qs = torch.stack(torch.meshgrid(ax[0], ax[1], indexing="ij"), -1).reshape(-1, 2)            # [ns, 2]
    qa = torch.stack(torch.meshgrid(ax[2], ax[3], indexing="ij"), -1).reshape(-1, 2)            # [na, 2]
    NB, nz, nphi = carrier.NB, carrier.nz, carrier.nphi
    bins = torch.arange(NB, device=dev)
    r, k = (bins // nphi).to(DT), (bins % nphi).to(DT)
    z0, z1 = r / nz, (r + 1) / nz
    z = torch.sqrt(z0[:, None] ** 2 + qa[None, :, 0] * (z1 ** 2 - z0 ** 2)[:, None])           # [NB, na]
    phi = (k[:, None] + qa[None, :, 1]) / nphi * (2 * math.pi) - math.pi
    sn = torch.sqrt((1 - z * z).clamp_min(0))
    local = torch.stack((sn * torch.cos(phi), sn * torch.sin(phi), z), -1).reshape(NB * na, 3)   # [NB na, 3]
    half = torch.full((1,), .5, dtype=DT, device=dev)
    fine = 16
    uf = (torch.arange(grid[0] * fine, dtype=DT, device=dev) + .5) / (grid[0] * fine)
    for s in range(0, len(patches), chunk):
        pc = patches[s:s + chunk]
        patch = pc.repeat_interleave(ns)
        q2 = qs.repeat(len(pc), 1)
        # u quadrature of a weighted chart: one point per cell at the centroid of the area weight, with the cell's
        # area share (exact for a linear integrand; the plain midpoint rule when the chart is uniform in area)
        dens = density(carrier, pc.repeat_interleave(len(uf)), torch.stack((uf.repeat(len(pc)),) * 4, -1)).view(len(pc), grid[0], fine)
        share = dens.sum(2) / fine                                                     # [m, grid0] = cell share * grid0
        centre = (dens * uf.view(1, grid[0], fine)).sum(2) / dens.sum(2).clamp_min(1e-300)
        share = share / share.mean(1, keepdim=True)
        q2 = q2.clone()
        q2[:, 0] = centre[:, :, None].expand(len(pc), grid[0], grid[1]).reshape(-1)
        cell_weight = share[:, :, None].expand(len(pc), grid[0], grid[1]).reshape(-1)       # per spatial point
        q4 = torch.cat((q2, half.expand(len(patch), 2)), -1)
        p, _, _ = carrier.rays(patch, torch.zeros_like(patch), q4)
        _, _, _, t, b, n = carrier.locate(carrier.patch_surface[patch], p, patch=patch)
        w = (t[:, None] * local[None, :, 0:1] + b[:, None] * local[None, :, 1:2] + n[:, None] * local[None, :, 2:3])
        m = len(patch)
        P = p[:, None, :].expand(m, NB * na, 3).reshape(-1, 3)
        W = w.reshape(-1, 3)
        pat = patch[:, None].expand(m, NB * na).reshape(-1)
        bn = bins.repeat_interleave(na)[None].expand(m, NB * na).reshape(-1)
        q = torch.cat((q2[:, None, :].expand(m, NB * na, 2), qa.repeat(NB, 1)[None].expand(m, NB * na, 2)), -1).reshape(-1, 4)
        if check and s == 0:
            pick = torch.arange(0, len(pat), max(1, len(pat) // 4096), device=dev)
            p2, _, w2 = carrier.rays(pat[pick], bn[pick], q[pick])
            assert float((p2 - P[pick]).abs().max()) < 1e-9 and float((w2 - W[pick]).abs().max()) < 1e-9
        cw = cell_weight[:, None].expand(m, NB * na).reshape(-1)
        flux = frame(f, P, W) * (carrier.patch_area[pat] * carrier.bin_projected[bn] * cw / (ns * na))[:, None]
        field.add(pat, bn, q, flux.to(dtype))
    return field


def read(field, patch, bins, q):
    return field.radiance(patch, bins, q).to(DT)


def interior_error(field, frame, f, count, seed, patches=None):
    """Samples uniform in area and projected solid angle: (world point, read, truth)."""
    car = field.carrier
    dev = car.device
    g = torch.Generator(device=dev).manual_seed(seed)
    area = car.patch_area if patches is None else car.patch_area[patches]
    k = torch.multinomial(area / area.sum(), count, replacement=True, generator=g)
    patch = k if patches is None else patches[k]
    bins = torch.multinomial(car.bin_projected / car.bin_projected.sum(), count, replacement=True, generator=g)
    q = torch.rand((count, 4), dtype=DT, device=dev, generator=g)
    q = uniform_q(car, patch, q)
    p, n, w = car.rays(patch, bins, q)
    return dict(point=p, normal=n, patch=patch, bins=bins, q=q, read=read(field, patch, bins, q), truth=frame(f, p, w))


def edge_jumps(field, frame, f, surface, per_edge=24, delta=1e-3, seed=0, patches=None, chunk=1 << 18):
    """Jump of the read radiance across the four chart edges of every patch.

    For a point on an edge, the points delta * sqrt(patch area) inside and outside along the in-surface normal of the
    edge are addressed by position, and one world direction that lies in both exterior hemispheres is read on both
    sides. Returns a dict of per-sample tensors: patch, edge (0: u=0, 1: u=1, 2: v=0, 3: v=1), neighbour patch,
    jump [n, 3] = (inside read - outside read) - (inside truth - outside truth), truth [n, 3], collapsed (the edge
    has no length there), gap (the outside point is not on the surface: no neighbour), normal_cos (cosine between the
    surface normals at the two addressed points)."""
    car = field.carrier
    dev = car.device
    g = torch.Generator(device=dev).manual_seed(seed)
    patches = torch.nonzero(car.patch_surface == surface)[:, 0] if patches is None else patches
    out = {k: [] for k in ("patch", "edge", "other", "jump", "truth", "collapsed", "gap", "point", "normal_cos")}
    rows = patches.repeat_interleave(4 * per_edge)
    edge = torch.arange(4, device=dev).repeat_interleave(per_edge).repeat(len(patches))
    for s in range(0, len(rows), chunk):
        patch, e = rows[s:s + chunk], edge[s:s + chunk]
        m = len(patch)
        t = torch.rand(m, dtype=DT, device=dev, generator=g) * 0.9 + 0.05
        fixed = (e % 2).to(DT)
        u = torch.where(e < 2, fixed, t)
        v = torch.where(e < 2, t, fixed)
        inward = torch.where(fixed > 0.5, -1.0, 1.0)
        eps = 1e-4
        zero = torch.zeros(m, dtype=torch.long, device=dev)
        half = torch.full((m,), .5, dtype=DT, device=dev)

        def pt(uu, vv):
            return car.rays(patch, zero, torch.stack((uu, vv, half, half), -1))
        pe, ne, _ = pt(u, v)
        pi, _, _ = pt(torch.where(e < 2, u + inward * eps, u), torch.where(e < 2, v, v + inward * eps))
        pa, _, _ = pt(torch.where(e < 2, u, (u + eps).clamp_max(1 - eps)), torch.where(e < 2, (v + eps).clamp_max(1 - eps), v))
        along = pa - pe
        length = torch.linalg.norm(along, dim=-1)
        step = delta * torch.sqrt(car.patch_area[patch])
        collapsed = length < 1e-3 * eps * torch.sqrt(car.patch_area[patch])
        along = along / length.clamp_min(1e-30)[:, None]
        d = torch.linalg.cross(along, ne)                     # in-surface normal of the edge
        d = d * torch.sign((d * (pe - pi)).sum(-1, keepdim=True))
        bad = torch.linalg.norm(d, dim=-1) < 0.5
        d = torch.where(bad[:, None], (pe - pi) / torch.linalg.norm(pe - pi, dim=-1, keepdim=True).clamp_min(1e-30), d)
        x_out, x_in = pe + d * step[:, None], pe - d * step[:, None]
        srf = torch.full((m,), surface, dtype=torch.long, device=dev)
        # one direction, cosine-distributed about the edge point's normal
        r = torch.rand((m, 2), dtype=DT, device=dev, generator=g)
        z = torch.sqrt(0.15 + 0.85 * r[:, 0])
        phi = 2 * math.pi * r[:, 1]
        ta = along
        tb = torch.linalg.cross(ne, ta)
        w = ta * (torch.sqrt(1 - z * z) * torch.cos(phi))[:, None] + tb * (torch.sqrt(1 - z * z) * torch.sin(phi))[:, None] + ne * z[:, None]
        w = w / torch.linalg.norm(w, dim=-1, keepdim=True)
        pin, bin_, qin, cin = car.address(srf, x_in, w)
        pout, bout, qout, cout = car.address(srf, x_out, w)
        back, n_out, _ = car.rays(pout, zero, torch.cat((qout[:, :2], half[:, None], half[:, None]), -1))
        _, n_in, _ = car.rays(pin, zero, torch.cat((qin[:, :2], half[:, None], half[:, None]), -1))
        gap = torch.linalg.norm(back - x_out, dim=-1) > 20 * step
        rin, rout = read(field, pin, bin_, qin), read(field, pout, bout, qout)
        tin, tout = frame(f, x_in, w), frame(f, x_out, w)
        ok = (cin > 0.1) & (cout > 0.1) & (pin == patch)
        ok &= density(car, patch, torch.stack((u, v, half, half), -1)) > 0      # the chart has surface at the edge point
        keep = ok
        for k, val in (("patch", patch), ("edge", e), ("other", pout), ("jump", (rin - rout) - (tin - tout)),
                       ("truth", 0.5 * (tin + tout)), ("collapsed", collapsed), ("gap", gap), ("point", pe),
                       ("normal_cos", (n_in * n_out).sum(-1))):
            out[k].append(val[keep])
    return {k: torch.cat(v) for k, v in out.items()}


def assembled_copy(field, reconstruct=False):
    """A copy of the field with assembled readout moments (the canonical readout; optionally the edge reconstruction)."""
    g = FunctionalField(field.carrier, *OUT, values=field.values.clone(), dtype=field.values.dtype)
    assemble_values(g.values, g.carrier, g.lattice.sizes, reconstruct=reconstruct)
    return g


def summary(samples):
    rel = (samples["read"] - samples["truth"]) / samples["truth"]
    return dict(rms=float(rel.pow(2).mean().sqrt()), mean=float(rel.mean()), p99=float(rel.abs().flatten().quantile(0.99)),
                max=float(rel.abs().max()))


def view_maps(field_by_name, frame, f, patches, view, up, extent, resolution=384, per_patch=None, chunk=None):
    """Orthographic maps of one surface seen along -view (object frame): for every readout in field_by_name the read
    radiance towards the viewer, plus truth, patch index and chart coordinates. Chart points of every patch (uniform in
    the chart) that face the viewer are splatted into the nearest pixel and averaged. Returns numpy arrays
    [resolution, resolution(, 3)]; pixels without a point are NaN. per_patch: chart points per axis; by default
    1.6 per pixel across the square root of the largest patch area (32 to 256)."""
    import numpy as np
    any_field = next(iter(field_by_name.values()))
    car = any_field.carrier
    dev = car.device
    view = torch.tensor(view, dtype=DT, device=dev)
    view = view / torch.linalg.norm(view)
    upv = torch.tensor(up, dtype=DT, device=dev)
    right = torch.linalg.cross(upv, view)
    right = right / torch.linalg.norm(right)
    upv = torch.linalg.cross(view, right)
    names = list(field_by_name)
    acc = {k: torch.zeros(resolution * resolution, 3, dtype=DT, device=dev) for k in names + ["truth", "chart", "tangent"]}
    cnt = torch.zeros(resolution * resolution, dtype=DT, device=dev)
    pid = torch.full((resolution * resolution,), -1, dtype=torch.long, device=dev)
    depth = torch.full((resolution * resolution,), -1e30, dtype=DT, device=dev)
    if per_patch is None:
        widest = float(car.patch_area[patches].max().sqrt())
        per_patch = int(min(256, max(32, math.ceil(1.6 * widest / (2 * extent / resolution)))))
    chunk = chunk or max(1, (1 << 20) // (per_patch * per_patch))
    g = (torch.arange(per_patch, dtype=DT, device=dev) + .5) / per_patch
    uv = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    half = torch.full((len(uv), 2), .5, dtype=DT, device=dev)
    for stage in (0, 1):                     # 0: front-most depth per pixel; 1: accumulate the points at that depth
        for s0 in range(0, len(patches), chunk):
            pc = patches[s0:s0 + chunk]
            patch = pc.repeat_interleave(len(uv))
            q = torch.cat((uv, half), -1).repeat(len(pc), 1)
            on = density(car, patch, q) > 0              # chart points where the patch has area
            patch, q = patch[on], q[on]
            p, _, _ = car.rays(patch, torch.zeros_like(patch), q)
            _, _, _, t, b, n = car.locate(car.patch_surface[patch], p, patch=patch)
            x = frame.local(p)
            _, w_world = frame.world(x, view[None].expand(len(x), 3))
            px = ((x @ right) / extent * .5 + .5) * resolution
            py = (.5 - (x @ upv) / extent * .5) * resolution
            keep = ((w_world * n).sum(-1) > 0.03) & (px >= 0) & (px < resolution) & (py >= 0) & (py < resolution)
            patch, q, p, t, b, n, x, w_world, px, py = (v[keep] for v in (patch, q, p, t, b, n, x, w_world, px, py))
            pix = py.long().clamp(0, resolution - 1) * resolution + px.long().clamp(0, resolution - 1)
            z = x @ view
            if stage == 0:
                depth.scatter_reduce_(0, pix, z, "amax")
                continue
            sel = torch.nonzero(z >= depth[pix] - 0.02 * extent)[:, 0]
            pix = pix[sel]
            bins, zz, pp, _ = car.direction_coords(w_world[sel], t[sel], b[sel], n[sel])
            q4 = torch.stack((q[sel, 0], q[sel, 1], zz, pp), -1)
            acc["truth"].index_add_(0, pix, frame(f, p[sel], w_world[sel]))
            for k in names:
                acc[k].index_add_(0, pix, read(field_by_name[k], patch[sel], bins, q4))
            acc["chart"].index_add_(0, pix, torch.stack((q[sel, 0], q[sel, 1], torch.zeros(len(sel), dtype=DT, device=dev)), -1))
            acc["tangent"].index_add_(0, pix, frame.local(p[sel], t[sel])[1])
            cnt.index_add_(0, pix, torch.ones(len(pix), dtype=DT, device=dev))
            pid[pix] = patch[sel]
    out = {}
    empty = (cnt == 0)
    for k, v in acc.items():
        img = v / cnt.clamp_min(1)[:, None]
        img[empty] = float("nan")
        out[k] = img.view(resolution, resolution, 3).cpu().numpy()
    out["patch"] = pid.view(resolution, resolution).cpu().numpy()
    return out
