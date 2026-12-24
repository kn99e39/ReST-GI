"""Intrinsic response operators on functional states (WL139 Phase B2, decision 1).

A local surface response maps the incident state at a point to the outgoing state at the same point. On the
hat-lattice states (flux moments per patch, direction bin and node) the map factorises into

  out[p, so, (bo, ao)] = sum_g sum_si W[p, g][so, si] sum_(bi, ai) K_g[(bo, ao), (bi, ai)] in[p, si, (bi, ai)]

  K_g   angular operator of material group g: the expected outgoing angular stencil weight of a unit incident flux
        drawn from the incident node (bi, ai), times the response's flux weight (f cos / pdf, light side)
  W     spatial weights of patch p for group g: the expected outgoing spatial stencil at positions drawn from the
        incident spatial node si, times the group's RGB scale at that position (textures) and its indicator

This is the expectation of the Phase A sampled composition (decode, physical response, encode) for responses that are
invariant under rotation about the normal; it has no sampling noise at application time. Compilation samples the
response, so K carries a compile-time Monte Carlo error that falls with the sample count.

Index layout follows FunctionalField: value row = (patch * NB + bin) * per + node, node = ((su * S + sv) * A + az) * A + ap.
"""

import math

import torch

from ..geometry.surfaces import TWO_PI
from .field import FunctionalField, take_rows
from .moments import _sample_hat

DT = torch.float64


def bin_directions(nz, nphi, bins, zz, pp):
    """Local (z-up) directions from (bin, zz, pp) with projected-solid-angle-uniform coordinates."""
    r, k = (bins // nphi).to(DT), (bins % nphi).to(DT)
    z0, z1 = r / nz, (r + 1) / nz
    z = torch.sqrt(z0 * z0 + zz * (z1 * z1 - z0 * z0)).clamp(0, 1)
    phi = (k + pp) / nphi * TWO_PI - math.pi
    s = torch.sqrt((1 - z * z).clamp_min(0))
    return torch.stack((s * torch.cos(phi), s * torch.sin(phi), z), -1)


def direction_bins(nz, nphi, w):
    """Local direction -> (bin, zz, pp) (inverse of bin_directions)."""
    z = w[:, 2].clamp(0, 1)
    phf = (torch.atan2(w[:, 1], w[:, 0]) + math.pi) / TWO_PI
    r = torch.clamp(torch.floor(z * nz), 0, nz - 1).long()
    k = torch.clamp(torch.floor(phf * nphi), 0, nphi - 1).long()
    z0, z1 = r.to(DT) / nz, (r + 1).to(DT) / nz
    zz = ((z * z - z0 * z0) / (z1 * z1 - z0 * z0)).clamp(0, 1)
    return r * nphi + k, zz, (phf * nphi - k).clamp(0, 1)


def hat_cell_means(size, cells, device="cuda"):
    """[size, cells]: the mean of every hat of a size-node lattice on [0, 1] over each of ``cells`` equal cells."""
    h = 1.0 / (size - 1)
    edge = torch.arange(cells + 1, dtype=DT, device=device) / cells
    t = (edge[None, :] - torch.arange(size, dtype=DT, device=device)[:, None] * h) / h
    below, above = (t.clamp(-1, 0) + 1) ** 2 / 2, .5 - (1 - t.clamp(0, 1)) ** 2 / 2       # integral of the unit hat up to t
    area = below + above
    return (area[:, 1:] - area[:, :-1]) * h * cells


def stencil_1d(size, x):
    """Two-node linear stencil on [0, 1] with size nodes: (lower index, weight of lower, weight of upper)."""
    t = x.clamp(0, 1) * (size - 1)
    lo = torch.clamp(t.floor().long(), max=size - 2)
    f = t - lo
    return lo, 1 - f, f


class AngularCompiler:
    """Compiles K_g from a response at representative surface points.

    response(wi_local [N, 3] torch) -> (wo_local [N, 3], weight [N, 3], valid [N]) in the carrier's local frame
    (t, b, n), light side (wi toward the source, weight = f cos / pdf).

    An entry of K is the flux that a hat of the incident lattice sends into a hat of the outgoing lattice. A direction
    drawn from the response lands in four outgoing nodes out of NB a_out^2, so from the drawn directions alone an
    entry is built from far less than one direction, and K carries that sampling error as one fixed pattern over the
    outgoing directions, the same on every patch of the group. A read at the first hit shows it as radial streaks on a
    diffuse surface, whose outgoing state must not depend on the direction at all (WL145). A response that can also be
    evaluated,

      response.sample(wi) -> (wo, weight, valid, pdf [N])         pdf of wo per solid angle, infinite for a delta event
      response.evaluate(wi, wo) -> (f cos(wo) [N, 3], pdf [N])    the value divided by the scale, like the weight

    is therefore also integrated on the outgoing lattice itself (the lattice technique of compile). A plain callable
    is compiled from its drawn directions alone.
    """

    def __init__(self, nz, nphi, a_in, a_out, device="cuda"):
        self.nz, self.nphi, self.a_in, self.a_out, self.device = nz, nphi, a_in, a_out, device
        self.NB = nz * nphi
        self.n_in, self.n_out = self.NB * a_in * a_in, self.NB * a_out * a_out

    def deposit(self, K, node_in, wo, weight, valid, scale):
        a = self.a_out
        wo, weight, node_in = wo[valid], weight[valid], node_in[valid]
        b, zz, pp = direction_bins(self.nz, self.nphi, wo)
        lz, az0, az1 = stencil_1d(a, zz)
        lp, ap0, ap1 = stencil_1d(a, pp)
        base = b * (a * a)
        for dz, wz in ((0, az0), (1, az1)):
            for dp, wp in ((0, ap0), (1, ap1)):
                out = base + (lz + dz) * a + (lp + dp)
                flat = out * self.n_in + node_in
                for c in range(3):
                    K[c].view(-1).index_add_(0, flat, (weight[:, c] * wz * wp * scale).to(K.dtype))

    def bin_measure(self):
        """[NB] projected solid angle of every direction bin."""
        ring = torch.arange(self.nz, dtype=DT, device=self.device).repeat_interleave(self.nphi)
        return (math.pi / self.nphi) * (((ring + 1) / self.nz) ** 2 - (ring / self.nz) ** 2)

    def lattice_points(self, grid):
        """The raster of the lattice technique: grid x grid equal cells of (zz, pp) in every outgoing bin, the response
        evaluated at each cell's midpoint. Returns (local directions of the midpoints [NB grid^2, 3], raster points per
        solid angle there [NB grid^2], mean of every outgoing hat node over every cell of one bin [a_out^2, grid^2]).

        The hats are integrated over the cells exactly (hat_cell_means), the response is taken as constant in a cell.
        A response that is constant in (zz, pp), a diffuse one, is therefore integrated exactly for every raster and
        every outgoing lattice; hat values at the midpoints would do so only for a raster aligned with the nodes and
        leave a fixed pattern over the outgoing directions otherwise."""
        dev, a = self.device, self.a_out
        mid = (torch.arange(grid, dtype=DT, device=dev) + .5) / grid
        zz, pp = torch.meshgrid(mid, mid, indexing="ij")
        bins = torch.arange(self.NB, device=dev).repeat_interleave(grid * grid)
        w = bin_directions(self.nz, self.nphi, bins, zz.reshape(-1).repeat(self.NB), pp.reshape(-1).repeat(self.NB))
        density = grid * grid * w[:, 2] / self.bin_measure()[bins]
        hat = hat_cell_means(a, grid, dev)
        return w, density, (hat[:, None, :, None] * hat[None, :, None, :]).reshape(a * a, grid * grid)

    def compile(self, responses, per_node, seed, batch_nodes=256, lattice_passes=4, grid=None, pair_chunk=1 << 21):
        """responses: list of responses (representative points of one group, already divided by their RGB scale
        inside the response). Returns K [3, n_out, n_in] float32, averaged over the representatives.

        K[(bo, ao), (bi, ai)] = E_wi [ integral hat_ao(wo) f(wi, wo) cos(wo) d wo ], wi drawn from the incident hat.
        Two techniques estimate it and are combined with the balance heuristic over the pair (wi, wo):

          drawn    per_node incident directions, one direction wo drawn from the response for each (every response)
          lattice  lattice_passes incident directions (a square number, stratified in the hat), the response
                   evaluated at the raster of every outgoing bin (responses with ``evaluate`` only)

        Every sample of either technique contributes f cos / (per_node p(wo | wi) + lattice_passes d(wo)), with p the
        response's density of drawing wo and d the raster's points per solid angle. A delta event (infinite p) keeps
        its whole weight; a lobe that is narrow against the raster stays with the drawn directions; a response that is
        smooth against the raster is taken from the raster, whose hat moments are a quadrature (exact for a diffuse
        response, see lattice_points) and carry no sampling error. The rule is decided per sample by the two
        densities, not per material. Each column is then scaled to the mean flux weight of its drawn directions, so
        the reflected flux of an incident node is exactly what the drawn directions alone give (the balance heuristic
        keeps it only in expectation).

        grid: raster cells per axis of a direction bin; default two cells on every interval of the outgoing nodes.
        lattice_passes is the accuracy setting for lobes near the raster's scale (WL145: GGX 0.10 operator error
        12 % at 4, 7 % at 16)."""
        if grid is None:
            grid = 2 * (self.a_out - 1)
        K = torch.zeros(3, self.n_out, self.n_in, dtype=torch.float32, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        R, a, dev = len(responses), self.a_in, self.device
        scale = 1.0 / (per_node * R)
        side = math.isqrt(lattice_passes)
        if side * side != lattice_passes:
            raise ValueError("lattice_passes must be a square number")
        raster = None
        total = torch.zeros(3, self.n_in, dtype=DT, device=dev)                  # column sums of the drawn directions
        for r, response in enumerate(responses):
            lattice = hasattr(response, "evaluate")
            if lattice and raster is None:
                raster = self.lattice_points(grid)
                measure = self.bin_measure()
            for start in range(0, self.n_in, batch_nodes):
                stop = min(start + batch_nodes, self.n_in)
                node = torch.arange(start, stop, device=dev).repeat_interleave(per_node)
                b, rest = node // (a * a), node % (a * a)
                u = torch.rand((len(node), 4), generator=gen, dtype=DT, device=dev)
                wi = bin_directions(self.nz, self.nphi, b, _sample_hat(a, rest // a, u[:, 0], u[:, 1]),
                                    _sample_hat(a, rest % a, u[:, 2], u[:, 3]))
                if not lattice:
                    wo, weight, valid = response(wi)
                    valid = valid & torch.isfinite(weight).all(-1) & (wo[:, 2] > 1e-7)
                    self.deposit(K, node, wo, weight, valid, scale)
                else:
                    wo, weight, valid, pdf = response.sample(wi)
                    valid = valid & torch.isfinite(weight).all(-1) & (wo[:, 2] > 1e-7)
                    bo, _, _ = direction_bins(self.nz, self.nphi, wo)
                    points = grid * grid * wo[:, 2].clamp_min(0) / measure[bo]   # raster points per solid angle at wo
                    finite = torch.isfinite(pdf)
                    p = torch.where(finite, pdf, torch.ones_like(pdf))
                    share = torch.where(finite, p / (per_node * p + lattice_passes * points).clamp_min(1e-300),
                                        torch.full_like(p, 1.0 / per_node))
                    self.deposit(K, node, wo, weight * share[:, None], valid, 1.0 / R)
                for c in range(3):
                    total[c].index_add_(0, node[valid], weight[valid, c] * scale)
            if not lattice:
                continue
            directions, density, hats = raster
            M = len(directions)
            step = max(1, pair_chunk // (lattice_passes * M))
            cell = torch.arange(lattice_passes, device=dev)
            Kv = K.view(3, self.NB, self.a_out * self.a_out, self.n_in)
            for start in range(0, self.n_in, step):
                node = torch.arange(start, min(start + step, self.n_in), device=dev)
                n = len(node)
                b, rest = node // (a * a), node % (a * a)
                jitter = torch.rand((n, lattice_passes, 2), generator=gen, dtype=DT, device=dev)
                zero = torch.zeros((n, lattice_passes), dtype=DT, device=dev)
                zz = _sample_hat(a, (rest // a)[:, None].expand(-1, lattice_passes), _triangle((cell // side + jitter[..., 0]) / side), zero)
                pp = _sample_hat(a, (rest % a)[:, None].expand(-1, lattice_passes), _triangle((cell % side + jitter[..., 1]) / side), zero)
                wi = bin_directions(self.nz, self.nphi, b[:, None].expand(-1, lattice_passes).reshape(-1), zz.reshape(-1), pp.reshape(-1))
                value, pdf = response.evaluate(wi.repeat_interleave(M, 0), directions.repeat(n * lattice_passes, 1))
                part = value / (per_node * pdf + lattice_passes * density.repeat(n * lattice_passes)).clamp_min(1e-300)[:, None]
                part = torch.where(torch.isfinite(part), part, torch.zeros_like(part)).view(n, lattice_passes, self.NB, grid * grid, 3).sum(1)
                Kv[:, :, :, start:start + n] += (torch.einsum("ag,jbgc->cbaj", hats, part) / R).to(K.dtype)
        if raster is not None:
            have = K.double().sum(1)
            K *= torch.where(have > 0, total / have.clamp_min(1e-300), torch.ones_like(have)).to(K.dtype)[:, None, :]
        return K


class DiffuseResponse:
    """A diffuse response of unit albedo in the local frame (the albedo is the group's RGB scale), with the density
    of its drawn directions and its value: the interface AngularCompiler.compile integrates on the outgoing lattice.
    Scene responses come from coflo.physical.response_sampling.point_response; this one is for scenes described
    without a BSDF plugin (fixtures)."""

    def __init__(self, seed=0, device="cuda"):
        self.gen = torch.Generator(device=device).manual_seed(int(seed))
        self.device = device

    def sample(self, wi):
        n = len(wi)
        u = torch.rand((n, 2), generator=self.gen, dtype=DT, device=self.device)
        r, phi = torch.sqrt(u[:, 0]), TWO_PI * u[:, 1]
        wo = torch.stack((r * torch.cos(phi), r * torch.sin(phi), torch.sqrt(1 - u[:, 0])), -1)
        return (wo, torch.ones((n, 3), dtype=DT, device=self.device), torch.ones(n, dtype=torch.bool, device=self.device),
                wo[:, 2] / math.pi)

    def __call__(self, wi):
        return self.sample(wi)[:3]

    def evaluate(self, wi, wo):
        value = wo[:, 2].clamp_min(0) / math.pi
        return value[:, None].expand(-1, 3), value


def _triangle(t):
    """The difference of two uniform numbers (density 1 - |x| on [-1, 1]) as a function of its probability t."""
    return torch.where(t < .5, torch.sqrt(2 * t) - 1, 1 - torch.sqrt((2 * (1 - t)).clamp_min(0)))


class SpatialWeights:
    """Per-patch spatial weights W[p, g] for the groups present on each patch.

    group_scale(patch [N], q [N, 4]) -> (group [N] long, scale [N, 3]) at surface positions (q[:, :2] patch coords).
    Stored as a list of (group, patch index tensor, W [P_g, 3, s_out^2, s_in^2]).

    The positions are drawn from each incident node's hat: one jittered point per cell of a regular grid over the
    hat's probability (``stratified``, which needs a square per_node), or independent draws. Both have the same
    expectation; the sampling error of the stratified points is far below that of independent draws at the same
    count. The error of W is fixed per patch and moves flux between the outgoing nodes of a patch without changing its
    total, so it is invisible to flux totals and to a read that integrates the state, and directly visible in a read
    at the first hit (WL145: 16 independent draws a node gave about 5 % per node, 64 about 3.7 %).
    """

    def __init__(self, carrier, s_in, s_out, group_scale, per_node=64, seed=0, chunk_patches=256, stratified=None,
                 patches=None):
        """patches: the patches to build weights for (all patches when absent).
        stratified: None (default) stratifies when per_node is a square number and draws independently otherwise;
        True requires a square per_node; False always draws independently."""
        dev = carrier.device
        self.s_in, self.s_out = s_in, s_out
        self.group_scale = group_scale          # kept for a reader that applies the material at its read point
        side = math.isqrt(per_node)
        if stratified is None:
            stratified = side * side == per_node
        if stratified and side * side != per_node:
            raise ValueError("stratified spatial weights need a square number of samples per node")
        self.stratified = bool(stratified)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        n_si, n_so = s_in * s_in, s_out * s_out
        entries = {}
        wanted = torch.arange(carrier.NP, device=dev) if patches is None else patches
        for p0 in range(0, len(wanted), chunk_patches):
            patches = wanted[p0:p0 + chunk_patches]
            P = len(patches)
            si = torch.arange(n_si, device=dev)
            patch = patches.repeat_interleave(n_si * per_node)
            node = si.repeat(P).repeat_interleave(per_node)
            if stratified:
                cell = torch.arange(per_node, device=dev).repeat(P * n_si)
                jitter = torch.rand((len(patch), 2), generator=gen, dtype=DT, device=dev)
                zero = torch.zeros(len(patch), dtype=DT, device=dev)
                qu = _sample_hat(s_in, node // s_in, _triangle((cell // side + jitter[:, 0]) / side), zero)
                qv = _sample_hat(s_in, node % s_in, _triangle((cell % side + jitter[:, 1]) / side), zero)
            else:
                u = torch.rand((len(patch), 4), generator=gen, dtype=DT, device=dev)
                qu = _sample_hat(s_in, node // s_in, u[:, 0], u[:, 1])
                qv = _sample_hat(s_in, node % s_in, u[:, 2], u[:, 3])
            q = torch.stack((qu, qv, torch.full_like(qu, .5), torch.full_like(qu, .5)), -1)
            group, scale = group_scale(patch, q)
            lu, au0, au1 = stencil_1d(s_out, qu)
            lv, av0, av1 = stencil_1d(s_out, qv)
            local_p = torch.arange(P, device=dev).repeat_interleave(n_si * per_node)
            for g in torch.unique(group).tolist():
                sel = group == g
                W = torch.zeros(P, 3, n_so, n_si, dtype=torch.float32, device=dev)
                for du, wu in ((0, au0), (1, au1)):
                    for dv, wv in ((0, av0), (1, av1)):
                        so = (lu + du) * s_out + (lv + dv)
                        w = (wu * wv)[sel, None] * scale[sel] / per_node
                        flat = ((local_p[sel] * 3)[:, None] + torch.arange(3, device=dev)[None, :]) * (n_so * n_si) \
                            + (so[sel] * n_si + node[sel])[:, None]
                        W.view(-1).index_add_(0, flat.reshape(-1), w.reshape(-1).to(torch.float32))
                used = W.flatten(1).abs().sum(1) > 0
                if used.any():
                    entries.setdefault(g, []).append((patches[used], W[used]))
        self.groups = {g: (torch.cat([e[0] for e in v]), torch.cat([e[1] for e in v])) for g, v in entries.items()}

    @property
    def blocks(self):
        """[(group, patches, W, s_in, s_out)]: the same weights as one list of blocks."""
        return [(g, patches, W, self.s_in, self.s_out) for g, (patches, W) in self.groups.items()]


class LayoutSpatial:
    """Spatial weights of a state layout: one SpatialWeights per distinct (s_in, s_out) pair of its patches."""

    def __init__(self, layout, group_scale, per_node=64, seed=0, chunk_patches=256, stratified=None):
        self.layout = layout
        self.group_scale = group_scale
        self.parts = [SpatialWeights(layout.carrier, s_in, s_out, group_scale, per_node, seed + 7919 * k, chunk_patches,
                                     stratified, patches)
                      for k, (s_in, s_out, patches) in enumerate(layout.spatial_classes())]

    @property
    def blocks(self):
        return [b for part in self.parts for b in part.blocks]


class OperatorStore(dict):
    """{key: K} with the operators kept in host memory (a reference-resolution operator is 291 MB; a scene with a
    hundred material groups does not hold them on the card). ``stage(key, device)`` gives the device copy, kept in a
    least-recently-used cache of at most ``budget`` bytes."""

    def __init__(self, items=(), budget=4 << 30):
        super().__init__(items)
        self.budget = budget
        self._staged = {}

    def stage(self, key, device):
        hit = self._staged.pop(key, None)
        if hit is None or hit.device != torch.device(device):
            hit = self[key].to(device)
        self._staged[key] = hit                                 # most recently used last
        held = sum(v.numel() * v.element_size() for v in self._staged.values())
        for old in list(self._staged):
            if held <= self.budget or old == key:
                break
            held -= self._staged[old].numel() * self._staged[old].element_size()
            del self._staged[old]
        return hit

    def release(self):
        self._staged.clear()


def operator_for(operators, group, a_in, a_out, NB, device=None):
    """K of a group at the given angular node counts: operators[(group, a_in, a_out)], or operators[group] when its
    shape is that one. device: where it is needed (an operator kept elsewhere is staged there)."""
    key = (group, a_in, a_out)
    K = operators.get(key)
    if K is None:
        key, K = group, operators.get(group)
    if K is None or K.shape[1] != NB * a_out * a_out or K.shape[2] != NB * a_in * a_in:
        raise KeyError(f"No operator of group {group} for angular nodes ({a_in}, {a_out})")
    if device is not None and K.device != torch.device(device):
        K = operators.stage(key, device) if hasattr(operators, "stage") else K.to(device)
    return K


class RotationOperator:
    """Angular operator of a response that is invariant under rotation about the normal, stored by azimuth offset.

    The direction bins are nz rings of nphi equal azimuth sectors and every sector has the same nodes, so a rotation
    by one sector maps nodes onto nodes and the operator of such a response is the same for every incident sector
    up to that rotation: K[(ro, ko, ao), (ri, ki, ai)] = B[(ro, ao), (ri, ai), ko - ki]. A compiled K has this form
    only up to its sampling noise; B is its mean over the nphi rotations, which keeps the expectation and lowers the
    noise. Applying B is a circular convolution over the sectors, done per azimuth frequency: nphi / 2 + 1 products
    of size [nz a_out^2, nz a_in^2] in place of one of size [NB a_out^2, NB a_in^2]. A response that depends on the
    azimuth (an anisotropic material) must keep its dense K."""

    def __init__(self, K, nz, nphi):
        c, n_out, n_in = K.shape
        NB = nz * nphi
        self.nz, self.nphi, self.shape = nz, nphi, K.shape
        ao, ai = n_out // NB, n_in // NB
        K6 = K.view(c, nz, nphi, ao, nz, nphi, ai)
        B = torch.zeros(c, nz, nphi, ao, nz, ai, dtype=K.dtype, device=K.device)
        for k in range(nphi):                                                    # sector offset ko - ki
            B += torch.roll(K6[:, :, :, :, :, k, :], -k, 2)
        B = (B / nphi).permute(0, 2, 1, 3, 4, 5).reshape(c, nphi, nz * ao, nz * ai)
        self.spectrum = torch.fft.rfft(B.float(), dim=1)                         # [3, nphi / 2 + 1, nz ao, nz ai]

    @property
    def device(self):
        return self.spectrum.device

    def dense(self):
        """The operator as a dense K [3, n_out, n_in]."""
        c, n_out, n_in = self.shape
        nz, nphi = self.nz, self.nphi
        ao, ai = n_out // (nz * nphi), n_in // (nz * nphi)
        B = torch.fft.irfft(self.spectrum, n=nphi, dim=1).view(c, nphi, nz, ao, nz, ai)
        K6 = torch.empty(c, nz, nphi, ao, nz, nphi, ai, dtype=B.dtype, device=B.device)
        for k in range(nphi):
            K6[:, :, :, :, :, k, :] = torch.roll(B, k, 1).permute(0, 2, 1, 3, 4, 5)
        return K6.reshape(c, n_out, n_in)

    def apply(self, channel, x):
        """x [..., n_in] -> [..., n_out] for one colour channel."""
        nz, nphi = self.nz, self.nphi
        n_out, n_in = self.shape[1:]
        ao, ai = n_out // (nz * nphi), n_in // (nz * nphi)
        lead = x.shape[:-1]
        X = torch.fft.rfft(x.reshape(-1, nz, nphi, ai).float(), dim=2)           # [N, nz, m, ai]
        X = X.permute(2, 0, 1, 3).reshape(X.shape[2], -1, nz * ai)               # [m, N, nz ai]
        Y = torch.matmul(X, self.spectrum[channel].transpose(1, 2))              # [m, N, nz ao]
        Y = Y.view(Y.shape[0], -1, nz, ao).permute(1, 2, 0, 3)                   # [N, nz, m, ao]
        return torch.fft.irfft(Y, n=nphi, dim=2).reshape(*lead, n_out)


def rotation_operators(operators, carrier):
    """{group: RotationOperator} of compiled operators of rotation-invariant responses (see RotationOperator)."""
    return {g: K if isinstance(K, RotationOperator) else RotationOperator(K, carrier.nz, carrier.nphi) for g, K in operators.items()}


def _apply_blocks(incident, operators, spatial, out, groups):
    """apply_response for states with per-patch lattices: every block of patches that share a group and both
    lattices goes through the same two products as the dense case."""
    car = incident.carrier
    NB = car.NB
    zero = torch.zeros(car.NP, dtype=torch.long, device=car.device)
    cls_in = zero if incident.lattices is None else incident.lattices.cls
    cls_out = zero if out.lattices is None else out.lattices.cls
    loc_in = None if incident.lattices is None else incident.lattices.local
    loc_out = None if out.lattices is None else out.lattices.local
    for g, patches, W, s_in, s_out in spatial.blocks:
        if g < 0 or (groups is not None and g not in groups):
            continue
        pair = cls_in[patches] * len(out.parts) + cls_out[patches]
        for key in torch.unique(pair).tolist():
            sel = torch.nonzero(pair == key)[:, 0]
            pin, pout = incident.parts[key // len(out.parts)], out.parts[key % len(out.parts)]
            a_in, a_out = pin.lattice.sizes[2], pout.lattice.sizes[2]
            if pin.lattice.sizes[0] != s_in or pout.lattice.sizes[0] != s_out:
                raise ValueError("Spatial weights and state lattices disagree")
            K = operator_for(operators, g, a_in, a_out, NB, W.device)
            inv = pin.values.view(pin.count, NB, s_in * s_in, a_in * a_in, 3)
            outv = pout.values.view(pout.count, NB, s_out * s_out, a_out * a_out, 3)
            pp = patches[sel]
            li = pp if loc_in is None else loc_in[pp]
            lo = pp if loc_out is None else loc_out[pp]
            chunk = max(64, (1 << 24) // (s_in * s_in * NB * max(a_in, a_out) ** 2))
            staged = outv.device != W.device                 # host-resident output: one chunk on the device at a time
            for c0 in range(0, len(sel), chunk):
                Wc = W[sel[c0:c0 + chunk]]
                n = len(Wc)
                x = take_rows(inv, li[c0:c0 + chunk]).permute(0, 2, 1, 3, 4).reshape(n, s_in * s_in, NB * a_in * a_in, 3)
                rows = lo[c0:c0 + chunk]
                part = torch.empty((n, NB, s_out * s_out, a_out * a_out, 3), dtype=outv.dtype, device=W.device) if staged else None
                for c in range(3):
                    t = K.apply(c, x[..., c]) if isinstance(K, RotationOperator) else torch.matmul(x[..., c], K[c].T)
                    y = torch.matmul(Wc[:, c], t)
                    y = y.view(n, s_out * s_out, NB, a_out * a_out).permute(0, 2, 1, 3)
                    if staged:
                        part[..., c] = y.to(outv.dtype)
                    else:
                        outv[rows, ..., c] += y.to(outv.dtype)
                if staged:
                    outv[rows.to(outv.device)] += part.to(outv.device)
    return out


def apply_response(incident, operators, spatial, out=None, chunk_patches=64, groups=None, layout=None):
    """out (FunctionalField, (s_out, a_out)) += S[incident]; operators: {group: K [3, n_out, n_in] or RotationOperator}.
    groups restricts the response to those material groups (sequence-resolved diagnostics); None applies every group.

    With per-patch lattices (layout, or fields that carry them) operators may also hold {(group, a_in, a_out): K}."""
    car = incident.carrier
    if layout is not None and out is None:
        out = layout.outgoing_field()
    if (incident.lattices is not None or (out is not None and out.lattices is not None) or not hasattr(spatial, "groups")
            or getattr(incident, "streamed", False)):
        return _apply_blocks(incident, operators, spatial, out, groups)
    s_in, a_in = incident.lattice.sizes[0], incident.lattice.sizes[2]
    any_K = next(iter(operators.values()))
    n_out = any_K.shape[1]
    a_out = round(math.sqrt(n_out // car.NB))
    s_out = spatial.s_out
    if out is None:
        out = FunctionalField(car, s_out, a_out)
    NB = car.NB
    inv = incident.values.view(car.NP, NB, s_in * s_in, a_in * a_in, 3)
    outv = out.values.view(car.NP, NB, s_out * s_out, a_out * a_out, 3)
    for g, (patches, W) in spatial.groups.items():
        if g < 0:                       # negative groups (medium boundaries) carry no surface response
            continue
        if groups is not None and g not in groups:
            continue
        K = operators[g]
        for c0 in range(0, len(patches), chunk_patches):
            pp, Wc = patches[c0:c0 + chunk_patches], W[c0:c0 + chunk_patches]           # [P], [P, 3, so, si]
            x = inv[pp].permute(0, 2, 1, 3, 4).reshape(len(pp), s_in * s_in, NB * a_in * a_in, 3)   # [P, si, n_in, 3]
            for c in range(3):                  # the spatial weights first: they leave fewer rows for the angular operator
                t = torch.matmul(Wc[:, c], x[..., c].to(Wc.dtype))                      # [P, so, n_in]
                y = K.apply(c, t) if isinstance(K, RotationOperator) else torch.matmul(t.to(K.dtype), K[c].T)   # [P, so, n_out]
                y = y.view(len(pp), s_out * s_out, NB, a_out * a_out).permute(0, 2, 1, 3)
                outv[pp, ..., c] += y.to(outv.dtype)
    return out


def response_block(x, patches, operators, spatial, a_out):
    """Differentiable S on patches that share their lattices: x [n, NB, s_in^2, a_in^2, 3] (incident moments of
    `patches`) -> [n, NB, s_out^2, a_out^2, 3]. spatial: an object with ``blocks``; the blocks whose spatial nodes are
    those of x (and whose patches include these) are applied with the operator of (group, a_in, a_out)."""
    n, NB, si, ai, _ = x.shape
    s_in, a_in = round(math.sqrt(si)), round(math.sqrt(ai))
    xt = x.permute(0, 2, 1, 3, 4).reshape(n, si, NB * ai, 3)
    y = None
    for g, gp, W, b_in, b_out in spatial.blocks:
        if g < 0 or b_in != s_in:
            continue
        hit = torch.searchsorted(gp, patches).clamp(max=len(gp) - 1) if _sorted(gp) else None
        if hit is None:
            row = torch.full((int(max(gp.max(), patches.max())) + 1,), -1, dtype=torch.long, device=x.device)
            row[gp] = torch.arange(len(gp), device=x.device)
            r = row[patches]
        else:
            r = torch.where(gp[hit] == patches, hit, torch.full_like(hit, -1))
        sel = torch.nonzero(r >= 0)[:, 0]
        if len(sel) == 0:
            continue
        if y is None:
            y = x.new_zeros(n, b_out * b_out, NB * a_out * a_out, 3)
        elif y.shape[1] != b_out * b_out:
            raise ValueError("Patches of more than one outgoing spatial lattice")
        Wc, K = W[r[sel]], operator_for(operators, g, a_in, a_out, NB, W.device)
        for c in range(3):
            t = K.apply(c, xt[sel, :, :, c]) if isinstance(K, RotationOperator) else torch.matmul(xt[sel, :, :, c], K[c].T)
            y[sel, :, :, c] = y[sel, :, :, c] + torch.matmul(Wc[:, c], t)
    if y is None:
        return None
    return y.view(n, -1, NB, a_out * a_out, 3).permute(0, 2, 1, 3, 4)


def _sorted(x):
    return len(x) < 2 or bool((x[1:] > x[:-1]).all())


def response_rows(x, patches, operators, spatial):
    """Differentiable S on a chunk of patches: x [n, NB, s_in^2, a_in^2, 3] (incident moments of `patches`) ->
    [n, NB, s_out^2, a_out^2, 3]. Same operator as apply_response."""
    n, NB, si, ai, _ = x.shape
    any_K = next(iter(operators.values()))
    ao = any_K.shape[1] // NB
    so = spatial.s_out * spatial.s_out
    P = int(patches.max()) + 1 if len(patches) else 0
    y = x.new_zeros(n, so, NB * ao, 3)
    xt = x.permute(0, 2, 1, 3, 4).reshape(n, si, NB * ai, 3)
    for g, (gp, W) in spatial.groups.items():
        if g < 0:
            continue
        row = torch.full((max(P, int(gp.max()) + 1),), -1, dtype=torch.long, device=x.device)
        row[gp] = torch.arange(len(gp), device=x.device)
        r = row[patches]
        sel = torch.nonzero(r >= 0)[:, 0]
        if len(sel) == 0:
            continue
        Wc, K = W[r[sel]], operators[g]
        for c in range(3):
            t = torch.matmul(xt[sel, :, :, c], K[c].T)                                   # [m, si, NB * ao]
            y[sel, :, :, c] = y[sel, :, :, c] + torch.matmul(Wc[:, c], t)
    return y.view(n, so, NB, ao, 3).permute(0, 2, 1, 3, 4)
