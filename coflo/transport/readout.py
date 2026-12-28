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
  faces stay discontinuous. Grid edges that collapse to a point (the sphere's poles) are left as they are unless
  ``poles`` is asked for (below). The patches of a mesh surface (coflo.geometry.mesh) are left as they are spatially:
  their neighbours are not a grid;
- angular: neighbouring direction bins of one address (sectors wrap in phi; ring edges are weighted by the rings'
  projected solid angles), and the surface normal, where every sector of the last ring meets: all nodes on that edge
  are the one direction n. The horizon is left as it is.
Frames are a function of the surface point on these faces, so a shared edge has the same local direction on both
sides.

Poles of a sphere face (WL146C, ``poles=True``; not the default). The grid edge that collapses to a pole is one
surface point for every node along u, but the local frame there turns with the azimuth: the tangent is the azimuthal
one, so the same world direction has the local azimuth phi -/+ u (south / north pole) at the node at u. The nodes of
that edge are therefore one function F of the direction in a frame fixed at the pole, seen by the node at u as F
shifted in phi by u. The join replaces the moments on the edge by the nearest such set (least squares over all nodes
of the edge, solved per frequency in phi; a shift between lattice nodes is the linear interpolation the lattice
itself uses). It is a projection: linear, idempotent, flux conserving, and it leaves a set that already is of that
form unchanged.
What it trades: left apart, the nodes of the edge hold one value per meridian, each the state at the centroid of its
one-sided hat (a third of the node spacing away from the pole), so a camera that looks at a pole sees their bias and
their noise as wedges and arcs around it; joined, the edge is one value, which is right where the state changes
little over the polar patches and wrong where it changes much there. A polar patch is wide: the first node spacing
spans 24 degrees of the sphere with 6 patch rows and 29 degrees with 4. Measured (Playground, 2026-12-25): on the
sss sphere, whose pole faces the camera, the join removes the pattern and lowers the seed-to-seed difference near
the pole from 1.8 % to 0.5 %; on the diffuse sphere of the area-light room, whose lower pole is lit from the side by
the floor's reflection of the light, it more than doubles the value read near that pole (seen in the floor's
reflection; the path-traced image agrees with the nodes left apart).

Mesh faces (WL141) have no grid, so their shared nodes are found geometrically (``node_correspondence``): spatial
lattice nodes are one degree of freedom when they are the same surface point with the same local frame, on the same
surface and side. Nodes of different surfaces, of the two sides of a surface, or with different frames (a crease, or a
chart whose tangent turns there) stay apart. Their moments are summed and spread back in proportion to the physical node
measures (patch area times the node mass of the chart), which reduces to the average above for equal measures.

Patches of one atlas chart (coflo.geometry.atlas, WL141A) share the lattice lines of the chart's grid. Where such a
line runs along mesh edges, the conditional area fraction of a node is taken from the triangles of either side, so the
nodes of the two patches lie a small share of the node spacing apart, and the interpolated normals differ by up to the
normal-split angle. Inside one chart of a mesh with vertex normals these are the same degree of freedom: they are
joined within ``JOIN_OFFSET`` of the node spacing and ``CHART_FRAME_TOLERANCE`` between the frames. Nodes of
different charts, of packed patches and of meshes without vertex normals keep the strict test above.

Mesh patches also have lattice edges with no corresponding node on the other side: where patches of different normal
classes meet, where a neighbour's chart has another extent, and on collapsed chart edges. There the lumped value is the
field at the centroid of a one-sided hat, not at the node, on both sides independently. The edge reconstruction
(``reconstruct=True``) replaces such a node value by the linear extrapolation of the lumped values of the node and of
the next node inwards, from their centroids to the node. It is second-order accurate at the edge like the joined
nodes, uses the two nodes of one patch only, never crosses an edge, and leaves a value at zero where the extrapolation
would change its sign. It is a reconstruction: unlike the assembly it does not conserve the total flux exactly.

Only camera readout uses this. Transport operators keep consuming the moments themselves.
"""

import math

import torch

from ..physical.cuda_kernel import on_host

POSITION_TOLERANCE = 1e-6        # of sqrt(patch area): two lattice nodes closer than this are the same surface point
FRAME_TOLERANCE = 1e-3           # radians between the local frames (normal and tangent) of nodes that are joined
FRAME_INSET = 1e-5               # chart units: frames are compared just inside each patch (the limit from the inside)
COVER = 0.3                      # cosine: a member lies across a lattice edge when its inward direction points out of it
JOIN_OFFSET = 0.02               # of the node spacing: nodes of one smooth atlas chart closer than this are one point
JOIN_SHIFTS = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.0, 0.25), (0.0, 0.5, 0.75))   # staggered cells of that test
CHART_FRAME_TOLERANCE = 0.05     # radians between the frames of such nodes (normals may differ by the split angle)


def _components(*keys):
    """Labels of the connected components of the union of partitions given by integer key rows."""
    n = len(keys[0])
    label = torch.arange(n, device=keys[0].device)
    groups = [torch.unique(k, dim=0, return_inverse=True)[1] for k in keys]
    while True:
        new = label
        for g in groups:
            low = torch.full((int(g.max()) + 1,), n, dtype=torch.long, device=g.device).scatter_reduce(0, g, new, "amin")
            new = low[g]
        if bool((new == label).all()):
            return label
        label = new


def node_correspondence(carrier, size):
    """Spatial lattice nodes of mesh faces that are one degree of freedom, and the lattice edges that have none.

    Returns a dict, cached on the carrier per lattice size (the test is rigid-invariant; surfaces are never joined with
    each other):
    - ``patch``, ``node`` (= iu * size + iv), ``group``, ``measure`` (float64): the members of every group with at least
      two members, sorted by group. A group is one surface point with one local frame, on one surface and side. A
      patch that has several nodes at the point (a chart edge collapsed to a point) is not a member: its nodes there
      are the limits along different directions of the chart and stay separate degrees of freedom.
    - ``open``: per spatial axis (0: u, 1: v) the tuple (patch, node, inner, gain, loss) of the boundary nodes whose
      lattice edge on that axis has no member patch on its other side. ``inner`` is the next node inwards; the edge
      reconstruction of ``assemble_values`` is ``gain * moment - loss * inner moment``.
    """
    cache = carrier.__dict__.setdefault("_node_correspondence", {})
    if size in cache:
        return cache[size]
    dev = carrier.device
    DT = torch.float64
    mesh = [f for f, face in enumerate(carrier._faces) if face[1] == "mesh"]
    empty = torch.empty(0, dtype=torch.long, device=dev)
    none = torch.empty(0, dtype=DT, device=dev)
    result = dict(patch=empty, node=empty, group=empty, measure=none, open=((empty, empty, empty, none, none),) * 2)
    if mesh and size >= 2:
        patch = torch.cat([torch.arange(carrier.face_base[f], carrier.face_base[f + 1], device=dev) for f in mesh])
        edge = torch.tensor([(i, j) for i in range(size) for j in range(size) if i in (0, size - 1) or j in (0, size - 1)],
                            device=dev)
        pat = patch.repeat_interleave(len(edge))
        ij = edge.repeat(len(patch), 1)
        m = len(pat)
        on = (ij == 0) | (ij == size - 1)                                   # [m, 2] the axes whose lattice edge holds the node
        inner_ij = torch.where(ij == 0, torch.ones_like(ij), torch.where(ij == size - 1, torch.full_like(ij, size - 2), ij))
        half = torch.full((m, 2), .5, dtype=DT, device=dev)
        zero = torch.zeros_like(pat)
        surface = carrier.patch_surface[pat]

        def position(i, j):
            uv = torch.stack((i, j), -1).to(DT) / (size - 1)
            return carrier.rays(pat, zero, torch.cat((uv, half), -1))[0]
        point = position(ij[:, 0], ij[:, 1])
        inside = (position(inner_ij[:, 0], ij[:, 1]), position(ij[:, 0], inner_ij[:, 1]))
        uv = ij.to(DT) / (size - 1)
        near, _, _ = carrier.rays(pat, zero, torch.cat((uv.clamp(FRAME_INSET, 1 - FRAME_INSET), half), -1))
        _, _, _, t, _, n = carrier.locate(surface, near, patch=pat)
        # poses differ per surface: compare in a frame fixed to the surface (world minus the surface's pose)
        local, lt, ln = torch.zeros_like(point), torch.zeros_like(t), torch.zeros_like(n)
        out = [torch.zeros_like(point), torch.zeros_like(point)]            # outward direction of each lattice edge
        for i in torch.unique(surface).tolist():
            rows = surface == i
            _, to_world, to_rest = carrier._rest(i)
            local[rows] = point[rows] @ to_rest[:3, :3].T + to_rest[:3, 3]
            lt[rows], ln[rows] = t[rows] @ to_rest[:3, :3].T, n[rows] @ to_rest[:3, :3].T
            chart_i = carrier._charts[i][0]
            if getattr(chart_i, "sweep", None) == "atlas":
                # atlas nodes are compared within a share of the node spacing, not at the same point, so the test
                # must not see the rounding of the pose: positions and frames come from the chart, in its rest frame
                idx = torch.nonzero(rows)[:, 0]
                own = pat[idx] - carrier.face_base[carrier._surface_faces[i][0]]
                local[idx] = chart_i.points(own, uv[idx, 0], uv[idx, 1])[0]
                inset = uv[idx].clamp(FRAME_INSET, 1 - FRAME_INSET)
                _, lt[idx], ln[idx] = chart_i.points(own, inset[:, 0], inset[:, 1])
            for k in (0, 1):
                out[k][rows] = (point[rows] - inside[k][rows]) @ to_rest[:3, :3].T
        for k in (0, 1):
            out[k] = out[k] / torch.linalg.norm(out[k], dim=-1, keepdim=True).clamp_min(1e-300) * on[:, k:k + 1]
        inward = -(out[0] + out[1])
        inward = inward / torch.linalg.norm(inward, dim=-1, keepdim=True).clamp_min(1e-300)
        tol = (POSITION_TOLERANCE * torch.sqrt(carrier.patch_area[pat])).median()
        side = carrier.patch_side[pat].long()
        ka = torch.cat((surface[:, None], side[:, None], (local / tol).round().long()), 1)
        kb = torch.cat((surface[:, None], side[:, None], (local / tol + .5).round().long()), 1)
        keys = [ka, kb]
        chart = getattr(carrier, "patch_chart", None)
        chart = None if chart is None else chart[pat]
        loose = None
        if chart is not None and bool((chart >= 0).any()):
            # patches of one atlas chart share lattice lines; where such a line runs along mesh edges, the conditional
            # area fraction is taken from the triangles of either side, so the nodes of the two patches lie a small
            # share of the node spacing apart. They are the same degree of freedom.
            loose = (chart >= 0) & carrier.patch_smooth[pat]
            step = torch.sqrt(carrier.patch_area[pat]) / (size - 1)
            low = torch.full((int(chart.max()) + 1,), float("inf"), dtype=DT, device=dev)
            low = low.scatter_reduce(0, chart.clamp_min(0), torch.where(chart >= 0, step, torch.full_like(step, float("inf"))), "amin")
            wide = JOIN_OFFSET * low[chart.clamp_min(0)]
            own = -1 - torch.arange(m, device=dev)                           # nodes outside atlas charts join nothing here
            for shift in JOIN_SHIFTS:
                cell = (local / wide[:, None] + torch.tensor(shift, dtype=DT, device=dev)).round().long()
                cell = torch.where((chart >= 0)[:, None], cell, own[:, None].expand(-1, 3))
                keys.append(torch.cat((torch.where(chart >= 0, chart, own)[:, None], side[:, None], cell), 1))
        label = _components(*keys)                                           # one label per surface point and side
        # frames: within a point, the nodes that agree with the first node not yet classed form a class
        index = torch.arange(m, device=dev)
        cls = torch.full((m,), -1, dtype=torch.long, device=dev)
        left = torch.ones(m, dtype=torch.bool, device=dev)
        rounds = 8
        for r in range(rounds):
            if not bool(left.any()):
                break
            first = torch.full((m,), m, dtype=torch.long, device=dev).scatter_reduce(0, label[left], index[left], "amin")[label]
            ref = first.clamp_max(m - 1)
            bound = math.cos(FRAME_TOLERANCE)
            if loose is not None:                                            # frames are continuous inside a smooth chart
                bound = torch.where(loose & loose[ref] & (chart == chart[ref]), math.cos(CHART_FRAME_TOLERANCE), bound)
            agree = left & (first < m) & ((ln * ln[ref]).sum(-1) > bound) & ((lt * lt[ref]).sum(-1) > bound)
            cls[agree] = label[agree] * rounds + r
            left = left & ~agree
        # a patch with several nodes in a class (collapsed chart edge) is not a member
        key = cls * (carrier.NP + 1) + pat
        _, inverse, count = torch.unique(key, return_inverse=True, return_counts=True)
        member = (cls >= 0) & (count[inverse] == 1)
        _, inverse, count = torch.unique(torch.where(member, cls, -1 - index), return_inverse=True, return_counts=True)
        member = member & (count[inverse] > 1)
        rows = torch.nonzero(member)[:, 0]
        rows = rows[torch.argsort(cls[rows], stable=True)]
        _, dense, sizes = torch.unique_consecutive(cls[rows], return_inverse=True, return_counts=True)
        mass = carrier.node_mass(size) if hasattr(carrier, "node_mass") else None
        axis = torch.full((size,), 1 / (size - 1), dtype=DT, device=dev)
        axis[0] *= .5
        axis[-1] *= .5
        mass_u = axis[None, :].expand(carrier.NP, size) if mass is None else mass
        mu = mass_u[pat, ij[:, 0]] * axis[ij[:, 1]] * carrier.patch_area[pat]
        # which lattice edges of a member have another member on their other side
        covered = torch.zeros((m, 2), dtype=torch.bool, device=dev)
        if len(rows):
            K = int(sizes.max())
            start = torch.cumsum(sizes, 0) - sizes
            slot = torch.arange(len(rows), device=dev) - start[dense]
            table = torch.full((len(sizes), K), -1, dtype=torch.long, device=dev)
            table[dense, slot] = rows
            live = table >= 0
            tc = table.clamp_min(0)
            e = inward[tc] * live[..., None]                                 # [G, K, 3]
            for k in (0, 1):
                dot = torch.einsum("gkx,gjx->gkj", out[k][tc], e)           # [G, K (node), K (other)]
                dot = dot.masked_fill(torch.eye(K, dtype=torch.bool, device=dev)[None], -1.0)
                hit = (dot > COVER).any(-1) & live
                covered[tc[hit], k] = True
        centre = carrier.node_centroid(size) if hasattr(carrier, "node_centroid") else None
        plain = torch.arange(size, dtype=DT, device=dev) / (size - 1)
        plain[0], plain[-1] = 1 / (3 * (size - 1)), 1 - 1 / (3 * (size - 1))
        centre_u = plain[None, :].expand(carrier.NP, size) if centre is None else centre
        opened = []
        for k in (0, 1):
            sel = torch.nonzero(on[:, k] & ~covered[:, k])[:, 0]
            if size < 3:
                sel = sel[:0]
            p_, i_, j_ = pat[sel], ij[sel, 0], ij[sel, 1]
            at, inn = (i_, inner_ij[sel, 0]) if k == 0 else (j_, inner_ij[sel, 1])
            if k == 0:
                c_at, c_in = centre_u[p_, at], centre_u[p_, inn]
                has = mass_u[p_, inn] > 0                # an inner node without area gives nothing to extrapolate from
                ratio = torch.where(has, mass_u[p_, at] / mass_u[p_, inn].clamp_min(1e-300), torch.zeros_like(c_at))
            else:
                c_at, c_in = plain[at], plain[inn]
                ratio = axis[at] / axis[inn]
            node_at = at.to(DT) / (size - 1)
            alpha = ((c_at - node_at) / (c_in - c_at)).clamp(-2.0, 2.0)     # extrapolation from the centroids to the node
            if k == 0:
                alpha = torch.where(has, alpha, torch.zeros_like(alpha))
            node = i_ * size + j_
            inner = (inn * size + j_) if k == 0 else (i_ * size + inn)
            opened.append((p_, node, inner, 1 + alpha, alpha * ratio))
        result = dict(patch=pat[rows], node=ij[rows, 0] * size + ij[rows, 1], group=dense, measure=mu[rows],
                      open=tuple(opened))
    cache[size] = result
    return result


def _assemble_mesh(v, carrier, sizes, row_of, reconstruct=False, budget=1 << 28):
    """Sum the moments of corresponding spatial nodes and spread them back by node measure. v: [rows, NB, ns0 * ns1,
    NA, 3] view of the state; row_of(patch) -> row of v or -1. With ``reconstruct``, the nodes on lattice edges that
    have no member on the other side are first replaced by the linear extrapolation of the lumped values to the edge."""
    if sizes[0] != sizes[1]:
        raise ValueError("Mesh faces need a spatial lattice with equal node counts on both axes")
    table = node_correspondence(carrier, sizes[0])
    per = v.shape[1] * v.shape[3] * 3
    step = max(1, budget // (per * 8))
    if reconstruct:
        for patch, node, inner, gain, loss in table["open"]:
            row = row_of(patch)
            keep = row >= 0
            row, node, inner, gain, loss = row[keep], node[keep], inner[keep], gain[keep], loss[keep]
            for s in range(0, len(row), step):
                sl = slice(s, s + step)
                old = v[row[sl], :, node[sl]].to(torch.float64)
                new = old * gain[sl].view(-1, 1, 1, 1) - v[row[sl], :, inner[sl]].to(torch.float64) * loss[sl].view(-1, 1, 1, 1)
                v[row[sl], :, node[sl]] = torch.where(new * old < 0, torch.zeros_like(new), new).to(v.dtype)
    patch, node, group, mu = table["patch"], table["node"], table["group"], table["measure"]
    if not len(patch):
        return
    row = row_of(patch)
    present = torch.zeros(int(group.max()) + 1, dtype=torch.bool, device=v.device).index_fill_(0, group[row < 0], True)
    live = ~present[group]                                   # groups with every member present
    row, node, group, mu = row[live], node[live], group[live], mu[live]
    if not len(row):
        return
    start = 0
    while start < len(row):
        stop = min(start + step, len(row))
        if stop < len(row):                                  # never cut a group
            stop = int(torch.nonzero(group[start:stop] != group[stop])[:, 0][-1]) + start + 1 if bool(
                (group[start:stop] != group[stop]).any()) else int(torch.nonzero(group == group[stop])[:, 0][-1]) + 1
        sl = slice(start, stop)
        g = group[sl] - group[start]
        block = v[row[sl], :, node[sl]].to(torch.float64)                                   # [m, NB, NA, 3]
        total = torch.zeros((int(g.max()) + 1,) + block.shape[1:], dtype=torch.float64, device=v.device).index_add_(0, g, block)
        weight = torch.zeros(int(g.max()) + 1, dtype=torch.float64, device=v.device).index_add_(0, g, mu[sl])
        share = torch.where(weight[g] > 0, mu[sl] / weight[g].clamp_min(1e-300), torch.zeros_like(mu[sl]))
        v[row[sl], :, node[sl]] = (total[g] * share.view(-1, 1, 1, 1)).to(v.dtype)
        start = stop


_TURNS = {}                       # what _pole_turns gives, by its arguments


def _pole_turns(K, M, north, device):
    """For poles (north: a tuple of bools): sigma [poles, K, 1, 1, frequencies, 1], what the shift of the K nodes along u does to
    the frequencies of M nodes along phi, and the weights of the nodes' mean, conj(sigma) / sum |sigma|^2."""
    key = (K, M, north, str(device))
    if key not in _TURNS:
        DT = torch.float64
        sign = torch.tensor([-1. if n else 1. for n in north], dtype=DT, device=device)[:, None]
        t = torch.arange(K, dtype=DT, device=device) * (M / K) * sign       # node k at u = k / K reads F at its local phi index m as F(m + t_k)
        j, f = torch.floor(t)[..., None], (t - torch.floor(t))[..., None]
        omega = 2 * math.pi * torch.arange(M // 2 + 1, dtype=DT, device=device) / M
        one = torch.ones_like(omega)
        sigma = torch.polar(one.expand(len(north), K, -1), omega * j) * ((1 - f) + f * torch.polar(one, omega))
        sigma = sigma.view(len(north), K, 1, 1, -1, 1)
        _TURNS[key] = sigma, sigma.conj() / (sigma.abs() ** 2).sum(1, keepdim=True)
    return _TURNS[key]


def _join_poles(rows, nz, nphi, sizes, north):
    """Moments on rows of spatial nodes that collapse to a pole of a sphere face, [poles, nu, NB, ns0, NA, 3] (after the joins
    along u and of the direction bins) -> the joined moments (see the module text). north: a bool for every pole."""
    ns0, _, na0, na1 = sizes
    P, nu = rows.shape[:2]
    K, M = nu * (ns0 - 1), nphi * (na1 - 1)                 # distinct nodes along u and along phi
    x = rows.reshape(P, nu, nz, nphi, ns0, na0, na1, 3).to(torch.float64)
    # full-hat moments of the distinct nodes: a shared node holds half of its hat's moment on each side
    shares = x.new_ones((ns0 - 1, 1, na1 - 1, 1))
    shares[0] *= 2
    shares[:, :, 0] *= 2
    d = (x[:, :, :, :, :ns0 - 1, :, :na1 - 1] * shares).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(P, K, nz, na0, M, 3)
    sigma, mean = _pole_turns(K, M, tuple(north), rows.device)
    F = (mean * torch.fft.rfft(d, dim=4)).sum(1, keepdim=True)
    d = torch.fft.irfft(sigma * F, n=M, dim=4)
    x[:, :, :, :, :ns0 - 1, :, :na1 - 1] = d.view(P, nu, ns0 - 1, nz, na0, nphi, na1 - 1, 3).permute(0, 1, 3, 5, 2, 4, 6, 7) / shares
    x[:, :, :, :, :ns0 - 1, :, na1 - 1] = x[:, :, :, :, :ns0 - 1, :, 0].roll(-1, dims=3)
    x[:, :, :, :, ns0 - 1] = x[:, :, :, :, 0].roll(-1, dims=1)
    return x.view(rows.shape).to(rows.dtype)


def _mean_pole(row):
    """``_join_poles`` for a state without direction, [nu, 1, ns0, 1, 3]: one function of the direction that is constant,
    so the nearest set is the mean over the distinct nodes along u."""
    full = row[:, :, :-1].to(torch.float64).clone()                          # node ns0 - 1 is node 0 of the next patch
    full[:, :, 0] *= 2                                                       # half of its hat's moment on each side
    row[:] = full.mean((0, 2), keepdim=True).to(row.dtype)
    row[:, :, 0] *= .5
    row[:, :, -1] *= .5


_SHARES = {}                      # what _direction_shares gives, by its arguments


def _direction_shares(nz, nphi, na1, dtype, device):
    """The shares by which join_directions deals out what it has joined: between the rings (the lower one's, the upper one's:
    by their projected solid angles) and along phi at the normal (by the nodes' measures)."""
    key = (nz, nphi, na1, dtype, str(device))
    if key not in _SHARES:
        ring = 2 * torch.arange(nz, dtype=dtype, device=device) + 1
        lower = (ring[:-1] / (ring[:-1] + ring[1:])).view(1, -1, 1, 1, 1, 1)
        share = torch.ones(na1, dtype=dtype, device=device)
        share[0] = share[-1] = .5
        _SHARES[key] = lower, 1 - lower, (share / (nphi * (na1 - 1))).view(1, 1, 1, na1, 1)
    return _SHARES[key]


def join_directions(blk):
    """In place on moments [patches, rings, sectors, spatial nodes, na0, na1, 3]: the nodes on shared edges of the
    direction bins of an address, and the surface normal, as one degree of freedom (see the module text)."""
    nz, nphi, na0, na1 = blk.shape[1], blk.shape[2], blk.shape[4], blk.shape[5]
    left, right = blk[..., na1 - 1, :], blk[..., 0, :]                    # sectors wrap in phi
    s = (left + right.roll(-1, dims=2)) * 0.5
    left.copy_(s)
    right.copy_(s.roll(1, dims=2))
    del s
    w, rest, share = _direction_shares(nz, nphi, na1, blk.dtype, blk.device)
    if nz > 1:
        top, bottom = blk[:, :, :, :, na0 - 1], blk[:, :, :, :, 0]
        s = top[:, :-1] + bottom[:, 1:]
        top[:, :-1] = s * w
        bottom[:, 1:] = s * rest
        del s
    normal = blk[:, nz - 1, :, :, na0 - 1]                                # [patches, sectors, spatial, na1, 3]
    normal.copy_(normal.sum((1, 3), keepdim=True) * share)


def joined_patches(carrier, patches):
    """[n] (sorted) these patches and all whose nodes the assembled readout joins with theirs: on a grid face the eight
    around each (u wraps on a sphere face) and beside a pole of a sphere face its whole row of patches; a mesh face as a
    whole. With the rows of all of them, the nodes of the given patches are joined as on whole faces."""
    held = torch.zeros(carrier.NP, dtype=torch.bool, device=carrier.device)
    held[patches] = True
    out = torch.zeros_like(held)
    for f in torch.unique(carrier.patch_face[patches]).tolist():
        _i, kind, _o, _eu, _ev, nu, nv = carrier._faces[f]
        rows = slice(carrier.face_base[f], carrier.face_base[f + 1])
        if kind == "mesh":
            out[rows] = True
            continue
        on = held[rows].view(nv, nu).clone()
        if kind == "sphere":
            for pole in (0, nv - 1):
                on[pole] |= on[pole].any()
        wide = on.clone()
        if kind == "sphere":
            wide |= on.roll(1, 1) | on.roll(-1, 1)
        else:
            wide[:, 1:] |= on[:, :-1]
            wide[:, :-1] |= on[:, 1:]
        on = wide.clone()
        wide[1:] |= on[:-1]
        wide[:-1] |= on[1:]
        out[rows] = wide.reshape(-1)
    return torch.nonzero(out)[:, 0]


def _present(carrier, patches):
    """The faces of a state that has rows for these patches alone: ({face: its first row} of the whole faces, whose rows
    lie together in the face's order; {face: [nv, nu] the row of every patch, -1 without one} of the other grid faces)."""
    at = on_host(patches)
    index = {p: k for k, p in enumerate(at.tolist())}
    whole, some = {}, {}
    for f in sorted(set(on_host(carrier.patch_face)[at].tolist())):
        b0, b1 = carrier.face_base[f], carrier.face_base[f + 1]
        rows = [index.get(p, -1) for p in range(b0, b1)]
        if rows[0] >= 0 and all(r == rows[0] + k for k, r in enumerate(rows)):
            whole[f] = rows[0]
        elif carrier._faces[f][1] != "mesh":
            nu, nv = carrier._faces[f][5:7]
            some[f] = torch.tensor(rows, dtype=torch.long, device=patches.device).view(nv, nu)
    return whole, some


def _join_some(v, grid, wraps):
    """The joins between the patches of a grid face that have rows in v [rows, NB, ns0, ns1, NA, 3]; grid: _present()."""
    nv, nu = grid.shape
    if nu > 1:
        ia = torch.arange(nu if wraps else nu - 1, device=grid.device)
        a, b = grid[:, ia], grid[:, (ia + 1) % nu]
        both = (a >= 0) & (b >= 0)
        a, b = a[both], b[both]
        s = (v[a, :, -1] + v[b, :, 0]) * 0.5
        v[a, :, -1] = s
        v[b, :, 0] = s
    if nv > 1:
        a, b = grid[:-1], grid[1:]
        both = (a >= 0) & (b >= 0)
        a, b = a[both], b[both]
        s = (v[a, :, :, -1] + v[b, :, :, 0]) * 0.5
        v[a, :, :, -1] = s
        v[b, :, :, 0] = s


def assemble_values(values, carrier, sizes, patches=None, chunk=256, reconstruct=False, poles=False, directions=True, present=None):
    """In place on the moments of an outgoing state: values [n_patches * NB * per, 3] for all carrier patches, or for
    the given patches (sorted). Returns values. On a face of which only some patches have rows, the ones that have are
    joined with each other (joined_patches: which rows a patch needs to end as on the whole face); a mesh face that is
    only partly there is left as it is.
    ``reconstruct`` adds the edge reconstruction of mesh faces, ``poles`` the join at the poles of sphere faces (see
    the module text). directions=False: the joins between patches alone (the joins between the direction bins act on
    each patch by itself and commute with them, so they can be part of a response, coflo.transport.split_states).
    sizes (ns0, ns1): a state without direction, values [n_patches * ns0 * ns1, 3]. present: _present(carrier, patches), for a
    caller that keeps it."""
    plain = len(sizes) == 2
    ns0, ns1, na0, na1 = (*sizes, 1, 1) if plain else sizes
    NB, NA = 1 if plain else carrier.NB, na0 * na1
    n_rows = carrier.NP if patches is None else len(patches)
    v = values.view(n_rows, NB, ns0, ns1, NA, 3)
    if patches is None:
        first, some = {f: carrier.face_base[f] for f in range(len(carrier._faces))}, {}
    else:
        first, some = _present(carrier, patches) if present is None else present
    if any(carrier._faces[f][1] == "mesh" for f in first):
        lookup = torch.full((carrier.NP,), -1, dtype=torch.long, device=values.device)
        for f, k0 in first.items():
            if carrier._faces[f][1] == "mesh":
                b0, b1 = carrier.face_base[f], carrier.face_base[f + 1]
                lookup[b0:b1] = torch.arange(k0, k0 + b1 - b0, device=values.device)
        _assemble_mesh(values.view(n_rows, NB, ns0 * ns1, NA, 3), carrier, sizes, lambda p: lookup[p], reconstruct)
    for f, k0 in first.items():
        _i, kind, _o, _eu, _ev, nu, nv = carrier._faces[f]
        if kind == "mesh":                     # joined above by node correspondence
            continue
        face = v[k0:k0 + nu * nv].view(nv, nu, NB, ns0, ns1, NA, 3)   # equal patch areas within a face
        if nu > 1:
            left, right = face[:, :, :, ns0 - 1], face[:, :, :, 0]
            if kind == "sphere":
                s = (left + right.roll(-1, 1)) * 0.5
                left.copy_(s)
                right.copy_(s.roll(1, 1))
            else:
                s = (left[:, :-1] + right[:, 1:]) * 0.5
                left[:, :-1] = s
                right[:, 1:] = s
            del s
        if nv > 1:
            top, bottom = face[:, :, :, :, ns1 - 1], face[:, :, :, :, 0]
            s = (top[:-1] + bottom[1:]) * 0.5
            top[:-1] = s
            bottom[1:] = s
            del s
    for f, grid in some.items():
        _join_some(v, grid, carrier._faces[f][1] == "sphere")
    if directions and not plain:
        a = values.view(n_rows, carrier.nz, carrier.nphi, ns0 * ns1, na0, na1, 3)
        for p0 in range(0, n_rows, chunk):
            join_directions(a[p0:p0 + chunk])
    if poles:
        join_at_poles(values, carrier, sizes, (first, some))             # after the joins above
    return values


def join_at_poles(values, carrier, sizes, present):
    """In place, the joins of assemble_values at the poles of sphere faces alone, on values that are joined otherwise. present: _present() of their rows."""
    plain = len(sizes) == 2
    ns0, ns1, na0, na1 = (*sizes, 1, 1) if plain else sizes
    v = values.view(-1, 1 if plain else carrier.NB, ns0, ns1, na0 * na1, 3)
    rings, (first, some) = [], present                                   # per face: rows of the patches around a pole, its node row
    for f, k0 in first.items():
        _i, kind, _o, _eu, _ev, nu, nv = carrier._faces[f]
        if kind == "sphere":
            rings.append([(slice(k0, k0 + nu), 0), (slice(k0 + (nv - 1) * nu, k0 + nv * nu), ns1 - 1)])
    for f, grid in some.items():
        if carrier._faces[f][1] == "sphere":
            rings.append([(grid[r], n) for r, n in ((0, 0), (len(grid) - 1, ns1 - 1)) if bool((grid[r] >= 0).all())])
    for ring in rings:
        if plain:
            for rows, n in ring:
                part = v[rows, :, :, n]
                _mean_pole(part)
                v[rows, :, :, n] = part
        elif ring:
            joined = _join_poles(torch.stack([v[rows, :, :, n] for rows, n in ring]), carrier.nz, carrier.nphi, sizes, [n > 0 for _, n in ring])
            for part, (rows, n) in zip(joined, ring):
                v[rows, :, :, n] = part
    return values


class FlatJoins:
    """What assemble_values does to a state without direction, for all of its faces in one step: the nodes that are joined, found
    once for the rows of a state (they hold no pose)."""

    def __init__(self, carrier, blocks, ns0, ns1, meshes=True):
        """blocks: [(first row, patches)] of the state; a block is joined with itself only. meshes=False: the mesh faces are left as they are, for a state whose borders on
        them somebody else joins (coflo.transport.borders)."""
        dev = carrier.device
        per = ns0 * ns1
        first, second = ([], []), ([], [])                                   # along u and along v
        rings, edges, groups, count = [], ([], []), [], 0
        i, j = torch.arange(ns0, device=dev), torch.arange(ns1, device=dev)

        def pair(axis, a, b, end, start):
            both = (a >= 0) & (b >= 0)
            first[axis].append((a[both][:, None] * per + end).reshape(-1))
            second[axis].append((b[both][:, None] * per + start).reshape(-1))
        for row, patches in blocks:
            whole, some = _present(carrier, patches)
            mesh = {f: k0 for f, k0 in whole.items() if carrier._faces[f][1] == "mesh"}
            if mesh and meshes:                                              # as _assemble_mesh
                if ns0 != ns1:
                    raise ValueError("Mesh faces need a spatial lattice with equal node counts on both axes")
                table = node_correspondence(carrier, ns0)
                lookup = torch.full((carrier.NP,), -1, dtype=torch.long, device=dev)
                for f, k0 in mesh.items():
                    b0, b1 = carrier.face_base[f], carrier.face_base[f + 1]
                    lookup[b0:b1] = torch.arange(row + k0, row + k0 + b1 - b0, device=dev)
                for axis, (patch, node, inner, gain, loss) in enumerate(table["open"]):
                    k = torch.nonzero(lookup[patch] >= 0)[:, 0]
                    at = lookup[patch[k]] * per
                    edges[axis].append((at + node[k], at + inner[k], gain[k][:, None], loss[k][:, None]))
                group, measure, at = table["group"], table["measure"], lookup[table["patch"]]
                if len(group):
                    size = int(group.max()) + 1
                    apart = torch.zeros(size, dtype=torch.bool, device=dev).index_fill_(0, group[at < 0], True)
                    k = torch.nonzero(~apart[group])[:, 0]                   # groups with every member present
                    total = torch.zeros(size, dtype=measure.dtype, device=dev).index_add_(0, group[k], measure[k])[group[k]]
                    share = torch.where(total > 0, measure[k] / total.clamp_min(1e-300), torch.zeros_like(total))
                    groups.append((at[k] * per + table["node"][k], group[k] + count, share[:, None]))
                    count += size
            for f, grid in [*whole.items(), *some.items()]:
                _i, kind, _o, _eu, _ev, nu, nv = carrier._faces[f]
                if kind == "mesh":
                    continue
                if not torch.is_tensor(grid):
                    grid = torch.arange(grid, grid + nu * nv, device=dev).view(nv, nu)
                grid = torch.where(grid >= 0, grid + row, grid)
                if nu > 1:
                    pair(0, *((grid, grid.roll(-1, 1)) if kind == "sphere" else (grid[:, :-1], grid[:, 1:])), (ns0 - 1) * ns1 + j, j)
                if nv > 1:
                    pair(1, grid[:-1], grid[1:], i * ns1 + ns1 - 1, i * ns1)
                if kind == "sphere":
                    rings += [grid[r][:, None] * per + i * ns1 + n for r, n in ((0, 0), (nv - 1, ns1 - 1)) if bool((grid[r] >= 0).all())]
        together = lambda parts: tuple(torch.cat(p) for p in zip(*parts))
        self.pairs = [(torch.cat(a), torch.cat(b)) for a, b in zip(first, second) if a]
        self.rings = rings
        self.edges = [together(e) for e in edges if e]                       # of mesh faces: (node, the next one inwards, gain, loss)
        self.groups, self.count = together(groups) if groups else None, count          # (node, its group, its share of the group)

    def __bool__(self):
        """Whether apply() without options changes anything."""
        return bool(self.pairs) or self.groups is not None

    def apply(self, values, poles=False, reconstruct=False):
        """In place on values [rows * ns0 * ns1, 3], or as many numbers a node as there are, but then without the options. poles, reconstruct: as for
        assemble_values."""
        double = torch.float64
        for at, inner, gain, loss in self.edges if reconstruct else ():
            old = values[at].to(double)
            new = old * gain - values[inner].to(double) * loss
            values[at] = torch.where(new * old < 0, torch.zeros_like(new), new).to(values.dtype)
        if self.groups is not None:
            at, group, share = self.groups
            total = torch.zeros((self.count, values.shape[1]), dtype=double, device=values.device).index_add_(0, group, values[at].to(double))
            values[at] = (total[group] * share).to(values.dtype)
        for a, b in self.pairs:
            s = (values[a] + values[b]) * 0.5
            values[a] = s
            values[b] = s
        for at in self.rings if poles else ():
            ring = values[at][:, None, :, None]                              # [nu, 1, ns0, 1, 3]
            _mean_pole(ring)
            values[at] = ring[:, 0, :, 0]


def assembled(field):
    """The field with its moments replaced in place by the assembled readout moments (returns the same object). A
    read state (coflo.transport.material_readout.MaterialField) assembles its own blocks of rows."""
    if hasattr(field, "assemble"):
        return field.assemble()
    assemble_values(field.values, field.carrier, field.lattice.sizes)
    return field
