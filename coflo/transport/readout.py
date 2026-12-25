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


def _join_pole(row, nz, nphi, sizes, north):
    """Moments on the row of spatial nodes that collapses to a pole of a sphere face, [nu, NB, ns0, NA, 3] (after the
    joins along u and of the direction bins) -> the joined moments (see the module text)."""
    ns0, _, na0, na1 = sizes
    nu = row.shape[0]
    K, M = nu * (ns0 - 1), nphi * (na1 - 1)                 # distinct nodes along u and along phi
    x = row.reshape(nu, nz, nphi, ns0, na0, na1, 3).to(torch.float64)
    # full-hat moments of the distinct nodes: a shared node holds half of its hat's moment on each side
    d = x[:, :, :, :ns0 - 1, :, :na1 - 1].clone()
    d[:, :, :, 0] *= 2
    d[:, :, :, :, :, 0] *= 2
    d = d.permute(0, 3, 1, 4, 2, 5, 6).reshape(K, nz, na0, M, 3)
    # node k at u = k / K reads F at its local phi index m as F(m + t_k)
    t = torch.arange(K, dtype=torch.float64, device=row.device) * (M / K) * (-1.0 if north else 1.0)
    j, f = torch.floor(t), t - torch.floor(t)
    omega = 2 * math.pi * torch.arange(M // 2 + 1, dtype=torch.float64, device=row.device) / M
    sigma = torch.polar(torch.ones_like(omega)[None], omega[None] * j[:, None]) \
        * ((1 - f)[:, None] + f[:, None] * torch.polar(torch.ones_like(omega), omega)[None])       # [K, frequencies]
    sigma = sigma.view(K, 1, 1, -1, 1)
    D = torch.fft.rfft(d, dim=3)
    F = (sigma.conj() * D).sum(0, keepdim=True) / (sigma.abs() ** 2).sum(0, keepdim=True)
    d = torch.fft.irfft(sigma * F, n=M, dim=3)
    d = d.reshape(nu, ns0 - 1, nz, na0, nphi, na1 - 1, 3).permute(0, 2, 4, 1, 3, 5, 6).clone()
    d[:, :, :, 0] *= .5
    d[:, :, :, :, :, 0] *= .5
    x[:, :, :, :ns0 - 1, :, :na1 - 1] = d
    x[:, :, :, :ns0 - 1, :, na1 - 1] = x[:, :, :, :ns0 - 1, :, 0].roll(-1, dims=2)
    x[:, :, :, ns0 - 1] = x[:, :, :, 0].roll(-1, dims=0)
    return x.reshape(row.shape).to(row.dtype)


def assemble_values(values, carrier, sizes, patches=None, chunk=256, reconstruct=False, poles=False):
    """In place on the moments of an outgoing state: values [n_patches * NB * per, 3] for all carrier patches, or for
    the given patches (sorted, whole faces; faces only partly present are left as they are). Returns values.
    ``reconstruct`` adds the edge reconstruction of mesh faces, ``poles`` the join at the poles of sphere faces (see
    the module text)."""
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
    share = torch.ones(na1, dtype=values.dtype, device=values.device)    # node measures along phi on the normal's edge
    share[0] = share[-1] = .5
    share = (share / (carrier.nphi * (na1 - 1))).view(1, 1, 1, na1, 1)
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
        normal = blk[:, carrier.nz - 1, :, :, na0 - 1]                    # [patches, sectors, spatial, na1, 3]
        normal.copy_(normal.sum((1, 3), keepdim=True) * share)
    for f, k0 in first.items() if poles else ():                         # after the joins above
        _i, kind, _o, _eu, _ev, nu, nv = carrier._faces[f]
        if kind == "sphere":
            face = v[k0:k0 + nu * nv].view(nv, nu, NB, ns0, ns1, NA, 3)
            face[0, :, :, :, 0] = _join_pole(face[0, :, :, :, 0], carrier.nz, carrier.nphi, sizes, north=False)
            face[nv - 1, :, :, :, ns1 - 1] = _join_pole(face[nv - 1, :, :, :, ns1 - 1], carrier.nz, carrier.nphi, sizes,
                                                        north=True)
    return values


def assembled(field):
    """The field with its moments replaced in place by the assembled readout moments (returns the same object). A
    read state (coflo.transport.material_readout.MaterialField) assembles its own blocks of rows."""
    if hasattr(field, "assemble"):
        return field.assemble()
    assemble_values(field.values, field.carrier, field.lattice.sizes)
    return field
