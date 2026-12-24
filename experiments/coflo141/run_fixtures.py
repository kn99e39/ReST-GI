"""WL141 E1: synthetic contract fixtures (protocol 5.2). Writes fixtures.json.

    python run_fixtures.py --out DIR
"""
import argparse, json, math, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch
from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import FunctionalField
from coflo.transport.readout import assemble_values, node_correspondence
import repr141 as R
import fixtures141 as X

DEV = "cuda"
DT = torch.float64
IMPORTED = dict(chart="area", frame="reference", sweep="class")
CANDIDATE = dict(chart="linear", frame="object", sweep="tilt")
CHART_TENSORS = ("keys", "p_cls", "p_axes", "patch_area", "p_amin", "p_amax", "t_ab", "t_rho", "t_plane", "t_normal")


def wave():
    f = lambda x, y: 0.15 * np.sin(2.3 * x) * np.cos(1.7 * y)
    g = lambda x, y: (0.15 * 2.3 * np.cos(2.3 * x) * np.cos(1.7 * y), -0.15 * 1.7 * np.sin(2.3 * x) * np.sin(1.7 * y))
    return f, g


def fixtures():
    """name -> dict(surfaces=[(id, (V, F, N), two_sided)], size, scale (of the pose), extent)."""
    s1 = X.sheet(8, 1.0)
    return {
        "F1 plane": dict(surfaces=[("p", s1, False)], size=0.25, scale=1.7, extent=1.0),
        "F1e plane, equal patches": dict(surfaces=[("p", s1, False)], size=0.25, scale=1.0, extent=1.0),
        "F2 smooth open": dict(surfaces=[("w", X.sheet(48, 1.5, wave()), False)], size=0.25, scale=1.0, extent=1.5),
        "F3 closed smooth": dict(surfaces=[("s", X.icosphere(4, 0.5), False)], size=0.25, scale=1.0, extent=0.5),
        "F4 creases": dict(surfaces=[("c", X.cube(0.35), False)], size=0.35, scale=1.0, extent=0.35),
        "F4b creased rims": dict(surfaces=[("y", X.cylinder(0.35, 0.8), False)], size=0.25, scale=1.0, extent=0.4),
        "F5 material": dict(surfaces=[("a", X.sheet(8, 1.0), False), ("b", X.sheet(8, 1.0, origin=(1.0, 0.0, 0.0)), False)],
                            size=0.25, scale=1.0, extent=1.0),
        "F6a two-sided": dict(surfaces=[("t", s1, True)], size=0.25, scale=1.0, extent=1.0),
        "F6b coincident": dict(surfaces=[("a", s1, False), ("b", s1, False)], size=0.25, scale=1.0, extent=1.0),
        "F6c layers": dict(surfaces=[("l", X.layers(8, 1.0, 0.05), False)], size=0.25, scale=1.0, extent=1.0),
    }


def random_pose(rng, scale=1.0):
    axis = rng.normal(size=3)
    R_ = X.rotation(axis, rng.uniform(0.3, 2.8))
    m = np.eye(4)
    m[:3, :3] = R_ * scale
    m[:3, 3] = rng.uniform(-2, 2, size=3)
    return m


def build(fx, pose, options):
    specs = [SurfaceSpec(sid, "mesh", tuple(pose.reshape(-1).tolist()), fx["size"], MeshData(*mesh), two, **options)
             for sid, mesh, two in fx["surfaces"]]
    return SurfaceCarrier(specs, device=DEV)


def set_pose(car, pose):
    t0 = time.perf_counter()
    for spec in car.specs:
        car.set_pose(spec.shape_id, pose)
    return time.perf_counter() - t0


def samples(car, n, seed, front=False, chart=False):
    """Addresses of surface points: patches at random, positions uniform in the area of the patch (the draw the
    transport uses). chart=True draws the chart coordinates uniformly instead: on a weighted chart some of those lie
    where the patch has no area (separate pieces along the chart axis) and address no surface point."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    patch = torch.randint(0, car.NP, (n,), generator=g, device=DEV)
    if front:
        patch = patch[~car.patch_side[patch]]
    bins = torch.randint(0, car.NB, (len(patch),), generator=g, device=DEV)
    q = torch.rand((len(patch), 4), dtype=DT, generator=g, device=DEV) * 0.99 + 0.005
    return patch, bins, (q if chart else R.uniform_q(car, patch, q))


def parents(car, patch, q):
    """Triangle index of chart points, per surface (the prim a ray hit there would report)."""
    out = torch.zeros_like(patch)
    for i, (chart, _) in car._charts.items():
        f = car._surface_faces[i][0]
        rows = torch.nonzero(car.patch_face[patch] == f)[:, 0]
        if len(rows):
            out[rows] = chart.parent(patch[rows] - car.face_base[f], q[rows, 0], q[rows, 1])
    return out


def round_trip(car, n=200_000, seed=21):
    patch, bins, q = samples(car, n, seed)
    x, _, w = car.rays(patch, bins, q)
    srf = car.patch_surface[patch]
    out = {}
    for name, prim in (("by point", None), ("with triangle", parents(car, patch, q))):
        pa, ba, qa, _ = car.address(srf, x, w, prim=prim)
        ok = (pa == patch) & (ba == bins)
        out[name] = dict(equal=float(ok.double().mean()), dq_max=float((qa - q)[ok].abs().max()) if bool(ok.any()) else None,
                         dq_max_all=float((qa - q).abs().max()))
    # chart coordinates without area: share of uniform chart draws, and u nodes of the outgoing lattice without mass
    cp, _, cq = samples(car, n, seed + 100, chart=True)
    out["chart_without_area"] = float((R.density(car, cp, cq) <= 0).double().mean())
    mass = car.node_mass(5)
    out["nodes_without_mass"] = 0 if mass is None else int((mass <= 0).sum())
    out["nodes_below_1pct"] = 0 if mass is None else int((mass < 0.01 / 4).sum())
    return out


def rest_triangles(car, i):
    spec = car.specs[i]
    to_rest = torch.linalg.inv(car._charts[i][1]).cpu().numpy()
    V = np.asarray(spec.mesh.vertices, float).reshape(-1, 3) @ to_rest[:3, :3].T + to_rest[:3, 3]
    F = np.asarray(spec.mesh.faces).reshape(-1, 3)
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def area_check(car):
    worst = 0.0
    for i, (chart, _) in car._charts.items():
        f = car._surface_faces[i][0]
        area = float(car.patch_area[car.face_base[f]:car.face_base[f] + chart.G].sum())
        worst = max(worst, abs(area / float(rest_triangles(car, i).sum()) - 1))
    return worst


def measure_check(car, n=2_000_000, seed=22):
    out = {}
    mass = car.node_mass(5)
    out["mass_sum_error"] = 0.0 if mass is None else float((mass.sum(1) - 1).abs().max())
    chi, dof = 0.0, 0
    g = torch.Generator(device=DEV).manual_seed(seed)
    for i, (chart, _) in car._charts.items():
        f = car._surface_faces[i][0]
        area = car.patch_area[car.face_base[f]:car.face_base[f] + chart.G]
        local = torch.multinomial(area / area.sum(), n, replacement=True, generator=g)
        patch = local + car.face_base[f]
        q = car.uniform_q(patch, torch.rand((n, 4), dtype=DT, generator=g, device=DEV))
        tri = chart.parent(local, q[:, 0], q[:, 1])
        tri_area = torch.as_tensor(rest_triangles(car, i), device=DEV)
        count = torch.bincount(tri, minlength=len(tri_area)).double()
        expect = n * tri_area / tri_area.sum()
        use = expect >= 5
        chi += float(((count - expect)[use] ** 2 / expect[use]).sum())
        dof += int(use.sum()) - 1
    out["chi2_per_dof"], out["chi2_dof"] = chi / max(dof, 1), dof
    out["chi2_bound"] = 4 * (2 / max(dof, 1)) ** 0.5    # |chi2/dof - 1| allowed: four standard deviations of the statistic
    # a constant radiance: exact node moments, read under every readout
    field = FunctionalField(car, 5, 3, dtype=DT)
    v = field.values.view(car.NP, car.NB, 5, 5, 9, 3)
    plain = torch.tensor([.125, .25, .25, .25, .125], dtype=DT, device=DEV)
    axis = torch.tensor([.25, .5, .25], dtype=DT, device=DEV)
    angular = (axis[:, None] * axis[None, :]).reshape(-1)
    mu = plain[None, :].expand(car.NP, 5) if mass is None else mass
    v[:] = (car.patch_area[:, None, None, None, None] * car.bin_projected[None, :, None, None, None]
            * (mu[:, :, None] * plain[None, None, :])[:, None, :, :, None] * angular[None, None, None, None, :])[..., None]
    patch, bins, q = samples(car, 50_000, seed + 1)
    worst = float((field.radiance(patch, bins, q) - 1).abs().max())
    total = float(field.values.sum())
    assemble_values(field.values, car, field.lattice.sizes)
    worst = max(worst, float((field.radiance(patch, bins, q) - 1).abs().max()))
    out["assembly_flux_change"] = abs(float(field.values.sum()) / total - 1)
    assemble_values(field.values, car, field.lattice.sizes, reconstruct=True)
    worst = max(worst, float((field.radiance(patch, bins, q) - 1).abs().max()))
    out["constant_error"] = worst
    return out


def tables(car):
    car.__dict__.pop("_node_correspondence", None)
    t = node_correspondence(car, 5)
    return t


def same_tables(a, b):
    ok = all(torch.equal(a[k], b[k]) for k in ("patch", "node", "group"))
    ok = ok and (not len(a["measure"]) or float((a["measure"] - b["measure"]).abs().max()) <= 1e-12 * float(a["measure"].abs().max()))
    for x, y in zip(a["open"], b["open"]):
        ok = ok and torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])
    return bool(ok)


def rigid_check(fx, options, base, rng, n=100_000):
    """C5 and C6 for one arm."""
    car = build(fx, base, options)
    frame = R.Frame(car, 0, fx["extent"])
    field = R.project(car, frame, R.smooth_field)
    patch, bins, q = samples(car, n, 23)
    x0, _, w0 = car.rays(patch, bins, q)
    srf = car.patch_surface[patch]
    prim = parents(car, patch, q)
    read0 = R.read(field, patch, bins, q)
    identity, hash0, table0 = car.identity, car.pose_hash(), tables(car)
    charts = {i: id(c[0]) for i, c in car._charts.items()}
    base_t = torch.as_tensor(base, dtype=DT, device=DEV)
    s = fx["scale"]
    edits = [("translation", base.copy()), ("rotation", base.copy()), ("combined", random_pose(rng, s))]
    edits[0][1][:3, 3] += np.array([0.7, -1.1, 0.4])
    edits[1][1][:3, :3] = X.rotation((1, -2, 0.5), 1.3) @ base[:3, :3]
    edits += [(f"consecutive {k + 1}", random_pose(rng, s)) for k in range(20)] + [("return", base.copy())]
    out = dict(steps=[], pose_update_s=[])
    worst = dict(equal=1.0, dq=0.0, field=0.0)
    for name, pose in edits:
        out["pose_update_s"].append(set_pose(car, pose))
        delta = torch.as_tensor(pose, dtype=DT, device=DEV) @ torch.linalg.inv(base_t)
        x = x0 @ delta[:3, :3].T + delta[:3, 3]
        w = w0 @ delta[:3, :3].T
        w = w / torch.linalg.norm(w, dim=-1, keepdim=True)
        pa, ba, qa, _ = car.address(srf, x, w, prim=prim)
        ok = (pa == patch) & (ba == bins)
        eq = float(ok.double().mean())
        dq = float((qa - q)[ok].abs().max())
        fd = float((R.read(field, pa, ba, qa) - read0).abs().max() / read0.abs().max())
        step = dict(step=name, equal=eq, dq_max=dq, field=fd, identity=car.identity == identity,
                    tables=same_tables(table0, tables(car)), same_chart_objects=all(id(c[0]) == charts[i] for i, c in car._charts.items()))
        if name in ("translation", "rotation", "combined", "consecutive 20", "return"):
            out["steps"].append(step)
        worst["equal"], worst["dq"] = min(worst["equal"], eq), max(worst["dq"], dq)
        worst["field"] = max(worst["field"], fd) if fd == fd and worst["field"] == worst["field"] else float("nan")
        worst["identity"] = worst.get("identity", True) and step["identity"]
        worst["tables"] = worst.get("tables", True) and step["tables"]
        worst["same_chart_objects"] = worst.get("same_chart_objects", True) and step["same_chart_objects"]
    out["worst"] = worst
    out["pose_hash_returns"] = car.pose_hash() == hash0
    out["pose_revision"] = car.pose_revision
    out["pose_update_s"] = float(np.median(out["pose_update_s"]))
    # C6: a carrier built at an edited pose against the edited carrier
    pose = edits[2][1]
    set_pose(car, pose)
    delta = torch.as_tensor(pose, dtype=DT, device=DEV) @ torch.linalg.inv(base_t)
    x = x0 @ delta[:3, :3].T + delta[:3, 3]
    w = w0 @ delta[:3, :3].T
    w = w / torch.linalg.norm(w, dim=-1, keepdim=True)
    other = build(fx, pose, options)
    c6 = dict(identity_equal=other.identity == car.identity, patches=(int(car.NP), int(other.NP)))
    if other.NP == car.NP:
        pa, ba, qa, _ = other.address(srf, x, w, prim=prim)
        ok = (pa == patch) & (ba == bins)
        c6["equal"] = float(ok.double().mean())
        c6["dq_max"] = float((qa - q)[ok].abs().max()) if bool(ok.any()) else None
        c6["same_address"] = float((ok & ((qa - q).abs().max(1).values <= 1e-6)).double().mean())
    else:
        c6["equal"], c6["same_address"] = 0.0, 0.0
    out["rebuild"] = c6
    return out


def ownership(name, fx, car):
    t = node_correspondence(car, 5)
    out = dict(members=int(len(t["patch"])), groups=int(t["group"].max()) + 1 if len(t["group"]) else 0,
               boundary_nodes=int(car.NP * 16))
    span = dict(surface=0, side=0, normal_class=0)
    if len(t["group"]):
        G = out["groups"]
        for key, value in (("surface", car.patch_surface[t["patch"]]), ("side", car.patch_side[t["patch"]].long())):
            lo = torch.full((G,), 1 << 40, device=DEV).scatter_reduce(0, t["group"], value, "amin")
            hi = torch.full((G,), -1, device=DEV).scatter_reduce(0, t["group"], value, "amax")
            span[key] = int((lo != hi).sum())
        cls = torch.zeros(car.NP, dtype=torch.long, device=DEV)
        flat = torch.zeros(car.NP, dtype=torch.bool, device=DEV)
        for i, (chart, _) in car._charts.items():
            f = car._surface_faces[i][0]
            cls[car.face_base[f]:car.face_base[f + 1]] = chart.p_cls.repeat(chart.NP // chart.G)
            flat[car.face_base[f]:car.face_base[f + 1]] = not chart.smooth
        value = cls[t["patch"]]
        lo = torch.full((G,), 1 << 40, device=DEV).scatter_reduce(0, t["group"], value, "amin")
        hi = torch.full((G,), -1, device=DEV).scatter_reduce(0, t["group"], value, "amax")
        any_flat = torch.zeros(G, dtype=torch.bool, device=DEV).index_fill_(0, t["group"][flat[t["patch"]]], True)
        span["normal_class"] = int(((lo != hi) & any_flat).sum())
    out["groups_spanning"] = span
    out["open_edges"] = [int(len(o[0])) for o in t["open"]]
    # addresses: every point is addressed on its own surface and side
    patch, bins, q = samples(car, 100_000, 24)
    x, n, w = car.rays(patch, bins, q)
    srf = car.patch_surface[patch]
    pa, _, _, _ = car.address(srf, x, w, prim=parents(car, patch, q))
    out["address_own_surface"] = float((car.patch_surface[pa] == srf).double().mean())
    out["address_own_side"] = float((car.patch_side[pa] == car.patch_side[patch]).double().mean())
    if name.startswith("F5") or name.startswith("F6b"):
        # nodes of the two surfaces that coincide in space
        size = 5
        edge = torch.tensor([(i, j) for i in range(size) for j in range(size) if i in (0, size - 1) or j in (0, size - 1)], device=DEV)
        pat = torch.arange(car.NP, device=DEV).repeat_interleave(len(edge))
        uv = edge.repeat(car.NP, 1).to(DT) / (size - 1)
        pos, _, _ = car.rays(pat, torch.zeros_like(pat), torch.cat((uv, torch.full_like(uv, .5)), -1))
        a, b = car.patch_surface[pat] == 0, car.patch_surface[pat] == 1
        d = torch.cdist(pos[a], pos[b])
        out["coincident_nodes_across_surfaces"] = int((d.min(1).values < 1e-9).sum())
    if name.startswith("F6c"):
        chart = car._charts[0][0]
        tri = parents(car, patch, q)
        upper = tri >= chart.triangles // 2
        res = {}
        for label, prim in (("by point", None), ("with triangle", tri)):
            pa, ba, qa, _ = car.address(srf, x, w, prim=prim)
            back, _, _ = car.rays(pa, ba, qa)
            res[label] = dict(maps_back=float((torch.linalg.norm(back - x, dim=-1) < 1e-9).double().mean()),
                              same_patch=float((pa == patch).double().mean()))
        res["patches"] = int(car.NP)
        res["upper_layer_share"] = float(upper.double().mean())
        out["layers"] = res
    # patches that hold more than one connected piece of surface (the partition does not follow connectivity)
    pieces = piece_counts(car)
    several = pieces > 1
    out["several_pieces"] = dict(patches=int(several.sum()), most=int(pieces.max()),
                                 area_share=float(car.patch_area[several].sum() / car.patch_area.sum()))
    return out


def piece_counts(car):
    """[NP] number of connected pieces of surface that each patch holds. Two triangles of a patch are connected when
    they share a mesh vertex (vertices welded at 1e-6 of the patch size), so the count is a lower bound."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    counts = np.ones(int(car.NP), np.int64)
    for i, (chart, _) in car._charts.items():
        spec = car.specs[i]
        V = np.asarray(spec.mesh.vertices, np.float64).reshape(-1, 3)
        F = np.asarray(spec.mesh.faces, np.int64).reshape(-1, 3)
        weld = np.unique(np.round(V / (1e-6 * chart.patch_size)).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)
        piece_patch = np.repeat(np.arange(chart.G), chart.p_cnt.cpu().numpy())
        pairs = np.unique(np.stack((piece_patch, chart.t_parent.cpu().numpy()), 1), axis=0)     # (patch, triangle)
        n = len(pairs)
        corner = np.unique(np.stack((np.repeat(pairs[:, 0], 3), weld[F[pairs[:, 1]]].reshape(-1)), 1), axis=0, return_inverse=True)[1].reshape(-1)
        rows = np.repeat(np.arange(n), 3)
        graph = coo_matrix((np.ones(3 * n), (rows, n + corner)), shape=(n + corner.max() + 1,) * 2)
        _, label = connected_components(graph, directed=False)
        per = np.unique(np.stack((pairs[:, 0], label[:n]), 1), axis=0)
        g = np.bincount(per[:, 0], minlength=chart.G)
        f = car._surface_faces[i][0]
        counts[int(car.face_base[f]):int(car.face_base[f]) + chart.NP] = np.tile(np.maximum(g, 1), chart.NP // chart.G)
    return torch.as_tensor(counts, device=DEV)


def patch_classes(car):
    """([NP] normal class, [NP] sweep axis) of the patches of mesh surfaces."""
    cls = torch.full((int(car.NP),), -1, dtype=torch.long, device=DEV)
    axis = torch.full((int(car.NP),), -1, dtype=torch.long, device=DEV)
    for i, (chart, _) in car._charts.items():
        f = car._surface_faces[i][0]
        rows = slice(int(car.face_base[f]), int(car.face_base[f]) + chart.NP)
        cls[rows] = chart.p_cls.repeat(chart.NP // chart.G)
        axis[rows] = chart.p_axes[:, 1].repeat(chart.NP // chart.G)
    return cls, axis


def representation(fx, car):
    frame = R.Frame(car, 0, fx["extent"])
    pieces = piece_counts(car)
    cls, axis = patch_classes(car)
    field = R.project(car, frame, R.smooth_field)
    out = {}
    for ro in ("L", "A", "R"):
        fld = field if ro == "L" else R.assembled_copy(field, reconstruct=ro == "R")
        s = R.interior_error(fld, frame, R.smooth_field, 200_000, 3)
        row = dict(R.summary(s))
        jumps = [R.edge_jumps(fld, frame, R.smooth_field, i) for i in range(len(car.specs))]
        live = [~j["collapsed"] & ~j["gap"] for j in jumps]
        rj = torch.cat([(j["jump"] / j["truth"])[:, 0][k] for j, k in zip(jumps, live)])
        row["edge_rms"], row["edge_p99"], row["edge_n"] = float(rj.pow(2).mean().sqrt()), float(rj.abs().quantile(.99)), int(len(rj))
        # where the edge step sits (reported): by the normal classes and sweep axes of the two patches, across a
        # crease (normals more than 10 degrees apart) or not, between two patches of at least a tenth of the nominal
        # cell face or not, and between patches of one connected piece or not
        row["edge_median"] = float(rj.abs().median())
        cos = torch.cat([j["normal_cos"][k] for j, k in zip(jumps, live)])
        small = 0.1 * fx["size"] ** 2
        regular = torch.cat([((car.patch_area[j["patch"]] >= small) & (car.patch_area[j["other"]] >= small))[k] for j, k in zip(jumps, live)])
        crease = cos < math.cos(math.radians(10))
        single = torch.cat([((pieces[j["patch"]] == 1) & (pieces[j["other"]] == 1))[k] for j, k in zip(jumps, live)])
        same_cls = torch.cat([(cls[j["patch"]] == cls[j["other"]])[k] for j, k in zip(jumps, live)])
        same_axis = torch.cat([(axis[j["patch"]] == axis[j["other"]])[k] for j, k in zip(jumps, live)])
        total = float(rj.pow(2).sum())
        row["edge_parts"] = {name: dict(rms=float(rj[m].pow(2).mean().sqrt()) if bool(m.any()) else None,
                                        median=float(rj[m].abs().median()) if bool(m.any()) else None, n=int(m.sum()),
                                        share_of_squares=float(rj[m].pow(2).sum()) / total if total > 0 else None)
                             for name, m in (("same normal class, same sweep axis", same_cls & same_axis),
                                             ("same normal class, other sweep axis", same_cls & ~same_axis),
                                             ("other normal class", ~same_cls),
                                             ("no crease", ~crease), ("crease", crease), ("regular patches", regular),
                                             ("a small patch", ~regular), ("one piece each", single), ("a patch of several pieces", ~single))}
        out[ro] = row
    return out


def linear_plane(car):
    """Exact node moments of a field linear in space on a plane, read under L, A and R.

    Returns the largest error of each readout and `gradient_step_estimate`: the largest of |grad f| * |w2 - w1| / 12
    over neighbouring patch extents w1, w2, which is what a joined node between patches of unequal extent
    is off by (its value is the field at the centroid of the joined measure, not at the node)."""
    coef = torch.tensor([0.5, -0.3, 0.2], dtype=DT, device=DEV)
    f = lambda x: 1 + x @ coef
    field = FunctionalField(car, 5, 3, dtype=DT)
    v = field.values.view(car.NP, car.NB, 5, 5, 9, 3)
    plain = torch.tensor([.125, .25, .25, .25, .125], dtype=DT, device=DEV)
    centre = torch.tensor([1 / 12, .25, .5, .75, 11 / 12], dtype=DT, device=DEV)
    axis = torch.tensor([.25, .5, .25], dtype=DT, device=DEV)
    angular = (axis[:, None] * axis[None, :]).reshape(-1)
    iu, iv = torch.meshgrid(torch.arange(5, device=DEV), torch.arange(5, device=DEV), indexing="ij")
    half = torch.full((25,), .5, dtype=DT, device=DEV)
    for p in range(car.NP):
        q = torch.stack((centre[iu.reshape(-1)], centre[iv.reshape(-1)], half, half), -1)
        x, _, _ = car.rays(torch.full((25,), p, device=DEV), torch.zeros(25, dtype=torch.long, device=DEV), q)
        value = f(x).view(5, 5) * plain[:, None] * plain[None, :] * car.patch_area[p]
        v[p] = (value[None, :, :, None] * car.bin_projected[:, None, None, None] * angular[None, None, None, :])[..., None]
    patch, bins, q = samples(car, 50_000, 25)
    x, _, _ = car.rays(patch, bins, q)
    truth = f(x)
    out = dict(lumped=float((field.radiance(patch, bins, q)[:, 0] - truth).abs().max()))
    for key, rec in (("assembled", False), ("reconstructed", True)):
        copy = FunctionalField(car, 5, 3, dtype=DT)
        copy.values.copy_(field.values)
        assemble_values(copy.values, car, copy.lattice.sizes, reconstruct=rec)
        out[key] = float((copy.radiance(patch, bins, q)[:, 0] - truth).abs().max())
    # extents of each patch along its two chart axes, in the world
    one = torch.ones(car.NP, dtype=DT, device=DEV)
    pat = torch.arange(car.NP, device=DEV)
    zero = torch.zeros(car.NP, dtype=torch.long, device=DEV)
    at = lambda u, v: car.rays(pat, zero, torch.stack((u * one, v * one, .5 * one, .5 * one), -1))[0]
    wu = torch.linalg.norm(at(1., .5) - at(0., .5), dim=-1)
    wv = torch.linalg.norm(at(.5, 1.) - at(.5, 0.), dim=-1)
    out["extent_min"], out["extent_max"] = float(torch.minimum(wu, wv).min()), float(torch.maximum(wu, wv).max())
    out["gradient_step_estimate"] = float(torch.linalg.norm(coef)) * (out["extent_max"] - out["extent_min"]) / 12
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated fixture name prefixes (development)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for number, (name, fx) in enumerate(fixtures().items()):
        rng = np.random.default_rng([141, number])       # poses of a fixture do not depend on which fixtures run
        if args.only and not any(name.startswith(o) for o in args.only.split(",")):
            continue
        t0 = time.time()
        base = random_pose(rng, fx["scale"])
        row = dict(triangles=int(sum(len(m[1]) for _, m, _ in fx["surfaces"])), patch_size=fx["size"])
        # C1: the candidate built at five poses
        built = [build(fx, base, CANDIDATE)] + [build(fx, random_pose(rng, fx["scale"]), CANDIDATE) for _ in range(4)]
        same = all(c.identity == built[0].identity for c in built)
        for c in built[1:]:
            for i in built[0]._charts:
                same = same and all(torch.equal(getattr(built[0]._charts[i][0], k), getattr(c._charts[i][0], k)) for k in CHART_TENSORS)
        row["C1"] = dict(identity_and_charts_equal=bool(same), poses=len(built))
        imported = [build(fx, base, IMPORTED)] + [build(fx, random_pose(rng, fx["scale"]), IMPORTED) for _ in range(4)]
        row["C1_imported"] = dict(identities=len({c.identity for c in imported}), patches=[int(c.NP) for c in imported])
        del built[1:], imported[1:]
        for arm, car, options in (("C", built[0], CANDIDATE), ("M0", imported[0], IMPORTED)):
            r = dict(patches=int(car.NP), seconds={})
            checks = [("C2", lambda: round_trip(car)), ("C3", lambda: area_check(car)), ("C4", lambda: measure_check(car)),
                      ("C5", lambda: rigid_check(fx, options, base, np.random.default_rng([1410, number]))),
                      ("C7", lambda: ownership(name, fx, car)), ("C8", lambda: representation(fx, car))]
            if name.startswith("F1"):
                checks.append(("C8_linear", lambda: linear_plane(car)))
            for key, run in checks:
                t1 = time.time()
                r[key] = run()
                r["seconds"][key] = round(time.time() - t1, 2)
            row[arm] = r
        row["seconds"] = round(time.time() - t0, 1)
        results[name] = row
        print(name, json.dumps({k: (v if k not in ("C", "M0") else {kk: vv for kk, vv in v.items() if kk in ("patches", "C3", "seconds")}) for k, v in row.items()}), flush=True)
        (out_dir / "fixtures.json").write_text(json.dumps(results, indent=1))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
