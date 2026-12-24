"""WL141A harness library: arms, carriers, geometric quality of a partition, contract checks and the field witness.

Everything that measures a carrier goes through the public carrier interface or through the WL141 harness
(experiments/coflo141: repr141, run_fixtures), so the grid arms and the atlas arms are measured by the same code.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "coflo141"), str(Path(__file__).parent)]
from coflo.geometry.atlas import AtlasChart, AtlasOptions, build_atlas, KINDS, REASONS      # noqa: E402
from coflo.geometry.mesh import MeshChart, MeshData                                       # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec                           # noqa: E402
from coflo.transport.readout import node_correspondence                                   # noqa: E402
import repr141 as R                                                                       # noqa: E402
import run_fixtures as RF                                                                 # noqa: E402

DEV = "cuda"
DT = torch.float64
IMPORTED = dict(chart="area", frame="reference", sweep="class")          # M0: the imported mesh carrier (WL140)
CANDIDATE = dict(chart="linear", frame="object", sweep="tilt")           # C: the WL141 candidate (grid partition)
ATLAS = dict(partition="atlas", frame="object")                          # U: the atlas, asset UV used where valid
ATLAS_GEO = dict(partition="atlas", frame="object", atlas=AtlasOptions(use_uv=False))    # G: the atlas, UV ignored
ARMS = {"M0": IMPORTED, "C": CANDIDATE, "U": ATLAS, "G": ATLAS_GEO}
READOUT = {"M0": "L", "C": "R", "U": "R", "G": "R"}                      # the readout each arm is reported with
LADDER = [2.0 ** (k / 8) for k in range(-8, 9)]                          # patch sizes tried for a matched patch count
FIELDS = {"A": R.smooth_field, "B": R.smooth_field_b}


def build(fx, pose, options):
    return RF.build(fx, pose, options)


def count_patches(mesh, size, options):
    """Patches of one mesh under an arm, without building a carrier (CPU)."""
    V, F, N, UV = mesh
    if options.get("partition", "grid") == "atlas":
        return int(build_atlas(V, F, N, UV, size, options.get("atlas") or AtlasOptions())["G"])
    return int(MeshChart(MeshData(V, F, N), np.eye(4), size, False, "cpu", chart=options["chart"], sweep=options["sweep"]).G)


def matched_size(meshes, size, options, target):
    """The patch size on the ladder ``size * LADDER`` whose patch count is closest to ``target`` (the larger size on a
    tie). Returns (size, count, {size: count})."""
    counts = {}
    for f in LADDER:
        counts[size * f] = sum(count_patches(m, size * f, options) for m in meshes)
    best = min(counts, key=lambda s: (abs(counts[s] - target), -s))
    return best, counts[best], counts


# ------------------------------------------------------------------------------------------------ geometry
def chart_of(car, i=0):
    return car._charts[i][0]


def normal_turn(car, n=9):
    """[NP] largest angle (degrees) between the normal at n x n chart points of a patch and their mean direction."""
    g = (torch.arange(n, dtype=DT, device=DEV) + .5) / n
    uv = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    out = []
    for s in range(0, car.NP, 4096):
        pc = torch.arange(s, min(s + 4096, car.NP), device=DEV)
        patch = pc.repeat_interleave(len(uv))
        q = torch.cat((uv, torch.full((len(uv), 2), .5, dtype=DT, device=DEV)), -1).repeat(len(pc), 1)
        q = R.uniform_q(car, patch, q)
        _, nrm, _ = car.rays(patch, torch.zeros_like(patch), q)
        nrm = nrm.view(len(pc), -1, 3)
        mean = nrm.mean(1)
        mean = mean / torch.linalg.norm(mean, dim=-1, keepdim=True).clamp_min(1e-300)
        out.append(torch.rad2deg(torch.acos((nrm * mean[:, None]).sum(-1).clamp(-1, 1)).max(1).values))
    return torch.cat(out)


def edge_samples(car, surface, per_edge=24, delta=1e-3, seed=0):
    """Points on the four chart edges of every patch of a surface, with the patch addressed just outside the edge.
    Returns patch, other, the frames (tangent, normal) addressed just inside and just outside, and the flags
    collapsed (the edge has no length) and gap (nothing of the surface lies outside)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    patches = torch.nonzero(car.patch_surface == surface)[:, 0]
    rows = patches.repeat_interleave(4 * per_edge)
    edge = torch.arange(4, device=DEV).repeat_interleave(per_edge).repeat(len(patches))
    out = {k: [] for k in ("patch", "other", "t_in", "t_out", "n_in", "n_out", "collapsed", "gap")}
    for s in range(0, len(rows), 1 << 18):
        patch, e = rows[s:s + (1 << 18)], edge[s:s + (1 << 18)]
        m = len(patch)
        t = torch.rand(m, dtype=DT, device=DEV, generator=g) * 0.9 + 0.05
        fixed = (e % 2).to(DT)
        u, v = torch.where(e < 2, fixed, t), torch.where(e < 2, t, fixed)
        inward = torch.where(fixed > 0.5, -1.0, 1.0)
        eps = 1e-4
        zero = torch.zeros(m, dtype=torch.long, device=DEV)
        half = torch.full((m,), .5, dtype=DT, device=DEV)
        pt = lambda uu, vv: car.rays(patch, zero, torch.stack((uu, vv, half, half), -1))
        pe, ne, _ = pt(u, v)
        pi, _, _ = pt(torch.where(e < 2, u + inward * eps, u), torch.where(e < 2, v, v + inward * eps))
        pa, _, _ = pt(torch.where(e < 2, u, (u + eps).clamp_max(1 - eps)), torch.where(e < 2, (v + eps).clamp_max(1 - eps), v))
        along = pa - pe
        length = torch.linalg.norm(along, dim=-1)
        root = torch.sqrt(car.patch_area[patch])
        collapsed = length < 1e-3 * eps * root
        along = along / length.clamp_min(1e-30)[:, None]
        d = torch.linalg.cross(along, ne)
        d = d * torch.sign((d * (pe - pi)).sum(-1, keepdim=True))
        bad = torch.linalg.norm(d, dim=-1) < 0.5
        d = torch.where(bad[:, None], (pe - pi) / torch.linalg.norm(pe - pi, dim=-1, keepdim=True).clamp_min(1e-30), d)
        step = delta * root
        x_out, x_in = pe + d * step[:, None], pe - d * step[:, None]
        srf = torch.full((m,), surface, dtype=torch.long, device=DEV)
        p_in, _, _, t_in, _, n_in = car.locate(srf, x_in)
        p_out, u_out, v_out, t_out, _, n_out = car.locate(srf, x_out)
        back, _, _ = car.rays(p_out, zero, torch.stack((u_out, v_out, half, half), -1))
        gap = torch.linalg.norm(back - x_out, dim=-1) > 20 * step
        keep = (p_in == patch) & (R.density(car, patch, torch.stack((u, v, half, half), -1)) > 0)
        for k, val in (("patch", patch), ("other", p_out), ("t_in", t_in), ("t_out", t_out), ("n_in", n_in), ("n_out", n_out),
                       ("collapsed", collapsed), ("gap", gap)):
            out[k].append(val[keep])
    return {k: torch.cat(v) for k, v in out.items()}


def quality(car, size, surface=0):
    """Geometric quality of the partition of one mesh surface (front side)."""
    rows = torch.nonzero((car.patch_surface == surface) & ~car.patch_side)[:, 0]
    area = car.patch_area[rows]
    rel = (area / size ** 2).cpu().numpy()
    pieces = RF.piece_counts(car)[rows]
    turn = normal_turn(car)[rows]
    mass = car.node_mass(5)
    mass = None if mass is None else mass[rows]
    out = dict(patches=int(len(rows)), area=float(area.sum()),
               area_over_nominal=dict(quantiles=[float(v) for v in np.quantile(rel, [0, .05, .25, .5, .75, .95, 1])],
                                      below_1pct=int((rel < 0.01).sum()), below_5pct=int((rel < 0.05).sum()),
                                      below_25pct=int((rel < 0.25).sum())),
               several_pieces=dict(patches=int((pieces > 1).sum()), most=int(pieces.max()),
                                   area_share=float(area[pieces > 1].sum() / area.sum())),
               normal_turn_deg=dict(quantiles=[float(v) for v in np.quantile(turn.cpu().numpy(), [.5, .9, .99, 1])],
                                    above_30=int((turn > 30).sum()), above_60=int((turn > 60).sum()),
                                    area_share_above_30=float(area[turn > 30].sum() / area.sum())),
               # slivers: small in area and without a turn of the normal that would justify a patch of their own
               slivers=dict(patches=int(((torch.as_tensor(rel, device=DEV) < 0.05) & (turn < 10)).sum()),
                            area_share=float(area[(torch.as_tensor(rel, device=DEV) < 0.05) & (turn < 10)].sum() / area.sum())),
               nodes_without_mass=0 if mass is None else int((mass <= 0).sum()),
               nodes_below_1pct_mass=0 if mass is None else int((mass < 0.01 / 4).sum()))
    g = torch.Generator(device=DEV).manual_seed(31)
    k = rows[torch.multinomial(torch.ones(len(rows), device=DEV), 200_000, replacement=True, generator=g)]
    q = torch.rand((200_000, 4), dtype=DT, generator=g, device=DEV)
    out["chart_without_area"] = float((R.density(car, k, q) <= 0).double().mean())
    # frames and correspondence across patch edges that are not creases
    e = edge_samples(car, surface)
    live = ~e["collapsed"] & ~e["gap"] & (e["other"] != e["patch"])
    smooth = live & ((e["n_in"] * e["n_out"]).sum(-1) > math.cos(math.radians(10)))
    # in-plane turn of the tangent: the outside tangent is compared after it is carried into the inside tangent plane
    t_out = e["t_out"] - e["n_in"] * (e["t_out"] * e["n_in"]).sum(-1, keepdim=True)
    t_out = t_out / torch.linalg.norm(t_out, dim=-1, keepdim=True).clamp_min(1e-300)
    turn_t = torch.rad2deg(torch.acos((e["t_in"] * t_out).sum(-1).clamp(-1, 1)))[smooth]
    out["edges"] = dict(samples=int(live.sum()), on_smooth_surface=int(smooth.sum()), collapsed=int(e["collapsed"].sum()),
                        border=int(e["gap"].sum()),
                        tangent_turn_deg=dict(median=float(turn_t.median()) if len(turn_t) else 0.0,
                                              p90=float(turn_t.quantile(.9)) if len(turn_t) else 0.0,
                                              share_above_5=float((turn_t > 5).double().mean()) if len(turn_t) else 0.0,
                                              share_above_45=float((turn_t > 45).double().mean()) if len(turn_t) else 0.0))
    t = node_correspondence(car, 5)
    mine = torch.isin(t["patch"], rows)
    out["correspondence"] = dict(boundary_nodes=int(len(rows) * 16), members=int(mine.sum()),
                                 joined_share=float(mine.sum()) / max(len(rows) * 16, 1),
                                 open_edges=[int(torch.isin(o[0], rows).sum()) for o in t["open"]])
    chart = chart_of(car, surface)
    if isinstance(chart, AtlasChart):
        rep = chart.report
        tot = max(rep["mesh_area"], 1e-300)
        out["atlas"] = dict(charts=rep["charts"], charts_by_kind=rep["charts_by_kind"], merged_parts=rep["merged_parts"],
                            packed_charts=rep["packed_charts"], packed_members=rep["packed_members"],
                            area_by_kind={k: v / tot for k, v in rep["area_by_kind"].items()},
                            area_by_reason={k: v / tot for k, v in rep["area_by_reason"].items()},
                            curved_share=rep["curved_area"] / tot, border_edges=rep["border_edges"],
                            patches_by_kind={KINDS[k]: int((chart.p_kind == k).sum()) for k in range(len(KINDS))})
    return out


# ------------------------------------------------------------------------------------------------ contract
def ownership(car, fx):
    """Groups of joined nodes never span surfaces or sides; every address lies on its own surface and side."""
    t = node_correspondence(car, 5)
    out = dict(members=int(len(t["patch"])), groups=int(t["group"].max()) + 1 if len(t["group"]) else 0)
    span = {}
    for key, value in (("surface", car.patch_surface), ("side", car.patch_side.long()), ("chart", car.patch_chart)):
        if not out["groups"]:
            span[key] = 0
            continue
        v = value[t["patch"]]
        lo = torch.full((out["groups"],), 1 << 40, device=DEV).scatter_reduce(0, t["group"], v, "amin")
        hi = torch.full((out["groups"],), -(1 << 40), device=DEV).scatter_reduce(0, t["group"], v, "amax")
        span[key] = int((lo != hi).sum())
    out["groups_spanning"] = span
    patch, bins, q = RF.samples(car, 100_000, 24)
    x, _, w = car.rays(patch, bins, q)
    srf = car.patch_surface[patch]
    pa, _, _, _ = car.address(srf, x, w, prim=RF.parents(car, patch, q))
    out["address_own_surface"] = float((car.patch_surface[pa] == srf).double().mean())
    out["address_own_side"] = float((car.patch_side[pa] == car.patch_side[patch]).double().mean())
    return out


def contract(fx, car, options, base, rng, rigid_n=100_000, measure_n=2_000_000):
    """The WL141 contract checks on one carrier: C2 round trip, C3 area, C4 measure, C5 / C6 rigid edits, C7 ownership."""
    out, seconds = {}, {}
    for key, run in (("C2", lambda: RF.round_trip(car)), ("C3", lambda: RF.area_check(car)), ("C4", lambda: RF.measure_check(car, n=measure_n)),
                     ("C5", lambda: RF.rigid_check(fx, options, base, rng, n=rigid_n)), ("C7", lambda: ownership(car, fx))):
        t0 = time.time()
        out[key] = run()
        seconds[key] = round(time.time() - t0, 2)
    out["seconds"] = seconds
    return out


def determinism(fx, options, base, rng, poses=4):
    """C1: the carrier built at several poses has one identity and bitwise equal chart tensors."""
    built = [build(fx, base, options)] + [build(fx, RF.random_pose(rng, fx["scale"]), options) for _ in range(poses)]
    same = all(c.identity == built[0].identity for c in built)
    names = ("patch_area", "t_ab", "t_rho", "t_lift", "t_normal", "t_tangent", "t_parent", "p_off", "p_cnt", "p_amin", "p_amax", "f_key", "f_patch")
    for c in built[1:]:
        for i in built[0]._charts:
            a, b = built[0]._charts[i][0], c._charts[i][0]
            same = same and all(torch.equal(getattr(a, k), getattr(b, k)) for k in names if hasattr(a, k))
    return dict(identity_and_charts_equal=bool(same), poses=len(built)), built[0]


# ------------------------------------------------------------------------------------------------ witness
def witness(car, fx, f, readouts, surface=0, seeds=(3,), count=200_000, keep="all"):
    """Known smooth field on the carrier: interior error and edge step per readout, with the split of the edge step.
    keep="last" (Amendment 1, memory only): the field of a readout is dropped once its numbers are taken, so at most the
    projected field and one read field are resident; only the last readout's field is returned. The numbers are the
    same: every readout is evaluated with its own seeded samples."""
    frame = R.Frame(car, surface, fx["extent"])
    field = R.project(car, frame, f)
    turn = normal_turn(car)
    chart = car.patch_chart
    out, fields = {}, {}
    for ro in readouts:
        fld = field if ro == "L" else R.assembled_copy(field, reconstruct=ro == "R")
        fields[ro] = fld
        rows = []
        for seed in seeds:
            s = R.interior_error(fld, frame, f, count, seed)
            rel = ((s["read"] - s["truth"]) / s["truth"])[:, 0]
            j = R.edge_jumps(fld, frame, f, surface, seed=seed)
            live = ~j["collapsed"] & ~j["gap"]
            rj = (j["jump"] / j["truth"])[:, 0][live]
            row = dict(rms=float(rel.pow(2).mean().sqrt()), max=float(rel.abs().max()), p999=float(rel.abs().quantile(.999)),
                       edge_rms=float(rj.pow(2).mean().sqrt()), edge_p99=float(rj.abs().quantile(.99)),
                       edge_median=float(rj.abs().median()), edge_n=int(len(rj)))
            if seed == seeds[0]:
                total = float(rj.pow(2).sum())
                crease = (j["normal_cos"] < math.cos(math.radians(10)))[live]
                tj = torch.maximum(turn[j["patch"]], turn[j["other"]])[live]
                same = ((chart[j["patch"]] == chart[j["other"]]) & (chart[j["patch"]] >= 0))[live]
                it = turn[s["patch"]]
                part = lambda m: dict(n=int(m.sum()), rms=float(rj[m].pow(2).mean().sqrt()) if bool(m.any()) else None,
                                      share_of_squares=float(rj[m].pow(2).sum()) / total if total > 0 else None)
                parts = {"crease": part(crease), "no crease": part(~crease), "same atlas chart": part(same),
                         "not the same atlas chart": part(~same)}
                for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 181)):
                    parts[f"normal turn {lo}-{hi}"] = part((tj >= lo) & (tj < hi))
                    m = (it >= lo) & (it < hi)
                    parts[f"interior, normal turn {lo}-{hi}"] = dict(n=int(m.sum()), rms=float(rel[m].pow(2).mean().sqrt()) if bool(m.any()) else None)
                row["parts"] = parts
            rows.append(row)
        keys = [k for k in rows[0] if k != "parts"]
        merged = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        merged["spread"] = {k: float(np.max([r[k] for r in rows]) - np.min([r[k] for r in rows])) for k in ("rms", "edge_rms", "edge_p99")}
        merged["parts"] = rows[0]["parts"]
        merged["flux_ratio"] = float(fld.values.sum() / field.values.sum())
        out[ro] = merged
        if keep == "last" and ro != readouts[-1]:
            del fields[ro], fld
            torch.cuda.empty_cache()
    return out, fields, frame


def patch_maps(car, surface=0):
    """Per-patch arrays for the figures: pieces per patch, normal turn, area over nominal, atlas kind and zone."""
    rows = torch.nonzero(car.patch_surface == surface)[:, 0]
    chart = chart_of(car, surface)
    out = dict(pieces=RF.piece_counts(car)[rows].cpu().numpy().astype(np.int32),
               turn=normal_turn(car)[rows].cpu().numpy().astype(np.float32),
               area=car.patch_area[rows].cpu().numpy().astype(np.float32),
               chart=car.patch_chart[rows].cpu().numpy().astype(np.int32))
    if isinstance(chart, AtlasChart):
        rep = chart.NP // chart.G
        out["kind"] = chart.p_kind.repeat(rep).cpu().numpy().astype(np.int32)
        out["curved"] = chart.p_curved.repeat(rep).cpu().numpy()
    return out
