"""Geometry-only matched-budget address survey and point-source projections."""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_high118g"))
import diagnose118g as G
from geometry118g import barycentric, native_pieces, parent_keys, subpieces

T, F = G.T, G.F
GRID = {"parent": (1, 1, 1), "projected": (8, 8), "volume": (4, 4, 4)}
RULE = json.loads((HERE / "protocol/stage_a.json").read_text(encoding="utf-8"))
SEED = RULE["execution"]["seed_root"]


def scene():
    xml, cams, prior = G.args_for("bmw")
    old = Path.home() / "rest_high118g/results/bmw"
    identity = json.loads((old / "identity.json").read_text())
    assert T.digest(xml) == identity["previous"]["xml_sha256"]
    assert T.digest(cams) == identity["previous"]["cameras_sha256"]
    lr, _ = F.load_scene("bmw", xml, cams)
    return lr, T.mi.ShapePtr(lr.scene.shapes()), xml, old, prior


def coords(position, axes, origin, extent, grid):
    normalized = (position[:, axes] - origin) / np.maximum(extent, 1e-10)
    return np.clip(np.floor(normalized * grid).astype(int), 0, np.asarray(grid) - 1)


def cell_parts(parent, axes, lo, hi, grid, cell):
    pieces, faces = parent
    origin, extent = lo[axes].astype(np.float32), (hi[axes] - lo[axes]).astype(np.float32)
    widths = np.maximum(extent, 1e-10) / grid
    a = np.where(cell == 0, lo[axes], origin + widths * cell)
    b = np.where(cell == np.asarray(grid)-1, hi[axes], origin + widths * (cell + 1))
    if np.any(b < a):
        return np.empty((0,3,3)), np.empty(0, dtype=np.int32), np.empty(0)
    pts, ids, area = subpieces(pieces, faces, axes, a, b)
    # Assign coplanar internal faces to one half-open address.
    member = np.all(coords(pts.mean(1), axes, origin, extent, grid) == cell, axis=1)
    return pts[member], ids[member], area[member]


def address_layout(lr, q, observed, grid):
    g = lr.ctx.G
    parents, bins = np.divmod(q["slot"], T.P.NB)
    objects, classes, voxels = parent_keys(g)
    n = len(parents)
    row = np.full(n, -1, dtype=np.int32)
    current = np.full(n, -1, dtype=np.int32)
    alternate = np.full(n, -1, dtype=np.int32)
    masks, records, packed = {}, defaultdict(list), defaultdict(list)
    start = 0
    for parent in np.unique(parents):
        selected = np.flatnonzero(parents == parent)
        oi = objects[parent]
        pieces, original, triangles, _ = native_pieces(lr, parent, oi, classes[parent], voxels[parent], T.P.MG)
        lo, hi = pieces.min((0, 1)), pieces.max((0, 1))
        axes = np.argsort(-(hi-lo), kind="stable")[:len(grid)]
        args = (axes, lo[axes].astype(np.float32), (hi[axes]-lo[axes]).astype(np.float32), grid)
        local = coords(q["position"][selected], *args)
        current[selected] = np.ravel_multi_index(local.T, grid)
        pair = selected[observed["alt_prim"][selected] >= 0]
        tri = triangles[observed["alt_prim"][pair]]
        pos = tri[:,0] + np.einsum("ni,nij->nj", observed["alt_uv"][pair], tri[:,1:] - tri[:,:1])
        alternate[pair] = np.ravel_multi_index(coords(pos, *args).T, grid)
        cover = []
        total = 0.
        for key, cell_ in enumerate(np.ndindex(grid)):
            cell = np.asarray(cell_)
            p, ids, area = cell_parts((pieces, original), axes, lo, hi, grid, cell)
            if not len(p):
                continue
            amount = area.sum()
            cover.append(key)
            total += amount
            chosen = selected[current[selected] == key]
            if not len(chosen):
                continue
            packed["uv"].append(barycentric(p, triangles[ids]))
            packed["prim"].append(ids)
            packed["cdf"].append(np.cumsum(area)/amount)
            for bn in np.unique(bins[chosen]):
                row[chosen[bins[chosen] == bn]] = len(records["parent"])
                for label, value in dict(parent=parent, bin=bn, object=oi, start=start,
                                         end=start+len(p), side=g.PSIDE[parent], area=amount, cell=key).items():
                    records[label].append(value)
            start += len(p)
        np.testing.assert_allclose(total, g.PAREA[parent], rtol=3e-7, atol=1e-11)
        masks[int(parent)] = sum(1 << c for c in cover)
    data = {k: np.concatenate(v) for k, v in packed.items()}
    data.update({k: np.asarray(v) for k, v in records.items()})
    data.update(row=row, cell_at_query=current, cell_at_pair=alternate, parents_all=np.asarray(list(masks)),
                occupancy=np.asarray(list(masks.values()), dtype=np.uint64))
    return data


def summarize(data, grid, seconds):
    n = sum(int(x).bit_count() for x in data["occupancy"])
    parents = len(data["occupancy"])
    meta = parents * (8 + 4 + len(grid) * (1 + 8))
    return dict(grid=grid, parents=parents, occupied_spatial_cells=n, occupied_rgb_coefficients=n*64,
                full_rgb_bytes=n*64*12, lookup_bytes=meta, persistent_bytes=n*64*12+meta,
                surveyed_rows=len(data["parent"]), sampled_rgb_bytes=len(data["parent"])*12,
                all_queries_supported=int(np.count_nonzero(data["row"]>=0)), layout_seconds=seconds)


def prepare(lr, ptr, old, previous, out):
    ident = json.loads((old / "identity.json").read_text())
    index = G.pack(old / "query_index.npz")["index"]
    q = {k: v[index] for k, v in G.pack(previous / "queries.npz").items() if k != "keys"}
    evidence = G.pack(old / "geometry.npz")
    assert evidence["obs_valid"].all() and (evidence["row"] >= 0).all()
    observed = G.observe(lr, q, ptr)
    for k in ("valid", "obj", "prim", "uv"):
        np.testing.assert_array_equal(observed[k], evidence[f"obs_{k}"])
    summary = {}
    for name, grid in GRID.items():
        begin = time.perf_counter()
        data = address_layout(lr, q, evidence, grid)
        summary[name] = summarize(data, grid, time.perf_counter()-begin)
        T.save(out / f"{name}.npz", **data)
        print("SURVEY", name, summary[name], flush=True)
    projection = G.pack(out / "projected.npz")
    volume = G.pack(out / "volume.npz")
    correspondence = np.unique(np.stack([projection["row"], evidence["row"]], axis=1), axis=0)
    assert len(correspondence) == len(evidence["parent"]) == len(projection["parent"])
    assert len(np.unique(correspondence[:,0])) == len(np.unique(correspondence[:,1])) == len(correspondence)
    view_split = np.array([v[0] for v in ident["previous"]["views"]])[q["view"]]
    principal = (view_split == "evaluation") & (q["region"] == 0)
    coupled = evidence["alt_prim"] >= 0
    assert np.count_nonzero(principal & coupled) == 301
    assert np.array_equal(projection["cell_at_query"][coupled], projection["cell_at_pair"][coupled])
    separated = coupled & (volume["cell_at_query"] != volume["cell_at_pair"])
    refs = []
    for replica in range(4):
        f = previous / f"tier1_source1_replica{replica}.npz"
        assert T.digest(f) == ident["reference_hashes"][f.name]
        refs.append(G.pack(f)["ref"][1,index])
    energy = (np.mean(refs, axis=0)*q["throughput"]).sum(1)*q["population_weight"]
    before = principal & coupled
    after = principal & separated
    support = all(v["all_queries_supported"] == len(index) for v in summary.values())
    cost = summary["volume"]["persistent_bytes"] / summary["projected"]["persistent_bytes"]
    count_fraction = float(after.sum()/before.sum())
    energy_fraction = float(energy[after].sum()/energy[before].sum())
    summary.update(geometry_support=support, state_ratio=cost, separated=int(after.sum()), collisions=int(before.sum()),
                   separated_count_fraction=count_fraction, separated_collision_energy_fraction=energy_fraction,
                   preflight_eligible=bool(support and cost <= 1.25 and count_fraction >= .60 and energy_fraction >= .70))
    T.save(out / "identities.npz", index=index, separated=separated, collision=coupled,
           historical_projected_row=evidence["row"], projected_correspondence=correspondence)
    (out / "preflight.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PREFLIGHT", summary, flush=True)


def measure(lr, ptr, xml, out, layout, replica, tier):
    assert json.loads((out / "preflight.json").read_text())["preflight_eligible"]
    lr.L, _ = F.choose_light(lr, "bmw", xml, 1, lr.L)
    slots = G.pack(out / f"{layout}.npz")
    n = (3072, 12288)[tier]
    seed = SEED+10000*tier+1000*(layout == "volume")+replica*100
    dest = out / f"{layout}_tier{tier}_r{replica}.npz"
    if dest.exists():
        return
    tick = time.perf_counter()
    values, _, _ = G.table(lr, ptr, slots, n, seed, direct_only=True, group=4)
    T.save(dest, direct=values[0], seconds=time.perf_counter()-tick, spp=n, seed=seed)
    print("POINT", layout, tier, replica, time.perf_counter()-tick, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layout", choices=("parent", "volume"))
    ap.add_argument("--replica", type=int, choices=range(4))
    ap.add_argument("--tier", type=int, choices=(0,1), default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lr, ptrs, xml, old, prior = scene()
    if args.layout is None:
        prepare(lr, ptrs, old, prior, args.out)
    else:
        measure(lr, ptrs, xml, args.out, args.layout, args.replica, args.tier)
