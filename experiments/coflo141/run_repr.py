"""WL141 E2: sphere artifact witness on a known smooth field (protocol 5.3). Writes repr.json and repr_maps.npz.

    python run_repr.py --out DIR
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch
from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.transport.field import FunctionalField
from coflo.transport.readout import node_correspondence
import repr141 as R
import fixtures141 as X

DEV = "cuda"
DT = torch.float64
RADIUS = 0.5
IMPORTED = dict(chart="area", frame="reference", sweep="class")
CANDIDATE = dict(chart="linear", frame="object", sweep="tilt")
POSE = np.eye(4)
POSE[:3, :3] = X.rotation((1, 2, 3), 0.6)
POSE[:3, 3] = (0.4, -0.7, 1.1)
FIELDS = {"A": R.smooth_field, "B": R.smooth_field_b}
SEEDS = (3, 4, 5)
NOISE_SEEDS = (11, 12, 13)
CAP = float(np.cos(np.radians(12)))
VIEWS = {"pole": ((0, 1, 0), (0, 0, 1)), "corner": ((1, 1, 1), (0, 1, 0)), "equator": ((1, 0, 0), (0, 1, 0))}


def carriers(level):
    V, F, N = X.icosphere(level, RADIUS)
    prim = POSE.copy()
    prim[:3, :3] = prim[:3, :3] * RADIUS
    flat = lambda m: tuple(m.reshape(-1).tolist())
    mesh = lambda size, opt: SurfaceCarrier([SurfaceSpec("s", "mesh", flat(POSE), size, MeshData(V, F, N), **opt)], device=DEV)
    # the last entry is the size of the object in its own frame: the analytic sphere is the unit sphere scaled by
    # its to_world, the mesh has its radius in the vertices
    return [("P0", "primitive 12 x 6", lambda: SurfaceCarrier([SurfaceSpec("s", "sphere", flat(prim), 0.27)], device=DEV), ("A",), 1.0),
            ("M0-54", "imported, patch 1/3", lambda: mesh(1 / 3, IMPORTED), ("L", "A"), RADIUS),
            ("C-54", "candidate, patch 1/3", lambda: mesh(1 / 3, CANDIDATE), ("A", "R"), RADIUS),
            ("M0-96", "imported, patch 0.25", lambda: mesh(0.25, IMPORTED), ("L", "A"), RADIUS),
            ("C-96", "candidate, patch 0.25", lambda: mesh(0.25, CANDIDATE), ("A", "R"), RADIUS)]


def cap_rms(direction, rel2, centres, chunk=100_000):
    total = torch.zeros(len(centres), dtype=DT, device=DEV)
    count = torch.zeros(len(centres), dtype=DT, device=DEV)
    for s in range(0, len(direction), chunk):
        inside = (direction[s:s + chunk] @ centres.T) > CAP
        total += (inside * rel2[s:s + chunk, None]).sum(0)
        count += inside.sum(0)
    rms = torch.sqrt(total / count.clamp_min(1))
    rms[count < 200] = 0
    return rms


def evaluate(fld, frame, f, centres):
    rows = []
    direction, rel2 = [], []
    for seed in SEEDS:
        s = R.interior_error(fld, frame, f, 400_000, seed)
        rel = ((s["read"] - s["truth"]) / s["truth"])[:, 0]
        x = frame.local(s["point"])
        d = x / torch.linalg.norm(x, dim=-1, keepdim=True)
        pole = d[:, 1].abs() > CAP
        j = R.edge_jumps(fld, frame, f, 0, seed=seed)
        rj = (j["jump"] / j["truth"])[:, 0]
        live = ~j["collapsed"] & ~j["gap"]
        rows.append(dict(rms=float(rel.pow(2).mean().sqrt()), max=float(rel.abs().max()), p999=float(rel.abs().quantile(0.999)),
                         pole_rms=float(rel[pole].pow(2).mean().sqrt()), edge_rms=float(rj[live].pow(2).mean().sqrt()),
                         edge_p99=float(rj[live].abs().quantile(0.99)), edge_n=int(live.sum()), collapsed=int(j["collapsed"].sum())))
        direction.append(d)
        rel2.append(rel * rel)
    caps = cap_rms(torch.cat(direction), torch.cat(rel2), centres)
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["spread"] = {k: float(np.max([r[k] for r in rows]) - np.min([r[k] for r in rows])) for k in ("rms", "pole_rms", "edge_rms", "edge_p99")}
    out["worst_cap_rms"] = float(caps.max())
    c = centres[int(caps.argmax())]
    out["worst_cap_centre"] = [round(float(v), 3) for v in c]
    return out


def noise_cost(field, frame, f, readouts):
    """RMS of the read noise (relative to the truth) for independent 5 % node noise, per readout."""
    out = {ro: [] for ro in readouts}
    clean = {ro: (field if ro == "L" else R.assembled_copy(field, reconstruct=ro == "R")) for ro in readouts}
    for seed in NOISE_SEEDS:
        g = torch.Generator(device=DEV).manual_seed(seed)
        noisy = FunctionalField(field.carrier, *R.OUT, dtype=DT,
                                values=field.values * (1 + 0.05 * torch.randn(field.values.shape, generator=g, dtype=DT, device=DEV)))
        s = R.interior_error(noisy, frame, f, 200_000, seed)
        for ro in readouts:
            n = noisy if ro == "L" else R.assembled_copy(noisy, reconstruct=ro == "R")
            diff = (R.read(n, s["patch"], _bins(s, n), s["q"]) - R.read(clean[ro], s["patch"], _bins(s, n), s["q"])) / s["truth"]
            out[ro].append(float(diff[:, 0].pow(2).mean().sqrt()))
            del n
        del noisy
    return {ro: float(np.mean(v)) for ro, v in out.items()}


def _bins(s, field):
    return s["bins"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=5)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    centres = torch.as_tensor(X.icosphere(4, 1.0)[0], dtype=DT, device=DEV)
    results, maps = {}, {}
    for key, label, make, readouts, scale in carriers(args.level):
        t0 = time.time()
        car = make()
        build_s = time.time() - t0
        frame = R.Frame(car, 0, scale)
        row = dict(label=label, patches=int(car.NP), build_s=round(build_s, 2), identity=car.identity, fields={})
        if key != "P0":
            t = node_correspondence(car, 5)
            row["members"], row["groups"] = int(len(t["patch"])), int(t["group"].max()) + 1 if len(t["group"]) else 0
            row["open_edges"] = [int(len(o[0])) for o in t["open"]]
            row["boundary_nodes"] = int(car.NP * 16)
            row["area_ratio"] = float(car.patch_area.max() / car.patch_area.min())
        for name, f in FIELDS.items():
            t1 = time.time()
            field = R.project(car, frame, f)
            entry = dict(project_s=round(time.time() - t1, 1))
            fields = {}
            for ro in readouts:
                fld = field if ro == "L" else R.assembled_copy(field, reconstruct=ro == "R")
                entry[ro] = evaluate(fld, frame, f, centres)
                entry[ro]["flux_ratio"] = float(fld.values.sum() / field.values.sum())
                fields[ro] = fld
            entry["noise"] = noise_cost(field, frame, f, readouts)
            row["fields"][name] = entry
            if name == "A":
                patches = torch.arange(car.NP, device=DEV)
                for view, (direction, up) in VIEWS.items():
                    m = R.view_maps(fields, frame, f, patches, direction, up, scale * 1.08, per_patch=256)
                    for k, v in m.items():
                        maps[f"{key}|{view}|{k}"] = v.astype(np.float32) if v.dtype != np.int64 else v.astype(np.int32)
            del field, fields
            torch.cuda.empty_cache()
        results[key] = row
        print(key, json.dumps({n: {ro: {k: round(v, 5) for k, v in e[ro].items() if isinstance(v, float)} for ro in readouts}
                               for n, e in row["fields"].items()}), flush=True)
        (out_dir / "repr.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(out_dir / "repr_maps.npz", **maps)


if __name__ == "__main__":
    main()
