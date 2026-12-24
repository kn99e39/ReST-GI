"""WL141 development check (no result of the batch): smooth field on a sphere, primitive carrier vs mesh carrier."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import numpy as np, torch
from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
import repr141 as R
from fixtures141 import icosphere

DEV = "cuda"
RADIUS = 0.5
I4 = tuple(np.eye(4).reshape(-1).tolist())


def sphere_primitive(size):
    m = np.eye(4); m[:3, :3] *= RADIUS
    return SurfaceCarrier([SurfaceSpec("s", "sphere", tuple(m.reshape(-1).tolist()), size)], device=DEV)


def sphere_mesh(size, level=4, **kw):
    V, F, N = icosphere(level, RADIUS)
    return SurfaceCarrier([SurfaceSpec("s", "mesh", I4, size, MeshData(V, F, N), **kw)], device=DEV)


def measure(name, car, scale, readouts=("L", "A", "R")):
    t0 = time.time()
    frame = R.Frame(car, 0, scale)
    field = R.project(car, frame, R.smooth_field)
    out = dict(name=name, patches=int(car.NP), project_s=round(time.time() - t0, 1))
    for ro in readouts:
        fld = field if ro == "L" else R.assembled_copy(field, reconstruct=ro == "R")
        s = R.interior_error(fld, frame, R.smooth_field, 400_000, 3)
        rel = ((s["read"] - s["truth"]) / s["truth"])[:, 0]
        out[ro] = dict(R.summary(s))
        # caps: around the lat-long poles (+-y) and around the eight cube corners
        d = s["point"] / torch.linalg.norm(s["point"], dim=-1, keepdim=True)
        pole = d[:, 1].abs() > np.cos(np.radians(12))
        corner = (d.abs() @ torch.full((3,), 3 ** -.5, dtype=d.dtype, device=d.device)) > np.cos(np.radians(12))
        out[ro]["pole_rms"] = float(rel[pole].pow(2).mean().sqrt())
        out[ro]["corner_rms"] = float(rel[corner].pow(2).mean().sqrt())
        j = R.edge_jumps(fld, frame, R.smooth_field, 0)
        rj = (j["jump"] / j["truth"])[:, 0]
        live = ~j["collapsed"] & ~j["gap"]
        out[ro]["edge_rms"] = float(rj[live].pow(2).mean().sqrt())
        out[ro]["edge_p99"] = float(rj[live].abs().quantile(0.99))
        out[ro]["edge_n"] = int(live.sum()); out[ro]["collapsed"] = int(j["collapsed"].sum()); out[ro]["gap"] = int(j["gap"].sum())
    return out


if __name__ == "__main__":
    rows = []
    for name, make in (("primitive 12x6", lambda: sphere_primitive(0.27)),
                       ("mesh area-chart s=1/3", lambda: sphere_mesh(1 / 3)),
                       ("mesh linear-chart s=1/3", lambda: sphere_mesh(1 / 3, chart="linear")),
                       ("mesh linear tilt object s=1/3", lambda: sphere_mesh(1 / 3, chart="linear", sweep="tilt", frame="object")),
                       ("mesh area-chart s=0.25", lambda: sphere_mesh(0.25)),
                       ("mesh linear-chart s=0.25", lambda: sphere_mesh(0.25, chart="linear")),
                       ("mesh linear tilt object s=0.25", lambda: sphere_mesh(0.25, chart="linear", sweep="tilt", frame="object"))):
        r = measure(name, make(), RADIUS)
        rows.append(r)
        print("==", r["name"], r["patches"], "project_s", r["project_s"], flush=True)
        for ro in ("L", "A", "R"):
            x = r[ro]
            print("   %s rms %.4f max %.4f pole %.4f corner %.4f edge %.4f / %.4f (n %d, collapsed %d)" % (
                ro, x["rms"], x["max"], x["pole_rms"], x["corner_rms"], x["edge_rms"], x["edge_p99"], x["edge_n"], x["collapsed"]), flush=True)
