"""WL142B, after the primary run (not part of the frozen protocol): one record's ray traced in the rest scene and in
edited scenes, with what the tracer returns for it (triangle, normal, facing) and the receiver address it leads to.

    python diagnose_ray.py --arm C --file results/coflo142b/diag1/kept_C_142002_nudge.json --poses rest,nudge,far --out results/coflo142b/diag1
"""
import argparse
import json
from pathlib import Path

import drjit as dr
import mitsuba as mi

import lib142b as B
from lib142b import np, torch
from coflo.physical.interop import bool_torch, index_torch, to_torch3
from coflo.physical.tracing import depart, intersect
from coflo.transport import records as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="C")
    ap.add_argument("--file", required=True)
    ap.add_argument("--poses", default="rest,nudge,far")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=256)
    args = ap.parse_args()
    source = json.loads(Path(args.file).read_text())
    out = dict(arm=args.arm, source=args.file, records=[])
    fixtures = {pose: B.fixture(args.arm, pose, args.resolution) for pose in args.poses.split(",")}
    for mode, entry in source["tables"].items():
        for rec in entry["records"]:
            ray = rec["ray"]["rest"]
            row = dict(table=mode, index=rec["index"], ray=ray, poses={})
            for pose, fx in fixtures.items():
                car = fx.carrier
                point = torch.tensor([ray["origin"]], dtype=R.DT, device=car.device)
                w = torch.tensor([ray["direction"]], dtype=R.DT, device=car.device)
                packets = depart(point, w, torch.ones_like(point))
                raw = fx.adapter.scene.ray_intersect(mi.Ray3f(packets.origin, packets.direction))
                si, index, valid = intersect(fx.adapter, packets)
                front = dr.dot(si.n, -packets.direction) > 0
                surface = index_torch(index)
                prim = index_torch(si.prim_index)
                got = dict(hit=bool(bool_torch(si.is_valid())[0]), valid=bool(bool_torch(valid)[0]), front=bool(bool_torch(front)[0]),
                           surface=car.specs[int(surface[0])].shape_id if int(surface[0]) < len(car.specs) else int(surface[0]),
                           prim=int(prim[0]), t=float(si.t.torch()[0]), point=[float(v) for v in to_torch3(si.p)[0]],
                           normal=[float(v) for v in to_torch3(si.n)[0]], raw_normal=[float(v) for v in to_torch3(raw.n)[0]],
                           uv=[float(v) for v in raw.uv.torch()[0]], cos=float(dr.dot(si.n, -packets.direction).torch()[0]))
                name = got["surface"]
                if isinstance(name, str) and name in B.OBJECTS:
                    v, f = np.asarray(B.OBJECTS[name][0], dtype=np.float64), np.asarray(B.OBJECTS[name][1])
                    m = np.asarray(B.POSES[pose][name], dtype=np.float64)
                    tri = v[f[got["prim"]]] @ m[:3, :3].T + m[:3, 3]
                    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                    n /= np.linalg.norm(n)
                    got.update(triangle=tri.tolist(), triangle_normal=n.tolist(), triangle_cos=float(-(n * np.asarray(ray["direction"])).sum()))
                if got["hit"] and got["valid"]:
                    toward = to_torch3(-packets.direction)
                    patch, bins, q, cos = car.address(surface, to_torch3(si.p), toward, prim)
                    got.update(address=dict(patch=int(patch[0]), bin=int(bins[0]), q=[float(x) for x in q[0]], cos=float(cos[0])))
                row["poses"][pose] = got
                print(mode, rec["index"], pose, json.dumps(got), flush=True)
            out["records"].append(row)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"ray_{Path(args.file).stem}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
