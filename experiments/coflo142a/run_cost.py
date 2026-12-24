"""WL142A E2: where the seconds of tracing coupling records go, per sender surface (measurement only; worklog 142A, M3).

    python run_cost.py --out results/coflo142a/primary

Per arm, at rest, for up to 2^20 records of each sender group (sphere, cube, walls): seconds of drawing the sender
addresses, of evaluating the sender rays from the addresses (carrier.rays), of reading the kept rays, of tracing, and of
addressing the receiver endpoints per receiver group. Each number is the smaller of three repetitions.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo142"))
import lib142 as L                                                   # noqa: E402
from lib142 import dr, torch                                         # noqa: E402
from coflo.physical.interop import bool_torch, index_torch, to_torch3    # noqa: E402
from coflo.physical.tracing import depart, intersect                 # noqa: E402

SEED, COUNT, REPEAT = 142001 + 7, 1 << 20, 3


def clock():
    dr.sync_thread()
    return L.sync()


def groups(car):
    sphere, cube = car.patch_surface == car.index["sphere"], car.patch_surface == car.index["cube"]
    return dict(sphere=sphere, cube=cube, walls=~(sphere | cube))


def measure(arm):
    fx = L.fixture(arm, "rest")
    car = fx.carrier
    sto = L.CouplingRecords(car, 1024, SEED, rays="stored")
    sto.build(fx.adapter)
    surface_group = {}
    for name, mask in groups(car).items():
        for i in torch.unique(car.patch_surface[mask]).tolist():
            surface_group[i] = name
    out = {}
    for name, mask in groups(car).items():
        patches = torch.nonzero(mask)[:, 0]
        index = (patches[:, None] * sto.block + torch.arange(sto.block, device=L.DEV)[None]).reshape(-1)
        index = index[torch.linspace(0, len(index) - 1, min(COUNT, len(index)), device=L.DEV).long()]
        best = {}
        for _ in range(REPEAT):
            t = [clock()]
            patch, bins, q = sto.sender(index); t.append(clock())
            point, _, w = car.rays(patch, bins, q); t.append(clock())
            point, w = sto._rays(car, index); t.append(clock())
            packets = depart(point, w, torch.ones_like(point))
            si, hit_index, valid = intersect(fx.adapter, packets)
            front = dr.dot(si.n, -packets.direction) > 0
            ok, surface = bool_torch(valid & front), index_torch(hit_index)
            p, toward, prim = to_torch3(si.p), to_torch3(-packets.direction), index_torch(si.prim_index)
            t.append(clock())
            row = dict(sender_s=t[1] - t[0], evaluated_rays_s=t[2] - t[1], kept_rays_s=t[3] - t[2], trace_s=t[4] - t[3])
            sel = torch.nonzero(ok)[:, 0]
            group = torch.tensor([list(groups(car)).index(surface_group[i]) for i in range(len(car.specs))], device=L.DEV)[surface[sel]]
            for k, receiver in enumerate(groups(car)):
                rows = sel[group == k]
                t0 = clock()
                if len(rows):
                    car.address(surface[rows], p[rows], toward[rows], prim[rows])
                row[f"address_{receiver}_s"] = clock() - t0
                row[f"hits_{receiver}"] = int(len(rows))
            del si, hit_index, valid, front, packets
            L.release()
            best = {k: (min(best[k], v) if k in best and k.endswith("_s") else v) for k, v in row.items()}
        out[name] = dict(records=int(len(index)), group_records=int(mask.sum()) * sto.block, **best)
    return dict(arm=arm, patches=int(car.NP), records=sto.count, groups=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="P,C")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for arm in args.arms.split(","):
        res = measure(arm)
        (Path(args.out) / f"cost_{arm}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res), flush=True)
        L.release()


if __name__ == "__main__":
    main()
