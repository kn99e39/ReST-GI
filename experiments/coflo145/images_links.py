"""WL145 development check (not a protocol): the camera's multi-bounce band with the link relation in place of the
traced records, against the path-traced references of the earlier development images.

    python images_links.py <reference folder with images_<pose>.npz> <models folder> <out folder> [pose ...]

A pose without a stored reference gets one here (two path-traced images of 4096 spp), kept in the out folder.

Arms: fixed Lambert factors and the trained generator L_1 (not retrained), each on the traced records and on the link
relation (two refinement settings for the fixed factors). Same camera, seeds and launches as evaluate145.py images."""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import GT, L, S, torch                                              # noqa: E402
from links_dev import Fixed, HLinks                                             # noqa: E402
from links_blocks import BlockLinks                                             # noqa: E402

REF, MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
RECORDS = HERE.parents[1] / "results/coflo145/records/test"
LAUNCHES = 32
CHEAP, FINE = dict(eps=1., max_level=6, vis_level=2, r0=1, eps_r=4., max_r=2), dict(eps=.5, max_level=6, vis_level=3, r0=1, eps_r=.5, max_r=4)


class Arm:
    def __init__(self, net, relation):
        self.net, self.relation = net, relation


def main():
    held = B.add_placements("test", 8, 145300)
    order = ("rest", *L.EDITS, *held)
    poses = tuple(sys.argv[4:]) or ("rest", "sphere_far")
    room = B.Room("P")
    P = room.local.P
    fixed = Fixed().cuda()
    fixed.rho = room.local.x[:, 1:4]
    c = torch.load(MODELS / "L_1.pt", map_location="cpu", weights_only=False)
    trained = B.model(c["arm"]).to("cuda").eval()
    trained.load_state_dict(c["state"])
    current = {}

    def incident(arm, geometry, source):
        fx, u = current["fx"], current["unit"]
        E = B.FunctionalField(fx.carrier, 7, 7)
        u.moments = arm.net.moments(source.values, P, 64)
        u.relation = current["relations"][arm.relation]
        v = E.values.view(P, 64, -1, 3)
        with torch.no_grad():
            for p in torch.arange(P, device="cuda").split(48):
                v[p] = B.incident("L", arm.net, u, p)
        return E

    GT.global_incident = incident
    arms = {"fixed_records": Arm(fixed, "records"), "fixed_links": Arm(fixed, "cheap"), "fixed_links_fine": Arm(fixed, "fine"),
            "trained_records": Arm(trained, "records"), "trained_links": Arm(trained, "cheap")}
    names = list(arms)
    lum = lambda x: x @ np.array([.2126, .7152, .0722])
    rows = {}
    for pose in poses:
        i = order.index(pose)
        t0 = time.time()
        fx = L.fixture("P", pose)
        if (REF / f"images_{pose}.npz").exists():
            z = dict(np.load(REF / f"images_{pose}.npz"))
        else:
            if not (OUT / f"reference_{pose}.npz").exists():
                refs = [S.reference_bands(fx, B.DEPTH, 4096, 145700 + 10 * i + k).astype(np.float32) for k in range(2)]
                np.savez_compressed(OUT / f"reference_{pose}.npz", reference=refs[0], reference_b=refs[1])
                L.release()
            z = dict(np.load(OUT / f"reference_{pose}.npz"))
        ref = .5 * (z["reference"][3] + z["reference_b"][3])
        fx.ops, fx.spatial = room.fx.ops, room.fx.spatial
        d = torch.load(RECORDS / f"{pose}.pt", map_location="cpu", weights_only=False)
        d.pop("target"); d.pop("again")
        u = B.Unit(room, d)
        relations = {"records": u.relation}
        info = {}
        relations["cheap"] = BlockLinks(fx.carrier, **CHEAP)
        relations["fine"] = HLinks(fx.carrier, **FINE)
        info = {k: dict(entries=len(relations[k].row), build_s=relations[k].seconds) for k in ("cheap", "fine")}
        current.update(fx=fx, unit=u, relations=relations)
        kept = {}
        S.coflo_response(fx.adapter, fx.carrier, fx.ops, fx.spatial, lambda n, f: kept.__setitem__(n, f.values.cpu()), launches=LAUNCHES,
                         packets=1 << 22, seed=145801 + 1000 * i, generator=arms[names[0]], geometry=True, arms={n: arms[n] for n in names[1:]})
        kept[f"learned_{names[0]}"] = kept.pop("learned")
        L.release()
        base = kept["single"] + kept["explicit"]
        bands = {}
        for n in names:
            bands[f"H_{n}"] = S.read_bands(fx, base + kept[f"learned_{n}"], spp=256, seed=L.CAMERA_SEED, readouts=("A",))["H_A"].astype(np.float32)
            L.release()
        np.savez_compressed(OUT / f"links_{pose}.npz", **bands)
        scale = lum(ref).mean()
        row = dict(relations=info, seconds=time.time() - t0,
                   reference_noise=float(np.sqrt(((lum(z["reference"][3]) - lum(z["reference_b"][3])) ** 2).mean()) / 2 / scale))
        for n in names:
            e = (lum(bands[f"H_{n}"].reshape(ref.shape)) - lum(ref)) / scale
            row[n] = dict(rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))
        for n in ("none", "R_1", "L_1"):                                        # the earlier development images, same reference
            if f"H_{n}" in z:
                e = (lum(z[f"H_{n}"].reshape(ref.shape)) - lum(ref)) / scale
                row[f"earlier_{n}"] = dict(rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()))
        rows[pose] = row
        print(pose, json.dumps({k: (round(v["rmse"], 4), round(v["bias"], 4)) if isinstance(v, dict) and "rmse" in v else v for k, v in row.items() if k != "relations"}), flush=True)
        del kept, base, relations, u
        L.release()
    (OUT / f"links_images_{'_'.join(poses)}.json").write_text(json.dumps(rows, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
