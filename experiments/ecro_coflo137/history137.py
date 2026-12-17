"""Evaluate new WL137 transport on the archived WL130B worklist and estimator."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from compose import D01, generator
from ports import DEVICE, DT, O, FrozenResponse, sender
from run137 import OUT, file_sha

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecro_hist130b"))
import stack130b as H
import analyze130b as A


def work(wl, model, atoms, spp):
    _, cam, sc = H.setup(wl)
    lens = H.CM.scene_of(wl) == "lens"
    camkey = H.GM.register_camera(wl, cam)
    room = D01("NONE", res=H.CM.RES)
    room.pl, room.lights = sc.pl, sc.lights
    room.external_domain = True
    room.optical = H.arms_K(sc, H.nets_frozen()[0])["C2_s13001"]
    local = room.carrier
    response = FrozenResponse(local, model)
    arrays, ledgers = {}, []
    for split in (0, 1):
        seed = H.CM.seed_of("maps", wl, split) + 300
        outgoing = None if lens else response(room.source(256, seed + 111))
        incident, maps, ledger = room.optical_flight(atoms, seed, outgoing)
        del outgoing
        o1 = response(incident)
        del incident, maps
        o2 = response(room.fly(o1, room.relation(8, seed + 10))) if lens else None
        res = room.res
        fit = torch.zeros((res**2, 3), device=DEVICE, dtype=DT)
        gen = generator(H.CM.seed_of("readout", wl, split) + 300)
        for o, d, pix in H.CA.cam_chunks(camkey, res, spp, gen, sub=2):
            cls, face, _, _, p, _ = H.SC.first_hit_ml(sc.pl, None, o, d)
            is_room = cls == 1
            pid = local.room.locate(face[is_room], p[is_room])
            state = o2 if lens else o1
            v = local.sample(state, pid, p[is_room], -d[is_room])
            fit.index_add_(0, pix[is_room], v / spp)
            hit = cls == 0
            if lens and bool(hit.any()):
                rigid = room.pl.rigid
                ex, _, _ = O.CA.smooth_chain(room.pl, {"K": room.optical},
                                             rigid.to_local_p(o[hit]), rigid.to_local_d(d[hit]))
                x, w, tag, sid, _, thr = ex.cat()
                x, w = rigid.to_world_p(x), rigid.to_world_d(w)
                c2, f2, u2, v2, p2, _ = H.SC.first_hit_ml(room.pl, None, x + 1e-7 * w, w)
                valid = (c2 == 1) & (H.S.bin_index(f2, u2, v2) >= 0)
                p2 = p2[valid]
                src = local.room.locate(f2[valid], p2)
                val = local.sample(o1, src, p2, -w[valid])
                fit.index_add_(0, pix[hit][sid[valid]], val * thr["K"][valid] / spp)
        arrays[f"candidate_{split}"] = fit.view(res, res, 3).cpu().numpy()
        ledgers.append(ledger)
        print(wl, "split", split, flush=True)
    H.SC.deactivate()
    np.savez_compressed(OUT / f"hist_{wl}.npz", **arrays)
    return ledgers


def score():
    report = {}
    for label, workloads in H.CM.SCENES.items():
        parts, anchors = [], []
        for wl in workloads:
            ref = A.load_probe(wl)
            mask = A.roi_of(ref, label)
            expected = [A.himg(ref, "match", "ref", i) for i in (0, 1)]
            archive, _, _ = A.load_stack(wl)
            with np.load(OUT / f"hist_{wl}.npz") as z:
                vals = [z[f"candidate_{i}"] for i in (0, 1)]
            parts.append((mask, vals, expected))
            anchors.append((mask, archive["R4a"], expected))
        report[label] = dict(candidate=A.boot(parts), archived=A.boot(anchors))
    print(report, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atoms", type=int, default=1048576)
    parser.add_argument("--spp", type=int, default=16)
    args = parser.parse_args()
    checkpoint = OUT / "opaque.pt"
    m = sender()
    m.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    m.eval()
    ledgers = {}
    with torch.no_grad():
        for wl in H.CM.WORKLOADS:
            ledgers[wl] = work(wl, m, args.atoms, args.spp)
    result = dict(atoms=args.atoms, spp=args.spp, opaque_sha256=file_sha(checkpoint), metrics=score(),
                  archived_protocol_sha256=file_sha(H.CM.PROTOCOL), ledgers=ledgers)
    (OUT / "historical.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
