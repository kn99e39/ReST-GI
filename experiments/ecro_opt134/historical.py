"""Retest the original WL130B S128 and L132 matched families, at both frozen halves."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from baseline import C, O, WA, generator
from evaluate import Operators, map_composition

sys.path.insert(0, str(C.EXP / "ecro_hist130b"))
import stack130b as H
import analyze130b as A

ARM = O.ARM_MAP


def compose(wl, scene, nets, fn):
    sphere = wl == "S128"
    source = "bounce" if sphere else "light"
    light = scene.lights[0]
    room = None
    if sphere:
        room = H.SC.RoomStateTex(scene.pl, light, H.M_PER_CELL, generator(H.CM.seed_of("room", wl)))
    torch.cuda.reset_peak_memory_stats()
    with map_composition(fn) as counts:
        (raw, info), elapsed = WA.map_time(lambda: H.EV.run_config(
            scene.pl, source, light, H.N_HALF, H.CM.seed_of("maps", wl), [ARM],
            {"lt": light, "room": room, "nets": nets}))
    values = raw[ARM]["maps"].double()
    E = (values[:, :H.S.NFAM].sum(1) / H.S.HB_R ** 2).float()
    ER = (values[:, 0] / H.S.HB_R ** 2).float()
    basis = {"E": E, "ER": ER}
    return basis, {"map_ms": elapsed, "counts": counts, "memory": C.mem(), "ledger": info[ARM]["ledger"]}


def readout(wl, camera, scene, response, basis):
    sphere = wl == "S128"
    images, pieces = [], {}
    for half in range(2):
        seed = H.CM.seed_of("readout", wl, half)
        e = basis["E"][half].double().to(H.DEV)
        if sphere:
            er = basis["ER"][half].double().to(H.DEV)
            result, _, _ = H.CA.opt_readout_ml(scene.pl, camera, H.CM.RES, {ARM: {"m": e, "mR": er}},
                                              H.CM.SPP_CAM, H.CM.SPP_CAM, seed)
            image = result[ARM]["m"][..., 0, :].astype(np.float32)
            pieces[f"reflected_{half}"] = result[ARM]["mR"][..., 0, :].astype(np.float32)
        else:
            hit, _, _, _ = H.lens_cam_half(scene, camera, H.CM.RES, H.CM.SPP_CAM, seed,
                                          {ARM: WA.SmoothResponse(response)}, {ARM: e})
            room, _, _ = H.CA.opt_readout_ml(scene.pl, camera, H.CM.RES, {ARM: {"m": e}},
                                            H.CM.SPP_CAM, H.CM.SPP_CAM, seed + 500)
            hit, room = hit[ARM].astype(np.float32), room[ARM]["m"][..., 1, :].astype(np.float32)
            image = hit.astype(np.float64) + room.astype(np.float64)
            pieces[f"lens_first_{half}"], pieces[f"room_first_{half}"] = hit, room
        images.append(image.astype(np.float64))
    return images, pieces


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    ops = Operators()
    report = {"revision": C.git_head(), "env": C.env_record(), "witnesses": {}}
    for wl, candidates in (("S128", ("OA", "OB", "OC", "OD", "OCB")), ("L132", ("OB",))):
        _, camera_spec, scene = H.setup(wl)
        camera = H.GM.register_camera(wl, camera_spec)
        nets, identities = H.nets_frozen()
        response = H.RS.LearnK(scene.pl.dom, nets[O.SEED])
        refs, _, _ = A.load_stack(wl)
        refs["O0"] = refs["R4a"]
        ref = A.load_probe(wl)
        kind = A.scene_of_wl(wl)
        roi = A.roi_of(ref, kind)
        original_maps = torch.load(H.CM.OUT / "stack" / f"maps_{wl}.pt", weights_only=False)["arms"][ARM]
        row = {"checkpoint": identities, "over_roi": int(roi.sum()), "halves": 2,
               "entry_atoms_per_half": H.N_HALF, "camera_spp_per_half": H.CM.SPP_CAM, "cases": {}}
        report["witnesses"][wl] = row
        history = {"O0": [*refs["O0"]], "roi": roi}
        for name in candidates:
            path = root / f"{wl}_{name}.json"
            if path.exists():
                row["cases"][name] = json.loads(path.read_text(encoding="utf-8"))
                with np.load(root / f"{wl}_{name}.npz") as z:
                    refs[name] = [z["half0"], z["half1"]]
                continue
            action = ops.resolve(name, scene.pl.dom, nets[O.SEED])
            basis, case = compose(wl, scene, nets, action)
            (images, detail), case["camera_ms"] = WA.map_time(lambda: readout(wl, camera, scene, response, basis))
            refs[name] = images
            case["maps"] = {key: compare([original_maps[key]], value) for key, value in basis.items()}
            previous, current = np.mean(refs["O0"], axis=0)[roi], np.mean(images, axis=0)[roi]
            case["paired_roi"] = compare([previous], current)
            case["roi_peak_abs_delta"] = float(np.abs(current - previous).max())
            case["historic_metric"] = A.boot_arm([ref], [refs], kind, "match", name)
            case["historic_pooled_l1"] = A.l1_bias([ref], [refs], kind, name)
            np.savez_compressed(root / f"{wl}_{name}.npz", half0=images[0], half1=images[1], **detail)
            C.jdump(case, path)
            row["cases"][name] = case
            print(wl, name, f"maps {case['map_ms']:.1f} ms", "historic eps", case["historic_metric"]["eps"], flush=True)
        row["historic_controls"] = {name: A.boot_arm([ref], [refs], kind, "match", name)
                                     for name in ("R1", "R2", "O0")}
        row["footprints"] = A.footprint([ref], [refs], kind, ["R0", "R1", "R2", "O0", *candidates])
        reference_images = [A.arm_imgs(ref, refs, "match", name) for name in ("R0", "R1", "R2", "O0")]
        np.savez_compressed(root / f"{wl}_references.npz", roi=roi,
                            **{name: np.mean(images, axis=0) for name, images in zip(("R0", "R1", "R2", "O0"), reference_images)})
        C.jdump(report, root / "historical.json")
    report["complete"] = True
    C.jdump(report, root / "historical.json")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
