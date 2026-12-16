"""Original-budget historical and RGB witnesses for the frozen final sink."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from bench import measure_binding
from baseline import WA, PROTOCOL, archived_maps, compare, make_frame, scene_state
from evaluate import map_composition
import historical as hist
from runtime import C, O, clock
from source_basis import SourceBasis


def history(root, arm, wl):
    H, A = hist.H, hist.A
    _, camera_spec, scene = H.setup(wl)
    view = H.GM.register_camera(wl, camera_spec)
    nets, hashes = H.nets_frozen()
    model = H.RS.LearnK(scene.pl.dom, nets[O.SEED])
    operator, setup = measure_binding(scene, arm)
    basis, case = hist.compose(wl, scene, nets, operator)
    (images, pieces), case["camera_ms"] = WA.map_time(lambda: hist.readout(wl, view, scene, model, basis))
    refs, _, _ = A.load_stack(wl)
    refs["O0"] = refs["R4a"]
    refs[arm] = images
    ref = A.load_probe(wl)
    scene_type = A.scene_of_wl(wl)
    roi = A.roi_of(ref, scene_type)
    original = torch.load(H.CM.OUT / "stack" / f"maps_{wl}.pt", weights_only=False)["arms"][hist.ARM]
    case["map_parity"] = {k: compare([original[k]], v) for k, v in basis.items()}
    case["half_parity"] = [compare([a], b, fp64=True) for a, b in zip(refs["O0"], images)]
    case["paired_roi"] = compare([np.mean(refs["O0"], axis=0)[roi]], np.mean(images, axis=0)[roi], fp64=True)
    case["historical"] = {name: A.boot_arm([ref], [refs], scene_type, "match", name) for name in ("R1", "O0", arm)}
    case["footprint"] = A.footprint([ref], [refs], scene_type, ["R0", "R1", "O0", arm])
    case["checkpoint"] = hashes
    case["revision"] = C.git_head()
    case["runner_sha256"] = C.sha_file(Path(__file__).resolve())
    case["binding"] = setup
    case["residency"] = operator.resident()
    case["roi_pixels"] = int(roi.sum())
    case["entry_samples_per_half"] = H.N_HALF
    case["camera_spp_per_half"] = H.CM.SPP_CAM
    mean = {name: np.mean(A.arm_imgs(ref, refs, "match", name), axis=0) for name in ("R0", "R1", "O0", arm)}
    np.savez_compressed(root / f"{wl}_{arm}.npz", roi=roi, half0=images[0], half1=images[1], **mean, **pieces)
    C.jdump(case, root / f"{wl}_{arm}.json")
    print(wl, arm, case["paired_roi"], case["historical"][arm]["verdict"], flush=True)


def mixed(root, arm):
    from bench import warm_trials

    pr, scene, nets, hashes = scene_state("E3_MIX")
    net = nets[O.SEED]
    operator, setup = measure_binding(scene, arm)
    with map_composition(operator) as count:
        basis, build = clock(lambda: SourceBasis(pr, scene, net, scene.name))
    maps = basis.apply(scene, net)
    one, two = (O.scene(name)[1] for name in ("E3_L1", "E3_L2"))
    first, second = basis.apply(one, net), basis.apply(two, net)
    refs, sha = archived_maps(scene.name)
    warm = warm_trials({"rgb_basis_apply": lambda: basis.apply(scene, net)})
    O.SC.activate(one)
    recolour_ctx, _, recolour_config = make_frame(one, first)
    recolour_response = O.RS.LearnK(one.pl.dom, net)
    warm_frame = warm_trials({"colour_edit_to_frame": lambda: WA.frame(
        one, recolour_ctx, "V0", recolour_config, PROTOCOL["camera_seed"], recolour_response,
        O.irr(basis.apply(one, net), O.ARM_MAP), True)}, n=3)
    O.SC.activate(scene)
    ctx, irradiance, config = make_frame(scene, maps)
    response = O.RS.LearnK(scene.pl.dom, net)
    frame, rendered = clock(lambda: WA.frame(scene, ctx, "V0", config, PROTOCOL["camera_seed"], response, irradiance, True))
    stale_rejected = False
    try:
        basis.apply(O.scene("E2_MOV")[1], net)
    except ValueError:
        stale_rejected = True
    torch.save(maps, root / f"E3_MIX_{arm}.pt")
    np.savez_compressed(root / f"E3_MIX_{arm}.npz", **frame)
    report = {"revision": C.git_head(), "runner_sha256": C.sha_file(Path(__file__).resolve()),
              "checkpoint": hashes, "reference_sha256": sha, "maps": {k: compare([refs[k]], v) for k, v in maps.items()},
              "superposition": {k: compare([v], first[k] * .5 + second[k]) for k, v in maps.items()}, "cold_build": build,
              "warm_recomposition": warm, "warm_colour_edit_to_frame": warm_frame,
              "camera": rendered, "rgb_basis_resident_bytes": basis.resident_bytes,
              "setup": setup, "current_descriptor": operator.resident(), "changed_support_rejected": stale_rejected,
              "counts": count}
    C.jdump(report, root / f"E3_MIX_{arm}.json")
    print("E3_MIX", arm, report["maps"], flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm")
    p.add_argument("fixture", choices=("S128", "L132", "E3_MIX"))
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    if args.fixture == "E3_MIX":
        mixed(args.root, args.arm)
    else:
        history(args.root, args.arm, args.fixture)
    C.flush_profiler()
    os._exit(0)


if __name__ == "__main__":
    main()
