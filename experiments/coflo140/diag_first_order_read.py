"""Development diagnostic (no result of the batch): is light lost when the camera reads a lattice state?

The camera's n = 2 band is a next-event estimate at x2 (L2) and is scored against the path-traced reference. The same
band can be had from a state: the physical light-traced first-order outgoing state 'q' (light scattered once), put
on the scene's layout and read at x2 through the same camera records. Both are the same physical quantity; the
second passes through the lattice (projection on the layout, read at x2), the first does not. Their difference on the
scored pixels is what the projection and the read change at the order where the truth is at hand.

  python diag_first_order_read.py <protocol or development config> [--launches 8] [--out DIR]

Uses the oracle arm's cached layout of the config's output folder. Writes first_order_read.npz / .json there (or
--out): per half the image of the read state (H_q) and of L2, and their sums and debiased relative L2.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "experiments/ecro_d01b")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--launches", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    if isinstance(P["layout_rule"], str):
        P["layout_rule"] = json.loads((HERE / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import drjit as dr
    import materials as M
    import reference as REF
    import scenes
    import stats_b as SB
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.interop import release_device_memory
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training.targets import probe_states

    name = P["scene"]
    src = ROOT / P["out"]
    out = Path(a.out) if a.out else src
    out.mkdir(parents=True, exist_ok=True)
    scene = scenes.load(name, mi)
    adapter = MeshSceneAdapter(scene, P["patch_size"], back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=dict(partition="grid"))
    car = SurfaceCarrier(adapter.specs, device="cuda")
    width, height = adapter.resolution
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm="oracle", compilers=None)
    layout = mats.layout(P["patch_size"], src / f"{name}_oracle_layout.pt")
    layout.storage = P.get("storage")
    image = lambda x: x.reshape(height, width, 3).cpu().numpy().astype(np.float32)
    Hq, L2, L1, seconds = [], [], [], []
    for half in range(2):
        t = time.time()
        seed = P["seeds"]["coflo"] + 100000 * half
        cam = TransportCamera(adapter, car, P["camera_spp_per_half"], seed + 77, batch=P.get("camera_batch", 4))
        base, samples = cam.trace()
        L2.append(image(base["L2"]))
        L1.append(image(base["L1"]))
        phys = {"q": layout.outgoing_field()}
        probe_states(adapter, car, phys, P["depth"], P["packets"], a.launches, seed + 900)
        Hq.append(image(cam.read(samples, phys["q"])))
        del phys, samples, base, cam
        release_device_memory()
        seconds.append(time.time() - t)
        print(f"{name} first-order read half {half} {seconds[-1]:.1f}s", flush=True)
    surface = REF.pixel_rois(mi, dr, adapter)
    Hq, L2, L1 = np.stack(Hq), np.stack(L2), np.stack(L1)
    np.savez_compressed(out / "first_order_read.npz", H_q=Hq, L2=L2, L1=L1, roi_surface=surface)
    st = SB.debiased(Hq[0], L2[0], Hq[1], L2[1], surface)
    lum = lambda x: float(SB.lum(x.mean(0).astype(np.float64))[surface].sum())
    info = dict(scene=name, config=str(a.protocol), launches=a.launches, packets=P["packets"], camera_spp_per_half=P["camera_spp_per_half"],
                patches=car.NP, seconds=seconds, sum_read_state=lum(Hq), sum_L2=lum(L2), energy=lum(Hq) / max(lum(L2), 1e-30),
                eps=float(st["eps"]), se=None if st.get("se") is None else float(st["se"]), n_eff=st.get("n_eff"),
                what="physical first-order outgoing state on the layout, read at x2 (H_q), against the camera's next-event "
                     "estimate at x2 (L2), scored pixels; stats_b.debiased over the two halves")
    (out / "first_order_read.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf8")
    print(json.dumps(info, default=str), flush=True)


if __name__ == "__main__":
    main()
