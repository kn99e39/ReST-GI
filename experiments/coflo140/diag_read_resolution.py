"""Development diagnostic (no result of the batch): does the lattice resolution set what the camera reads from a state?

The physical light-traced second-event state Y2 is pure particle transport; the only approximation between it and
the path-traced n = 3 band is its projection on the layout and the read at x2. This script traces Y2 on several
layouts of the same scene and reads each through the camera:

  base      the scene's layout as the protocol decides it (cached oracle layout of the config's output folder)
  angular   the same carrier and spatial nodes, outgoing angular nodes raised to --angular on every group that has
            more than 2
  carrier   a finer carrier (patch size and surface budget from --fine-patch / --fine-budget), the base rule's nodes
  both      the finer carrier with the raised angular nodes

  python diag_read_resolution.py <development config> --reference <split reference npz at depth 3> [--launches 8]

Output: read_resolution_<variant>.npz and read_resolution.json in --out: per variant and half the image of the read state, and per variant its
sum over the scored pixels against the reference's 'rest' band n = 3 (stats_b.debiased over the two halves).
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
    ap.add_argument("--reference", required=True, help="reference_split.py output at depth 3 (band n3p = n3)")
    ap.add_argument("--launches", type=int, default=8)
    ap.add_argument("--angular", type=int, default=17)
    ap.add_argument("--fine-patch", type=float, default=0.125)
    ap.add_argument("--fine-budget", type=int, default=16384)
    ap.add_argument("--variants", default="base,angular,carrier,both")
    ap.add_argument("--out", required=True)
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
    from coflo.transport.layout import StateLayout

    name = P["scene"]
    src = ROOT / P["out"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = scenes.load(name, mi)
    ref = np.load(a.reference)
    rest = ref["rest"][:, 2].astype(np.float64)                 # [2, H, W, 3]
    info = dict(scene=name, config=str(a.protocol), launches=a.launches, packets=P["packets"],
                            camera_spp_per_half=P["camera_spp_per_half"], reference=str(a.reference), variants={})
    base_nodes = None
    for variant in a.variants.split(","):
        try:
            t = time.time()
            fine = variant in ("carrier", "both")
            size = a.fine_patch if fine else P["patch_size"]
            budget = a.fine_budget if fine else P.get("surface_budget")
            adapter = MeshSceneAdapter(scene, size, back=P["back"], budget=budget, mesh=dict(partition="grid"))
            car = SurfaceCarrier(adapter.specs, device="cuda")
            width, height = adapter.resolution
            mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm="oracle", compilers=None)
            if base_nodes is None:
                d = torch.load(src / f"{name}_oracle_layout.pt", map_location="cuda", weights_only=False)
                base_nodes = {g: tuple(v) for g, v in d["nodes"].items()}
            nodes = dict(base_nodes)
            if variant in ("angular", "both"):
                nodes = {g: (v[0], a.angular if v[1] > 2 else v[1]) for g, v in nodes.items()}
            layout = StateLayout.from_groups(car, mats.groups.coverage(), nodes, patch_size=size, rule=dict(diagnostic=variant))
            layout.storage = P.get("storage")
            image = lambda x: x.reshape(height, width, 3).cpu().numpy().astype(np.float32)
            halves = []
            for half in range(2):
                seed = P["seeds"]["coflo"] + 100000 * half
                cam = TransportCamera(adapter, car, P["camera_spp_per_half"], seed + 77, batch=P.get("camera_batch", 4))
                base, samples = cam.trace()
                phys = {"Y2": layout.outgoing_field()}
                probe_states(adapter, car, phys, 3, P["packets"], a.launches, seed + 900)
                halves.append(image(cam.read(samples, phys["Y2"])))
                del phys, samples, base, cam
                release_device_memory()
            surface = REF.pixel_rois(mi, dr, adapter)
            H = np.stack(halves).astype(np.float64)
            st = SB.debiased(H[0], rest[0], H[1], rest[1], surface)
            lum = lambda x: float(SB.lum(x.mean(0))[surface].sum())
            z = layout.sizes()
            row = dict(patches=car.NP, patch_size=size, surface_budget=budget, outgoing_bytes=layout.nbytes()[1],
                       group_nodes={str(g): list(v) for g, v in nodes.items()},
                       outgoing_spatial_nodes=[int(z[:, 2].min()), int(z[:, 2].max())],
                       sum_read=lum(H), sum_rest_n3=lum(rest), energy=lum(H) / max(lum(rest), 1e-30), eps=float(st["eps"]),
                       se=None if st.get("se") is None else float(st["se"]), n_eff=st.get("n_eff"), seconds=time.time() - t,
                       peak_torch_gb=torch.cuda.max_memory_allocated() / 1e9)
            info["variants"][variant] = row
            np.savez_compressed(out / f"read_resolution_{variant}.npz", H=H.astype(np.float32), roi_surface=surface)
            print(variant, json.dumps(row, default=str), flush=True)
            (out / "read_resolution.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf8")
            del adapter, car, mats, layout
            release_device_memory()
            torch.cuda.reset_peak_memory_stats()

        except Exception as error:            # a variant that fails is recorded; the others still run
            import traceback
            traceback.print_exc()
            info["variants"][variant] = dict(error=repr(error))
            (out / "read_resolution.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf8")
            release_device_memory()

if __name__ == "__main__":
    main()
