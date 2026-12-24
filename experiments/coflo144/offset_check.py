"""Does the ray offset at the medium boundary change the image? Mitsuba's volpath moves a ray by (1 + max |p|) RayEpsilon
at every surface; our walk by medium["offset"]. The camera bands n = 0 to 2 are measured for several offsets (diagnostic).

    python offset_check.py PROTOCOL
"""

import json
import os
import sys
from pathlib import Path

import lego_run as R
import numpy as np


def main():
    P = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    L = R.Lego(P)
    import drjit as dr
    import mitsuba as mi
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    a, n = L.adapter, P["resolution"]
    ray, _ = a.rays(5, 1)
    si = a.scene.ray_intersect(ray)
    part, p = np.array(a.shape_index(si)).astype(int), np.abs(np.array(si.p)).reshape(-1, 3).max(1)
    names = [s.shape_id for s in a.specs]
    yellow = part == names.index("yellow")
    eps = float(mi.math.RayEpsilon)
    print("RayEpsilon", eps, "Mitsuba's offset on yellow, mean and range", float((1 + p[yellow]).mean() * eps), float((1 + p[yellow]).min() * eps),
          float((1 + p[yellow]).max() * eps), "mean free paths", [round(1 / s, 5) for s in a.medium["sigma"]], flush=True)
    refs = [np.load(R.DATA / P["out"] / f"R0_h{h}.npz")["R"].reshape(-1, 3).astype(float) for h in (0, 1)]
    print("reference yellow", (sum(refs) / 2)[yellow].sum(0).round(1).tolist(), flush=True)
    for offset in (1e-5, 1e-4, 2e-4, 3e-4):
        a.medium["offset"] = offset
        bands, _ = TransportCamera(a, L.car, P["camera_spp_per_half"], 77, medium_excursion=True, connect=True).trace()
        row = {k: bands[k].reshape(-1, 3).cpu().numpy()[yellow].sum(0).round(1).tolist() for k in ("L1", "L2")}
        print(f"offset {offset:.0e}  yellow {row}", flush=True)
        del bands, _
        release_device_memory()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
