"""WL139B ROIs of one sss configuration (pose A), in addition to the Phase D surface / medium ROIs:

  contact  floor pixels (floor: the rect the sphere rests on) whose first hit lies within 0.18 (world units) of the sphere centre, measured in the floor
           plane, excluding pixels within one pixel of any medium-first ray: the WL112 / WL113 "near" region of the historical SSS gate (common112.masks), applied to this
           fixture's floor and sphere. A pixel belongs to it only if all its rays do (phase_d.pixel_rois rule).

  python experiments/coflo139b/rois139b.py OUT [view=sss:0]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments/coflo139"), str(ROOT), str(ROOT / "experiments/ecro_d01b")]
import phase_d as D                                                     # noqa: E402

NEAR = 0.18


def main(out, view="sss:0", seed=5, spp=16):
    fx = D.load_view(view)
    res = fx.resolution
    names = [s.shape_id for s in fx.specs]
    c = np.asarray(fx.medium["center"], np.float64)
    rad = float(fx.medium["radius"])
    # the floor: the rect the sphere rests on (plane at distance ~ radius from the centre, normal toward the centre)
    cand = []
    for i, s in enumerate(fx.specs):
        if s.kind != "rect":
            continue
        T = np.asarray(s.to_world, np.float64)
        nn = T[:3, 2] / np.linalg.norm(T[:3, 2])
        dist = float((c - T[:3, 3]) @ nn)
        if dist > 0:
            cand.append((abs(dist - rad), i, nn))
    _, floor, n = min(cand, key=lambda x: x[0])
    from coflo.physical.tracing import medium_spec_index
    spec_m = medium_spec_index(fx)
    ray, pixel = fx.rays(seed, spp)
    si = fx.scene.ray_intersect(ray)
    index = np.array(fx.shape_index(si)).astype(np.int64)
    valid = np.array(si.is_valid()) & (index < len(fx.specs))
    p = np.stack([np.array(si.p.x), np.array(si.p.y), np.array(si.p.z)], -1).astype(np.float64)
    d = p - c
    r = np.linalg.norm(d - (d @ n)[:, None] * n, axis=-1)
    ok = valid & (index == floor) & (r < NEAR)
    contact = np.ones(res * res, bool)
    np.logical_and.at(contact, np.array(pixel), ok)
    contact = contact.reshape(res, res)
    # pixels any of whose rays reach the medium, dilated by one pixel, are excluded: the camera's own jittered rays
    # at the sphere silhouette would otherwise mix medium-first samples into the floor region
    med_any = np.zeros(res * res, bool)
    np.logical_or.at(med_any, np.array(pixel), valid & (index == spec_m))
    med_any = med_any.reshape(res, res)
    dil = med_any.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            dil |= np.roll(np.roll(med_any, dy, 0), dx, 1)
    contact &= ~dil
    out.mkdir(parents=True, exist_ok=True)
    tag = view.replace(":", "_")
    np.savez_compressed(out / f"rois_{tag}.npz", contact=contact)
    info = dict(view=view, floor_spec=floor, floor_normal=n.tolist(), sphere_center=c.tolist(),
                sphere_radius=fx.medium["radius"], near=NEAR, contact_pixels=int(contact.sum()), specs=names)
    (out / f"rois_{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    main(Path(sys.argv[1]), **kw)
