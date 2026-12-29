"""turned.py: WL155: the Reconstructor with the environment (sun and sky) turned, and with the objects turned about their own axes.

    python turned.py out.json out.npz name=net.pt ..

The angles are none of those that data.py makes views with (it leaves out 4 degrees around each), the poses neither. Every image is compared with the one without noise of the same state (4 x 4 sub-pixels with 16 samples each,
the scene's pixel filter): what is left of the noise and what the filter takes away, not the state's error."""

import copy
import json
import sys

import dining                                                           # first (experiments/coflo150)
import numpy as np
from apply import SPPS, srgb_psnr
from data import ASIS, FINE, TRIED, Rooms, tent, turned
from frame import N
from profile_moving import path_of

from coflo.rendering.reconstructor import Reconstructor


def main(table, out, nets):
    rooms, pics, rows = Rooms(), {}, {}
    fine = copy.copy(rooms.room.adapter)
    fine.resolution = (N * FINE, N * FINE)
    cases = {"as the scene has it": (ASIS, {}, path_of(0, 48)), **{f"light at {a} degrees": (a, {}, path_of(0, 48)) for a in TRIED},
             "objects turned": (ASIS, turned(rooms.room.carrier, lambda: 50, 120), [.5, .4, .1, .1, .1])}          # (the chairs by 50 degrees, the things on the table by 120, the lamps low: worklog 152)
    for case, (angle, objects, pose) in cases.items():
        r = None                                                        # (the renderer of the case before goes first: two of the default settings do not fit)
        r = rooms.arranged(case, angle, objects)
        rooms.place(pose)
        r.update()
        clean = tent((sum(r.image(1, 100 + j, adapter=fine)[0] for j in range(16)) / 16).float().view(N * FINE, N * FINE, 3)).double().cpu().numpy()
        pics[f"{case}, clean"], rows[case] = clean.astype(np.float32), {}
        for spp in SPPS:
            for n in ("none", *nets):
                got = [r.image(spp, 1000 + 17 * j, reconstructor=nets.get(n))[0].cpu().numpy().reshape(N, N, 3) for j in range(4)]
                rows[case][f"{n}, {spp}"] = float(np.mean([srgb_psnr(x, clean) for x in got]))
                pics[f"{case}, {n}, {spp}"] = got[0].astype(np.float32)
        print(case, {k: round(v, 2) for k, v in rows[case].items()}, flush=True)
    json.dump(rows, open(table, "w"), indent=1)
    np.savez_compressed(out, **pics)
    dining.end()


if __name__ == "__main__":
    main(*sys.argv[1:3], {a.split("=")[0]: Reconstructor(a.split("=", 1)[1]) for a in sys.argv[3:]})
