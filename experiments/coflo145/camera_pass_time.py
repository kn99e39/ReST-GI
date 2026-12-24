"""Times of the first-hit camera pass and of the read, one read record a pixel, all-diffuse fixture at rest
(measurement only): python camera_pass_time.py <out.json> <res> <spp...>. Median of three images after a warm-up image."""
import json, sys, time
import numpy as np
import torch
import lib145 as B
from lib145 import L
from first_hit_readout import Scene
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.field import FunctionalField

def sync():
    torch.cuda.synchronize(); return time.perf_counter()

B.add_placements("test", 8, 145300)
out_file, res = sys.argv[1], int(sys.argv[2])
result = {}
view = Scene("diffuse", "rest", res)
field = FunctionalField(view.carrier, 5, 11)
field.values.uniform_(0, 1)
n = res * res
for spp in [int(x) for x in sys.argv[3:]]:
    rows, keep = [], None
    for k in range(4):
        cam = TransportCamera(view.adapter, view.carrier, spp, L.CAMERA_SEED + k, batch=max(1, min(spp, (1 << 24) // n)))
        t0 = sync(); base, rec = cam.trace_first(reads=1); t1 = sync()
        h = cam.read(rec, field); t2 = sync()
        rows.append((t1 - t0, t2 - t1))
        if k == 0:
            keep = (float(base["EMIT"].sum()), float(base["L1"].sum()), float(h.sum()), len(rec["surface"]))
        del cam, base, rec, h
    r = np.array(rows[1:])
    result[str(spp)] = dict(trace=float(np.median(r[:, 0])), read=float(np.median(r[:, 1])), sum_EMIT=keep[0], sum_L1=keep[1], sum_H=keep[2], records=keep[3], runs=rows)
    json.dump(dict(resolution=res, reads=1, samples=result), open(out_file, "w"), indent=1)
    print(f"res {res} spp {spp} trace {1000*np.median(r[:,0]):.1f} read {1000*np.median(r[:,1]):.1f} ms | sums EMIT {keep[0]:.6f} L1 {keep[1]:.6f} H {keep[2]:.4f} records {keep[3]:,}", flush=True)
