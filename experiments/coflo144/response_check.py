"""One response of the optical boundaries, learned against physical, on the same incident state.

    python response_check.py PROTOCOL [--packets N]

The incident state is the light-traced second incidence e_2 of the Lego scene (what the first production response
reads). Every arm answers it with two seeds, so a physical-physical row gives the noise of the comparison. Rows are
per part: relative L2 over (patch, direction bin) sums, over (patch, 5 x 5 position) sums, and the flux ratio per channel.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

import lego_run as R


def views(field, car, sel):
    v = field.values.view(car.NP, car.NB, 25, 121, 3)
    out = {"direction": torch.zeros(len(sel), car.NB, 3), "position": torch.zeros(len(sel), 25, 3)}
    for s in range(0, len(sel), 64):
        b = v[sel[s:s + 64]].double()
        out["direction"][s:s + 64], out["position"][s:s + 64] = b.sum((2, 3)).cpu(), b.sum((1, 3)).cpu()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--medium-only", action="store_true")
    ap.add_argument("--packets", type=int, default=1 << 21)
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    out = R.DATA / P["out"]
    # opaque parts take no part here: one coarse patch size for them keeps the states small
    P["sizes"] = {n: 2. for n in ("black", "black_open", "brown", "gray", "gray_open", "light_brown", "sand", "yellow_solid")}
    L = R.Lego(P)
    from coflo.physical.interop import release_device_memory
    from coflo.physical.tracing import trace_light
    from coflo.transport.coupling import divide_field, encode_incidence
    from coflo.transport.field import FunctionalField
    car, e = L.car, FunctionalField(L.car, 7, 7)
    t = time.time()
    trace_light(L.adapter, 1 << 21, 2, 77, lambda k, inc: encode_incidence(e, car, inc) if k == 2 else None, None)
    divide_field(e, 1)
    release_device_memory()
    print("incident state", round(time.time() - t, 1), "s", flush=True)
    names = [L.adapter.medium["shape_id"]] + [d["shape_id"] for d in L.adapter.dielectrics]
    got, seconds = {}, {}
    for arm in ("physical", "learned"):
        for k, dom in enumerate(L.domains(arm, out)[:1 if a.medium_only else None]):
            sel = torch.nonzero(car.patch_surface == L.spec(names[k]))[:, 0]
            for seed in (1, 2):
                f, t = FunctionalField(car, 5, 11), time.time()
                dom(e, f, adapter=L.adapter, launches=1, packets=a.packets, seed=1000 * seed + k)
                torch.cuda.synchronize()
                seconds[arm, names[k], seed] = round(time.time() - t, 1)
                print("  ", arm, names[k], seed, seconds[arm, names[k], seed], "s", flush=True)
                got[arm, names[k], seed] = views(f, car, sel)
                del f
                release_device_memory()
    rows, names = {}, names[:1] if a.medium_only else names
    for n in names:
        for label, x, y in (("noise", ("physical", n, 1), ("physical", n, 2)), ("learned", ("learned", n, 1), ("physical", n, 2)),
                            ("learned, other seeds", ("learned", n, 2), ("physical", n, 1))):
            r = {v: float((got[x][v] - got[y][v]).norm() / got[y][v].norm()) for v in ("direction", "position")}
            r["flux"] = (got[x]["position"].sum((0, 1)) / got[y]["position"].sum((0, 1)).clamp_min(1e-30)).tolist()
            r["seconds"] = seconds[x]
            rows[f"{n}: {label}"] = r
            print(f"{n:12s} {label:22s} direction {r['direction']:.4f} position {r['position']:.4f} flux {[round(z, 4) for z in r['flux']]} {seconds[x]} s", flush=True)
    (out / "response_check.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
