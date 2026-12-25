"""WL146H measurement: mirror, glass and narrow-lobe senders on the room fixture of first_hit_readout.py, with the
source's light through delta events in the state (without records) and in ray records (coflo.transport.delta_chains).

Scene configuration and measurement only; every mechanism is canonical code (coflo/). Per case: the link coupling, the
composition's explicit orders b_2 .. b_12 as one read state (coflo.transport.compose.explicit_total; compiled
operators, no learned generator), and the first-hit camera at 256 samples a pixel. Reference: the path-traced halves
that first_hit_readout.py saved.

    python chain_senders.py <out folder> <folder with reference_*.npz> --case mirror_floor mirror_cube
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import first_hit_readout as F                                                   # noqa: E402
from first_hit_readout import LINKS, L, Scene, TransportCamera, compare, rotation_operators, scene_coupling, torch   # noqa: E402
from coflo.physical.response_sampling import scene_lobes                        # noqa: E402
from coflo.physical.tracing import surface_cover                                # noqa: E402
from coflo.rendering.first_hit import relation_holds_emitters                   # noqa: E402
from coflo.transport.compose import explicit_total                              # noqa: E402
from coflo.transport.delta_chains import DeltaChains                            # noqa: E402
from coflo.transport.exposure import Exposure                                   # noqa: E402
from coflo.transport.material_readout import MaterialReadout                    # noqa: E402
from coflo.transport.readout import assembled                                   # noqa: E402

DEPTH = {"mirror_floor": 64, "mirror_cube": 64, "glass_sphere": 64, "glossy_floor_0.05": 12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("references")
    ap.add_argument("--case", nargs="+", default=list(DEPTH))
    ap.add_argument("--orders", type=int, default=12)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--launches", type=int, default=4)
    ap.add_argument("--packets", type=int, default=1 << 20)
    ap.add_argument("--domain-atoms", type=int, default=1 << 18, help="atoms an order draws on the glass boundary")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for case in a.case:
        t0 = time.perf_counter()
        sc = Scene(case, "rest", 256)
        sc.domain_atoms = a.domain_atoms
        ad, car = sc.adapter, sc.carrier
        halves = np.load(Path(a.references) / f"reference_{case}_rest_depth{DEPTH[case]}.npz")["reference"].astype(np.float64)
        ra, rb = halves[0, 0], halves[1, 0]
        ops, read = rotation_operators(sc.ops, car), MaterialReadout(car, sc.spatial)
        cover = Exposure(car, surface_cover(ad), skip=read.primary < 0)
        coupling = scene_coupling(ad, car, source=relation_holds_emitters(ad), lobes=scene_lobes(ad, car), exposure=cover, **LINKS["level1"])
        chains = DeltaChains(ad, car)
        t1 = time.perf_counter()
        chains.trace()
        row = dict(case=case, patches=int(car.NP), setup_seconds=t1 - t0, first_trace_seconds=time.perf_counter() - t1,
                   chain_surfaces=[s.shape_id for s, c in zip(ad.specs, chains.surfaces.tolist()) if c], arrivals=len(chains),
                   chain_flux=chains.flux().tolist(), arms={})
        images = dict(reference=((ra + rb) / 2).astype(np.float32))
        for arm, with_ in (("without", None), ("records", chains)):
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            R, seconds = explicit_total(ad, car, ops, sc.spatial, orders=a.orders, launches=a.launches, packets=a.packets, seed=146801,
                                        medium=sc.domain("state"), coupling=coupling, read=read, chains=with_)
            R.expose(cover)
            assembled(R)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            cam = TransportCamera(ad, car, a.spp, L.CAMERA_SEED, batch=16, chains=with_)
            base, rec = cam.trace_first()
            H = cam.read(rec, R)
            low = (base["EMIT"] + base["L1"]).cpu().numpy()
            img = low + H.cpu().numpy()
            images[arm], images[arm + "_camera"] = img.astype(np.float32), low.astype(np.float32)
            row["arms"][arm] = dict(state_seconds=t3 - t2, parts={k: round(v, 3) for k, v in seconds.items()}, **compare(img, ra, rb))
            print(case, arm, {k: round(v, 4) for k, v in row["arms"][arm].items() if isinstance(v, float)}, flush=True)
            del R, rec, H
            L.release()
        np.savez_compressed(out / f"senders_{case}.npz", **images)
        (out / f"senders_{case}.json").write_text(json.dumps(row, indent=1), encoding="utf8")
        print(case, "chain surfaces", row["chain_surfaces"], "arrivals", row["arrivals"], "setup", round(row["setup_seconds"], 1), "s", flush=True)


if __name__ == "__main__":
    main()
