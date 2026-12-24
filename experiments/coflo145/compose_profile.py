"""WL145 measurement: seconds of every step from a rigid edit to an image on the canonical composition, with the link
relation in place of traced couplings and the camera's first-hit readout.

One edit = set_pose on the carrier, then (all canonical code)

  update     LinkCoupling.update: the relation and the source relation at the new poses
  source     s from the links that leave the light
  q, single  S s, C q, S E1
  global     E = generator(s) (trained L_1 of WL145 dev3), S E, C, S (learned part); C single, S (explicit part)
  camera     trace_first (first hit, direct light) and the read of single + global, at --spp samples a pixel

The responses are applied densely and in their rotation form; the arm "rotation, one state" builds the sum of the
parts as one state (compose.coflo_total: three responses and two couplings). The Mitsuba scene of the camera is loaded at the new
pose beforehand; its update is not timed (a path tracer pays it as well). Path tracer times at the same resolution
are listed for comparison.

    python compose_profile.py <out.json> [--setting level1] [--resolution 256 1440] [--spp 1 4]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, torch                                                     # noqa: E402
import mitsuba as mi                                                            # noqa: E402
from first_hit_readout import LINKS, Scene, generator                           # noqa: E402
from coflo.rendering.transport_camera import TransportCamera                    # noqa: E402
from coflo.training.global_training import global_incident                      # noqa: E402
from coflo.transport.compose import coflo_total                                 # noqa: E402
from coflo.transport.field import FunctionalField                               # noqa: E402
from coflo.transport.link_coupling import scene_coupling                        # noqa: E402
from coflo.transport.links import move                                          # noqa: E402
from coflo.transport.operator import apply_response, rotation_operators         # noqa: E402
from coflo.transport.readout import assemble_values                             # noqa: E402


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class Clock:
    def __init__(self):
        self.rows, self.t = {}, sync()

    def __call__(self, name):
        now = sync()
        self.rows[name] = self.rows.get(name, 0.) + now - self.t
        self.t = now


def state(sc, coupling, ops, net, local, clock):
    """The production composition on the relation; returns R = single + explicit + learned (values, device)."""
    car = sc.carrier
    S = lambda x: apply_response(x, ops, sc.spatial)
    s = coupling.source(); clock("source")
    q = S(s); clock("response")
    E1 = coupling.apply(q); clock("coupling")
    single = S(E1); clock("response")
    E = global_incident(net, (local, coupling.rel), s); clock("generator")
    SE = S(E); clock("response")
    inc = coupling.apply(SE); clock("coupling")
    learned = S(inc); clock("response")
    inc = coupling.apply(single); clock("coupling")
    explicit = S(inc); clock("response")
    R = single.values + explicit.values + learned.values
    assemble_values(R, car, (5, 5, 11, 11), reconstruct=False); clock("assemble")
    return R


parts = state                                   # the composition part by part (four responses, three couplings)


def state_total(sc, coupling, ops, net, local, clock):
    """The same sum as one state (compose.coflo_total); returns its values on the device."""
    R, seconds = coflo_total(sc.adapter, sc.carrier, ops, sc.spatial, launches=1, packets=1, seed=0, generator=net,
                             geometry=(local, coupling.rel), coupling=coupling)
    for k, v in seconds.items():
        clock.rows[k] = clock.rows.get(k, 0.) + v
    clock.t = sync()
    assemble_values(R.values, sc.carrier, (5, 5, 11, 11), reconstruct=False); clock("assemble")
    return R.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--setting", nargs="+", default=["level1", "level2"])
    ap.add_argument("--resolution", type=int, nargs="+", default=[256, 1440])
    ap.add_argument("--spp", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--edits", nargs="+", default=["cube_turn", "rest", "cube_turn", "rest", "cube_turn"])
    ap.add_argument("--path-spp", type=int, nargs="+", default=[1, 4, 16, 64])
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)
    out = dict(args=vars(a), settings={}, camera={}, path_tracer={})
    sc = Scene("diffuse", "rest", 256)
    car = sc.carrier
    net, local = generator(sc)
    for setting in a.setting:
        row = out["settings"][setting] = {}
        rotation = rotation_operators(sc.ops, car)
        for name, ops, state in (("dense", sc.ops, parts), ("rotation", rotation, parts), ("rotation, one state", rotation, state_total)):
            coupling = scene_coupling(sc.adapter, car, ordered=True, **LINKS[setting])
            state(sc, coupling, ops, net, local, Clock())                       # warm-up at rest
            edits, at = [], "rest"
            for pose in a.edits:
                clock = Clock()
                for obj in ("sphere", "cube"):
                    move(car, obj, L.POSES[at][obj], L.POSES[pose][obj])
                clock("set_pose")
                coupling.update(); clock("update")
                R = state(sc, coupling, ops, net, local, clock)
                edits.append(dict(pose=pose, entries=len(coupling.rel.row), source_entries=len(coupling.src.row), flux=float(R.sum()),
                                  seconds=clock.rows, total=sum(clock.rows.values())))
                at = pose
            for obj in ("sphere", "cube"):                                       # back to rest for the next arm
                move(car, obj, L.POSES[at][obj], L.POSES["rest"][obj])
            keys = edits[0]["seconds"].keys()
            row[name] = dict(edits=edits, median={k: float(np.median([e["seconds"][k] for e in edits[1:]])) for k in keys},
                             median_total=float(np.median([e["total"] for e in edits[1:]])))
            print(setting, name, json.dumps({k: round(1000 * v, 1) for k, v in row[name]["median"].items()}),
                  "total ms", round(1000 * row[name]["median_total"], 1), flush=True)
            del coupling
            L.release()
    # camera: first hit, direct light, read of the state
    R = parts(sc, scene_coupling(sc.adapter, car, ordered=True, **LINKS[a.setting[0]]), sc.ops, net, local, Clock())
    for res in a.resolution:
        view = Scene("diffuse", "rest", res)
        field = FunctionalField(view.carrier, 5, 11, values=R.clone())
        for spp in a.spp:
            rows = []
            for k in range(4):
                cam = TransportCamera(view.adapter, view.carrier, spp, L.CAMERA_SEED + k, batch=spp)
                t0 = sync()
                base, records = cam.trace_first()
                t1 = sync()
                h = cam.read(records, field)
                image = base["EMIT"] + base["L1"] + h
                t2 = sync()
                rows.append(dict(trace_first=t1 - t0, read=t2 - t1))
                del cam, base, records, h, image
            out["camera"][f"{res}x{res}_{spp}spp"] = dict(runs=rows, median={k: float(np.median([r[k] for r in rows[1:]])) for k in rows[0]})
            print("camera", res, spp, json.dumps({k: round(1000 * v, 1) for k, v in out["camera"][f"{res}x{res}_{spp}spp"]["median"].items()}), flush=True)
        integrator = mi.load_dict(dict(type="path", max_depth=B.DEPTH, rr_depth=1000))
        for spp in a.path_spp:
            times = []
            for k in range(4):
                t0 = time.perf_counter()
                img = mi.render(view.scene, integrator=integrator, spp=min(spp, 16), seed=k)
                for extra in range(spp // 16 - 1):
                    img = img + mi.render(view.scene, integrator=integrator, spp=16, seed=100 * k + extra + 1)
                np.asarray(img)
                times.append(time.perf_counter() - t0)
            out["path_tracer"][f"{res}x{res}_{spp}spp"] = float(np.median(times[1:]))
            print("path tracer", res, spp, round(1000 * out["path_tracer"][f"{res}x{res}_{spp}spp"], 1), "ms", flush=True)
        del view, field
        L.release()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
