"""WL145 measurement: the link coupling (coflo.transport.link_coupling) against the traced coupling of the canonical
composition (coflo.transport.compose._couple) on the room fixture.

For one pose: s = source state, q = S s (the canonical first response, learned / compiled operators of the fixture),
then E1 = C q three ways: traced twice with independent seeds (their difference is the noise of the reference) and
through the link relation. The comparison is made on the incident state (per patch, per (patch, bin), per node) and
on single = S E1, the outgoing state the camera reads.

    python coupling_check.py <out.json> [--pose rest cube_turn] [--setting level1 level2]
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, torch                                                     # noqa: E402
from links_fused import FusedLinks                                              # noqa: E402
from coflo.transport import compose                                             # noqa: E402
from coflo.transport.link_coupling import LinkCoupling                          # noqa: E402

SETTINGS = {"level2": (1., 6, 2, 2, 4., 2), "level1": (1., 6, 1, 1, 4., 1)}


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def levels(field, car):
    """The state's flux at three resolutions: per patch, per (patch, bin), per node (RGB kept)."""
    v = field.values.view(car.NP, car.NB, -1, 3).double()
    return dict(patch=v.sum((1, 2)), address=v.sum(2), node=v)


def difference(a, b, car):
    """Relative root mean square difference of two states (a against b) at the three resolutions, and the flux ratio."""
    x, y = levels(a, car), levels(b, car)
    out = {k: float(((x[k] - y[k]) ** 2).sum().sqrt() / (y[k] ** 2).sum().sqrt()) for k in x}
    out["total_flux_ratio"] = float(x["patch"].sum() / y["patch"].sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--pose", nargs="+", default=["rest", "cube_turn"])
    ap.add_argument("--setting", nargs="+", default=["level1", "level2"])
    ap.add_argument("--packets", type=int, default=1 << 22)
    ap.add_argument("--launches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=145700)
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)
    rows = []
    for pose in a.pose:
        fx = L.fixture("P", pose)
        car = fx.carrier
        respond = lambda x, k: compose._respond(x, fx.ops, fx.spatial, None, fx.adapter, a.launches, a.packets, a.seed + 7 * k)
        s = compose._source(fx.adapter, car, a.packets, a.launches, a.seed)
        q = respond(s, 1)
        del s
        traced = []
        for k in range(2):
            t0 = sync()
            traced.append(compose._couple(fx.adapter, car, q, a.launches, a.packets, a.seed + 101 + 1000 * k))
            seconds = sync() - t0
        mean = compose.FunctionalField(car, 7, 7, values=(traced[0].values + traced[1].values) / 2)
        row = dict(pose=pose, patches=int(car.NP), rays_per_traced_coupling=a.packets * a.launches, traced_seconds=seconds,
                   traced_noise=difference(traced[0], traced[1], car), settings={})
        single = [respond(t, 2) for t in traced]
        row["traced_noise_single"] = difference(single[0], single[1], car)
        single_mean = compose.FunctionalField(car, 5, 11, values=(single[0].values + single[1].values) / 2)
        del single, traced
        for name in a.setting:
            v = SETTINGS[name]
            cfg = dict(eps=v[0], max_level=v[1], vis_level=v[2], r0=v[3], eps_r=v[4], max_r=v[5])
            t0 = sync()
            rel = FusedLinks(car, angles=True, ordered=False, **cfg)
            t1 = sync()
            C = LinkCoupling(rel)
            C.apply(q)
            times = []
            for _ in range(3):
                t2 = sync()
                E = C.apply(q)
                times.append(sync() - t2)
            row["settings"][name] = dict(entries=len(rel.row), build_seconds=t1 - t0, apply_seconds=sorted(times)[1],
                                         incident=difference(E, mean, car), single=difference(respond(E, 2), single_mean, car))
            del rel, C, E
            torch.cuda.empty_cache()
        rows.append(row)
        print(json.dumps(row), flush=True)
        del q, mean, single_mean
        L.release()
    Path(a.out).write_text(json.dumps(dict(rows=rows), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
