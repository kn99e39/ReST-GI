"""WL145: checks of the kernel link relation (``coflo.transport.links_kernels``) on the room fixture.

    python links_fused.py <out.json> [--start rest] [--to cube_turn]     (also checks itself against the tensor version)

``main`` belongs to the relation as WL145 left it (e74cdddf). What it checks is now a test, tests/test_coflo_links.py.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import drjit as dr                                                              # noqa: E402,F401

import links_blocks as K                                                        # noqa: E402
from links_blocks import B, L, DT, BlockLinks, Elements, torch                  # noqa: E402,F401
from coflo.transport.links_kernels import KernelLinkRelation                    # noqa: E402


class FusedLinks(K.FixtureLight, KernelLinkRelation):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="rest")
    ap.add_argument("--to", nargs="+", default=["cube_turn"])
    ap.add_argument("--repeat", type=int, default=4)
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)
    cfg = dict(eps=1., max_level=6, vis_level=2, r0=1, eps_r=4., max_r=2, keys=True)
    rows = []
    for target in a.to:
        fx = L.fixture("P", a.start)
        car = fx.carrier
        tables = Elements(car, 6)
        plain = BlockLinks(car, tables=tables, **cfg)
        build = lambda: FusedLinks(car, tables=tables, chunk=1 << 22, **cfg)
        full0 = [build() for _ in range(a.repeat)]
        rel = full0[-1]
        # against the tensor version: the same entries, coefficients equal to rounding
        oa, ob = torch.argsort(plain.ent["key"]), torch.argsort(rel.ent["key"])
        same_keys = len(oa) == len(ob) and bool((plain.ent["key"][oa] == rel.ent["key"][ob]).all())
        worst = float(((plain.ent["coef"][oa] - rel.ent["coef"][ob]).abs() / plain.ent["coef"][oa].abs().clamp_min(1e-12)).max()) if same_keys else None
        row = dict(start=a.start, to=target, tensor_full_s=round(plain.seconds, 4), fused_full_s=[round(r.seconds, 4) for r in full0],
                   fused_full_times={k: round(v, 4) for k, v in rel.times.items()}, same_links_as_tensor_version=same_keys,
                   entry_counts=(len(oa), len(ob)), worst_relative_coefficient_difference=worst, **rel.stats)
        del full0, plain
        moved = [n for n in L.POSES[target] if not (L.POSES[target][n] == L.POSES[a.start][n]).all()]
        for n in moved:
            K.move(car, n, L.POSES[a.start][n], L.POSES[target][n])
        counts = rel.update()
        row.update(moved=moved, update_s=round(rel.seconds, 4), update_times={k: round(v, 4) for k, v in rel.times.items()}, **{f"update_{k}": v for k, v in counts.items()})
        full1 = [build() for _ in range(a.repeat)]
        ok, diff = K.same_entries(rel, full1[-1])
        row.update(full_target_s=[round(r.seconds, 4) for r in full1], same_as_full_rebuild=ok, differing=diff)
        times = []
        for _ in range(3):                                                   # warm updates there and back
            for src, dst in ((target, a.start), (a.start, target)):
                for n in moved:
                    K.move(car, n, L.POSES[src][n], L.POSES[dst][n])
                rel.update()
                times.append(round(rel.seconds, 4))
        ok2, _ = K.same_entries(rel, build())           # the poses went there and back: compare at the matrices of now
        row.update(update_warm_s=times, same_after_six_more_updates=ok2)
        rows.append(row)
        print(json.dumps(row), flush=True)
        del rel, full1, tables
        L.release()
    Path(a.out).write_text(json.dumps(dict(rows=rows), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
