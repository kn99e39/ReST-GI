"""WL145: checks of the link relation (``coflo.transport.links``) on the room fixture.

The relation itself lives in ``coflo/transport/links.py``; this file keeps the fixture's light, the names the WL145
scripts use and the update-against-rebuild check.

    python links_blocks.py <out.json> --from rest --to cube_turn [--repeat 3]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lib145 as B                                                              # noqa: E402
from lib145 import L, torch                                                     # noqa: E402
from coflo.transport.links import DT, Elements, LinkRelation, move, polygon_projected, same_entries, segment_hits   # noqa: E402,F401

LIGHT = dict(z=2.38, half=.3)                    # the room fixture's light (a rectangle facing down): a blocker


class FixtureLight:
    """Default of the WL145 scripts: without ``free`` the room fixture's light blocks as fixed geometry outside the
    carrier (it is then not a carrier surface)."""

    def __init__(self, car, *args, free=None, **kw):
        if free is None:
            free = ()
            kw["fixed"] = [("rect", torch.tensor([[1 / LIGHT["half"], 0, 0, 0], [0, 1 / LIGHT["half"], 0, 0], [0, 0, 1, -LIGHT["z"]],
                                                  [0, 0, 0, 1]], dtype=DT, device=car.device))]
        super().__init__(car, *args, free=free, **kw)


class BlockLinks(FixtureLight, LinkRelation):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="rest")
    ap.add_argument("--to", nargs="+", default=["cube_turn"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--setting", default="1.0,6,2,1,4.0,2")
    a = ap.parse_args()
    B.add_placements("test", 8, 145300)
    p = a.setting.split(",")
    cfg = dict(eps=float(p[0]), max_level=int(p[1]), vis_level=int(p[2]), r0=int(p[3]), eps_r=float(p[4]), max_r=int(p[5]), keys=True)
    rows = []
    for target in a.to:
        fx = L.fixture("P", a.start)
        car = fx.carrier
        tables = Elements(car, max(cfg["max_level"], cfg["vis_level"]))
        build = lambda: BlockLinks(car, tables=tables, **cfg)
        full0 = [build() for _ in range(a.repeat)]
        rel = full0[-1]
        row = dict(start=a.start, to=target, full_start_s=[round(r.seconds, 4) for r in full0], full_start_times={k: round(v, 4) for k, v in rel.times.items()},
                   **rel.stats)
        del full0
        moved = [n for n in L.POSES[target] if not (L.POSES[target][n] == L.POSES[a.start][n]).all()]
        for n in moved:
            move(car, n, L.POSES[a.start][n], L.POSES[target][n])
        torch.cuda.synchronize()
        counts = rel.update()
        row.update(moved=moved, update_s=round(rel.seconds, 4), update_times={k: round(v, 4) for k, v in rel.times.items()}, **{f"update_{k}": v for k, v in counts.items()})
        full1 = [build() for _ in range(a.repeat)]
        ok, diff = same_entries(rel, full1[-1])
        row.update(full_target_s=[round(r.seconds, 4) for r in full1], full_target_times={k: round(v, 4) for k, v in full1[-1].times.items()},
                   same_as_full_rebuild=ok, differing=diff)
        # and back again, from the updated relation (timing of a warm update)
        for n in moved:
            move(car, n, L.POSES[target][n], L.POSES[a.start][n])
        back = rel.update()
        row.update(update_back_s=round(rel.seconds, 4), update_back_entries_kept=back["entries_kept"])
        rows.append(row)
        print(json.dumps(row), flush=True)
        del rel, full1, tables
        L.release()
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(dict(setting=a.setting, rows=rows, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30), indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
