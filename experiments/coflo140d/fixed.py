"""fixed.py ROOT: worklog 140D: `see` and `see_again` of ROOT/coflo/transport/cluster_relation.cu without a branch around the trace: with it the launch of a link that traces a segment and then lets a short one by does not end (LabServer69, driver 550.54.15)."""
from pathlib import Path
import sys
p = Path(sys.argv[1]) / "coflo/transport/cluster_relation.cu"; t = p.read_text(encoding="utf8")
for was, new in (("        if (far <= 2 * lift || passes(scene.world, from, d, lift, far - lift, kinds)) pass |= 1u << k;",
                  "        const bool close = far <= 2 * lift;             // its ray asks nothing. (A branch around the trace instead: a driver, 550.54, makes a loop of it that does not end)\n"
                  "        if (passes(scene.world, from, d, lift, close ? 2 * lift : far - lift, close ? 0 : kinds)) pass |= 1u << k;"),
                 ("        if (far > 2 * lift && !passes(scene.world, from, 1 / far * way, lift, far - lift, kinds)) pass &= ~(1u << k);",
                  "        const bool close = far <= 2 * lift;             // (see)\n"
                  "        if (!passes(scene.world, from, 1 / most(far, 1e-12f) * way, lift, close ? 2 * lift : far - lift, close ? 0 : kinds)) pass &= ~(1u << k);")):
    assert t.count(was) == 1; t = t.replace(was, new)
p.write_text(t, encoding="utf8"); print("written", p)
