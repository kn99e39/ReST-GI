"""How far two builds of the same states are apart: dense states and states on a layout with reference lattices, same seed, on the
scene of tests/test_coflo_layout_domains.py. Prints the relative L2 of the flux per patch of every pair.

    python layout_repeat.py [builds]
"""
import itertools
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_coflo_layout_domains import TestLayoutDomains as T      # noqa: E402

T.setUpClass()
t, n = T(), int(sys.argv[1]) if len(sys.argv) > 1 else 4
x = {f"dense{i}": t.states(None) for i in range(n)}
x.update({f"layout{i}": t.states(T.full) for i in range(n)})
x["seed"] = t.states(None, seed=900)
for name in ("q", "single", "b3"):
    rows = {}
    for a, b in itertools.combinations(x, 2):
        key = f"{a.rstrip('0123456789')}-{b.rstrip('0123456789')}"
        rows.setdefault(key, []).append(float(f"{float((x[a][name] - x[b][name]).norm() / x[a][name].norm()):.3g}"))
    print(json.dumps({name: {k: sorted(v) for k, v in rows.items()}}), flush=True)
sys.stdout.flush()
os._exit(0)
