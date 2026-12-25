"""How far two builds of the same states are apart: dense states and states on a layout with reference lattices, same seed, on the
scene of tests/test_coflo_layout_domains.py. Prints the relative L2 of the flux per patch of every pair, and how often the former rule
of test_reference_lattices_everywhere_equal_the_dense_states (distance < 3 x the distance of one pair of dense builds + 1e-3)
(until 2026-12-25) fails over all choices of the three builds: with a layout build as the third one, and with a dense build in its place (control).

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
    far = {(a, b): float((x[a][name] - x[b][name]).norm() / x[a][name].norm()) for a, b in itertools.permutations(x, 2)}
    dense = [k for k in x if k.startswith("dense")]
    for what, third in (("layout", [k for k in x if k.startswith("layout")]), ("dense", dense)):
        fails = [far[a, c] >= 3 * far[a, b] + 1e-3 for a, b in itertools.permutations(dense, 2) for c in third if c not in (a, b)]
        print(f"  {name}: the former rule fails in {sum(fails)} of {len(fails)} choices with a {what} build as the third", flush=True)
sys.stdout.flush()
os._exit(0)
