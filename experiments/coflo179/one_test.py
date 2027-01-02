"""one_test.py ROOT FILE: one test file of ROOT/tests in this process (under results/coflo150a/capped.py), with the package coflo of ROOT; one line for the file, and one for every test that did not pass."""
import os, sys, time, unittest
from pathlib import Path
ROOT, name = Path(sys.argv[1]).resolve(), sys.argv[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import coflo                                                            # noqa: E402
assert Path(coflo.__file__).resolve().is_relative_to(ROOT), coflo.__file__
t0, bad = time.time(), []
try:
    suite = unittest.defaultTestLoader.loadTestsFromName("tests." + name)
    r = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w")).run(suite)
    for case, text in [*r.failures, *r.errors]: bad.append(f"{case.id()}: {text.strip().splitlines()[-1][:300]}")
    print(f"{name}: {r.testsRun} tests, {len(r.failures)} failures, {len(r.errors)} errors, {len(r.skipped)} skipped, {time.time() - t0:.0f} s", flush=True)
except Exception as e:
    bad.append(f"{name}: not loaded: {e}"); print(f"{name}: not loaded", flush=True)
for b in bad: print("   not passed:", b, flush=True)
sys.stdout.flush(); os._exit(1 if bad else 0)
