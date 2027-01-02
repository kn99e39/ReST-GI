"""run_tests.py FILE..: test files of tests/ of the checkout that this file lies in, one after the other in this process (one file a process: run.sh once for each; experiments/coflo166/all_tests.sh says why), with what did
not pass in full."""
import gc, os, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path[0] = str(ROOT)                               # (in place of this folder)
import coflo
assert Path(coflo.__file__).resolve().is_relative_to(ROOT), coflo.__file__
import torch
torch.cuda.set_per_process_memory_fraction(.85)
print("coflo of", coflo.__file__, flush=True)
bad, t0 = 0, time.time()
for name in sys.argv[1:]:
    only = name.split(":")                                              # FILE or FILE:test_name
    suite = unittest.defaultTestLoader.loadTestsFromName("tests." + only[0])
    if len(only) > 1:
        suite = unittest.TestSuite(t for group in suite for t in group if t._testMethodName in only[1:])
    r = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    bad += len(r.failures) + len(r.errors)
    print(f"{only[0]}: {r.testsRun} tests, {len(r.failures)} failures, {len(r.errors)} errors, {len(r.skipped)} skipped, {time.time() - t0:.0f} s | torch at most {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    gc.collect()
sys.stdout.flush(); os._exit(1 if bad else 0)
