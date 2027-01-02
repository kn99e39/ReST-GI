"""one_test.py FILE..: test files of tests/ in this process (one file a process is the rule: experiments/coflo166/all_tests.sh), on the package coflo of this checkout."""
import gc, os, sys, time, unittest
ROOT = os.environ["COFLO170_ROOT"]; os.chdir(ROOT); sys.path.insert(0, ROOT)
import coflo
assert os.path.abspath(coflo.__file__).lower().startswith(os.path.abspath(ROOT).lower()), coflo.__file__
print("coflo:", coflo.__file__, flush=True)
import torch
torch.cuda.set_per_process_memory_fraction(.85)
bad, t0 = [], time.time()
for name in sys.argv[1:]:
    suite = unittest.defaultTestLoader.loadTestsFromName("tests." + name)
    r = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    for case, text in [*r.failures, *r.errors]: bad.append(f"{case.id()}: {text.strip().splitlines()[-1][:300]}")
    print(f"{name}: {r.testsRun} tests, {len(r.failures)} failures, {len(r.errors)} errors, {len(r.skipped)} skipped, {time.time() - t0:.0f} s; torch peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB", flush=True); gc.collect()
for b in bad: print("   not passed:", b, flush=True)
sys.stdout.flush(); os._exit(1 if bad else 0)
