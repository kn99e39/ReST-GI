"""run_tests.py FILE..: worklog 174: test files of tests/ by the code of COFLO174_ROOT, one after the other in this process (run.sh: one launch a file, as experiments/coflo166/all_tests.sh does: in one process
for many of them the memory adds up)."""
import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import first                                                            # noqa: F401  (first)
import gc, time, unittest
os.chdir(first.ROOT); ran, bad, t0 = 0, [], time.time()
for name in sys.argv[1:]:
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName("tests." + name)
    except Exception as e:
        bad.append(f"{name}: not loaded: {e}"); continue
    r = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w")).run(suite); ran += r.testsRun
    for case, text in [*r.failures, *r.errors]: bad.append(f"{case.id()}: {' | '.join(text.strip().splitlines()[-4:])[:900]}")
    for case, text in r.skipped: print("   skipped:", case.id(), text[:300], flush=True)
    print(f"{name}: {r.testsRun} tests, {len(r.failures)} failures, {len(r.errors)} errors, {len(r.skipped)} skipped, {time.time() - t0:.0f} s", flush=True); gc.collect()
for b in bad: print("   not passed:", b, flush=True)
sys.stdout.flush(); os._exit(1 if bad else 0)
