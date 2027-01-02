"""all_tests.py [FILE..]: test files of tests/ (default: all), each in this process one after the other, under results/coflo150a/capped.py (a bound on the process's memory). all_tests.sh runs every file in a process of its own:
in one process for all of them the memory of 54 files adds up and the run ends in the middle (worklog 166)."""
import gc, os, sys, time, unittest
from pathlib import Path
os.chdir("C:/Projects/ReST-GI"); sys.path.insert(0, "C:/Projects/ReST-GI")
ran = 0; bad = []; t0 = time.time(); files = [Path("tests") / (n if n.endswith(".py") else n + ".py") for n in sys.argv[1:]] or sorted(Path("tests").glob("test_*.py"))
for f in files:
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName("tests." + f.stem)
    except Exception as e:
        bad.append(f"{f.stem}: not loaded: {e}"); continue
    r = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w")).run(suite); ran += r.testsRun
    for case, text in [*r.failures, *r.errors]: bad.append(f"{case.id()}: {text.strip().splitlines()[-1][:200]}")
    print(f"{f.stem}: {r.testsRun} tests, {len(r.failures)} failures, {len(r.errors)} errors, {len(r.skipped)} skipped, {time.time() - t0:.0f} s", flush=True); gc.collect()
for b in bad: print("   not passed:", b, flush=True)
sys.stdout.flush(); os._exit(1 if bad else 0)
