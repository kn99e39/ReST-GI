"""Resumable detached Stage A execution. Every unit publishes its evidence atomically."""
import argparse
import concurrent.futures
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from freeze123b import HERE, REPO, WL123A, check, digest

PLAN = WL123A / "protocol" / "planA.json"
QUIET = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def main(args):
    root, source, dev = (Path(a).resolve() for a in (args.root, args.source, args.dev))
    for directory in (root, root / "logs", root / "lens_cache", root / "tmp"):
        directory.mkdir(parents=True, exist_ok=True)
    status = root / "chain.status"
    lock = root / "chain.lock"
    with lock.open("x", encoding="utf-8") as locked:
        locked.write(str(os.getpid()))

    def note(msg):
        with status.open("a", encoding="utf-8") as stream:
            stream.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")
        print(msg, flush=True)

    env = dict(os.environ, PYTHONUTF8="1", D01_LOOP_RECORD="0", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("SI123A_DEV", None)

    def run(name, script, *parts):
        local_env = dict(env)
        # Separate Dr.Jit caches avoid concurrent writes in the Windows driver cache.
        tmp = root / "tmp" / threading.current_thread().name
        tmp.mkdir(exist_ok=True)
        local_env.update(TMP=str(tmp), TEMP=str(tmp))
        with (root / "logs" / (name + ".log")).open("ab") as log:
            subprocess.run([sys.executable, "-u", str(HERE / script), *map(str, parts)],
                           cwd=REPO, env=local_env, stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=QUIET)

    gpu = None
    try:
        check()
        note(f"START Stage A, pid={os.getpid()} workers={args.workers} freeze={args.freeze}")
        gpu = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw",
             "--format=csv", "-l", "5", "-f", str(root / f"gpu_{os.getpid()}.csv")], creationflags=QUIET)
        if not (root / "tests.json").exists():
            run("tests", "test123b_recon.py", dev, root / "tests.json")
        if not json.loads((root / "tests.json").read_text(encoding="utf-8"))["all_pass"]:
            raise RuntimeError("Focused tests failed")
        # Copy geometry by hash into the experiment-local cache before workers start.
        import shutil
        for p in (source / "lens_cache").rglob("*.ply"):
            target = root / "lens_cache" / p.relative_to(source / "lens_cache")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(p, target)
            if digest(target) != digest(p):
                raise RuntimeError(f"Lens geometry differs from WL123A: {p.name}")
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        rows = [(wl, view, seed, plan["spp"].get(wl[0], plan["spp"]["default"]))
                for wl, views in plan["workloads"].items() for view in views for seed in (0, 1)]
        rows.sort(key=lambda r: (r[1] != "VTLL", r[1] != "ZC", r))
        done = [(row, root / f"recon_{row[0]}_{row[1]}_s{row[2]}.npz") for row in rows]
        pending = [row for row, target in done if not target.exists()]
        completed = len(rows) - len(pending)
        note(f"STEP probes {completed}/{len(rows)} already present")

        def probe(row):
            wl, view, seed, _ = row
            run(f"probe_{wl}_{view}_s{seed}", "jobs123b_recon.py", root, source, *row, "--reuse-wl123a")

        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as workers:
            running = {workers.submit(probe, row): row for row in pending}
            while running:
                finished, _ = concurrent.futures.wait(running, timeout=60,
                                                       return_when=concurrent.futures.FIRST_COMPLETED)
                if not finished:
                    note(f"ACTIVE probes {completed}/{len(rows)}")
                for future in finished:
                    row = running.pop(future)
                    try:
                        future.result()
                    except Exception as err:
                        errors.append(row)
                        note(f"PROBE_FAILED {row}: {err}")
                    else:
                        completed += 1
                        note(f"PROBE_DONE {completed}/{len(rows)} {row}")
        if errors:
            raise RuntimeError(f"{len(errors)} probe jobs failed; resume preserves completed jobs")
        note("STEP measure and analyze")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers:
            analysis = workers.submit(run, "analysis", "analyze123b_recon.py", root, PLAN, args.analysis_workers)
            run("measure_S128", "measure123b_recon.py", root, source, "S128", "ZC")
            run("measure_L132", "measure123b_recon.py", root, source, "L132", "VTLL")
            analysis.result()
        stage = json.loads((root / "stageA.json").read_text(encoding="utf-8"))
        note(f"DONE Stage A outcome={stage['outcome']} selected={stage['selected']}")
    except BaseException as e:
        note(f"FAILED {e}")
        raise
    finally:
        if gpu is not None:
            gpu.terminate()
            gpu.wait()
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "dev", "freeze"):
        cli.add_argument("--" + key, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--analysis-workers", type=int, default=4)
    main(cli.parse_args())
