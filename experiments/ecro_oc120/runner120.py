"""WL120 (OCQ v1) job runner (from ecro_d01b/jobs_b.py = ecro_d01/jobs_d01.py, run from ecro_oc120): run the python jobs listed in a file
(one job per line: the script and its arguments) with at most N concurrent processes AND an estimated GPU-memory budget (a 24 GB card:
six lens camera passes at once filled it in development chain 5 and two jobs never recovered).  Each job script skips an existing output,
so a re-run resumes.  A job that exceeds JOB_TIMEOUT_S is killed and counts as failed.  A failed job is retried once; the runner exits 1
if any job failed twice.  Progress is logged at least every 60 s.
  python runner120.py JOBFILE NPROC LOG"""
import os, shlex, subprocess, sys, tempfile, time

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
GPU_BUDGET_GB = 20.5            # of 24 GB: the estimated per-job GPU memory below must fit (headroom for spikes and the driver)
JOB_TIMEOUT_S = 7200            # a job running longer is killed (development: the longest job took ~1 min at 1/8 budget)


def gpu_cost_gb(job):
    """Estimated peak GPU memory of a job (development chains 4-5, LabServer69 RTX 3090): lens camera passes ~4-4.5 GB (moved / rotated
    lens views build a second scene), sphere camera passes ~3 GB, E1 ~2-3.5 GB, maps / references / contract ~2-3 GB, bench ~6 GB."""
    a = job.split()
    kind = a[2] if len(a) > 2 else ''
    if kind == 'cpass':
        return 5.0 if a[3].startswith('LZ') else 3.3
    return {'e1': 3.5, 'bench': 6.0, 'mapbuild': 3.0, 'ref': 2.5, 'contract': 3.0}.get(kind, 3.0)


def main(jobfile, nproc, logf):
    global TMPD
    TMPD = os.path.dirname(os.path.abspath(logf))      # job output buffers next to the log (not the shared /tmp)
    jobs = [l.strip() for l in open(jobfile) if l.strip() and not l.startswith('#')]
    pending = [(j, 0) for j in jobs]; running = []; failed = []; done = 0; t0 = time.time(); last = 0
    with open(logf, 'a') as L:
        L.write(f'START {time.strftime("%Y-%m-%d %H:%M:%S")} {jobfile} n={len(jobs)} nproc={nproc} gpu_budget_gb={GPU_BUDGET_GB} '
                f'timeout_s={JOB_TIMEOUT_S}\n'); L.flush()
        while pending or running:
            used = sum(gpu_cost_gb(j) for _, j, _, _, _ in running)
            i = 0
            while i < len(pending) and len(running) < nproc:
                j, tries = pending[i]
                c = gpu_cost_gb(j)
                if running and used + c > GPU_BUDGET_GB:   # this job does not fit now: try a lighter one later in the list
                    i += 1; continue
                pending.pop(i)
                fo = tempfile.TemporaryFile(dir=TMPD)   # a file, not a pipe: a job that prints a lot cannot block on a full pipe buffer
                p = subprocess.Popen([PY, '-u'] + shlex.split(j), cwd=HERE, stdout=fo, stderr=subprocess.STDOUT)
                running.append((p, j, tries, time.time(), fo)); used += c
            time.sleep(0.5)
            still = []
            for p, j, tries, ts, fo in running:
                rc = p.poll()
                if rc is None and time.time() - ts > JOB_TIMEOUT_S:
                    p.kill(); p.wait(); rc = -9
                    L.write(f'TIMEOUT after {JOB_TIMEOUT_S}s {j}\n'); L.flush()
                if rc is None:
                    still.append((p, j, tries, ts, fo)); continue
                fo.seek(0); outp = fo.read().decode(errors='replace'); fo.close()
                if rc == 0:
                    done += 1
                else:
                    L.write(f'FAIL rc={rc} try={tries} {j}\n{outp[-3000:]}\n'); L.flush()
                    if tries == 0:
                        pending.append((j, 1))
                    else:
                        failed.append(j)
            running = still
            if time.time() - last > 60:
                last = time.time()
                L.write(f'PROGRESS {time.strftime("%H:%M:%S")} done={done}/{len(jobs)} running={len(running)} failed={len(failed)} '
                        f'gpu_est_gb={sum(gpu_cost_gb(j) for _, j, _, _, _ in running):.1f} elapsed={time.time() - t0:.0f}s\n'); L.flush()
        L.write(f'END {time.strftime("%Y-%m-%d %H:%M:%S")} done={done}/{len(jobs)} failed={len(failed)} elapsed={time.time() - t0:.0f}s\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
