"""WL119B (D01B) job runner (copy of ecro_d01/jobs_d01.py, run from ecro_d01b): run the python jobs listed in a file (one job per line: the script and its arguments) with N concurrent
processes. Each job script skips an existing output, so a re-run resumes. A failed job is retried once; the runner exits 1 if any
job failed twice. Progress is logged at least every 60 s.
  python jobs_b.py JOBFILE NPROC LOG"""
import os, shlex, subprocess, sys, tempfile, time

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


def main(jobfile, nproc, logf):
    global TMPD
    TMPD = os.path.dirname(os.path.abspath(logf))      # job output buffers next to the log (not the shared /tmp)
    jobs = [l.strip() for l in open(jobfile) if l.strip() and not l.startswith('#')]
    pending = [(j, 0) for j in jobs]; running = []; failed = []; done = 0; t0 = time.time(); last = 0
    with open(logf, 'a') as L:
        L.write(f'START {time.strftime("%Y-%m-%d %H:%M:%S")} {jobfile} n={len(jobs)} nproc={nproc}\n'); L.flush()
        while pending or running:
            while pending and len(running) < nproc:
                j, tries = pending.pop(0)
                fo = tempfile.TemporaryFile(dir=TMPD)   # a file, not a pipe: a job that prints a lot cannot block on a full pipe buffer
                p = subprocess.Popen([PY, '-u'] + shlex.split(j), cwd=HERE, stdout=fo, stderr=subprocess.STDOUT)
                running.append((p, j, tries, time.time(), fo))
            time.sleep(0.5)
            still = []
            for p, j, tries, ts, fo in running:
                rc = p.poll()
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
                        f'elapsed={time.time() - t0:.0f}s\n'); L.flush()
        L.write(f'END {time.strftime("%Y-%m-%d %H:%M:%S")} done={done}/{len(jobs)} failed={len(failed)} elapsed={time.time() - t0:.0f}s\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
