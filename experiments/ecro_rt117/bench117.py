"""WL117 shared benchmark utilities (protocol wl117.json 'measurement'): synchronised wall timing, statistics, contention checks,
memory snapshots. Primary runs use time_op (one sync before / after each operation); profiling lives elsewhere."""
import json, os, statistics, subprocess, time
from pathlib import Path


def _win_compute_pids():
    """Windows (WDDM, display GPU; WL117 Amendment 1): --query-compute-apps also lists the desktop's C+G processes (dwm, explorer,
    ...). Only pure compute ('C') processes of the plain nvidia-smi table count as foreign compute work."""
    out = subprocess.run(['nvidia-smi', '-i', '0'], capture_output=True, text=True, timeout=10).stdout
    pids, on = [], False
    for ln in out.splitlines():
        if 'Processes:' in ln:
            on = True
            continue
        f = ln.strip('| ').split()
        if on and len(f) >= 5 and f[3].isdigit() and f[4] == 'C':
            pids.append((int(f[3]), -1.0))
    return pids


def nvsmi():
    """(utilisation %, memory used MiB, [(pid, used MiB)] of compute processes) of GPU 0."""
    try:
        q = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout.strip().split(',')
        if os.name == 'nt':
            return float(q[0]), float(q[1]), _win_compute_pids()
        apps = subprocess.run(['nvidia-smi', '-i', '0', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        procs = []
        for a in apps:
            p = [x.strip() for x in a.split(',')]
            if len(p) == 2 and p[0].isdigit():
                procs.append((int(p[0]), float(p[1]) if p[1].replace('.', '').isdigit() else -1.0))
        return float(q[0]), float(q[1]), procs
    except Exception:                                         # noqa: BLE001
        return -1.0, -1.0, []


def cpu_load():
    """Machine CPU utilisation % (all logical CPUs) since the previous call; None without psutil. Recorded, not gated (Amendment 1)."""
    try:
        import psutil
        return float(psutil.cpu_percent(interval=None))
    except Exception:                                         # noqa: BLE001
        return None


def other_procs(procs):
    me = os.getpid()
    return [p for p in procs if p[0] != me]


def contention(window_s=10.0, util_max=5.0, ignore_self=True):
    """Samples nvidia-smi for window_s; returns {'ok', 'max_util', 'others'} (others: foreign compute processes seen)."""
    t0 = time.time(); mu = 0.0; others = set(); cpu = []
    cpu_load()
    while time.time() - t0 < window_s:
        u, _, procs = nvsmi()
        mu = max(mu, u)
        for p in (other_procs(procs) if ignore_self else procs):
            others.add(p[0])
        time.sleep(1.0)
        c = cpu_load()
        if c is not None:
            cpu.append(c)
    return {'ok': (mu < util_max or mu < 0) and not others, 'max_util': mu, 'others': sorted(others),
            'cpu_mean_pct': (sum(cpu) / len(cpu)) if cpu else None, 'cpu_max_pct': max(cpu) if cpu else None}


def wait_idle(window_s=10.0, util_max=5.0, poll_s=30.0, timeout_s=None, log=print):
    t0 = time.time()
    while True:
        c = contention(window_s, util_max)
        if c['ok']:
            return c
        if timeout_s and time.time() - t0 > timeout_s:
            return c
        log(f'GPU busy {c}; waiting')
        time.sleep(poll_s)


def stats(ms):
    s = sorted(ms)
    n = len(s)
    q = lambda f: s[min(n - 1, int(round(f * (n - 1))))]
    return {'n': n, 'median_ms': statistics.median(s), 'mean_ms': statistics.fmean(s), 'p95_ms': q(0.95),
            'p99_ms': q(0.99) if n >= 100 else None, 'min_ms': s[0], 'max_ms': s[-1]}


def time_op(fn, sync, reps, warm=5):
    """cold (first call) + warm-up + reps timed calls, each bracketed by sync. Returns (cold_ms, [ms])."""
    sync(); t = time.perf_counter(); fn(); sync(); cold = 1e3 * (time.perf_counter() - t)
    for _ in range(warm):
        fn()
    sync()
    out = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); fn(); sync(); out.append(1e3 * (time.perf_counter() - t))
    return cold, out


def torch_mem(reset=False):
    import torch
    if reset:
        torch.cuda.reset_peak_memory_stats()
        return None
    return {'allocated_mib': torch.cuda.memory_allocated() / 2 ** 20, 'reserved_mib': torch.cuda.memory_reserved() / 2 ** 20,
            'max_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'max_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20}


def jdump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    json.dump(obj, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
