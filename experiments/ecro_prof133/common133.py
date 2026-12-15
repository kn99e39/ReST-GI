"""WL133 shared profiling utilities (protocol protocol/prof133.json 'measurement').

Pure Python + torch; imports no Mitsuba. Every workload harness passes its own `sync` (torch.cuda.synchronize, plus
dr.sync_thread where Dr.Jit runs) so that every timed interval ends with all submitted GPU work complete.

  time_block(fn, sync, warm, n)   uninstrumented synchronised wall timing (one sync before and after each call)
  Events                          CUDA-event substage timing (instrumented runs only; overhead measured separately)
  torch_prof(fn)                  torch.profiler summary of one call: kernel launches, summed kernel time, CPU time, top kernels
  mem / MemTrack                  torch allocated / reserved / peak snapshots and per-stage peak deltas
  Sampler                         background nvidia-smi sampler (utilisation, memory used) during a block
  nbytes(obj)                     logical bytes of tensors / sparse tensors / nested containers
"""
import hashlib, json, os, platform, statistics, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
sys.path.insert(0, str(EXP / 'ecro_rt117'))
import bench117 as BN  # noqa: E402  (WL117 contention / nvidia-smi helpers, unchanged)

PROTOCOL = HERE / 'protocol' / 'prof133.json'
OUT = Path(os.environ.get('PROF133_OUT') or (REPO / 'results' / 'prof133'))
WARM_MIN_S = float(os.environ.get('PROF133_WARM_MIN_S', '1.0'))   # minimum warm-up seconds per timed block


def protocol():
    return json.loads(PROTOCOL.read_text(encoding='utf-8'))


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default), encoding='utf-8')
    tmp.replace(path)


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def git_head():
    try:
        return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty(paths):
    try:
        return subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', *map(str, paths)],
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def env_record(extra=None):
    import torch
    e = {'python': sys.version.split()[0], 'executable': sys.executable, 'platform': platform.platform(),
         'torch': torch.__version__, 'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
         'git_head': git_head(), 'prof133_modules_sha256': {p.name: sha_file(p) for p in sorted(HERE.glob('*.py'))},
         'protocol_sha256': sha_file(PROTOCOL) if PROTOCOL.exists() else None,
         'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32}
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,clocks.max.sm,clocks.max.mem,power.limit',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=10).stdout.strip()
        e['nvidia_smi'] = q
    except Exception:  # noqa: BLE001
        pass
    if extra:
        e.update(extra)
    return e


# ------------------------------------------------------------------------------------------------ statistics
def stats(xs):
    xs = sorted(float(x) for x in xs)
    n = len(xs)
    q = lambda p: xs[min(n - 1, max(0, int(round(p * (n - 1)))))]
    med = statistics.median(xs)
    return {'n': n, 'median': med, 'mean': statistics.fmean(xs), 'min': xs[0], 'max': xs[-1], 'p05': q(0.05), 'p25': q(0.25),
            'p75': q(0.75), 'p95': q(0.95), 'iqr_rel': (q(0.75) - q(0.25)) / med if med > 0 else None,
            'cv': (statistics.pstdev(xs) / statistics.fmean(xs)) if n > 1 and statistics.fmean(xs) > 0 else None}


def time_block(fn, sync, warm, n, keep=True):
    """Warm-up calls (excluded) then n measured calls, each bracketed by sync(). Returns (stats ms, samples ms, first warm-up ms)."""
    sync()
    t = time.perf_counter(); fn(); sync(); first = 1e3 * (time.perf_counter() - t)
    # warm-up = at least `warm` calls AND at least WARM_MIN_S seconds (GPU clock ramp-up; dev run
    # 2026-12-15 showed short blocks measured before the clocks settled), capped at 1000 calls
    t0, k = time.perf_counter(), 1
    while k < warm or (time.perf_counter() - t0 < WARM_MIN_S and k < 1000):
        fn(); sync(); k += 1
    sync()
    ms = []
    for _ in range(n):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        ms.append(1e3 * (time.perf_counter() - t))
    st = stats(ms)
    st['sm_clock_mhz_after'] = sm_clock()
    return st, (ms if keep else None), first


def sm_clock():
    """Current SM clock (MHz) from nvidia-smi, read outside every timed interval (clock ramp-up check)."""
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=clocks.sm', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10).stdout.split()
        return float(o[0]) if o else None
    except Exception:
        return None


class Events:
    """Named CUDA events in stream order; durations between consecutive marks (instrumented runs only)."""

    def __init__(self, enabled=True):
        import torch
        self.torch, self.enabled, self.marks = torch, enabled, []

    def mark(self, name):
        if not self.enabled:
            return
        e = self.torch.cuda.Event(enable_timing=True)
        e.record()
        self.marks.append((name, e))

    def durations(self):
        self.torch.cuda.synchronize()
        out = {}
        for (n0, e0), (n1, e1) in zip(self.marks[:-1], self.marks[1:]):
            out[n1] = out.get(n1, 0.0) + e0.elapsed_time(e1)
        if len(self.marks) >= 2:
            out['_total'] = self.marks[0][1].elapsed_time(self.marks[-1][1])
        return out


def event_profile(run, reps, warm=2):
    """run(ev) records marks; returns {stage: stats over reps} (warm-up excluded)."""
    per = {}
    for i in range(reps + warm):
        ev = Events()
        run(ev)
        d = ev.durations()
        if i < warm:
            continue
        for k, v in d.items():
            per.setdefault(k, []).append(v)
    return {k: stats(v) for k, v in per.items()}


def torch_prof(fn, sync, top=20, trace=None):
    """One profiled call after one unprofiled warm call. Kernel launches / summed kernel time / CPU self time / top kernels /
    memcpy counts. Summed kernel time is aggregate GPU work, not elapsed time."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    fn(); sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as p:
        fn(); sync()
    if trace:
        Path(trace).parent.mkdir(parents=True, exist_ok=True)
        p.export_chrome_trace(str(trace))
    ev = p.key_averages()
    dt = lambda e: getattr(e, 'device_time_total', getattr(e, 'cuda_time_total', 0.0))
    kern = [e for e in ev if e.device_type is not None and 'CUDA' in str(e.device_type) and dt(e) > 0]
    memcpy = [e for e in ev if 'Memcpy' in e.key or 'memcpy' in e.key.lower()]
    top_k = sorted(kern, key=dt, reverse=True)[:top]
    return {'kernel_launches': int(sum(e.count for e in kern)), 'kernel_time_ms': sum(dt(e) for e in kern) / 1e3,
            'cpu_self_time_ms': sum(e.self_cpu_time_total for e in ev) / 1e3,
            'memcpy_events': [{'name': e.key[:60], 'count': e.count, 'device_ms': dt(e) / 1e3} for e in memcpy],
            'top_kernels': [{'name': e.key[:110], 'count': e.count, 'device_ms': dt(e) / 1e3} for e in top_k]}


# ------------------------------------------------------------------------------------------------ memory
def mem():
    import torch
    return {'allocated': int(torch.cuda.memory_allocated()), 'reserved': int(torch.cuda.memory_reserved()),
            'peak_allocated': int(torch.cuda.max_memory_allocated()), 'peak_reserved': int(torch.cuda.max_memory_reserved())}


class MemTrack:
    """Per-stage live-memory deltas: allocated after - before, and peak-during - before (transient working set)."""

    def __init__(self, sync):
        import torch
        self.torch, self.sync, self.rows = torch, sync, {}

    def run(self, name, fn):
        self.sync()
        a0 = self.torch.cuda.memory_allocated()
        self.torch.cuda.reset_peak_memory_stats()
        out = fn()
        self.sync()
        a1 = self.torch.cuda.memory_allocated()
        pk = self.torch.cuda.max_memory_allocated()
        self.rows[name] = {'allocated_before': int(a0), 'allocated_after': int(a1), 'retained_delta': int(a1 - a0),
                           'transient_peak_over_before': int(pk - a0), 'reserved_after': int(self.torch.cuda.memory_reserved())}
        return out


def nbytes(o):
    """Logical bytes held by tensors in o (dense: numel * element size; sparse CSR / COO: values + indices)."""
    import torch
    if o is None:
        return 0
    if isinstance(o, torch.Tensor):
        if o.layout == torch.sparse_csr:
            return int(o.values().nbytes + o.col_indices().nbytes + o.crow_indices().nbytes)
        if o.is_sparse:
            o = o.coalesce()
            return int(o.values().nbytes + o.indices().nbytes)
        return int(o.numel() * o.element_size())
    if isinstance(o, dict):
        return sum(nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(nbytes(v) for v in o)
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return int(o.nbytes)
    except ImportError:
        pass
    return 0


def tensor_inventory(obj, prefix='', depth=2, seen=None):
    """{dotted name: bytes} of tensor attributes of an object (one level of nesting into dicts / modules)."""
    import torch
    seen = seen if seen is not None else set()
    out = {}
    items = obj.items() if isinstance(obj, dict) else (vars(obj).items() if hasattr(obj, '__dict__') else [])
    for k, v in items:
        name = f'{prefix}{k}'
        if id(v) in seen:
            continue
        if isinstance(v, torch.Tensor):
            seen.add(id(v))
            out[name] = nbytes(v)
        elif isinstance(v, torch.nn.Module):
            seen.add(id(v))
            out[name] = sum(nbytes(p) for p in v.parameters()) + sum(nbytes(b) for b in v.buffers())
        elif isinstance(v, (dict,)) and depth > 0:
            out.update(tensor_inventory(v, name + '.', depth - 1, seen))
    return {k: v for k, v in out.items() if v}


# ------------------------------------------------------------------------------------------------ GPU sampler
class Sampler:
    """nvidia-smi utilisation / memory samples at ~period seconds while a block runs (coarse: driver averaging window)."""

    def __init__(self, period=0.5):
        self.period, self.samples, self._stop = period, [], threading.Event()

    def __enter__(self):
        self.t0 = time.time()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            u, m, _ = BN.nvsmi()
            self.samples.append((time.time() - self.t0, u, m))
            self._stop.wait(self.period)

    def __exit__(self, *a):
        self._stop.set()
        self.th.join(timeout=15)

    def summary(self):
        us = [s[1] for s in self.samples if s[1] >= 0]
        ms = [s[2] for s in self.samples if s[2] >= 0]
        return {'n': len(self.samples), 'util_mean': statistics.fmean(us) if us else None, 'util_max': max(us) if us else None,
                'mem_used_max_mib': max(ms) if ms else None}


def gate(log=print, window_s=10.0, util_max=5.0, timeout_s=3 * 3600):
    """Contention gate before a measurement block (WL117 rule): no foreign compute process and utilisation < util_max for window_s."""
    c = BN.wait_idle(window_s, util_max, 30.0, timeout_s, log)
    return c


def nvtx(name):
    import torch
    return torch.cuda.nvtx.range(name)


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *a):
        s = time.strftime('%Y-%m-%dT%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(s + '\n')


def flush_profiler():
    """cudaProfilerStop() flushes Nsight Systems' CUDA trace buffers (--flush-on-cudaprofilerstop defaults to true);
    harmless without a profiler. Called before os._exit, which is kept for the Dr.Jit 1.5 Windows shutdown fault."""
    try:
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    except Exception:
        pass
